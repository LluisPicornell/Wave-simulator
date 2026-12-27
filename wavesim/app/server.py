"""Servidor web local de la aplicación, con la biblioteca estándar.

Sólo escucha en este ordenador y pide una clave que se genera al arrancar: desde la consola se puede ejecutar Python,
así que ninguna otra página ni otro usuario del equipo debe poder hablar con él.
"""

from __future__ import annotations

import hmac
import json
import secrets
import tempfile
import threading
import webbrowser
from collections import OrderedDict
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from ..lang import SceneError, Session
from ..lang.context import size_of
from ..lang.lexer import KEYWORDS
from ..lang.reference import STATEMENTS, gallery, help_text, libraries
from ..lang.registry import as_dict
from ..lang.session import CONSTANTS
from ..lang.units import UNITS
from ..lang.values import SceneObject
from ..lang.views import FORMATS, View, save_views
from ..lang.volumes import ORGAN_NAMES
from . import edits
from .assistant import Assistant
from .kernel import Job, Kernel
from .shell import COMMANDS, FigureView

STATIC = Path(__file__).parent / "static"
MAX_BODY = 5_000_000  # bytes de una petición
MAX_VIEW_BYTES = 8e8  # memoria para las vistas que se pueden volver a pedir
MAX_EVENTS = 5000
WAIT = 25.0  # s que se deja esperando al navegador si no hay novedades
_TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml",
          ".png": "image/png", ".gif": "image/gif", ".pdf": "application/pdf", ".csv": "text/csv",
          ".npz": "application/octet-stream", ".onda": "text/plain"}


class EventLog:
    """Lo que va pasando, numerado, para que el navegador pida lo que aún no ha visto.

    Las vistas se guardan aparte y se piden por su número: pueden ocupar varios megas.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._events: list[dict] = []
        self._views: OrderedDict[int, View] = OrderedDict()
        self._next = 1

    def add(self, kind: str, data: dict, replace: str | None = None) -> None:
        """Apunta un suceso. Con ``replace`` sustituye al anterior de la misma clase (el progreso, por ejemplo)."""
        with self._condition:
            if replace is not None:
                self._events = [e for e in self._events if e.get("replace") != replace]
            view = data.get("view")
            if isinstance(view, View):
                self._views[self._next] = view
                data = {**data, "view": self._next, "title": view.title, "viewKind": view.kind,
                        "formats": formats(view)}
                while sum(size_of(vars(v)) for v in self._views.values()) > MAX_VIEW_BYTES and len(self._views) > 1:
                    self._views.popitem(last=False)
            event = {"seq": self._next, "kind": kind, "data": data}
            if replace is not None:
                event["replace"] = replace
            self._events.append(event)
            self._events = self._events[-MAX_EVENTS:]
            self._next += 1
            self._condition.notify_all()

    def since(self, seq: int, wait: float) -> list[dict]:
        """Sucesos posteriores a ``seq``; si no hay, espera hasta ``wait`` segundos."""
        with self._condition:
            self._condition.wait_for(lambda: self._next > seq + 1, wait)
            return [e for e in self._events if e["seq"] > seq]

    def view(self, seq: int) -> View | None:
        with self._condition:
            return self._views.get(seq)

    def forget_results(self) -> None:
        """Quita las vistas y los avisos de ejecuciones anteriores (la conversación y los textos se quedan)."""
        with self._condition:
            self._events = [e for e in self._events if e["kind"] not in ("vista", "aviso", "simulacion", "archivo")]
            self._views.clear()


def formats(view: View) -> list[str]:
    """Extensiones en las que se puede guardar una vista."""
    out = [".png"] if isinstance(view, FigureView) else [".png", ".svg", ".pdf"]
    if view.kind == "pelicula":
        out.append(".gif")
    if view.kind in ("grafica", "tabla"):
        out.append(".csv")
    if view.kind not in ("tabla", "figura"):
        out.append(".npz")
    return out


class _Known:
    """Qué resultados hay calculados en el proceso de cálculo, para que la comprobación lo sepa."""

    def __init__(self):
        self.names: set[str] = set()

    def __contains__(self, key: str) -> bool:
        return key in self.names


class App:
    """Estado de la aplicación: la carpeta, el proceso de cálculo, los sucesos y el asistente."""

    def __init__(self, workdir: str | Path):
        self.workdir = Path(workdir).resolve()
        self.log = EventLog()
        self.names: list[dict] = []
        self.checker = Session(self.workdir)
        self.checker.cache = self.known = _Known()
        self._lock = threading.Lock()  # la sesión de comprobar se comparte entre peticiones
        self.kernel = Kernel(self.workdir, self._on_event)
        self.assistant = Assistant(self.check, self.kernel.submit, self.log.add)

    def close(self) -> None:
        self.assistant.stop()
        self.kernel.close()

    def _on_event(self, job: Job, kind: str, data: dict) -> None:
        if kind == "empieza" and job.kind == "escena":
            self.log.forget_results()
        if kind == "fin" and "names" in data:
            self.names, self.known.names = data["names"], set(data["cached"])
            self.checker.speed.update(data["speed"])
            data = {k: v for k, v in data.items() if k not in ("cached", "speed")}
        origin = {"job": job.id, "source": job.options.get("source", job.kind)}
        self.log.add(kind, {**data, **origin}, replace=f"progreso{job.id}" if kind == "progreso" else None)

    # --- consultas ----------------------------------------------------------
    def info(self) -> dict:
        """Todo lo que la interfaz necesita saber del lenguaje."""
        materials = sorted(k for k, v in CONSTANTS.items() if isinstance(v, SceneObject))
        return {**as_dict(), "statements": [list(s) for s in STATEMENTS], "gallery": gallery(),
                "libraries": libraries(), "keywords": sorted(KEYWORDS), "units": sorted(UNITS), "materials": materials,
                "organs": sorted(ORGAN_NAMES), "commands": COMMANDS, "formats": FORMATS, "workdir": str(self.workdir),
                "assistant": self.assistant.status(), "names": self.names, "busy": self.kernel.busy}

    def check(self, text: str) -> dict:
        """Errores, tiempo previsto y árbol de componentes de una escena."""
        with self._lock:
            out = self.checker.check(text).as_dict()
        try:
            out["outline"] = edits.outline(text)
        except SceneError:
            out["outline"] = None  # con un error de escritura no hay árbol que enseñar
        return out

    def preview(self, text: str, name: str | None) -> dict:
        """Montaje de la escena. A medio escribir es normal que no se pueda dibujar: se dice por qué, sin más."""
        with self._lock:
            try:
                view = self.checker.preview(text, name)
            except SceneError as e:
                return {"view": None, "error": e.message}
            return {"view": view.payload() if view is not None else None}

    def view(self, seq: int) -> dict:
        view = self.log.view(seq)
        if view is None:
            raise FileNotFoundError("esa vista ya no está en memoria: vuelve a ejecutar la escena")
        return view.payload()

    def export(self, seq: int, suffix: str) -> bytes:
        """Una vista en un formato de archivo."""
        view = self.log.view(seq)
        if view is None:
            raise FileNotFoundError("esa vista ya no está en memoria: vuelve a ejecutar la escena")
        if suffix not in formats(view):
            raise SceneError(f"esta vista no se puede guardar en {suffix}")
        if isinstance(view, FigureView):
            return view.png
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"vista{suffix}"
            save_views([view], path)
            return path.read_bytes()

    # --- archivos de la carpeta de trabajo ------------------------------------
    def files(self) -> dict:
        """Escenas y resultados guardados, los más recientes primero."""
        found = []
        for pattern in ("*", "*/*"):
            for p in self.workdir.glob(pattern):
                if p.suffix.lower() in (".onda", *FORMATS) and p.is_file():
                    found.append((p.stat().st_mtime, p.relative_to(self.workdir).as_posix(), p.stat().st_size))
        return {"files": [{"name": name, "modified": when, "size": size, "scene": name.endswith(".onda")}
                          for when, name, size in sorted(found, reverse=True)[:500]]}

    def _path(self, name: str, suffixes: tuple[str, ...]) -> Path:
        path = (self.workdir / name).resolve()
        if not path.is_relative_to(self.workdir) or path.suffix.lower() not in suffixes:
            raise SceneError(f"«{name}» no es un archivo de la carpeta de trabajo")
        return path

    def read(self, name: str) -> dict:
        path = self._path(name, (".onda",))
        return {"name": name, "text": path.read_text(encoding="utf-8"), "modified": path.stat().st_mtime}

    def write(self, name: str, text: str, modified: float | None) -> dict:
        """Guarda una escena. Si el archivo ha cambiado desde que se abrió, no lo pisa."""
        name = name.strip() if name.strip().endswith(".onda") else name.strip() + ".onda"
        path = self._path(name, (".onda",))
        if path.exists() and path.stat().st_mtime != modified:
            raise FileExistsError(f"«{name}» ya existe o ha cambiado fuera de la aplicación")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return {"name": name, "modified": path.stat().st_mtime}

    def download(self, name: str) -> tuple[Path, bytes]:
        path = self._path(name, (".onda", *FORMATS))
        return path, path.read_bytes()


class Handler(BaseHTTPRequestHandler):
    """Rutas: ``/`` y ``/static/…`` para la página; ``/api/…`` para los datos, en JSON."""

    protocol_version = "HTTP/1.1"
    server: "Server"

    def log_message(self, *_) -> None:
        """El registro de peticiones no le dice nada a quien usa la aplicación."""

    # --- seguridad ----------------------------------------------------------
    def _local(self) -> bool:
        """La petición va dirigida a este servidor por su nombre local (evita que otra web apunte aquí su dominio)."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        hosts = {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}
        return host in hosts and (origin is None or origin.removeprefix("http://") in hosts)

    def _allowed(self) -> bool:
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get(self.server.cookie)
        given = cookie.value if cookie else self.headers.get("X-Wavesim-Token", "")
        return hmac.compare_digest(given.encode(), self.server.token.encode())

    # --- respuestas ---------------------------------------------------------
    def _send(self, body: bytes, content_type: str, status: int = 200, **headers: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type + ("; charset=utf-8" if content_type.startswith("text/")
                                                         or content_type.endswith("json") else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; form-action 'none'")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: dict, status: int = 200) -> None:
        self._send(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json", status)

    def _error(self, message: str, status: int, hint: str | None = None) -> None:
        self._json({"error": message, "hint": hint}, status)

    def _answer(self, action) -> None:
        """Responde con lo que dé ``action``, o con su error en JSON."""
        try:
            result = action()
            if result is not None:
                self._json(result)
        except SceneError as e:
            self._error(e.message, HTTPStatus.UNPROCESSABLE_ENTITY, e.hint)
        except FileNotFoundError as e:
            self._error(str(e) if e.errno is None else "ese archivo no existe", HTTPStatus.NOT_FOUND)
        except FileExistsError as e:
            self._error(str(e), HTTPStatus.CONFLICT)
        except (KeyError, TypeError, ValueError) as e:
            self._error(f"petición incorrecta: {e}", HTTPStatus.BAD_REQUEST)
        except OSError as e:
            self._error(f"no se ha podido leer o escribir: {e.strerror or e}", HTTPStatus.INTERNAL_SERVER_ERROR)

    # --- rutas --------------------------------------------------------------
    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if not self._local():
            return self._error("dirección no permitida", HTTPStatus.FORBIDDEN)
        if url.path == "/" and "token" in query:
            # La clave pasa de la dirección a una cookie, para que no quede en el historial ni a la vista
            if not hmac.compare_digest(query["token"].encode(), self.server.token.encode()):
                return self._send("Clave incorrecta. Usa la dirección que ha salido en la terminal.".encode(),
                                  "text/plain", HTTPStatus.FORBIDDEN)
            cookie = f"{self.server.cookie}={self.server.token}; HttpOnly; SameSite=Strict; Path=/"
            return self._send(b"", "text/plain", HTTPStatus.SEE_OTHER, Location="/", Set_Cookie=cookie)
        if not self._allowed():
            return self._send("Falta la clave. Abre la dirección que ha salido en la terminal.".encode(), "text/plain",
                              HTTPStatus.FORBIDDEN)
        if url.path == "/" or url.path.startswith("/static/"):
            return self._static(url.path)
        app = self.server.app
        routes = {
            "/api/info": app.info,
            "/api/events": lambda: {"events": app.log.since(int(query["since"]), WAIT)},
            "/api/view": lambda: app.view(int(query["id"])),
            "/api/files": app.files,
            "/api/file": lambda: app.read(query["name"]),
            "/api/help": lambda: {"text": help_text(query.get("name"))},
            "/api/export": lambda: self._export(int(query["id"]), query["format"], query.get("name", "vista")),
            "/api/download": lambda: self._download(query["name"]),
        }
        if url.path not in routes:
            return self._error("no existe", HTTPStatus.NOT_FOUND)
        self._answer(routes[url.path])

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(length, MAX_BODY + 1))
        if not self._local() or not self._allowed():
            return self._error("no permitido", HTTPStatus.FORBIDDEN)
        if length > MAX_BODY or not self.headers.get("Content-Type", "").startswith("application/json"):
            return self._error("petición incorrecta", HTTPStatus.BAD_REQUEST)
        try:
            data = json.loads(body)
        except ValueError:
            return self._error("petición incorrecta", HTTPStatus.BAD_REQUEST)
        app = self.server.app
        routes = {
            "/api/check": lambda: app.check(data["text"]),
            "/api/preview": lambda: app.preview(data["text"], data.get("name")),
            "/api/run": lambda: {"job": app.kernel.submit("escena", data["text"]).id},
            "/api/line": lambda: {"job": app.kernel.submit("orden", data["text"], mode=data.get("mode")).id},
            "/api/stop": lambda: app.kernel.stop() or {},
            "/api/edit": lambda: self._edit(data),
            "/api/file": lambda: app.write(data["name"], data["text"], data.get("modified")),
            "/api/assistant/config": lambda: app.assistant.configure(data),
            "/api/assistant/send": lambda: app.assistant.send(data["text"], data.get("scene", "")) or {},
            "/api/assistant/models": app.assistant.models,
            "/api/assistant/stop": lambda: app.assistant.stop() or {},
            "/api/assistant/new": lambda: app.assistant.reset() or {},
        }
        if self.path not in routes:
            return self._error("no existe", HTTPStatus.NOT_FOUND)
        self._answer(routes[self.path])

    def _static(self, path: str) -> None:
        file = (STATIC / ("index.html" if path == "/" else path.removeprefix("/static/"))).resolve()
        if not file.is_relative_to(STATIC.resolve()) or not file.is_file():
            return self._error("no existe", HTTPStatus.NOT_FOUND)
        self._send(file.read_bytes(), _TYPES.get(file.suffix, "application/octet-stream"))

    def _attachment(self, body: bytes, name: str, suffix: str) -> None:
        self._send(body, _TYPES.get(suffix, "application/octet-stream"),
                   Content_Disposition=f"attachment; filename*=UTF-8''{quote(name)}")

    def _export(self, seq: int, suffix: str, name: str) -> None:
        self._attachment(self.server.app.export(seq, suffix), name + suffix, suffix)

    def _download(self, name: str) -> None:
        path, body = self.server.app.download(name)
        self._attachment(body, path.name, path.suffix.lower())

    @staticmethod
    def _edit(data: dict) -> dict:
        text, action = data["text"], data["action"]
        if action == "param":
            return {"text": edits.set_param(text, data["start"], data["name"], data.get("value"))}
        if action == "remove":
            return {"text": edits.remove(text, data["start"])}
        if action == "add":
            new, start = edits.add(text, data["type"], data.get("parent"))
            return {"text": new, "start": start}
        raise ValueError(f"no existe el cambio «{action}»")


class Server(ThreadingHTTPServer):
    """Servidor en ``127.0.0.1``. ``url`` lleva la clave de acceso de esta sesión."""

    daemon_threads = True

    def __init__(self, app: App, port: int = 0):
        super().__init__(("127.0.0.1", port), Handler)
        self.app = app
        self.token = secrets.token_urlsafe(24)
        self.cookie = f"wavesim_{self.server_port}"  # las cookies no distinguen puertos: el nombre sí

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/?token={self.token}"

    def handle_error(self, request, client_address) -> None:
        """Una pestaña que se cierra a mitad de una respuesta no es un error."""
        import sys

        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def serve(workdir: str | Path = ".", port: int = 8420, browser: bool = True) -> None:
    """Abre la aplicación y no vuelve hasta que se cierra con Ctrl+C."""
    app = App(workdir)
    try:
        server = Server(app, port)
    except OSError:  # el puerto está ocupado: vale cualquiera libre
        server = Server(app)
    print(f"Wavesim está abierto en:\n\n  {server.url}\n\nCarpeta de trabajo: {app.workdir}\n"
          "Ctrl+C para cerrar.", flush=True)
    if browser:
        threading.Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando.")
    finally:
        server.server_close()
        app.close()


__all__ = ["App", "Server", "serve"]
