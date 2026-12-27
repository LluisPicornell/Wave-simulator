"""Asistente: un modelo de lenguaje que escribe, comprueba y ejecuta escenas.

Sólo puede usar el lenguaje de escenas, que no ejecuta código arbitrario ni lee archivos, y cuando ejecuta una no
puede escribir en el disco. Lo que propone no cambia el editor hasta que el usuario lo acepta.
"""

from __future__ import annotations

import base64
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..lang import SceneError
from ..lang.reference import help_text, prompt_text
from ..lang.views import BodyView, ImageView, MovieView, PlotView, TableView, View, save_views
from .kernel import Job
from .llm import (DEFAULT_MODEL, PRESETS, PROVIDERS, SUGGESTED_MODELS, Cancelled, Chat, LlmError, Reply, Settings,
                  Tool, ToolCall, ToolResult, list_models, new_chat)

MAX_ROUNDS = 25  # respuestas seguidas con herramientas por cada mensaje del usuario
MAX_IMAGES = 4
MAX_TEXT = 12_000  # caracteres de resultados que se le devuelven de una vez
TIME_LIMIT = 120.0  # s: lo que puede tardar una escena que ejecuta por su cuenta
_FLUSH = 0.08  # s entre dos envíos de texto a la interfaz

INTRO = """\
Eres el asistente de Wavesim, un simulador de ondas en tejidos humanos (ecografía, ondas elásticas, microondas, \
impedancia, luz, rayos X y resonancia magnética). Ayudas a montar simulaciones con su lenguaje de escenas y a entender \
los resultados.

Cómo trabajar:
- Contesta en el idioma del usuario, con frases claras y cortas. Quien pregunta puede no saber programar ni física.
- Cuando haga falta una escena, escríbela, compruébala con comprobar_escena y corrige los errores antes de enseñarla. \
Entrégala con proponer_escena: el usuario la ve y decide si pasa al editor. No la repitas en el mensaje.
- Si preguntan por un resultado, ejecuta la escena con ejecutar_escena y contesta con los números que dé. No des por \
hecho un resultado que no has visto. Si tarda más de lo permitido, propón la escena y que la ejecute el usuario.
- Parte de la escena que ya tiene en el editor y cambia sólo lo que pida.
- Usa sólo lo que está en la descripción del lenguaje. Si algo no se puede simular, dilo y ofrece lo más parecido.
- Elige valores realistas y di cuáles has supuesto. Procura que las simulaciones tarden segundos: empieza con cuerpos \
estrechos y frecuencias moderadas.
- El modelo es bidimensional y lineal. Es una herramienta para aprender e investigar: no sirve para diagnosticar, y si \
preguntan por un caso clínico real hay que decirlo.

El lenguaje de escenas:

"""

TOOLS = [
    Tool("ayuda", "Detalles y ejemplo de una instrucción del lenguaje.", {"nombre": "nombre de la instrucción"}),
    Tool("comprobar_escena", "Revisa una escena sin simular: errores con su línea, avisos y tiempo previsto de cada "
         "simulación.", {"codigo": "la escena completa"}),
    Tool("ejecutar_escena", "Ejecuta una escena y devuelve los textos, las tablas y un resumen de cada imagen y "
         "gráfica. El usuario ve los resultados. No se guardan archivos.", {"codigo": "la escena completa"}),
    Tool("proponer_escena", "Enseña una escena al usuario para que la pase al editor si quiere. Tiene que ser válida.",
         {"codigo": "la escena completa", "resumen": "qué hace o qué ha cambiado, en una frase"}),
]


def _cut(text: str, limit: int = MAX_TEXT) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n[recortado: {len(text)} caracteres]"


def describe_view(view: View) -> str:
    """Una vista contada con números, para quien no puede verla."""
    head = f"[{view.kind}] {view.title}"
    if isinstance(view, ImageView):
        finite = np.isfinite(view.data)
        if not finite.any():
            return f"{head}: sin datos"
        x0, x1, z0, z1 = view.extent_mm
        j, i = np.unravel_index(np.nanargmax(np.where(finite, view.data, np.nan)), view.data.shape)
        nz, nx = view.data.shape
        low, mid, high = np.percentile(view.data[finite], (5, 50, 95))
        return (f"{head}: {view.label}; x de {x0:.3g} a {x1:.3g} mm, z de {z0:.3g} a {z1:.3g} mm; percentiles 5, 50 y "
                f"95: {low:.4g}, {mid:.4g} y {high:.4g}; máximo {view.data[finite].max():.4g} en x = "
                f"{x0 + (i + 0.5) * (x1 - x0) / nx:.3g} mm, z = {z0 + (j + 0.5) * (z1 - z0) / nz:.3g} mm")
    if isinstance(view, PlotView):
        lines = [f"{head}: {view.y_label} frente a {view.x_label}"]
        for s in view.series:
            pick = np.unique(np.linspace(0, s.x.size - 1, min(s.x.size, 12)).astype(int))
            lines.append(f"  {s.name}: " + ", ".join(f"({s.x[k]:.4g}, {s.y[k]:.4g})" for k in pick)
                         + (f"; máximo {np.nanmax(s.y):.4g} en {s.x[np.nanargmax(s.y)]:.4g}"
                            if np.isfinite(s.y).any() else ""))
        return "\n".join(lines)
    if isinstance(view, TableView):
        return f"[tabla] {view.text()}"
    if isinstance(view, MovieView):
        return f"{head}: {len(view.times)} fotogramas hasta {view.times[-1] * 1e6:.4g} µs"
    if isinstance(view, BodyView):
        return f"{head}: mapa de tejidos con " + ", ".join(t["name"] for t in view.payload()["legend"])
    return head


def _png(view: View) -> str:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "vista.png"
        save_views([view], path)
        return base64.b64encode(path.read_bytes()).decode("ascii")


class Assistant:
    """Conversación con el modelo y ejecución de lo que pide.

    ``check(código)`` devuelve el diccionario de ``Check``; ``submit(clase, código, …)`` encarga un trabajo al proceso
    de cálculo; ``emit(clase, datos)`` recibe lo que hay que enseñar: ``asistente_texto``, ``asistente_accion``,
    ``propuesta`` y ``asistente_fin``.
    """

    def __init__(self, check: Callable[[str], dict], submit: Callable[..., Job],
                 emit: Callable[[str, dict], None], settings: Settings | None = None):
        self.check, self.submit, self.emit = check, submit, emit
        self.settings = settings or Settings.from_env()
        self.can_run = True
        self.time_limit = TIME_LIMIT
        self._chat: Chat | None = None
        self._scene: str | None = None
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    # --- configuración --------------------------------------------------------
    def status(self) -> dict:
        s = self.settings
        return {"provider": s.provider, "model": s.model, "url": s.url, "ready": s.ready,
                "keyFrom": s.credential()[0], "canRun": self.can_run, "timeLimit": self.time_limit, "busy": self.busy,
                "providers": PROVIDERS, "presets": PRESETS, "suggested": list(SUGGESTED_MODELS)}

    def configure(self, data: dict) -> dict:
        """Cambia el proveedor, el modelo o los permisos. Con otro modelo la conversación empieza de nuevo."""
        if self.busy:
            raise SceneError("espera a que el asistente termine o párale antes de cambiar la conexión")
        old, provider = self.settings, data.get("provider", self.settings.provider)
        if provider not in PROVIDERS:
            raise SceneError(f"no existe el proveedor «{provider}»")
        url = (data.get("url") or PROVIDERS[provider]).strip().rstrip("/")
        model = data.get("model", old.model).strip() or (DEFAULT_MODEL if provider == "anthropic" else "")
        same_place = (url, provider) == (old.url, old.provider)
        # Una clave vale para el servidor para el que se dio: al cambiar de servidor se olvida
        key = data.get("key", "").strip() or (old.key if same_place and not data.get("forgetKey") else "")
        new = Settings(provider, model, url, key)
        try:
            new.check_url()
        except LlmError as e:
            raise SceneError(str(e)) from None
        self.settings = new
        self.can_run = bool(data.get("canRun", self.can_run))
        self.time_limit = float(data.get("timeLimit", self.time_limit))
        if not same_place or model != old.model:
            self.reset()
        elif self._chat is not None:
            self._chat.settings = new
        return self.status()

    def models(self) -> dict:
        """Modelos del servidor configurado."""
        try:
            return {"models": list_models(self.settings)}
        except LlmError as e:
            raise SceneError(str(e)) from None

    # --- conversación ---------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def reset(self) -> None:
        self.stop()
        if self._thread is not None:
            self._thread.join(10)
        self._chat = self._scene = None
        self.emit("asistente_nuevo", {})

    def stop(self) -> None:
        self._cancel.set()

    def send(self, text: str, scene: str = "") -> None:
        """Manda un mensaje; la respuesta llega por ``emit`` desde otro hilo."""
        with self._lock:
            if self.busy:
                raise SceneError("el asistente todavía está contestando")
            if not self.settings.ready:
                raise SceneError("el asistente no está conectado a ningún modelo",
                                 hint="Define ANTHROPIC_API_KEY antes de empezar o elige uno en «Conexión», en la "
                                      "aplicación.")
            if self._chat is None:
                self._chat = new_chat(self.settings, INTRO + prompt_text(), TOOLS)
            message = text
            if scene != self._scene:  # sólo se manda si ha cambiado desde el mensaje anterior
                message += f"\n\n<escena_del_editor>\n{scene.strip() or '(vacía)'}\n</escena_del_editor>"
                self._scene = scene
            self._chat.user(message)
            self.emit("asistente_usuario", {"text": text})
            self._cancel = threading.Event()
            self._thread = threading.Thread(target=self._work, args=(self._chat, self._cancel), daemon=True)
            self._thread.start()

    def wait(self) -> None:
        """Espera a que termine de contestar."""
        if self._thread is not None:
            self._thread.join()

    def _work(self, chat: Chat, cancel: threading.Event) -> None:
        out = _TextStream(self.emit)
        try:
            for _ in range(MAX_ROUNDS):
                reply = chat.reply(out, cancel)
                out.flush()
                if reply.stop != "herramientas":
                    self.emit("asistente_fin", {"error": _problem(reply)})
                    return
                results = [self._use(call, chat.images, cancel) for call in reply.calls]
                chat.results(results)  # todas las peticiones tienen que llevar su respuesta, también si se para
                if cancel.is_set():
                    raise Cancelled
            self.emit("asistente_fin", {"error": "El asistente ha dado demasiados pasos sin terminar. Escríbele para "
                                                 "que siga."})
        except Cancelled:
            out.flush()
            self.emit("asistente_fin", {"error": None, "stopped": True})
        except LlmError as e:
            out.flush()
            self.emit("asistente_fin", {"error": f"No se ha podido completar la respuesta: {e}."})
        except Exception as e:  # el hilo no puede morir en silencio: la interfaz esperaría para siempre
            self.emit("asistente_fin", {"error": f"Fallo interno del asistente: {type(e).__name__}: {e}"})

    # --- herramientas ---------------------------------------------------------
    def _use(self, call: ToolCall, images: bool, cancel: threading.Event) -> ToolResult:
        if cancel.is_set():
            return ToolResult(call, "El usuario ha parado al asistente.", error=True)
        if call.input is None:
            return ToolResult(call, "Los argumentos no son válidos: repite la llamada con los que pide la herramienta. "
                                    f"Se ha recibido: {call.raw[:500]}", error=True)
        given = call.input
        if call.name == "ayuda":
            self._action(f"Consulta la ayuda de «{given['nombre']}»")
            return ToolResult(call, help_text(given["nombre"]))
        code = given["codigo"]
        check = self.check(code)
        if call.name == "comprobar_escena":
            self._action("Comprueba la escena" if check["ok"] else "Comprueba la escena: tiene errores")
            return ToolResult(call, _check_text(check, code), error=not check["ok"])
        if not check["ok"]:
            return ToolResult(call, _check_text(check, code), error=True)
        if call.name == "proponer_escena":
            self.emit("propuesta", {"code": code, "summary": given["resumen"], "seconds": check["seconds"]})
            return ToolResult(call, "El usuario ya la ve y puede pasarla al editor.")
        return self._run(call, code, check, images, cancel)

    def _run(self, call: ToolCall, code: str, check: dict, images: bool, cancel: threading.Event) -> ToolResult:
        if not self.can_run:
            return ToolResult(call, "El usuario no permite que ejecutes simulaciones: propón la escena.", error=True)
        if check["seconds"] > self.time_limit:
            return ToolResult(call, f"Tardaría unos {check['seconds']:.0f} s y el límite es {self.time_limit:.0f} s. "
                                    "Hazla más ligera o propónsela al usuario para que la ejecute él.", error=True)
        self._action(f"Ejecuta la escena (unos {max(check['seconds'], 1):.0f} s)")
        job = self.submit("escena", code, save=False, source="asistente")
        while not job.done.wait(0.2):
            if cancel.is_set():
                return ToolResult(call, "El usuario ha parado al asistente.", error=True)
        lines, pictures = [], []
        for kind, data in job.events:
            if kind == "texto":
                lines.append(data["text"])
            elif kind == "aviso":
                lines.append(f"Aviso: {data['text']}")
            elif kind == "vista":
                lines.append(describe_view(data["view"]))
                if images and len(pictures) < MAX_IMAGES and not isinstance(data["view"], TableView):
                    pictures.append(_png(data["view"]))
        state = job.result["state"]
        if state == "error":
            lines.append(f"Error: {job.result['error']['message']}")
        elif state == "parado":
            lines.append("El usuario ha parado la simulación.")
        return ToolResult(call, _cut("\n".join(lines) or "La escena no enseña nada: añade «mostrar» o «escribir»."),
                          error=state != "hecho", images=pictures)

    def _action(self, text: str) -> None:
        self.emit("asistente_accion", {"text": text})


def _check_text(check: dict, code: str) -> str:
    """Resultado de la comprobación con la línea de cada error."""
    lines = code.splitlines()
    out = []
    for e in check["errors"]:
        where = ""
        if e["span"] and e["span"]["source"] == "escena":
            k = e["span"]["line"]
            where = f"línea {k} (`{lines[k - 1].strip() if k <= len(lines) else ''}`): "
        out.append(f"Error: {where}{e['message']}" + (f". {e['hint']}" if e["hint"] else ""))
    out += ["Aviso" + (f" (línea {w['line']})" if w["line"] else "") + f": {w['text']}" for w in check["warnings"]]
    if check["ok"]:
        out += [f"{p['type']} {p['name'] or ''}: unos {p['seconds']:.0f} s ({p['detail']})" for p in check["planned"]]
        out.append(f"La escena es válida. Tiempo total: unos {check['seconds']:.0f} s.")
    return _cut("\n".join(out))


def _problem(reply: Reply) -> str | None:
    """Explicación de un final que no es normal."""
    return {"fin": None, "limite": "La respuesta se ha cortado por ser demasiado larga.",
            "rechazo": "El modelo ha rechazado la petición" + (f" ({reply.detail})" if reply.detail else "")
                       + ". Prueba a plantearla de otra forma en una conversación nueva.",
            "invalida": "El modelo ha dado una respuesta mal formada. Vuelve a preguntar."}[reply.stop]


class _TextStream:
    """Junta los trozos de texto para no mandar un suceso por palabra."""

    def __init__(self, emit):
        self.emit, self.buffer, self.last = emit, "", 0.0

    def __call__(self, text: str) -> None:
        self.buffer += text
        if time.monotonic() - self.last > _FLUSH:
            self.flush()

    def flush(self) -> None:
        if self.buffer:
            self.emit("asistente_texto", {"text": self.buffer})
        self.buffer, self.last = "", time.monotonic()
