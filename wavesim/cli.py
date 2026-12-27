"""Línea de órdenes: abrir la aplicación, ejecutar escenas, usar la consola o preguntar al asistente.

Sin argumentos abre la aplicación. ``wavesim -h`` enseña el resto.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
from pathlib import Path

from .lang import SceneCancelled, SceneError, Session
from .lang.reference import gallery, help_text
from .lang.views import MovieView, TableView, save_views


class Output:
    """Lleva a la terminal lo que produce una escena: textos y tablas en pantalla, imágenes a una carpeta."""

    def __init__(self, folder: Path):
        self.folder, self.count = folder, 0
        self.out = sys.stdout  # el modo Python de la consola redirige la salida estándar hacia aquí mismo
        self.live = sys.stderr.isatty()  # el progreso sólo tiene sentido si alguien lo mira

    def __call__(self, kind: str, data: dict) -> None:
        if kind == "progreso":
            self._status(f"{data['type']} {data['name'] or ''}: {100 * data['fraction']:.0f} %")
            return
        self._status("")
        if kind == "texto":
            print(data["text"], file=self.out)
        elif kind == "vista":
            self._view(data["view"])
        elif kind == "archivo":
            print(f"Guardado en {data['path']}", file=self.out)
        elif kind == "aviso":
            where = f" (línea {data['line']})" if data["line"] else ""
            print(f"Aviso{where}: {data['text']}", file=sys.stderr)
        elif kind == "simulacion" and data["state"] == "empieza":
            print(f"{data['type']} {data['name'] or ''}: unos {max(data['seconds'], 1):.0f} s ({data['detail']})",
                  file=sys.stderr)

    def _status(self, text: str) -> None:
        if self.live:
            print(f"\r\x1b[K{text}", end="", file=sys.stderr, flush=True)

    def _view(self, view) -> None:
        if isinstance(view, TableView):
            print(view.text(), file=self.out)
            return
        self.count += 1
        title = unicodedata.normalize("NFKD", view.title).encode("ascii", "ignore").decode()
        name = re.sub(r"\W+", "_", title).strip("_").lower()[:60]
        path = self.folder / f"{self.count:02d}_{name}{'.gif' if isinstance(view, MovieView) else '.png'}"
        save_views([view], path)
        print(f"{view.title}: {path}", file=self.out)


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"No se puede leer «{path}»: {e.strerror}") from None


def _run(args) -> int:
    text = _read(args.escena)
    session = Session(Path(args.escena).parent, Output(Path(args.salida)))
    check = session.check(text)
    if not check.ok:
        return _errors(check.errors, text)
    try:
        session.run(text)
    except SceneError as e:
        return _errors([e], text)
    except SceneCancelled:
        print("\nParado.", file=sys.stderr)
        return 130
    return 0


def _errors(errors: list[SceneError], text: str) -> int:
    for e in errors:
        print(e.render(text), file=sys.stderr)
    return 1


def _check(args) -> int:
    text = _read(args.escena)
    check = Session(Path(args.escena).parent).check(text)
    for message, span in check.warnings:
        print(f"Aviso{f' (línea {span.line})' if span else ''}: {message}", file=sys.stderr)
    if not check.ok:
        return _errors(check.errors, text)
    for p in check.planned:
        print(f"{p.type} {p.name or ''}: unos {max(p.seconds, 1):.0f} s, {p.memory_mb:.0f} MB ({p.detail})")
    print(f"La escena es válida. Tiempo total: unos {max(check.seconds, 1):.0f} s.")
    return 0


def _console(args) -> int:
    from .app.shell import Shell, incomplete

    try:
        import readline  # noqa: F401  (al importarlo, input() tiene historial y edición; en Windows no existe)
    except ImportError:
        pass
    shell = Shell(Session(args.carpeta, Output(Path(args.carpeta) / "resultados")))
    print("Consola de Wavesim. «ayuda» enseña las instrucciones; Ctrl+D para salir.")
    while True:
        try:
            text = input("py> " if shell.mode == "python" else "onda> ")
            while incomplete(text, shell.mode):
                text += "\n" + input("...  ")
            if text.strip():
                shell.execute(text)
        except EOFError:
            print()
            return 0
        except SceneError as e:
            print(e.message if shell.mode == "python" else e.render(text), file=sys.stderr)
        except (SceneCancelled, KeyboardInterrupt):
            print("\nParado.", file=sys.stderr)


def _help(args) -> int:
    print(help_text(args.nombre))
    return 0


def _examples(args) -> int:
    found = gallery()
    if args.nombre is None:
        for g in found:
            print(f"{g['id']}\n    {g['title']}. {g['summary']}")
        return 0
    match = [g for g in found if args.nombre in g["id"]]
    if not match:
        print(f"No hay ningún ejemplo «{args.nombre}».", file=sys.stderr)
        return 1
    print(match[0]["code"], end="")
    return 0


def _app(args) -> int:
    from .app.server import serve

    folder = Path(args.carpeta)
    if not folder.is_dir():
        print(f"No existe la carpeta «{folder}».", file=sys.stderr)
        return 1
    serve(folder, args.puerto, not args.sin_navegador)
    return 0


def _ask(args) -> int:
    from .app.assistant import Assistant
    from .app.kernel import Kernel

    session, final = Session("."), {}
    output = Output(Path(args.salida))

    def show(kind: str, data: dict) -> None:
        if kind == "asistente_texto":
            print(data["text"], end="", flush=True)
        elif kind == "asistente_accion":
            print(f"\n[{data['text']}]", file=sys.stderr)
        elif kind == "propuesta":
            final["code"] = data["code"]
            print(f"\n\n{data['summary']}\n\n{data['code'].rstrip()}\n")
        elif kind == "asistente_fin":
            final["error"] = data["error"]

    def on_event(job, kind: str, data: dict) -> None:
        if kind in ("vista", "progreso", "simulacion"):
            output(kind, data)

    kernel = Kernel(".", on_event)
    try:
        assistant = Assistant(lambda text: session.check(text).as_dict(), kernel.submit, show)
        assistant.send(args.pregunta, _read(args.escena) if args.escena else "")
        assistant.wait()
    except SceneError as e:
        print(f"{e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        kernel.close()
    print()
    if final.get("error"):
        print(final["error"], file=sys.stderr)
        return 1
    if args.guardar and "code" in final:
        path = Path(args.guardar)
        if path.exists():
            print(f"«{path}» ya existe: no se ha guardado la escena.", file=sys.stderr)
            return 1
        path.write_text(final["code"], encoding="utf-8")
        print(f"Escena guardada en {path}")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wavesim", description="Simulador de ondas en tejidos humanos.",
                                epilog="Sin argumentos abre la aplicación en la carpeta actual.")
    sub = p.add_subparsers(metavar="orden")

    def command(name: str, action, doc: str) -> argparse.ArgumentParser:
        c = sub.add_parser(name, help=doc, description=doc)
        c.set_defaults(action=action)
        return c

    c = command("app", _app, "Abre la aplicación en el navegador.")
    c.add_argument("carpeta", nargs="?", default=".", help="carpeta de trabajo (la actual)")
    c.add_argument("--puerto", type=int, default=8420)
    c.add_argument("--sin-navegador", action="store_true", help="sólo escribe la dirección")
    c = command("ejecutar", _run, "Ejecuta una escena.")
    c.add_argument("escena", help="archivo .onda")
    c.add_argument("-o", "--salida", default="resultados", help="carpeta para las imágenes de «mostrar» (resultados)")
    c = command("comprobar", _check, "Revisa una escena sin simular y estima cuánto tardará.")
    c.add_argument("escena", help="archivo .onda")
    c = command("consola", _console, "Consola interactiva.")
    c.add_argument("carpeta", nargs="?", default=".", help="carpeta de trabajo (la actual)")
    c = command("ayuda", _help, "Explica las instrucciones del lenguaje.")
    c.add_argument("nombre", nargs="?", help="una instrucción; sin ella, la lista")
    c = command("ejemplos", _examples, "Enseña los ejemplos incluidos o el código de uno.")
    c.add_argument("nombre", nargs="?", help="parte del nombre, por ejemplo 01")
    c = command("preguntar", _ask, "Pregunta al asistente, que puede escribir y ejecutar escenas.")
    c.add_argument("pregunta")
    c.add_argument("-e", "--escena", help="escena de partida")
    c.add_argument("-g", "--guardar", help="archivo en el que guardar la escena que proponga")
    c.add_argument("-o", "--salida", default="resultados", help="carpeta para las imágenes (resultados)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not hasattr(args, "action"):
        args = parser().parse_args(["app"])
    try:
        code = args.action(args)
        sys.stdout.flush()
        return code
    except BrokenPipeError:  # quien leía la salida ya se ha ido, como en «wavesim ayuda | head»
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
