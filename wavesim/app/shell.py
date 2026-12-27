"""Consola: órdenes del lenguaje de escenas o de Python sobre la misma sesión."""

from __future__ import annotations

import ast
import codeop
import contextlib
import io
import sys
import traceback

from ..lang import SceneCancelled, SceneError, Session
from ..lang.lexer import tokenize
from ..lang.reference import help_text
from ..lang.values import DATA, SceneObject, describe, display
from ..lang.views import View

MODES = ("onda", "python")

COMMANDS = {
    "ayuda": "la lista de instrucciones, o los detalles de una: ayuda ecografia",
    "nombres": "lo que hay definido",
    "python": "pasa a escribir Python (numpy es np, y están los nombres de la escena)",
    "onda": "vuelve al lenguaje de escenas",
    "reiniciar": "olvida lo definido",
}


class FigureView(View):
    """Figura de matplotlib hecha en modo Python."""

    kind = "figura"

    def __init__(self, title: str, png: bytes):
        self.title, self.png = title, png

    def payload(self) -> dict:
        import base64

        return {"kind": self.kind, "title": self.title, "png": base64.b64encode(self.png).decode("ascii"), "note": ""}


def incomplete(text: str, mode: str = "onda") -> bool:
    """¿Falta algo por escribir (una llave sin cerrar, el cuerpo de un bucle)? La consola espera otra línea."""
    if mode == "python":
        try:
            return codeop.compile_command(text, "<consola>", "single") is None
        except (SyntaxError, ValueError, OverflowError):
            return False  # que lo diga al ejecutarlo
    try:
        kinds = [t.kind for t in tokenize(text)]
    except SceneError:
        return False
    return any(kinds.count(a) > kinds.count(b) for a, b in ("{}", "[]", "()"))


def describe_names(session: Session) -> list[dict[str, str]]:
    """Lo que ha definido el usuario: nombre, tipo y valor abreviado."""
    out = []
    for name, value in session.names.items():
        kind = value.type if isinstance(value, SceneObject) else describe(value)
        kind = kind.removeprefix("una ").removeprefix("un ")
        text = display(value) if not isinstance(value, (SceneObject, *DATA)) else ""
        out.append({"name": name, "type": kind, "text": text if len(text) < 80 else text[:77] + "…"})
    return out


class _Writer(io.TextIOBase):
    """Salida estándar que pasa cada línea completa a la sesión."""

    def __init__(self, emit):
        self.emit, self.buffer = emit, ""

    def write(self, text: str) -> int:
        *lines, self.buffer = (self.buffer + text).split("\n")
        if lines:
            self.emit("texto", {"text": "\n".join(lines), "line": None})
        return len(text)

    def finish(self) -> None:
        if self.buffer:
            self.emit("texto", {"text": self.buffer, "line": None})
            self.buffer = ""


class Shell:
    """Ejecuta órdenes en una sesión. ``mode``: el lenguaje en el que se está escribiendo (``MODES``)."""

    def __init__(self, session: Session):
        self.session, self.mode = session, "onda"
        self._namespace: dict | None = None

    def execute(self, text: str, mode: str | None = None) -> None:
        """Ejecuta una orden; lo que produce sale por ``session.emit``. Lanza ``SceneError`` si está mal."""
        words = text.split()
        command = words[0].lower() if words else ""
        if len(words) == 1 and command in MODES:
            self.mode = command
        elif (mode or self.mode) == "python":
            self.python(text)
        elif command == "ayuda" and len(words) <= 2:
            self._say(help_text(*words[1:]))
            if len(words) == 1:
                self._say("Órdenes de la consola:\n" + "\n".join(f"  {c}: {d}" for c, d in COMMANDS.items()))
        elif words == ["nombres"]:
            names = describe_names(self.session)
            self._say("\n".join(f"  {d['name']}: {d['type']}" + (f" = {d['text']}" if d["text"] else "")
                                for d in names) or "Aún no hay nada definido.")
        elif words == ["reiniciar"]:
            self.reset()
            self._say("Se ha olvidado todo lo definido.")
        else:
            self.session.run_line(text)

    def reset(self) -> None:
        self.session.reset()
        self._namespace = None

    def _say(self, text: str) -> None:
        self.session.emit("texto", {"text": text, "line": None})

    # --- Python -------------------------------------------------------------
    def python(self, code: str) -> None:
        """Ejecuta Python. El valor de la última expresión se enseña, igual que las figuras de matplotlib."""
        import numpy as np

        import wavesim

        if self._namespace is None:
            self._namespace = {"__name__": "__console__", "np": np, "wavesim": wavesim, "sesion": self.session}
        ns = self._namespace
        ns.update(self.session.names)
        out = _Writer(self.session.emit)
        try:
            tree = ast.parse(code, "<consola>")
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                exec(compile(tree, "<consola>", "exec"), ns)
                if last is not None:
                    self._show(eval(compile(ast.Expression(last.value), "<consola>", "eval"), ns))
        except KeyboardInterrupt:
            raise SceneCancelled("parado") from None
        except (Exception, SystemExit) as e:
            # El primer tramo es de esta función y no le dice nada a quien escribe
            tb = e.__traceback__.tb_next if e.__traceback__ and not isinstance(e, SyntaxError) else None
            limit = 0 if isinstance(e, SyntaxError) else None
            raise SceneError("".join(traceback.format_exception(type(e), e, tb, limit=limit)).rstrip()) from None
        finally:
            out.finish()
            self._figures()

    def _show(self, value) -> None:
        if value is None:
            return
        views = value.views() if isinstance(value, (SceneObject, *DATA)) else [value] if isinstance(value, View) else []
        for view in views:
            self.session.emit("vista", {"view": view, "line": None})
        if not views:
            self._say(repr(value))

    def _figures(self) -> None:
        plt = sys.modules.get("matplotlib.pyplot")
        for k in plt.get_fignums() if plt else ():
            figure, buffer = plt.figure(k), io.BytesIO()
            figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
            heading = figure.get_suptitle() if hasattr(figure, "get_suptitle") else ""  # desde Matplotlib 3.8
            title = heading or (figure.axes[0].get_title() if figure.axes else "") or "Figura"
            self.session.emit("vista", {"view": FigureView(title, buffer.getvalue()), "line": None})
            plt.close(figure)
