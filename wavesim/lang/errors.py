"""Errores del lenguaje de escenas, siempre con la posición del código que los causa."""

from __future__ import annotations

import difflib
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    """Tramo del código: posiciones de carácter ``[start, end)`` y línea y columna (desde 1) del comienzo."""

    start: int
    end: int
    line: int
    col: int
    source: str = "escena"

    def to(self, other: "Span") -> "Span":
        """Tramo desde el comienzo de este hasta el final de ``other``."""
        return Span(self.start, max(self.end, other.end), self.line, self.col, self.source)


class SceneError(Exception):
    """Error en una escena: mensaje, posición y, si se puede, una pista para arreglarlo.

    ``param``: parámetro del componente que lo causa, para señalar su valor y no el componente entero.
    """

    def __init__(self, message: str, span: Span | None = None, hint: str | None = None, param: str | None = None):
        super().__init__(message)
        self.message, self.span, self.hint, self.param = message, span, hint, param

    def at(self, span: Span) -> "SceneError":
        """Le pone posición si aún no la tiene (los valores no saben en qué línea están)."""
        if self.span is None:
            self.span = span
        return self

    def __str__(self) -> str:
        where = f"línea {self.span.line}, columna {self.span.col}: " if self.span else ""
        if self.span and self.span.source != "escena":
            where = f"{self.span.source}, {where}"
        return where + self.message + (f". {self.hint}" if self.hint else "")

    def render(self, text: str) -> str:
        """Mensaje con la línea del código y un subrayado, para la terminal."""
        if self.span is None or self.span.source != "escena":
            return f"Error: {self}"
        lines = text.splitlines() or [""]
        code = lines[min(self.span.line, len(lines)) - 1]
        width = max(1, min(self.span.end - self.span.start, len(code) - self.span.col + 1))
        out = [f"Error en la línea {self.span.line}: {self.message}", f"  {code}",
               "  " + " " * (self.span.col - 1) + "^" * width]
        if self.hint:
            out.append(f"  {self.hint}")
        return "\n".join(out)

    def as_dict(self) -> dict:
        span = None if self.span is None else {"start": self.span.start, "end": self.span.end,
                                               "line": self.span.line, "col": self.span.col,
                                               "source": self.span.source}
        return {"message": self.message, "hint": self.hint, "span": span}


class SceneCancelled(Exception):
    """El usuario ha parado la simulación."""


def suggest(word: str, options: Iterable[str], intro: str = "¿Querías decir") -> str | None:
    """``"¿Querías decir «x»?"`` con la opción más parecida, o ``None`` si ninguna se parece."""
    options = list(options)
    lowered = {o.lower(): o for o in options}
    close = difflib.get_close_matches(word.lower(), lowered, n=1, cutoff=0.6)
    return f"{intro} «{lowered[close[0]]}»?" if close else None


def listing(options: Iterable[str]) -> str:
    """Enumeración en español: ``"a, b o c"``."""
    options = [str(o) for o in options]
    return options[0] if len(options) == 1 else ", ".join(options[:-1]) + " o " + options[-1]
