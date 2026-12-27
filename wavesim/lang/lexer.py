"""Análisis léxico: del texto de una escena a una lista de símbolos con su posición."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import SceneError, Span
from .units import match_unit, strip_accents

KEYWORDS = frozenset("""sea para en si sino funcion devolver con mostrar guardar escribir comprobar usar como paso
y o no verdadero falso""".split())

_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_WORD = re.compile(r"[^\W\d]\w*")
_SYMBOLS = ("..", "==", "!=", "<=", ">=", "{", "}", "[", "]", "(", ")", ":", ",", ";", ".", "+", "-", "*", "/", "^",
            "<", ">", "=")
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "{": "{", "}": "}"}


@dataclass(frozen=True)
class Token:
    """``kind``: ``numero``, ``unidad``, ``texto``, ``palabra`` (clave), ``nombre``, un símbolo, ``linea`` o ``fin``.

    ``value`` es el valor ya convertido: el número, la pareja (factor, dimensiones) de una unidad, el nombre sin
    tildes o las piezas de un texto (cadenas y, para lo que va entre llaves, tuplas ``(código, posición)``).
    """

    kind: str
    value: object
    span: Span
    text: str


def tokenize(text: str, source: str = "escena") -> list[Token]:
    """Símbolos de ``text``. Dentro de paréntesis y corchetes los saltos de línea no cuentan."""
    tokens: list[Token] = []
    pos, line, line_start = 0, 1, 0
    open_stack: list[str] = []

    def span(a: int, b: int) -> Span:
        return Span(a, b, line, a - line_start + 1, source)

    def push(kind: str, value, a: int, b: int) -> None:
        tokens.append(Token(kind, value, span(a, b), text[a:b]))

    while pos < len(text):
        c = text[pos]
        if c == "\n":
            if (not open_stack or open_stack[-1] == "{") and tokens and tokens[-1].kind != "linea":
                push("linea", None, pos, pos + 1)
            pos += 1
            line, line_start = line + 1, pos
        elif c in " \t\r\u00a0":
            pos += 1
        elif c == "#":
            end = text.find("\n", pos)
            pos = len(text) if end < 0 else end
        elif c == '"':
            parts, end = _string(text, pos, span)
            push("texto", parts, pos, end)
            pos = end
        elif m := _NUMBER.match(text, pos):
            push("numero", float(m.group()), pos, m.end())
            pos = _unit_after(text, m.end(), push)
        elif m := _WORD.match(text, pos):
            word = strip_accents(m.group())
            push("palabra" if word in KEYWORDS else "nombre", word, pos, m.end())
            pos = m.end()
        else:
            symbol = next((s for s in _SYMBOLS if text.startswith(s, pos)), None)
            if symbol is None:
                raise SceneError(f"no entiendo el carácter «{c}»", span(pos, pos + 1))
            start, pos = pos, pos + len(symbol)
            push(symbol, None, start, pos)
            if symbol in "([{":
                open_stack.append(symbol)
            elif symbol in ")]}" and open_stack:
                open_stack.pop()
            if symbol in ")]":
                pos = _unit_after(text, pos, push)
    push("linea", None, len(text), len(text))
    push("fin", None, len(text), len(text))
    return tokens


def _unit_after(text: str, pos: int, push) -> int:
    """Si tras un número, ``)`` o ``]`` hay una unidad en la misma línea, la añade."""
    start = pos
    while start < len(text) and text[start] in " \t\u00a0":
        start += 1
    unit = match_unit(text, start)
    if unit is None:
        return pos
    end, factor, dim = unit
    push("unidad", (factor, dim), start, end)
    return end


def _string(text: str, start: int, span) -> tuple[list, int]:
    """Texto entre comillas; ``{expresión}`` se separa para calcularla al ejecutar."""
    parts: list = []
    buffer, pos = "", start + 1
    while True:
        if pos >= len(text) or text[pos] == "\n":
            raise SceneError("falta cerrar las comillas", span(start, pos))
        c = text[pos]
        if c == '"':
            break
        if c == "\\" and pos + 1 < len(text) and text[pos + 1] in _ESCAPES:
            buffer += _ESCAPES[text[pos + 1]]
            pos += 2
        elif c == "{":
            end = text.find("}", pos)
            if end < 0 or "\n" in text[pos:end]:
                raise SceneError("falta cerrar la llave dentro del texto", span(pos, pos + 1),
                                 "Para escribir una llave tal cual, pon «\\{».")
            parts += [buffer] if buffer else []
            parts.append((text[pos + 1:end], span(pos + 1, end)))
            buffer, pos = "", end + 1
        else:
            buffer += c
            pos += 1
    if buffer or not parts:
        parts.append(buffer)
    return parts, pos + 1

