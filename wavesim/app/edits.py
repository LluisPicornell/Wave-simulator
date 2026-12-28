"""Cambios en el código de una escena desde los formularios.

El código es la única descripción de la escena: los formularios lo leen con ``outline`` y lo modifican cambiando sólo
el trozo que toca, sin tocar los comentarios ni el formato del resto. Un componente se identifica por la posición en
la que empieza.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..lang import nodes as n
from ..lang.errors import SceneError
from ..lang.lexer import tokenize
from ..lang.parser import parse
from ..lang.registry import COMPONENTS, Component, Param
from ..lang.units import strip_accents

INDENT = "  "
_BEFORE_SIMULATIONS = ("Anatomía", "Formas", "Equipo")


@dataclass
class Item:
    """Un componente escrito en la escena. ``node`` es la sentencia entera; ``open`` y ``close``, sus llaves."""

    node: n.Node
    type: str
    name: str
    base: str | None
    body: list[n.Node]
    open: int
    close: int
    children: list["Item"] = field(default_factory=list)

    @property
    def params(self) -> list[n.Param]:
        return [s for s in self.body if isinstance(s, n.Param)]

    def as_dict(self, text: str) -> dict:
        return {
            "start": self.node.span.start, "end": self.node.span.end, "line": self.node.span.line, "type": self.type,
            "name": self.name, "base": self.base,
            "params": {p.name: text[p.value.span.start:p.value.span.end] for p in self.params},
            "children": [c.as_dict(text) for c in self.children],
        }


def _braces(text: str) -> dict[int, int]:
    """Posición de cada «}» y la de su «{»."""
    stack, out = [], {}
    for t in tokenize(text):
        if t.kind == "{":
            stack.append(t.span.start)
        elif t.kind == "}" and stack:
            out[t.span.start] = stack.pop()
    return out


def _items(body: list[n.Node], text: str, braces: dict[int, int], types: dict[str, str]) -> list[Item]:
    out: list[Item] = []
    for node in body:
        if isinstance(node, n.For):
            out += _items(node.body, text, braces, types)
        elif isinstance(node, n.If):
            out += _items(node.body + node.orelse, text, braces, types)
        elif isinstance(node, (n.Define, n.ExprStatement, n.Param)):
            value, base = node.value, None
            if isinstance(value, n.Extend):
                base = text[value.base.span.start:value.base.span.end]
            elif not isinstance(value, n.Component):
                continue
            close = value.span.end - 1
            if isinstance(node, n.Define):
                type_, name = node.type, text[node.name_span.start:node.name_span.end]
                if node.key is not None:
                    name += f"[{text[node.key.span.start:node.key.span.end]}]"
                types[node.name] = type_
            else:
                name = ""
                type_ = value.type if isinstance(value, n.Component) else types.get(base or "", "")
            out.append(Item(node, type_, name, base, value.body, braces[close], close,
                            _items(value.body, text, braces, types)))
    return out


def items(text: str) -> list[Item]:
    """Componentes de la escena, también los de dentro de bucles y condiciones. Lanza ``SceneError`` si no se lee."""
    return _items(parse(text), text, _braces(text), {})


def outline(text: str) -> list[dict]:
    """La escena como árbol de componentes, para los formularios."""
    return [i.as_dict(text) for i in items(text)]


def _find(text: str, start: int) -> Item:
    pending = items(text)
    while pending:
        item = pending.pop()
        if item.node.span.start == start:
            return item
        pending += item.children
    raise SceneError("ese componente ya no está en la escena")


def _checked(text: str) -> str:
    """Comprueba que el resultado se puede leer, para no dejar la escena rota desde un formulario."""
    parse(text)
    return text


def _line_start(text: str, pos: int) -> int:
    return text.rfind("\n", 0, pos) + 1


def _line_end(text: str, pos: int) -> int:
    end = text.find("\n", pos)
    return len(text) if end < 0 else end


def _indent_at(text: str, pos: int) -> str:
    line = text[_line_start(text, pos):pos]
    return line[:len(line) - len(line.lstrip())]


def _insert(text: str, item: Item, code: str, last: bool) -> str:
    """Mete ``code`` en el cuerpo de ``item``: al final, o detrás de sus parámetros."""
    body, inner = item.body, text[item.open + 1:item.close]
    anchor = body[-1].span.end if last and body else item.params[-1].span.end if item.params else None
    if "\n" not in inner and "\n" not in code:  # todo en una línea: así se queda
        if not body:
            return text[:item.open] + f"{{ {code} }}" + text[item.close + 1:]
        if anchor is None:
            return text[:body[0].span.start] + f"{code}, " + text[body[0].span.start:]
        return f"{text[:anchor]}, {code}{text[anchor:]}"
    outer = _indent_at(text, item.node.span.start)
    own_line = body and not text[_line_start(text, body[0].span.start):body[0].span.start].strip()
    indent = _indent_at(text, body[0].span.start) if own_line else outer + INDENT
    code = code.replace("\n", "\n" + indent)
    if anchor is None:
        rest = text[item.open + 1:]
        return text[:item.open + 1] + f"\n{indent}{code}" + (rest if rest.startswith("\n") else f"\n{outer}{rest}"
                                                             if not body else f"\n{indent}{rest.lstrip()}")
    end = min(_line_end(text, anchor), item.close)
    tail = text[end:]
    return text[:end].rstrip() + f"\n{indent}{code}" + (tail if tail.startswith("\n") else f"\n{outer}{tail}")


def _cut(text: str, start: int, end: int) -> str:
    """Quita un trozo con su coma o, si estaba solo en sus líneas, las líneas enteras."""
    line, stop = _line_start(text, start), _line_end(text, end)
    after = text[end:stop].strip()
    if not text[line:start].strip() and (not after or after.startswith("#") or after == ","):
        return text[:line] + text[stop + 1:]
    tail = text[end:]
    if tail.lstrip(" ").startswith((",", ";")):
        return text[:start] + tail.lstrip(" ")[1:].lstrip(" ")
    head = text[:start].rstrip(" ")
    return (head[:-1] if head.endswith((",", ";")) else head) + tail


def set_param(text: str, start: int, name: str, value: str | None) -> str:
    """Cambia un parámetro del componente que empieza en ``start``; con ``None`` lo quita."""
    item, key = _find(text, start), strip_accents(name)
    written = [p for p in item.params if strip_accents(p.name) == key]
    if value is None or not value.strip():
        for p in reversed(written):
            text = _cut(text, p.span.start, p.span.end)
        return _checked(text)
    value = value.strip()
    if "\n" in value:
        raise SceneError("el valor de un parámetro va en una sola línea")
    if written:
        span = written[-1].value.span
        return _checked(text[:span.start] + value + text[span.end:])
    return _checked(_insert(text, item, f"{name}: {value}", last=False))


def remove(text: str, start: int) -> str:
    """Quita un componente de la escena."""
    span = _find(text, start).node.span
    return _checked(_cut(text, span.start, span.end))


def _example_params(spec: Component) -> dict[str, str]:
    """Parámetros del ejemplo de la instrucción, como punto de partida."""
    found = next((i for i in items(spec.example) if i.type == spec.name), None)
    return found.as_dict(spec.example)["params"] if found else {}


def _snippet(spec: Component, defined: dict[str, list[str]], name: str) -> str:
    """Código de un componente nuevo con lo que necesita para valer relleno."""
    example, lines = _example_params(spec), []

    def value_for(p: Param) -> str | None:
        if p.kind == "objeto":
            names = [x for t in p.types for x in defined.get(t, [])]
            return names[-1] if names else None
        return example.get(p.name)

    for p in spec.params:
        value = value_for(p) if p.required or p.starter else None
        if value:
            lines.append(f"{p.name}: {value}")
    for child in spec.children:
        if child.starter:
            inside = _example_params(COMPONENTS[child.type])
            lines.append(child.type + " { " + ", ".join(f"{k}: {v}" for k, v in inside.items()) + " }")
    head = f"{spec.name} {name}".rstrip()
    if not lines:
        return head + (" {\n}" if name else " { }")  # suelto y en varias líneas, para que crezca una por parámetro
    return head + " {\n" + "".join(f"{INDENT}{line}\n" for line in lines) + "}"


def add(text: str, type_: str, parent: int | None = None) -> tuple[str, int]:
    """Añade un componente nuevo, suelto o dentro de otro. Devuelve el código y dónde empieza el componente.

    Si necesita otro que no está en la escena (un «tac», un cuerpo; un «calentamiento», una onda), lo crea antes. Si
    dentro del otro sólo cabe uno y ya está, devuelve el que hay.
    """
    spec = COMPONENTS.get(type_)
    if spec is None:
        raise SceneError(f"no hay ningún componente «{type_}»")
    for p in spec.params if parent is None else ():
        if p.required and p.kind == "objeto" and not any(i.name and i.type in p.types for i in items(text)):
            text, _ = add(text, p.types[0])
    found = items(text)
    defined: dict[str, list[str]] = {}
    for i in found:
        if i.name:
            defined.setdefault(i.type, []).append(i.name)
    if parent is not None:
        host = _find(text, parent)
        outer = COMPONENTS[host.type]
        slot = outer.child(type_) or next((p for p in outer.params if type_ in p.types), None)
        there = next((c for c in host.children if c.type == type_), None)
        if there is not None and slot is not None and not slot.many:
            return text, there.node.span.start
        code = _snippet(spec, defined, "")
        code = code.replace("{\n" + INDENT, "{ ").replace("\n" + INDENT, ", ").replace("\n}", " }")
        new = _checked(_insert(text, host, code, last=True))
        added = [c for c in _find(new, parent).children if c.type == type_][-1]
    else:
        taken = {i.name for i in found} | set(COMPONENTS)
        name = next(c for k in range(1, 10_000) if (c := f"{type_}_{k}") not in taken)
        code = _snippet(spec, defined, name)
        first = next((i for i in found if COMPONENTS[i.type].group not in _BEFORE_SIMULATIONS), None) \
            if spec.group in _BEFORE_SIMULATIONS else None
        if first is not None:  # lo que se examina va antes que las simulaciones que lo usan
            at = _line_start(text, first.node.span.start)
            while at and text[_line_start(text, at - 1):at].lstrip().startswith("#"):
                at = _line_start(text, at - 1)  # sin separar la simulación de su comentario
            new = _checked(text[:at] + code + "\n\n" + text[at:])
        else:
            body = text.rstrip()
            new = _checked((body + "\n\n" if body else "") + code + "\n")
        added = next(i for i in items(new) if i.name == name)
    return new, added.node.span.start
