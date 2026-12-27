"""Árbol sintáctico de una escena. Cada nodo guarda el tramo del código del que sale."""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import Span


@dataclass
class Node:
    span: Span


# --- Expresiones ------------------------------------------------------------
@dataclass
class Literal(Node):
    """Número (con o sin unidades), verdadero o falso."""

    value: object


@dataclass
class Text(Node):
    """Texto; las piezas que no son cadenas son expresiones que se calculan al ejecutar."""

    parts: list


@dataclass
class Name(Node):
    id: str


@dataclass
class ListExpr(Node):
    items: list[Node]


@dataclass
class Comprehension(Node):
    """``[expresión para x en lista si condición]``"""

    item: Node
    var: str
    source: Node
    condition: Node | None


@dataclass
class RangeExpr(Node):
    first: Node
    last: Node
    step: Node | None


@dataclass
class WithUnit(Node):
    """Unidad aplicada a un paréntesis o una lista: ``[1, 2, 3] mm``."""

    value: Node
    factor: float
    dim: tuple


@dataclass
class Unary(Node):
    op: str
    value: Node


@dataclass
class Binary(Node):
    op: str
    left: Node
    right: Node


@dataclass
class Call(Node):
    func: str
    args: list[Node]
    named: dict[str, Node]


@dataclass
class Attribute(Node):
    value: Node
    name: str


@dataclass
class Index(Node):
    value: Node
    key: Node


@dataclass
class Component(Node):
    """``tipo { … }``: construye un componente."""

    type: str
    body: list[Node]
    type_span: Span


@dataclass
class Extend(Node):
    """``base con { … }``: copia de ``base`` con cambios."""

    base: Node
    body: list[Node]


# --- Sentencias -------------------------------------------------------------
@dataclass
class Let(Node):
    name: str
    value: Node


@dataclass
class Assign(Node):
    name: str
    value: Node


@dataclass
class Define(Node):
    """``tipo nombre { … }``, ``tipo nombre[clave] { … }`` o ``tipo nombre = expresión``."""

    type: str
    type_span: Span
    name: str
    name_span: Span
    key: Node | None
    value: Node


@dataclass
class Param(Node):
    """``nombre: valor`` dentro de un componente."""

    name: str
    name_span: Span
    value: Node


@dataclass
class For(Node):
    var: str
    source: Node
    body: list[Node]


@dataclass
class If(Node):
    condition: Node
    body: list[Node]
    orelse: list[Node] = field(default_factory=list)


@dataclass
class Function(Node):
    name: str
    params: list[tuple[str, Node | None]]
    body: list[Node]


@dataclass
class Return(Node):
    value: Node | None


@dataclass
class Show(Node):
    values: list[Node]
    title: Node | None


@dataclass
class Save(Node):
    value: Node
    path: Node


@dataclass
class Print(Node):
    values: list[Node]


@dataclass
class Check(Node):
    condition: Node
    message: Node | None


@dataclass
class Use(Node):
    name: str


@dataclass
class ExprStatement(Node):
    value: Node
