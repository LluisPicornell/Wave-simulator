"""Registro de instrucciones: qué componentes y funciones hay, con qué parámetros y qué significan.

Es la única descripción del lenguaje. De aquí salen la validación de los parámetros, la ``ayuda``, el
autocompletado y los formularios de la aplicación, ``docs/referencia.md`` y lo que se le explica al asistente. Para
añadir una instrucción basta con registrarla; nada más tiene que enterarse.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .errors import SceneError, listing, suggest
from .units import format_number, is_number, parse_unit, split, strip_accents, to_unit
from .values import Curve, Family, Image, Pending, SceneObject, describe

#: Orden de los grupos en la ayuda, los menús y la referencia.
COMPONENT_GROUPS = ("Anatomía", "Formas", "Equipo", "Simulaciones", "Resultados")
FUNCTION_GROUPS = ("Análisis", "Física", "Listas", "Matemáticas")


@dataclass(frozen=True)
class Param:
    """Parámetro de un componente.

    ``kind``: ``cantidad`` (número en ``unit``), ``entero``, ``opcion``, ``texto``, ``logico``, ``punto`` (``[x, z]``
    en ``unit``), ``punto_3d`` (``[x, y, z]``), ``objeto`` (un componente de los tipos ``types``), ``material``,
    ``organo`` (una palabra: la comprueba el componente, que sabe qué hay en su cuerpo) o ``valor`` (cualquier cosa).
    ``many``: una lista de ellos. ``repeat``: se puede escribir varias veces y se acumula. ``auto`` explica qué pasa
    si no se da y no hay valor por defecto. ``advanced``: la interfaz lo esconde hasta que se pide. ``starter``: no es
    obligatorio, pero sin ninguno como él el componente no vale, así que los formularios lo ponen al crearlo.
    """

    name: str
    kind: str
    doc: str
    unit: str = ""
    default: object = None
    required: bool = False
    options: tuple[str, ...] = ()
    types: tuple[str, ...] = ()
    low: float | None = None
    high: float | None = None
    many: bool = False
    repeat: bool = False
    auto: str = ""
    advanced: bool = False
    starter: bool = False

    @property
    def key(self) -> str:
        return strip_accents(self.name)

    def convert(self, value):
        """Comprueba ``value`` y lo pasa a lo que usa el simulador (un número en ``unit``, una tupla...)."""
        if isinstance(value, Pending):
            return value
        if not self.many:
            return self._one(value)
        items = value if isinstance(value, list) else [value]
        if self.kind.startswith("punto") and items and is_number(items[0]):  # un solo punto, sin otra lista alrededor
            items = [items]
        if not items:
            raise SceneError(f"la lista de «{self.name}» está vacía")
        return tuple(self._one(v) for v in items)

    def _one(self, v):
        if isinstance(v, Pending):
            return v
        return getattr(self, f"_{self.kind}")(v)

    def _wrong(self, wanted: str, v) -> SceneError:
        return SceneError(f"«{self.name}» tiene que ser {wanted}, y esto es {describe(v)}")

    def _cantidad(self, v) -> float:
        if not is_number(v):
            raise self._wrong("un número" + (f" en {self.unit}" if self.unit else ""), v)
        try:
            x = to_unit(v, self.unit)
        except SceneError as e:
            raise SceneError(f"«{self.name}»: {e.message}", hint=e.hint) from None
        self._check_range(x)
        return x

    def _check_range(self, x: float) -> None:
        unit = f" {self.unit}" if self.unit else ""
        if self.low is not None and x < self.low * (1 - 1e-9):
            raise SceneError(f"«{self.name}» no puede ser menor que {format_number(self.low)}{unit}")
        if self.high is not None and x > self.high * (1 + 1e-9):
            raise SceneError(f"«{self.name}» no puede ser mayor que {format_number(self.high)}{unit}")

    def _entero(self, v) -> int:
        if not is_number(v) or split(v)[0] != int(split(v)[0]):
            raise self._wrong("un número entero", v)
        x = to_unit(v, "")
        self._check_range(x)
        return int(x)

    def _opcion(self, v) -> str:
        if not isinstance(v, str):
            raise self._wrong(listing(self.options), v)
        for option in self.options:
            if strip_accents(option).lower() == strip_accents(v).lower():
                return option
        raise SceneError(f"«{v}» no vale para «{self.name}»", hint=suggest(v, self.options) or
                         f"Opciones: {listing(self.options)}.")

    def _texto(self, v) -> str:
        if not isinstance(v, str):
            raise self._wrong("un texto entre comillas", v)
        return v

    def _logico(self, v) -> bool:
        if not isinstance(v, bool):
            raise self._wrong("verdadero o falso", v)
        return v

    def _punto(self, v) -> tuple[float, float]:
        if not isinstance(v, list) or len(v) != 2 or not all(is_number(x) or isinstance(x, Pending) for x in v):
            raise SceneError(f"«{self.name}» es un punto: dos números entre corchetes",
                             hint=f"Por ejemplo, [0, 10] {self.unit}: x (lateral) y z (profundidad).")
        return tuple(x if isinstance(x, Pending) else to_unit(x, self.unit) for x in v)  # type: ignore[return-value]

    def _punto_3d(self, v) -> tuple[float, float, float]:
        if not isinstance(v, list) or len(v) != 3 or not all(is_number(x) or isinstance(x, Pending) for x in v):
            raise SceneError(f"«{self.name}» es un punto en el espacio: tres números entre corchetes",
                             hint=f"Por ejemplo, [900, 0, 120] {self.unit}: x (de los pies a la cabeza), y (hacia la "
                                  "izquierda) y z (hacia atrás).")
        return tuple(x if isinstance(x, Pending) else to_unit(x, self.unit) for x in v)  # type: ignore[return-value]

    def _organo(self, v) -> str:
        if not isinstance(v, str):
            raise self._wrong("el nombre de un órgano", v)
        return strip_accents(v).lower()

    def _objeto(self, v) -> SceneObject:
        if not isinstance(v, SceneObject) or v.type not in self.types:
            raise self._wrong(f"un componente de tipo {listing(self.types)}", v)
        return v

    def _material(self, v) -> SceneObject:
        if not isinstance(v, SceneObject) or v.type != "material":
            raise self._wrong("un material", v)
        return v

    def _valor(self, v):
        return v


@dataclass(frozen=True)
class Child:
    """Componente que se puede escribir dentro de otro. ``many``: varios; si no, el último sustituye al anterior.

    ``starter``: sin él no hay nada que calcular, así que los formularios ponen uno al crear el de fuera.
    """

    type: str
    doc: str
    many: bool = True
    starter: bool = False


@dataclass(frozen=True)
class Component:
    """Tipo de componente. ``build(args, ctx)`` devuelve el objeto; ``properties`` documenta lo que se lee con punto."""

    name: str
    group: str
    summary: str
    params: tuple[Param, ...]
    build: Callable
    example: str
    properties: dict[str, str] = field(default_factory=dict)
    children: tuple[Child, ...] = ()
    notes: str = ""

    def param(self, name: str) -> Param | None:
        return next((p for p in self.params if p.key == name), None)

    def child(self, type_: str) -> Child | None:
        return next((c for c in self.children if c.type == type_), None)


@dataclass(frozen=True)
class Function:
    """Función del lenguaje. ``signature`` es la forma de llamarla, para la ayuda."""

    name: str
    group: str
    signature: str
    summary: str
    example: str
    call: Callable


COMPONENTS: dict[str, Component] = {}
FUNCTIONS: dict[str, Function] = {}


def component(name: str, group: str, summary: str, params: list[Param], example: str,
              properties: dict[str, str] | None = None, children: tuple[Child, ...] = (), notes: str = ""):
    """Decorador que registra ``build(args, ctx)`` como componente."""

    def register(build: Callable) -> Callable:
        COMPONENTS[name] = Component(name, group, summary, tuple(params), build, example, properties or {}, children,
                                     notes)
        return build

    return register


def function(name: str, group: str, signature: str, summary: str, example: str):
    """Decorador que registra una función del lenguaje."""

    def register(call: Callable) -> Callable:
        FUNCTIONS[name] = Function(name, group, signature, summary, example, call)
        return call

    return register


def default_text(p: Param) -> str:
    """Valor por defecto como se escribiría en una escena."""
    if p.required:
        return "obligatorio"
    if p.default is None:
        return p.auto or "ninguno"
    return literal(p, p.default)


def literal(p: Param, value) -> str:
    """Un valor ya convertido, escrito en el lenguaje."""
    if isinstance(value, bool):
        return "verdadero" if value else "falso"
    if isinstance(value, SceneObject):
        return value.name or value.type
    if isinstance(value, tuple):
        inner = ", ".join(format_number(v, 6) if isinstance(v, (int, float)) else literal(p, v) for v in value)
        return f"[{inner}]" + (f" {p.unit}" if p.unit and all(isinstance(v, (int, float)) for v in value) else "")
    if isinstance(value, (int, float)):
        return format_number(value, 6) + (f" {p.unit}" if p.unit else "")
    return f'"{value}"' if p.kind == "texto" else str(value)


def unit_help(p: Param) -> str:
    """Qué hay que escribir en el parámetro, en pocas palabras."""
    text = {
        "cantidad": p.unit if p.unit else "número", "entero": "entero", "opcion": " · ".join(p.options),
        "texto": "texto", "logico": "verdadero o falso", "punto": f"[x, z] en {p.unit}",
        "punto_3d": f"[x, y, z] en {p.unit}", "organo": "órgano o lesión",
        "objeto": listing(p.types) if p.types else "", "material": "material", "valor": "valor",
    }[p.kind]
    return f"lista de: {text}" if p.many else text


def as_dict() -> dict:
    """El registro entero en tipos de JSON, para la aplicación."""
    def param(p: Param) -> dict:
        return {"name": p.name, "key": p.key, "kind": p.kind, "doc": p.doc, "unit": p.unit, "required": p.required,
                "options": list(p.options), "types": list(p.types), "low": p.low, "high": p.high, "many": p.many,
                "repeat": p.repeat, "advanced": p.advanced, "default": default_text(p),
                "defaultValue": None if p.default is None else literal(p, p.default), "help": unit_help(p)}

    # lo que sólo tiene sentido escrito dentro de otro; la fractura es, además, un parámetro del cuerpo
    nested = {k.type for c in COMPONENTS.values() for k in c.children} | {"fractura"}
    return {
        "componentGroups": list(COMPONENT_GROUPS), "functionGroups": list(FUNCTION_GROUPS),
        "components": [{"name": c.name, "group": c.group, "summary": c.summary, "params": [param(p) for p in c.params],
                        "example": c.example, "properties": c.properties, "notes": c.notes,
                        "nested": c.name in nested,
                        "children": [{"type": k.type, "doc": k.doc, "many": k.many} for k in c.children]}
                       for c in COMPONENTS.values()],
        "functions": [{"name": f.name, "group": f.group, "signature": f.signature, "summary": f.summary,
                       "example": f.example} for f in FUNCTIONS.values()],
    }


__all__ = ["COMPONENTS", "COMPONENT_GROUPS", "FUNCTIONS", "FUNCTION_GROUPS", "Child", "Component", "Curve", "Family",
           "Function", "Image", "Param", "as_dict", "component", "default_text", "function", "literal", "parse_unit",
           "unit_help"]
