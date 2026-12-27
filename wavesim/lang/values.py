"""Valores que maneja una escena: componentes, familias, curvas, imágenes y resultados aún sin calcular."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from ..core.grid3d import Grid3D
from .errors import SceneError, suggest
from .units import (LENGTH, NONE, Dim, Quantity, best_unit, describe_dim, format_quantity, is_number, make, split,
                    strip_accents)


class Pending:
    """Resultado que todavía no existe porque sólo se está comprobando la escena, sin simular.

    Cualquier operación con él da otro ``Pending``, de modo que se puede revisar la escena entera sin calcular nada.
    """

    def __init__(self, what: str = "un resultado"):
        self.what = what

    def __repr__(self) -> str:
        return f"<{self.what} pendiente>"


def pending(v, results: bool = False) -> bool:
    """¿Es o contiene algo sin calcular? ``results``: una simulación que sólo se está comprobando también cuenta."""
    if isinstance(v, (list, tuple)):
        return any(pending(item, results) for item in v)
    if isinstance(v, SceneObject):
        return v.args.pending() or (results and not v.ready)
    return isinstance(v, Pending)


class Args:
    """Parámetros ya comprobados de un componente y los componentes que lleva dentro."""

    def __init__(self, given: dict, defaults: dict, children: list["SceneObject"]):
        self._given, self._defaults, self.children = given, defaults, children

    def __getitem__(self, name: str):
        return self._given[name] if name in self._given else self._defaults[name]

    def given(self, name: str) -> bool:
        return name in self._given

    @property
    def explicit(self) -> dict:
        """Sólo lo que se ha escrito en la escena."""
        return dict(self._given)

    def of_type(self, *types: str) -> list["SceneObject"]:
        return [c for c in self.children if c.type in types]

    def pending(self) -> bool:
        """¿Depende de algún resultado sin calcular?"""
        return any(map(pending, self._given.values())) or any(c.args.pending() for c in self.children)


class SceneObject:
    """Componente construido. Las subclases añaden propiedades (``prop_…``) y cómo se ven (``views``)."""

    span = None  # dónde se escribió, si va dentro de otro componente

    def __init__(self, type_: str, args: Args):
        self.type, self.args = type_, args
        self.name: str | None = None

    @property
    def ready(self) -> bool:
        """``False`` si le faltan resultados porque la escena sólo se está comprobando."""
        return True

    def get(self, name: str):
        """Propiedad ``objeto.nombre``: un resultado o el valor de un parámetro."""
        method = getattr(self, f"prop_{name}", None)
        if method is not None:
            return method() if self.ready else Pending(f"{self.type}.{name}")
        from .registry import COMPONENTS

        spec = COMPONENTS[self.type]
        p = spec.param(name)
        if p is not None:
            return from_param(p, self.args[name])
        known = [n[5:] for n in dir(self) if n.startswith("prop_")] + [q.name for q in spec.params]
        raise SceneError(f"«{self.type}» no tiene «{name}»", hint=suggest(name, known) or
                         (f"Tiene: {', '.join(known)}." if known else None))

    def views(self) -> list:
        """Lo que enseña ``mostrar``. Por defecto, los parámetros en una tabla."""
        from .registry import COMPONENTS, literal
        from .views import TableView

        spec = COMPONENTS[self.type]
        rows = [[p.name, literal(p, self.args[p.key]) if self.args[p.key] is not None else p.auto or "sin definir"]
                for p in spec.params if self.args.given(p.key) or self.args[p.key] is not None]
        return [TableView(self.label, ["parámetro", "valor"], rows)]

    @property
    def label(self) -> str:
        return self.name or self.type

    def digest(self) -> str:
        """Huella de todo lo que define el componente: dos iguales dan el mismo resultado."""
        def canon(v):
            if isinstance(v, SceneObject):
                return ["obj", v.digest()]
            if isinstance(v, (list, tuple)):
                return [canon(x) for x in v]
            if isinstance(v, Quantity):
                return ["q", v.value, list(v.dim)]
            if isinstance(v, (Curve, Image)):
                return ["datos", hashlib.sha256(v.data_bytes()).hexdigest()]
            if isinstance(v, dict):
                return {str(k): canon(x) for k, x in v.items()}
            if v is None or isinstance(v, (bool, int, float, str)):
                return v
            raise TypeError(f"valor sin huella: {type(v).__name__}")

        # Se incluyen los valores por defecto: si cambian de una versión a otra, el resultado también
        data = [self.type, canon({**self.args._defaults, **self.args._given}),
                [[c.name, c.digest()] for c in self.args.children]]
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def __repr__(self) -> str:
        return f"<{self.type} {self.name or ''}>"


def from_param(p, value):
    """El valor interno de un parámetro, de vuelta a un valor del lenguaje (con sus unidades)."""
    from .units import parse_unit

    if isinstance(value, tuple):
        return [from_param(p, v) for v in value]
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if number and p.kind in ("cantidad", "punto", "punto_3d", "entero"):
        factor, dim = parse_unit(p.unit)
        return make(value * factor, dim)
    return value


class Family:
    """Componentes con el mismo nombre y distinta clave: ``pierna[4 semanas]``."""

    def __init__(self, name: str):
        self.name = name
        self.items: dict[object, tuple[object, object]] = {}

    @staticmethod
    def _key(key) -> object:
        if is_number(key):
            v, d = split(key)
            return float(f"{v:.12g}"), d  # la misma clave aunque la conversión de unidades redondee distinto
        if isinstance(key, (str, bool)):
            return key
        raise SceneError(f"la clave tiene que ser un número o un texto, y esto es {describe(key)}")

    def set(self, key, value) -> None:
        self.items[self._key(key)] = (key, value)

    def get(self, key):
        k = self._key(key)
        if k not in self.items:
            keys = ", ".join(display(original) for original, _ in self.items.values())
            raise SceneError(f"«{self.name}» no tiene la clave {display(key)}", hint=f"Tiene: {keys}.")
        return self.items[k][1]

    def keys(self) -> list:
        return [k for k, _ in self.items.values()]

    def values(self) -> list:
        return [v for _, v in self.items.values()]


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
@dataclass
class Curve:
    """Curva y(x) con unidades. Los valores están en SI (o en la unidad de ``y_unit`` si no tiene dimensiones)."""

    x: np.ndarray
    y: np.ndarray
    x_dim: Dim = NONE
    y_dim: Dim = NONE
    x_label: str = "x"
    y_label: str = "y"
    name: str = ""
    x_unit: str = ""  # unidad para dibujar; vacía = la que mejor se lea
    y_unit: str = ""

    def data_bytes(self) -> bytes:
        return np.ascontiguousarray(self.x, float).tobytes() + np.ascontiguousarray(self.y, float).tobytes()

    def views(self) -> list:
        from .views import plot_of

        return [plot_of([self], self.name or self.y_label)]


@dataclass
class Image:
    """Mapa 2D: ``data[z, x]`` con las coordenadas de los centros de los píxeles en metros."""

    data: np.ndarray
    x: np.ndarray
    z: np.ndarray
    label: str = ""
    dim: Dim = NONE
    name: str = ""
    cmap: str = "gris"
    vmin: float | None = None
    vmax: float | None = None
    outlines: tuple = ()  # contornos para superponer, ver ``views.Outline``
    apparent_depth: bool = False  # ecografía: la profundidad sale del tiempo de vuelo
    axes: tuple[str, str] = ("x", "profundidad z")

    def data_bytes(self) -> bytes:
        return np.ascontiguousarray(self.data).tobytes()

    @property
    def extent_mm(self) -> tuple[float, float, float, float]:
        """Bordes ``(x0, x1, z0, z1)`` en milímetros."""
        hx = 0.5 * (self.x[1] - self.x[0]) if self.x.size > 1 else 0.5e-3
        hz = 0.5 * (self.z[1] - self.z[0]) if self.z.size > 1 else 0.5e-3
        return tuple(1e3 * float(v) for v in (self.x[0] - hx, self.x[-1] + hx, self.z[0] - hz, self.z[-1] + hz))

    def views(self) -> list:
        from .views import ImageView

        return [ImageView.of(self)]

    def nearest(self, x: float, z: float) -> tuple[int, int]:
        x0, x1, z0, z1 = (v / 1e3 for v in self.extent_mm)
        if not (x0 <= x <= x1 and z0 <= z <= z1):
            raise SceneError(f"el punto ({x * 1e3:.4g}, {z * 1e3:.4g}) mm queda fuera de la imagen",
                             hint=f"La imagen va de x = {x0 * 1e3:.4g} a {x1 * 1e3:.4g} mm y de z = {z0 * 1e3:.4g} "
                                  f"a {z1 * 1e3:.4g} mm.")
        return int(np.argmin(np.abs(self.z - z))), int(np.argmin(np.abs(self.x - x)))


@dataclass
class Movie:
    """Campo con signo que cambia en el tiempo: ``frames[k, z, x]`` en ``times[k]`` (s)."""

    frames: np.ndarray
    times: np.ndarray
    extent_mm: tuple[float, float, float, float]
    background: np.ndarray  # anatomía en gris, 0..1
    label: str = "presión"
    name: str = ""
    axes: tuple[str, str] = ("x", "profundidad z")

    def views(self) -> list:
        from .views import MovieView

        return [MovieView(self.name or self.label, self.frames, self.times, self.extent_mm, self.background,
                          self.label, self.axes)]


@dataclass
class Volume:
    """Mapa 3D: ``data[z, y, x]`` en la malla ``grid``. ``tissues`` (índices de tejido) va debajo, como fondo."""

    data: np.ndarray | None
    grid: Grid3D
    label: str = ""
    dim: Dim = NONE
    name: str = ""
    cmap: str = "gris"
    vmin: float | None = None
    vmax: float | None = None
    tissues: np.ndarray | None = None
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    at: tuple[float, float, float] | None = None  # punto (m) por el que se corta al enseñarlo
    patient: bool = False  # si los ejes son los del cuerpo entero: pies a cabeza, izquierda y hacia atrás
    beams: tuple = ()  # aparatos que se dibujan encima (``views.Beamlines``)
    probe: bool = False  # si los ejes son los de una sonda: sus dos lados y la profundidad

    def data_bytes(self) -> bytes:
        return b"" if self.data is None else np.ascontiguousarray(self.data).tobytes()

    def views(self) -> list:
        from .views import VolumeView

        return [VolumeView.of(self)]

    def nearest(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        g = self.grid
        for name, v, axis in (("x", x, g.x), ("y", y, g.y), ("z", z, g.z)):
            if not axis[0] - g.dx <= v <= axis[-1] + g.dx:
                raise SceneError(f"el punto queda fuera del volumen: {name} = {v * 1e3:.4g} mm",
                                 hint=f"{name} va de {axis[0] * 1e3:.4g} a {axis[-1] * 1e3:.4g} mm.")
        return g.index_of(x, y, z)


class Curves(list):
    """Lista de curvas que se enseña en una sola gráfica."""

    def __init__(self, curves, name: str = ""):
        super().__init__(curves)
        self.name = name

    def views(self) -> list:
        from .views import plot_of

        return [plot_of(self, self.name or self[0].y_label)]


#: Resultados con datos, que se pueden mostrar y guardar.
DATA = (Curve, Image, Movie, Volume, Curves)


# --------------------------------------------------------------------------
# Presentación
# --------------------------------------------------------------------------
def describe(v) -> str:
    """Qué clase de valor es, para los mensajes de error."""
    if isinstance(v, bool):
        return "verdadero o falso"
    if is_number(v):
        return describe_dim(split(v)[1])
    if isinstance(v, str):
        return f"el texto «{v}»"
    if isinstance(v, list):
        return "una lista"
    if isinstance(v, SceneObject):
        return f"un componente «{v.type}»"
    if isinstance(v, Family):
        return f"el conjunto «{v.name}»"
    if isinstance(v, Curve):
        return "una curva"
    if isinstance(v, Image):
        return "una imagen"
    if isinstance(v, Movie):
        return "una película"
    if isinstance(v, Volume):
        return "un volumen"
    if v is None:
        return "nada"
    return "una función" if callable(v) else type(v).__name__


def display(v) -> str:
    """Texto de un valor para ``escribir`` y la consola."""
    if isinstance(v, bool):
        return "verdadero" if v else "falso"
    if is_number(v):
        return format_quantity(v)
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return "[" + ", ".join(map(display, v)) + "]"
    if isinstance(v, Family):
        return f"{v.name}[{', '.join(display(k) for k in v.keys())}]"
    if isinstance(v, Curve):
        return f"curva «{v.name or v.y_label}» de {v.x.size} puntos"
    if isinstance(v, Image):
        return f"imagen «{v.name or v.label}» de {v.data.shape[1]} × {v.data.shape[0]} píxeles"
    if isinstance(v, Movie):
        return f"película «{v.name or v.label}» de {len(v.times)} fotogramas"
    if isinstance(v, Volume):
        nz, ny, nx = v.grid.shape
        return f"volumen «{v.name or v.label}» de {nx} × {ny} × {nz} celdas"
    if isinstance(v, SceneObject):
        return v.label
    if isinstance(v, Pending):
        return "(sin calcular)"
    return "nada" if v is None else str(v)


def length(v: float) -> Quantity:
    return Quantity(float(v), LENGTH)


def curve_units(c: Curve) -> tuple[tuple[str, float], tuple[str, float]]:
    """``((unidad, factor), (unidad, factor))`` con las que se dibujan los ejes de una curva."""
    from .units import parse_unit

    def pick(values: np.ndarray, dim: Dim, unit: str) -> tuple[str, float]:
        if unit:
            try:
                factor, d = parse_unit(unit)
            except SceneError:
                return unit, 1.0  # etiqueta sin conversión (p. ej. "HU" o "I/I0")
            return (unit, factor) if d == dim else (unit, 1.0)
        finite = np.abs(values[np.isfinite(values)])
        return best_unit(float(finite.max()) if finite.size else 0.0, dim) if dim != NONE else ("", 1.0)

    return pick(c.x, c.x_dim, c.x_unit), pick(c.y, c.y_dim, c.y_unit)


__all__ = ["DATA", "Args", "Curve", "Curves", "Family", "Image", "Movie", "Pending", "SceneObject", "Volume",
           "curve_units", "describe", "display", "from_param", "length", "strip_accents"]
