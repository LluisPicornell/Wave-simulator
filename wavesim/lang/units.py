"""Magnitudes con unidades y análisis dimensional.

Un número sin unidades es un ``float`` de Python. Un número con unidades es una ``Quantity``: el valor en unidades SI
y sus dimensiones. Las operaciones comprueban las dimensiones, de modo que sumar milímetros y megahercios es un
error y no un resultado absurdo.

A las siete dimensiones habituales que usa el simulador se añaden el ángulo y el decibelio. No son dimensiones
físicas, pero tratarlas como tales impide confundir grados con radianes o dB con un cociente.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .errors import SceneError, suggest

#: Dimensiones, en el orden de los exponentes de ``Quantity.dim``.
BASES = ("m", "kg", "s", "A", "K", "rad", "dB")
NONE = (0,) * len(BASES)
Dim = tuple[float, ...]


def _dim(**exponents: float) -> Dim:
    return tuple(exponents.get(b, 0) for b in BASES)


LENGTH, MASS, TIME, CURRENT = _dim(m=1), _dim(kg=1), _dim(s=1), _dim(A=1)
TEMPERATURE, ANGLE, DECIBEL = _dim(K=1), _dim(rad=1), _dim(dB=1)
FREQUENCY = _dim(s=-1)
ENERGY = _dim(m=2, kg=1, s=-2)
PRESSURE = _dim(m=-1, kg=1, s=-2)
POWER = _dim(m=2, kg=1, s=-3)
VOLTAGE = _dim(m=2, kg=1, s=-3, A=-1)
MAGNETIC = _dim(kg=1, s=-2, A=-1)
RESISTANCE = _dim(m=2, kg=1, s=-3, A=-2)
CONDUCTANCE = _dim(m=-2, kg=-1, s=3, A=2)
DOSE = _dim(m=2, s=-2)
EV = 1.602176634e-19

#: Unidades que admiten prefijo: símbolo -> (factor SI, dimensiones, prefijos admitidos).
_PREFIXED: dict[str, tuple[float, Dim, str]] = {
    "m": (1.0, LENGTH, "nuµmck"),
    "s": (1.0, TIME, "npuµm"),
    "Hz": (1.0, FREQUENCY, "kMGT"),
    "g": (1e-3, MASS, "mk"),
    "Pa": (1.0, PRESSURE, "kMG"),
    "V": (1.0, VOLTAGE, "uµmk"),
    "A": (1.0, CURRENT, "uµm"),
    "W": (1.0, POWER, "mkM"),
    "J": (1.0, ENERGY, "mk"),
    "eV": (EV, ENERGY, "kM"),
    "T": (1.0, MAGNETIC, "um"),
    "S": (1.0, CONDUCTANCE, "m"),
    "ohm": (1.0, RESISTANCE, "k"),
    "Gy": (1.0, DOSE, "nuµmck"),
    "Bq": (1.0, FREQUENCY, "kMGT"),
}
_PREFIX = {"n": 1e-9, "p": 1e-12, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "c": 1e-2, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}

#: Unidades sin prefijo.
_PLAIN: dict[str, tuple[float, Dim]] = {
    "K": (1.0, TEMPERATURE),
    "dB": (1.0, DECIBEL),
    "rad": (1.0, ANGLE),
    "grados": (math.pi / 180.0, ANGLE), "grado": (math.pi / 180.0, ANGLE), "°": (math.pi / 180.0, ANGLE),
    "%": (0.01, NONE),
    "ppm": (1e-6, NONE),
    "min": (60.0, TIME), "h": (3600.0, TIME),
    "dias": (86400.0, TIME), "dia": (86400.0, TIME),
    "semanas": (604800.0, TIME), "semana": (604800.0, TIME),
    "Ω": (1.0, RESISTANCE), "Ohm": (1.0, RESISTANCE),
}


def _build_units() -> dict[str, tuple[float, Dim]]:
    units = dict(_PLAIN)
    for symbol, (factor, dim, prefixes) in _PREFIXED.items():
        units[symbol] = (factor, dim)
        for p in prefixes:
            units[p + symbol] = (_PREFIX[p] * factor, dim)
    return units


UNITS: dict[str, tuple[float, Dim]] = _build_units()

#: Una unidad simple con exponente opcional (``m3``, ``cm2``, ``MHz``), o un símbolo (``%``, ``°``).
_ATOM = re.compile(r"([A-Za-zµΩáéíóú]+|%|°)(\^-?\d+|\d+|[²³])?")
_SUPERSCRIPT = {"²": 2, "³": 3}


def _match_atom(text: str, pos: int) -> tuple[int, float, Dim] | None:
    m = _ATOM.match(text, pos)
    if not m:
        return None
    unit = UNITS.get(strip_accents(m.group(1)) if m.group(1) not in UNITS else m.group(1))
    if unit is None:
        return None
    raw = m.group(2)
    power = 1 if raw is None else _SUPERSCRIPT[raw] if raw in _SUPERSCRIPT else int(raw.lstrip("^"))
    return m.end(), unit[0] ** power, tuple(d * power for d in unit[1])


def match_unit(text: str, pos: int) -> tuple[int, float, Dim] | None:
    """La unidad más larga que empieza en ``pos``: ``(final, factor SI, dimensiones)`` o ``None``.

    Las unidades compuestas se escriben sin espacios (``kg/m3``, ``dB/cm/MHz``). Si lo que sigue a ``/`` o ``·`` no
    es una unidad, la unidad acaba antes y lo demás es una división normal.
    """
    first = _match_atom(text, pos)
    if first is None or (first[0] < len(text) and (text[first[0]].isalnum() or text[first[0]] == "_")):
        return None
    end, factor, dim = first
    while end < len(text) and text[end] in "/·":
        nxt = _match_atom(text, end + 1)
        if nxt is None or (nxt[0] < len(text) and (text[nxt[0]].isalnum() or text[nxt[0]] == "_")):
            break
        sign = -1 if text[end] == "/" else 1
        end, factor = nxt[0], factor * nxt[1] ** sign
        dim = tuple(a + sign * b for a, b in zip(dim, nxt[2]))
    return end, factor, dim


def parse_unit(unit: str) -> tuple[float, Dim]:
    """``(factor SI, dimensiones)`` de una unidad escrita como en el lenguaje. ``""`` es adimensional."""
    if not unit:
        return 1.0, NONE
    m = match_unit(unit, 0)
    if m is None or m[0] != len(unit):
        raise SceneError(f"no conozco la unidad «{unit}»", hint=suggest(unit, UNITS))
    return m[1], m[2]


_ACCENTS = str.maketrans("áéíóúüñÁÉÍÓÚÜÑ", "aeiouunAEIOUUN")


def strip_accents(word: str) -> str:
    """Quita tildes, diéresis y virgulillas: ``ángulo`` y ``angulo`` son la misma palabra."""
    return word.translate(_ACCENTS)


@dataclass(frozen=True)
class Quantity:
    """Número con dimensiones. ``value`` está en unidades SI (radianes para ángulos, dB para decibelios)."""

    value: float
    dim: Dim

    def __str__(self) -> str:
        return format_quantity(self)


def make(value: float, dim: Dim):
    """``Quantity``, o el número a secas si las dimensiones se han cancelado."""
    return float(value) if dim == NONE else Quantity(float(value), dim)


def split(x) -> tuple[float, Dim]:
    """``(valor SI, dimensiones)`` de un número con o sin unidades."""
    return (x.value, x.dim) if isinstance(x, Quantity) else (float(x), NONE)


def is_number(x) -> bool:
    return isinstance(x, Quantity) or (isinstance(x, (int, float)) and not isinstance(x, bool))


def _unify(a, b, verb: str) -> tuple[float, float, Dim]:
    (va, da), (vb, db) = split(a), split(b)
    if da == db:
        return va, vb, da
    # El cero vale para cualquier magnitud: «0 .. 10 mm» o «x > 0» no necesitan unidades
    if va == 0 and da == NONE:
        return va, vb, db
    if vb == 0 and db == NONE:
        return va, vb, da
    raise SceneError(f"no se puede {verb} {describe_dim(da)} con {describe_dim(db)}")


def add(a, b):
    va, vb, d = _unify(a, b, "sumar")
    return make(va + vb, d)


def subtract(a, b):
    va, vb, d = _unify(a, b, "restar")
    return make(va - vb, d)


def multiply(a, b):
    (va, da), (vb, db) = split(a), split(b)
    return make(va * vb, tuple(x + y for x, y in zip(da, db)))


def divide(a, b):
    (va, da), (vb, db) = split(a), split(b)
    if vb == 0:
        raise SceneError("división por cero")
    return make(va / vb, tuple(x - y for x, y in zip(da, db)))


def power(a, b):
    (va, da), (vb, db) = split(a), split(b)
    if db != NONE:
        raise SceneError(f"el exponente no puede tener unidades (es {describe_dim(db)})")
    if va < 0 and vb != int(vb):
        raise SceneError("no se puede elevar un número negativo a un exponente no entero")
    if va == 0 and vb < 0:
        raise SceneError("división por cero")
    try:
        value = va**vb
    except OverflowError:
        raise SceneError("el resultado de la potencia es demasiado grande") from None
    return make(value, tuple(d * vb for d in da))


def compare(a, b) -> int:
    """-1, 0 o 1. La igualdad admite el error de redondeo de las conversiones de unidades."""
    va, vb, _ = _unify(a, b, "comparar")
    if math.isclose(va, vb, rel_tol=1e-9, abs_tol=0.0):
        return 0
    return -1 if va < vb else 1


def to_unit(x, unit: str) -> float:
    """Valor de ``x`` expresado en ``unit``; error si las dimensiones no son las de esa unidad."""
    factor, dim = parse_unit(unit)
    v, d = split(x)
    if d != dim and v != 0:
        if d == NONE:
            raise SceneError(f"falta la unidad: {format_number(v)} de qué", hint=f"Escribe, por ejemplo, "
                             f"«{format_number(v)} {unit}».")
        raise SceneError(f"se esperaba {describe_dim(dim)} y esto es {describe_dim(d)}")
    return v / factor


# --------------------------------------------------------------------------
# Presentación
# --------------------------------------------------------------------------
_DIM_NAMES: dict[Dim, str] = {
    NONE: "un número sin unidades", LENGTH: "una longitud", MASS: "una masa", TIME: "un tiempo",
    CURRENT: "una corriente", TEMPERATURE: "una temperatura", ANGLE: "un ángulo", DECIBEL: "un nivel en dB",
    FREQUENCY: "una frecuencia", ENERGY: "una energía", PRESSURE: "una presión", POWER: "una potencia",
    VOLTAGE: "una tensión", MAGNETIC: "un campo magnético", RESISTANCE: "una resistencia",
    CONDUCTANCE: "una conductancia", DOSE: "una dosis", _dim(m=1, s=-1): "una velocidad",
    _dim(kg=1, m=-3): "una densidad",
    _dim(m=2): "un área", _dim(m=3): "un volumen",
}

#: Unidades con las que se escribe cada magnitud, de menor a mayor.
_DISPLAY: dict[Dim, tuple[str, ...]] = {
    LENGTH: ("nm", "µm", "mm", "m", "km"),
    TIME: ("ns", "µs", "ms", "s", "h", "dias", "semanas"),
    FREQUENCY: ("Hz", "kHz", "MHz", "GHz", "THz"),
    MASS: ("mg", "g", "kg"),
    CURRENT: ("µA", "mA", "A"),
    VOLTAGE: ("µV", "mV", "V", "kV"),
    PRESSURE: ("Pa", "kPa", "MPa", "GPa"),
    POWER: ("mW", "W", "kW"),
    MAGNETIC: ("uT", "mT", "T"),
    RESISTANCE: ("ohm", "kohm"),
    CONDUCTANCE: ("mS", "S"),
    DOSE: ("nGy", "µGy", "mGy", "Gy", "kGy"),
    ANGLE: ("grados",),
    DECIBEL: ("dB",),
    TEMPERATURE: ("K",),
    _dim(m=1, s=-1): ("m/s",),
    _dim(kg=1, m=-3): ("kg/m3",),
    _dim(m=2): ("mm2", "cm2", "m2"),
    _dim(m=3): ("mm3", "cm3", "m3"),
    _dim(m=-1): ("m^-1",),
    _dim(m=-1, kg=1, s=-3): ("W/m3", "kW/m3", "MW/m3"),
    _dim(kg=1, s=-3): ("W/m2", "kW/m2"),
    _dim(m=1, kg=1, s=-3, K=-1): ("W/m/K",),
    _dim(m=2, s=-2, K=-1): ("J/kg/K",),
    _dim(m=3, kg=-1, s=-1): ("cm3/min/kg",),
}


def describe_dim(dim: Dim) -> str:
    """Nombre de la magnitud para los mensajes de error."""
    return _DIM_NAMES.get(dim) or f"una magnitud en {_dim_symbol(dim)}"


def _dim_symbol(dim: Dim) -> str:
    def power_of(b, e):
        return b if e == 1 else f"{b}^{e:g}"

    up = "·".join(power_of(b, e) for b, e in zip(BASES, dim) if e > 0)
    down = "".join("/" + power_of(b, -e) for b, e in zip(BASES, dim) if e < 0)
    return (up or "1") + down


def format_number(v: float, digits: int = 4) -> str:
    """Número con ``digits`` cifras significativas, sin exponente salvo que haga falta."""
    if v == 0 or not math.isfinite(v):
        return "0" if v == 0 else "∞" if v == math.inf else "-∞" if v == -math.inf else "sin dato"
    if abs(v) >= 1e6 or abs(v) < 1e-4:
        mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
        return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"  # 1e6, y no 1.000e+06
    if v == int(v):
        return str(int(v))
    decimals = max(digits - 1 - math.floor(math.log10(abs(v))), 0)
    text = f"{v:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def best_unit(value: float, dim: Dim) -> tuple[str, float]:
    """Unidad con la que ``value`` (SI) se lee mejor, y su factor SI."""
    names = _DISPLAY.get(dim)
    if names is None:
        return _dim_symbol(dim), 1.0
    if value == 0:
        chosen = names[len(names) // 2]
        return chosen, parse_unit(chosen)[0]
    chosen = names[0]
    for name in names:
        if abs(value) >= parse_unit(name)[0] * (1 - 1e-9):
            chosen = name
    return chosen, parse_unit(chosen)[0]


def format_quantity(q, digits: int = 4) -> str:
    """Texto legible: ``5 MHz``, ``0.4 mm``, ``20 grados``."""
    v, dim = split(q)
    if dim == NONE:
        return format_number(v, digits)
    unit, factor = best_unit(v, dim)
    return f"{format_number(v / factor, digits)} {unit}"
