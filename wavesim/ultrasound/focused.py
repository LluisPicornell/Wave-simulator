"""Ultrasonido focalizado en 3D: transductores curvos o planos en onda continua, a través del cuerpo.

``simulate_focused`` lanza el solver elástico 3D (``elastic3d``) hasta el régimen estacionario y devuelve la amplitud y
la fase de la presión y el calor que queda en cada punto. El modelo es lineal: el campo escala con la presión emitida.

El transductor es una superficie que emite igual por las dos caras y que las ondas atraviesan, como si estuviera
sumergido y no reflejara. En agua, su campo es la integral de Rayleigh de un pistón con velocidad normal uniforme
``p0 / (rho c)`` (``Transducer.in_water``), que en el eje de un cuenco es la fórmula de O'Neil (JASA 21:516, 1949).

``correct_to`` calcula antes la fase con la que llega a cada elemento la onda de una fuente puntual en el foco, y los
hace emitir con la contraria: por reciprocidad, todas las ondas llegan al foco a la vez (Thomas y Fink, IEEE UFFC
43:1122, 1996). Es lo que hacen los equipos que atraviesan el cráneo a partir de un TAC.

Validación en ``docs/validacion/ultrasonido_focalizado.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core.grid3d import Grid3D
from ..core.progress import Progress
from ..materials.acoustic import ACOUSTIC
from ..phantoms.limb3d import Phantom3D
from .elastic3d import ElasticSolver3D, Source3D

_WATER = ACOUSTIC["water"]
_RAMP = 3.0  # periodos que tarda en llegar a la amplitud final
#: M-PML: con la capa clásica, el cráneo que la atraviesa amplifica la onda ×6 cada 30 µs y a los 300 µs ya se nota
_PML_RATIO = 0.1


@dataclass(frozen=True)
class Transducer:
    """Cuenco esférico (``radius`` es su radio de curvatura) o disco plano (``radius=None``).

    ``vertex``: su centro (x, y, z) en m; ``direction``: hacia dónde emite. ``elements``: en cuántas piezas de tamaño
    parecido se divide, cada una con su fase.
    """

    vertex: tuple[float, float, float]
    direction: tuple[float, float, float]
    diameter: float
    radius: float | None = None
    elements: int = 1

    def __post_init__(self):
        if self.radius is not None and self.diameter > 2 * self.radius:
            raise ValueError(f"un cuenco de {1e3 * self.radius:g} mm de radio no puede medir más de "
                             f"{2e3 * self.radius:g} mm de diámetro")
        if not np.any(self.direction):
            raise ValueError("la dirección del transductor no puede ser nula")

    @classmethod
    def focused_at(cls, focus, direction, diameter: float, radius: float, elements: int = 1) -> "Transducer":
        """Cuenco con el centro de curvatura en ``focus``."""
        way = np.asarray(direction, float) / np.linalg.norm(direction)
        return cls(tuple(np.asarray(focus, float) - radius * way), tuple(way), diameter, radius, elements)

    @property
    def axis(self) -> np.ndarray:
        return np.asarray(self.direction, float) / np.linalg.norm(self.direction)

    @property
    def height(self) -> float:
        """Lo que sobresale el borde del vértice (m)."""
        a = 0.5 * self.diameter
        return 0.0 if self.radius is None else self.radius - np.sqrt(max(self.radius**2 - a**2, 0.0))

    @property
    def area(self) -> float:
        return np.pi * (0.25 * self.diameter**2 + self.height**2)

    def _spiral(self, n: int) -> np.ndarray:
        """``n`` puntos ``(n, 3)`` de la superficie que se reparten su área por igual (espiral de Fibonacci)."""
        part = (np.arange(n) + 0.5) / n
        depth = part * self.height
        across = 0.5 * self.diameter * np.sqrt(part) if self.radius is None else \
            np.sqrt(2.0 * self.radius * depth - depth**2)
        turn = np.pi * (3.0 - np.sqrt(5.0)) * np.arange(n)
        axis = self.axis
        side = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        side /= np.linalg.norm(side)
        return (np.asarray(self.vertex, float) + depth[:, None] * axis + (across * np.cos(turn))[:, None] * side
                + (across * np.sin(turn))[:, None] * np.cross(axis, side))

    def points(self, spacing: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Puntos ``(n, 3)`` de la superficie, el elemento de cada uno y el área que representan (m²)."""
        n = max(int(np.ceil(self.area / spacing**2)), 8 * self.elements)
        where = self._spiral(n)
        element = np.zeros(n, int)
        if self.elements > 1:
            nearest = np.full(n, np.inf)
            for e, center in enumerate(self._spiral(self.elements)):
                d = np.sum((where - center) ** 2, axis=1)
                element[d < nearest] = e
                nearest = np.minimum(nearest, d)
        return where, element, self.area / n

    def source_cells(self, grid: Grid3D, frequency: float) -> tuple[np.ndarray, ...]:
        """Celdas ``(k, j, i)`` que emiten, el elemento de cada una y su peso, para ``Source3D``.

        Cada punto de la superficie se reparte entre 4 x 4 x 4 celdas (``tone_weights``): marcar las celdas que toca
        dejaría una superficie escalonada que emite un campo distinto.
        """
        where, element, area = self.points(0.5 * grid.dx)
        at = (where - [grid.x0, grid.y0, grid.z0]) / grid.dx
        if np.any(at < 1) or np.any(at > np.array([grid.nx, grid.ny, grid.nz]) - 3):
            raise ValueError("el transductor se sale de la malla")
        base = np.floor(at).astype(int) - 1
        weights = tone_weights(at - base - 1, _WATER.c_p / (frequency * grid.dx))
        parts = []
        for e in range(self.elements):
            own = element == e
            low = base[own].min(axis=0)
            size = base[own].max(axis=0) + 4 - low
            total = np.zeros(size.prod())
            b, w = base[own] - low, weights[own]
            for n in np.ndindex(4, 4, 4):
                cell = np.ravel_multi_index(tuple(b[:, a] + n[a] for a in range(3)), size)
                total += np.bincount(cell, w[:, n[0], 0] * w[:, n[1], 1] * w[:, n[2], 2], total.size)
            used = np.nonzero(np.abs(total) > 1e-6 * np.abs(total).max())[0]
            i, j, k = (v + o for v, o in zip(np.unravel_index(used, size), low))
            parts.append((k, j, i, np.full(used.size, e), total[used] * area / grid.dx**2))
        return tuple(np.concatenate(p) for p in zip(*parts))

    def in_water(self, x, y, z, frequency: float, pressure: float = 1.0, phases: np.ndarray | None = None,
                 speed: float = _WATER.c_p) -> np.ndarray:
        """Amplitud compleja en agua sin pérdidas en los puntos dados (m): la integral de Rayleigh."""
        target = np.stack(np.broadcast_arrays(x, y, z), axis=-1).astype(float)
        wavenumber = 2.0 * np.pi * frequency / speed
        where, element, area = self.points(speed / frequency / 8)
        drive = np.ones(len(where)) if phases is None else np.exp(1j * np.asarray(phases)[element])
        out = np.empty(target.shape[:-1], complex)
        for n in np.ndindex(out.shape):
            r = np.linalg.norm(where - target[n], axis=1)
            out[n] = np.sum(drive * np.exp(-1j * wavenumber * r) / r)
        return 1j * wavenumber * pressure * area / (2.0 * np.pi) * out


@dataclass
class FocusedField:
    """Régimen estacionario de una onda continua. Los volúmenes son ``(nz, ny, nx)`` sobre ``grid``."""

    grid: Grid3D
    frequency: float
    amplitude: np.ndarray  # compleja: p(t) = Im(amplitude · e^{iωt}), en Pa
    heat: np.ndarray  # W/m³
    phases: np.ndarray  # con la que emite cada elemento (rad)
    frames: list[np.ndarray]
    times: list[float]

    @property
    def pressure(self) -> np.ndarray:
        """Amplitud de la presión (Pa)."""
        return np.abs(self.amplitude)


def simulate_focused(
    phantom: Phantom3D,
    transducer: Transducer,
    frequency: float,
    pressure: float = 1e5,
    *,
    correct_to: tuple[float, float, float] | None = None,
    duration: float | None = None,
    periods: int = 4,
    npml: int = 10,
    plane: tuple[str, int] | None = None,
    frames: int = 0,
    backend: str = "auto",
    progress: Progress = False,
) -> FocusedField:
    """Campo de ``transducer`` en ``phantom`` cuando emite un seno continuo de ``pressure`` (Pa en su superficie).

    ``correct_to``: punto en el que tienen que coincidir todos los elementos, con sus fases corregidas (ver la
    cabecera). ``duration``: lo que se espera al régimen estacionario (s); por defecto ``settling_time``. La amplitud
    se mide en los ``periods`` periodos siguientes. ``plane`` y ``frames``: corte e instantes que se guardan para una
    película.
    """
    options = {"npml": npml, "period": 1.0 / frequency, "backend": backend, "pml_ratio": _PML_RATIO}
    solver = ElasticSolver3D(phantom, frequency, **options)
    wait = settling_time(phantom.grid, transducer) if duration is None else duration
    first = int(np.ceil((wait + _RAMP / frequency) / solver.dt))
    nt = first + periods * solver.period_steps
    cells = transducer.source_cells(phantom.grid, frequency)
    k, j, i, element, weight = cells
    phases = np.zeros(transducer.elements)
    half = progress
    if correct_to is not None:
        if callable(progress):
            half = _shifted(progress, 0.5)
            progress = _shifted(progress, 0.0)
        at = phantom.grid.index_of(*correct_to)
        solver.add_source(Source3D(*(np.array([v]) for v in at), np.zeros(1, int),
                                   _tone(solver, nt, frequency, np.zeros(1))))
        heard = solver.run(nt, track_amplitude=True, measure_from=first, progress=progress).amplitude[k, j, i]
        total = (np.bincount(element, weight * part, transducer.elements) for part in (heard.real, heard.imag))
        phases = -np.angle(next(total) + 1j * next(total))
        solver = ElasticSolver3D(phantom, frequency, medium=solver.medium, **options)
    solver.add_source(Source3D(k, j, i, element, pressure * _tone(solver, nt, frequency, phases), weight=weight))
    res = solver.run(nt, snapshot_every=max(nt // frames, 1) if frames else None, snapshot_plane=plane,
                     track_amplitude=True, track_heat=True, measure_from=first, progress=half)
    return FocusedField(phantom.grid, frequency, res.amplitude, res.heat / (periods / frequency), phases,
                        res.snapshots, res.snapshot_times)


def tone_weights(t: np.ndarray, points_per_wavelength: float) -> np.ndarray:
    """Pesos de cuatro celdas, en -1, 0, 1 y 2, para un punto que está en ``t`` (entre 0 y 1): ``(puntos, 4, ejes)``.

    Son los que mejor reproducen, por mínimos cuadrados, todas las ondas hasta la longitud de onda dada. Con ondas muy
    largas son los de la interpolación cúbica, que con 6 celdas por longitud de onda se deja hasta un 2.6 %; éstos, un
    0.7 %.
    """
    q = 2.0 / min(points_per_wavelength, 40.0)  # con ondas más largas el sistema se vuelve singular
    cells = np.arange(-1.0, 3.0)
    gram = np.sinc(q * (cells[:, None] - cells))
    return np.einsum("ab,pbx->pax", np.linalg.inv(gram), np.sinc(q * (cells[None, :, None] - t[:, None, :])))


def settling_time(grid: Grid3D, transducer: Transducer) -> float:
    """El doble de lo que tarda la onda en llegar a la esquina más lejana de la malla: el resto es para los ecos.

    Dentro del cráneo, donde más ecos hay, la presión queda a menos de un 2 % de la definitiva.
    """
    corners = np.stack(np.meshgrid(*((a[0], a[-1]) for a in (grid.x, grid.y, grid.z))), axis=-1).reshape(-1, 3)
    where = transducer.points(0.1 * transducer.diameter)[0]
    far = max(float(np.linalg.norm(where - c, axis=1).min()) for c in corners)
    return 2.0 * far / _WATER.c_p


def _tone(solver: ElasticSolver3D, nt: int, frequency: float, phases: np.ndarray) -> np.ndarray:
    """Un seno que arranca con suavidad para cada fase."""
    t = solver.time_axis(nt) - 0.5 * solver.dt  # lo que se suma en un paso entra, de media, a la mitad
    rise = 0.5 * (1.0 - np.cos(np.pi * np.clip(t * frequency / _RAMP, 0.0, 1.0)))
    return rise * np.sin(2.0 * np.pi * frequency * t + phases[:, None])


def _shifted(progress: Callable[[float], None], start: float) -> Callable[[float], None]:
    """El progreso de una de las dos simulaciones, contado sobre las dos."""
    return lambda done: progress(start + 0.5 * done)


__all__ = ["FocusedField", "Transducer", "settling_time", "simulate_focused", "tone_weights"]
