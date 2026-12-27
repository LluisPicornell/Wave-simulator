"""Radiación dispersa del haz cónico, por Monte Carlo en 3D.

Es lo que más estropea una radiografía del tronco: con el detector pegado al paciente le llegan varias veces más
fotones dispersados que directos, y a medio metro aún son tantos los unos como los otros. Se siguen con el mismo núcleo
que la dosis (``particles._transport``: Compton con la función de dispersión de cada tejido, Rayleigh, fotoeléctrico y
fluorescencia), contrastado con Geant4.

La imagen dispersa cambia despacio de un punto a otro, así que se cuenta en celdas de ``cell`` y se suaviza; en un TAC
se calcula en ``n_views`` ángulos y se interpola. Se cuentan fotones, como en el resto del haz cónico: ``I/I0`` es 1
donde no hay nada delante.

El cuerpo acaba en el borde de la malla: lo que dispersa el resto del paciente no se cuenta. ``grid_ratio`` pone una
rejilla antidifusora enfocada, con las láminas a lo largo del eje del cuerpo. Es ideal: no frena el haz directo (una
real le quita alrededor de un tercio) y sus láminas no dejan pasar nada.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..core.progress import Progress, report
from ..materials import xray as xd
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX
from .xray import XraySpectrum
from .xray_scatter import CORRECTION_TISSUES

if TYPE_CHECKING:
    from .conebeam import ConeGeometry

_BATCH = 100_000  # historias de cada tarea; con su semilla, así que el resultado no depende del número de hilos
_PHOTON_CUT = 0.01  # MeV; un fotón de menos energía no sale del cuerpo


@dataclass(frozen=True)
class ConeScatter:
    """Opciones de la radiación dispersa de ``conebeam``.

    ``n_photons``: fotones por vista. ``cell``: lado de las celdas en las que se cuentan, en el detector (m).
    ``grid_ratio``: altura de las láminas de la rejilla entre su separación (lo normal, de 8 a 12; ``None``, sin
    rejilla).
    """

    n_photons: float = 4e6
    n_views: int = 12
    cell: float = 0.02
    grid_ratio: float | None = None
    seed: int = 0

    def __post_init__(self):
        if self.n_photons < 1 or self.n_views < 1 or self.cell <= 0:
            raise ValueError("n_photons, n_views y cell deben ser positivos")
        if self.grid_ratio is not None and self.grid_ratio <= 0:
            raise ValueError("grid_ratio debe ser positivo, o None para no poner rejilla")


def _bell(n: int) -> np.ndarray:
    """Matriz que suaviza ``n`` celdas seguidas con una gaussiana de una celda de anchura."""
    i = np.arange(n)
    k = np.exp(-0.5 * (i[:, None] - i) ** 2)
    return k / k.sum(axis=1, keepdims=True)


def _between(n: int, fine: int) -> np.ndarray:
    """Matriz que interpola ``n`` celdas en los centros de ``fine`` píxeles que ocupan lo mismo."""
    if n == 1:
        return np.ones((fine, 1))
    at = np.clip((np.arange(fine) + 0.5) * n / fine - 0.5, 0.0, n - 1.0)
    i = np.minimum(at.astype(int), n - 2)
    out = np.zeros((fine, n))
    out[np.arange(fine), i], out[np.arange(fine), i + 1] = 1 - (at - i), at - i
    return out


def scatter_views(phantom: Phantom3D, angles_deg, spectrum: XraySpectrum, geometry: ConeGeometry, axis: str = "x",
                  options: ConeScatter = ConeScatter(), progress: Progress = False) -> tuple[np.ndarray, np.ndarray]:
    """``(directos, dispersos)`` respecto al haz sin cuerpo, ``(ángulos, filas, columnas)`` en las celdas gruesas."""
    from ..core.parallel import map_threads
    from ..particles import _transport as tr
    from ..particles.dose import _cells, _threads
    from ..particles.tables import photon_tables

    if spectrum.energies_kev.max() > 1000.0:
        raise ValueError("la radiación dispersa del haz cónico es para tubos de rayos X, hasta 1000 keV")
    if not tr.HAS_NUMBA:
        warnings.warn("sin Numba la radiación dispersa del haz cónico va cientos de veces más despacio: `pip install "
                      "wavesim[fast]`", RuntimeWarning, stacklevel=2)
    cells, keys = _cells(phantom)
    tables = photon_tables(keys)
    h = np.full(3, 100.0 * phantom.grid.dx)  # el núcleo trabaja en cm
    size = h * np.array(phantom.grid.shape[::-1])
    source = np.stack([1e-3 * spectrum.energies_kev, np.cumsum(spectrum.weights) / np.sum(spectrum.weights)])
    half = 50.0 * geometry.det_spacing * np.array([geometry.n_u, geometry.n_v])
    detector = np.array([100.0 * geometry.sdd, *half, options.grid_ratio or 0.0])
    columns, rows = (max(int(round(2.0 * s / (100.0 * options.cell))), 1) for s in half)
    along = np.array([1.0, 0.0, 0.0] if axis == "x" else [0.0, 1.0, 0.0])
    across = np.array([0.0, 1.0, 0.0] if axis == "x" else [1.0, 0.0, 0.0])
    depth = np.array([0.0, 0.0, 1.0])
    angles = np.radians(np.atleast_1d(np.asarray(angles_deg, float)))
    each = min(int(options.n_photons), _BATCH)
    batches = int(np.ceil(options.n_photons / each))
    out = np.zeros((2, angles.size, rows, columns))

    def run(task: tuple[int, int]) -> np.ndarray:
        view, batch = task
        ray = np.sin(angles[view]) * across + np.cos(angles[view]) * depth
        turned = np.cos(angles[view]) * across - np.sin(angles[view]) * depth
        image = np.zeros((2, rows, columns))
        start = 0.5 * size - 100.0 * geometry.sid * ray
        with np.errstate(over="ignore"):  # sin Numba, el generador de azar desborda a propósito
            tr.run_projection(each, options.seed, (view * batches + batch) * each, source, tables, cells, size, h,
                              np.zeros(cells.shape), _PHOTON_CUT, np.stack([start, ray, turned, along]), detector,
                              image)
        return image

    tasks = [(view, batch) for view in range(angles.size) for batch in range(batches)]
    together = 4 * _threads()
    for begin in range(0, len(tasks), together):
        report(progress, begin, len(tasks))
        group = tasks[begin:begin + together]
        for (view, _), image in zip(group, map_threads(run, group) if tr.HAS_NUMBA else map(run, group)):
            out[:, view] += image
    return tuple(out * rows * columns / (batches * each))


def scatter_images(phantom: Phantom3D, angles_deg, spectrum: XraySpectrum, geometry: ConeGeometry, axis: str = "x",
                   options: ConeScatter = ConeScatter(), progress: Progress = False):
    """Función que da la imagen dispersa ``(filas, columnas)``, en píxeles del detector y respecto al haz sin cuerpo,
    de cada ángulo de ``angles_deg``."""
    angles = np.atleast_1d(np.asarray(angles_deg, float))
    whole = angles.size > options.n_views  # un TAC: menos vistas que ángulos, repartidas en la vuelta
    computed = np.arange(options.n_views) * 360.0 / options.n_views if whole else angles
    coarse = scatter_views(phantom, computed, spectrum, geometry, axis, options, progress)[1]
    rows, columns = coarse.shape[1:]
    down = _between(rows, geometry.n_v) @ _bell(rows)
    right = (_between(columns, geometry.n_u) @ _bell(columns)).T

    def image(a: int) -> np.ndarray:
        if not whole:
            return down @ coarse[a] @ right
        n = options.n_views
        k, part = divmod(angles[a] / 360.0 * n, 1.0)
        return down @ ((1.0 - part) * coarse[int(k) % n] + part * coarse[int(k + 1) % n]) @ right

    return image


def segment_volume(mu: np.ndarray, phantom: Phantom3D, e_kev: float) -> Phantom3D:
    """Tejidos básicos a partir de una reconstrucción, como ``xray_scatter.segment_ct``: el de atenuación más próxima.

    Es el cuerpo con el que se estima lo que hay que restar. Como en un escáner, sólo se conoce la imagen.
    """
    order = sorted(CORRECTION_TISSUES, key=lambda k: float(xd.linear_attenuation(k, e_kev)))
    levels = np.array([float(xd.linear_attenuation(k, e_kev)) for k in order])
    index = np.searchsorted(0.5 * (levels[1:] + levels[:-1]), mu)
    return Phantom3D(phantom.grid, np.array([TISSUE_INDEX[k] for k in order], np.int16)[index])
