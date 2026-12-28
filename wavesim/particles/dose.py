"""Dosis absorbida en un fantoma 3D por Monte Carlo de fotones, electrones, positrones y protones.

    phantom = body_phantom("torax", dx=3e-3)
    beam = Beam(linac_spectrum(6), target=(1.30, 0.08, 0.0), field=(0.05, 0.05))
    dose = simulate_dose(phantom, beam, histories=5e6)
    dose.organ_doses()["heart"]         # Gy por fotón del haz, y su error

La dosis sale por partícula emitida o por desintegración: se multiplica por las que haya (``scaled``).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field, replace

import numpy as np

from ..core.parallel import map_threads
from ..core.progress import Progress, report
from ..phantoms.limb3d import Phantom3D
from . import _transport as tr
from .atoms import ENERGY, MEC2, compound
from .nuclides import radionuclide
from .sources import Source
from .stopping import collision_stopping
from .tables import Precision, build_tables

MEV_TO_J = 1.602176634e-13
_ELECTRON_CUTS = (0.02, 0.05, 0.1, 0.2)


def precision_for(dx: float) -> Precision:
    """Cortes que convienen a una celda de ``dx`` metros.

    El electrón que se deja de seguir recorrería como mucho un tercio de la celda.
    """
    water = compound("water")
    inverse = 1.0 / collision_stopping(water, ENERGY)
    reach = np.cumsum(0.5 * (inverse[1:] + inverse[:-1]) * np.diff(ENERGY))  # cm de agua
    short = [cut for cut in _ELECTRON_CUTS if np.interp(cut, ENERGY[1:], reach) <= 100.0 * dx / 3.0]
    return Precision(electron_cut=short[-1] if short else _ELECTRON_CUTS[0])


@dataclass(frozen=True)
class DoseResult:
    """``dose``: Gy por partícula o desintegración (lo dice ``per``). ``error``: desviación típica relativa por celda.

    ``regions``: dosis media de cada órgano (o de cada tejido si el fantoma no distingue órganos) y de cada máscara del
    fantoma, como ``{clave: (Gy, error relativo)}``. ``deposited``: fracción de la energía emitida que se queda en él.
    """

    phantom: Phantom3D = field(repr=False)
    dose: np.ndarray = field(repr=False)
    error: np.ndarray = field(repr=False)
    regions: dict[str, tuple[float, float]]
    per: str
    histories: int
    deposited: float
    seconds: float

    def scaled(self, number: float) -> "DoseResult":
        """Dosis en Gy de ``number`` partículas o desintegraciones."""
        regions = {k: (number * d, e) for k, (d, e) in self.regions.items()}
        return replace(self, dose=number * self.dose, regions=regions, per="total")

    def dose_at(self, position: tuple[float, float, float], radius: float = 0.0) -> tuple[float, float]:
        """Dosis media en una esfera de ``radius`` metros alrededor de ``position`` (m), y su error relativo.

        El error supone que el de cada celda es independiente; el real es algo mayor.
        """
        g = self.phantom.grid
        distance2 = ((g.x - position[0]) ** 2 + (g.y[:, None] - position[1]) ** 2
                     + (g.z[:, None, None] - position[2]) ** 2)
        inside = distance2 <= max(radius, 0.51 * g.dx) ** 2
        reference = float(self.dose[inside].mean()) if inside.any() else 0.0
        if reference <= 0:
            where = ", ".join(f"{1e3 * float(v):.0f}" for v in position)
            raise ValueError(f"el punto ({where}) mm está fuera del cuerpo o no recibe dosis")
        return reference, float(np.linalg.norm(self.error[inside] * self.dose[inside]) / inside.sum() / reference)

    def prescribed(self, gray: float, position: tuple[float, float, float], radius: float = 0.0) -> "DoseResult":
        """Dosis en Gy si en ``position`` (m) se dan ``gray``. La referencia es la de ``dose_at``."""
        return self.scaled(gray / self.dose_at(position, radius)[0])

    def in_tissue(self) -> np.ndarray:
        """Dosis sin las celdas de aire: pesan tan poco que la suya es casi todo ruido."""
        if "air" not in self.phantom.present_tissues():
            return self.dose
        return np.where(self.phantom.mask("air"), 0.0, self.dose)

    def uncertainty(self) -> float:
        """Error relativo medio de las celdas de tejido con más de la mitad de la dosis máxima."""
        dose = self.in_tissue()
        return float(self.error[dose > 0.5 * dose.max()].mean())

    def volume_histogram(self, key: str, bins: int = 200) -> tuple[np.ndarray, np.ndarray]:
        """``(dosis, fracción del volumen que recibe al menos esa dosis)`` del órgano o tejido ``key``."""
        from .sources import region_mask

        values = np.sort(self.dose[region_mask(self.phantom, (key,))])
        dose = np.linspace(0.0, values[-1], bins)
        return dose, 1.0 - np.searchsorted(values, dose) / values.size


def _regions(phantom: Phantom3D) -> tuple[np.ndarray, list[str]]:
    """``(número de región de cada celda, nombres)``."""
    if hasattr(phantom, "organs"):
        from ..phantoms.organs import ORGANS

        return phantom.organs, [o.key for o in ORGANS]
    from ..materials import tissue_keys

    return phantom.labels, list(tissue_keys())


def _cells(phantom: Phantom3D) -> tuple[np.ndarray, list[str]]:
    """``(índice de material de cada celda, materiales)``."""
    present = np.unique(phantom.labels)
    lookup = np.zeros(int(present.max()) + 1, np.uint8)
    lookup[present] = np.arange(present.size)
    return lookup[phantom.labels], phantom.present_tissues()


class Transporter:
    """Un fantoma preparado para seguir partículas en él: materiales, tablas y, si se pide, la tarjeta gráfica.

    Llamado con unas partículas da la energía (MeV) que dejan en cada celda, la suma de todas.
    """

    def __init__(self, phantom: Phantom3D, precision: Precision | None = None, backend: str = "auto"):
        if backend not in ("auto", "gpu"):
            raise ValueError(f"backend desconocido '{backend}' (use 'auto' o 'gpu')")
        if backend != "gpu" and not tr.HAS_NUMBA:
            warnings.warn("sin Numba el transporte de partículas va cientos de veces más despacio: `pip install "
                          "wavesim[fast]`", RuntimeWarning, stacklevel=3)
        grid = phantom.grid
        precision = precision or precision_for(grid.dx)
        self.cells, keys = _cells(phantom)
        self.tables = build_tables(keys, precision=precision)
        self.h = np.full(3, 100.0 * grid.dx)
        self.size = self.h * np.array([grid.nx, grid.ny, grid.nz])
        self.cuts = np.array([precision.photon_cut, precision.electron_cut])
        self.card = None
        if backend == "gpu":
            from ._opencl_transport import Transport

            self.card = Transport(self.tables, self.cells, self.size, self.h, self.cuts)

    def __call__(self, particles: np.ndarray, seed: int, first: int) -> np.ndarray:
        """``first``: número de la primera partícula, del que sale el azar de cada una."""
        particles = np.ascontiguousarray(particles)
        if self.card is not None:
            return self.card.run(particles, seed, first)
        energy = np.zeros(self.cells.shape)
        with np.errstate(over="ignore"):  # sin Numba, el generador de azar desborda a propósito
            tr.run_batch(particles, seed, first, self.tables, self.cells, self.size, self.h, energy, self.cuts)
        return energy

    def mass(self) -> np.ndarray:
        """Masa de cada celda (kg)."""
        return (1e-3 * self.h.prod() * self.tables.density)[self.cells]

    @property
    def at_once(self) -> int:
        """Cuántos lotes conviene seguir a la vez."""
        return 1 if self.card is not None else _threads()


def simulate_dose(phantom: Phantom3D, source: Source, histories: float = 1e6, *, precision: Precision | None = None,
                  seed: int = 0, batches: int = 16, progress: Progress = False, backend: str = "auto") -> DoseResult:
    """Sigue ``histories`` partículas de ``source`` por el fantoma.

    El error sale de comparar ``batches`` lotes independientes y baja con la raíz de ``histories``. ``precision``: los
    cortes y la longitud de los pasos; por defecto, los de ``precision_for``. El resultado es el mismo con cualquier
    número de hilos. Los neutrones no se siguen: importan poco dentro del haz de protones y son casi toda la dosis lejos
    de él.

    ``backend``: "auto" (Numba, o Python si no está) o "gpu", la tarjeta gráfica (pide ``wavesim[gpu]``). La tarjeta
    calcula en float32: las mismas historias, con una diferencia mucho menor que el error estadístico.
    """
    if batches < 2:
        raise ValueError("hacen falta al menos 2 lotes para estimar el error")
    start = time.perf_counter()
    transport = Transporter(phantom, precision, backend)
    cells = transport.cells
    each = max(int(np.ceil(histories / batches)), 1)
    labels, names = _regions(phantom)
    labels = labels.ravel()
    marked = {k: np.flatnonzero(m) for k, m in phantom.masks.items() if m.any()}

    def run(batch: int) -> tuple[np.ndarray, float]:
        particles = source.sample(each, np.random.default_rng([seed, batch]), phantom)
        energy = transport(particles, seed, batch * each)
        given = particles[:, 1] + 2.0 * MEC2 * (particles[:, 0] == tr.POSITRON)  # al pararse, el positrón se aniquila
        return energy / each, float((given * particles[:, 8]).sum()) / each

    first, second = np.zeros(cells.shape), np.zeros(cells.shape)
    by_region, emitted = [], 0.0
    together = transport.at_once
    for begin in range(0, batches, together):
        report(progress, begin, batches)
        items = range(begin, min(begin + together, batches))
        for energy, given in (map_threads(run, items) if together > 1 else map(run, items)):
            first += energy
            second += energy ** 2
            by_region.append(np.concatenate([np.bincount(labels, weights=energy.ravel(), minlength=len(names)),
                                             [energy.ravel()[inside].sum() for inside in marked.values()]]))
            emitted += given / batches
    report(progress, batches, batches)
    mean = first / batches
    variance = np.maximum(second / batches - mean ** 2, 0.0) / (batches - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.where(mean > 0, np.sqrt(variance) / mean, 0.0)
    mass = transport.mass()
    mass_of_region = np.concatenate([np.bincount(labels, weights=mass.ravel(), minlength=len(names)),
                                     [mass.ravel()[inside].sum() for inside in marked.values()]])
    names = [*names, *marked]
    per_region = np.array(by_region)
    regions = {}
    for i in np.flatnonzero(mass_of_region):
        values = per_region[:, i]
        average = values.mean()
        spread = values.std(ddof=1) / np.sqrt(batches) / average if average > 0 else 0.0
        regions[names[i]] = (float(average * MEV_TO_J / mass_of_region[i]), float(spread))
    return DoseResult(phantom, mean * MEV_TO_J / mass, error, regions, source.per, each * batches,
                      float(mean.sum() / emitted), time.perf_counter() - start)


def _threads() -> int:
    if not tr.HAS_NUMBA:
        return 1
    from numba import get_num_threads

    return get_num_threads()


def decays(nuclide: str, activity: float, uptake: float = 1.0, biological_half_life: float | None = None,
           duration: float | None = None) -> float:
    """Desintegraciones en un órgano que capta ``uptake`` de ``activity`` (Bq) y la elimina con ese periodo (s).

    ``duration``: sólo las de ese tiempo (s), como en un implante que se retira; por defecto, todas.
    """
    rate = radionuclide(nuclide).decay_constant
    if biological_half_life is not None:
        rate += np.log(2.0) / biological_half_life
    return activity * uptake / rate * (1.0 if duration is None else -np.expm1(-rate * duration))


