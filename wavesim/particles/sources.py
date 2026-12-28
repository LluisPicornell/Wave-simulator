"""De dónde salen las partículas: haces de radioterapia, fuentes puntuales y radiofármacos en los órganos.

Cada fuente tiene ``sample(n, rng, phantom)``, que devuelve ``n`` partículas listas para el núcleo (tipo, energía en
MeV, posición en cm desde la esquina de la malla, dirección y peso). Las posiciones que da el usuario van en metros, en
las coordenadas del fantoma.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..phantoms.limb3d import Phantom3D
from ._transport import ELECTRON, PHOTON, POSITRON, PROTON
from .atoms import ENERGY, MEC2, N_A, atomic_data, photon_cross_sections
from .nuclides import Radionuclide, beta_spectrum, radionuclide

PARTICLES = {"foton": PHOTON, "electron": ELECTRON, "positron": POSITRON, "proton": PROTON}


@dataclass(frozen=True)
class EnergySpectrum:
    """Espectro discreto: ``energy`` en MeV y ``weight``, número relativo de partículas."""

    energy: np.ndarray
    weight: np.ndarray

    @property
    def mean_energy(self) -> float:
        return float(np.average(self.energy, weights=self.weight))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Energías al azar, repartidas dentro de cada intervalo."""
        i = rng.choice(self.energy.size, n, p=self.weight / self.weight.sum())
        if self.energy.size < 2:
            return self.energy[i]
        half = 0.5 * np.gradient(self.energy)
        return self.energy[i] + half[i] * rng.uniform(-1.0, 1.0, n)


def from_tube(spectrum) -> EnergySpectrum:
    """Convierte un ``em.xray.XraySpectrum`` (keV)."""
    return EnergySpectrum(1e-3 * np.asarray(spectrum.energies_kev, float), np.asarray(spectrum.weights, float))


#: Tungsteno (g/cm²) que cruza el haz de cada acelerador, blanco y filtro aplanador juntos. Es el único número ajustado:
#: el que da los rendimientos en profundidad habituales de un campo de 10 cm × 10 cm (docs/validacion/particulas.md).
LINAC_FILTRATION = {4: 12.0, 6: 10.0, 10: 17.0, 15: 20.0, 18: 25.0}


def linac_spectrum(megavolts: int, filtration: float | None = None, n: int = 80) -> EnergySpectrum:
    """Fotones de un acelerador lineal: frenado de Schiff hacia delante, filtrado por tungsteno."""
    if filtration is None:
        if megavolts not in LINAC_FILTRATION:
            raise ValueError(f"no hay acelerador de {megavolts} MV (hay de {', '.join(map(str, LINAC_FILTRATION))})")
        filtration = LINAC_FILTRATION[megavolts]
    top = float(megavolts)
    k = (np.arange(n) + 0.5) * top / n
    start, end = top + MEC2, top - k + MEC2
    m = 1.0 / np.sqrt((MEC2 * k / (2.0 * start * end)) ** 2 + (74 ** (1.0 / 3.0) / 111.0) ** 2)
    forward = 2.0 * (1.0 + (end / start) ** 2) * np.log(m) - (1.0 + end / start) ** 2  # Schiff (1951) a 0 grados
    tungsten = photon_cross_sections(74)
    mu = sum(tungsten.values()) * N_A / atomic_data()["weight"][73]
    weight = np.maximum(forward, 0.0) / k * np.exp(-np.interp(np.log(k), np.log(ENERGY), mu) * filtration)
    return EnergySpectrum(k, weight / weight.sum())


#: Regla de Bragg y Kleeman en agua: alcance = 0.0022 cm · E^1.77 (Bortfeld, 1997).
BRAGG_KLEEMAN = (0.0022, 1.77)


def _bragg_curve(reach: float, edges: np.ndarray) -> np.ndarray:
    """Dosis relativa en agua de protones de alcance ``reach`` entre cada dos ``edges`` (cm), según Bortfeld (1997)."""
    _, p = BRAGG_KLEEMAN
    lost, local = 0.012, 0.6  # protones perdidos por cm en reacciones, y la parte de su energía que se queda allí
    left = np.clip(reach - edges, 0.0, None)
    total = p * left ** (1.0 / p) + lost * (1.0 + local * p) * p / (1.0 + p) * left ** (1.0 / p + 1.0)
    dose = (total[:-1] - total[1:]) / np.diff(edges) / (1.0 + lost * reach)
    z, sigma = 0.5 * (edges[1:] + edges[:-1]), 0.012 * reach ** 0.935  # dispersión del alcance
    blur = np.exp(-0.5 * ((z[:, None] - z) / sigma) ** 2)
    return blur @ dose / blur.sum(axis=1).max()


def spread_out_peak(energy: float, width: float, layers: int | None = None) -> EnergySpectrum:
    """Protones de varias energías que dejan una dosis casi constante en los últimos ``width`` metros de agua.

    ``energy`` (MeV) es la del más penetrante. Por defecto hay una capa cada 4 mm.
    """
    a, p = BRAGG_KLEEMAN
    reach, width = a * energy ** p, 100.0 * width  # cm
    if not 0 < width < reach:
        raise ValueError(f"la meseta tiene que ser más corta que el alcance de {energy:g} MeV ({10 * reach:.0f} mm)")
    n = layers or max(int(np.ceil(width / 0.4)), 3)
    ranges = np.linspace(reach - width, reach, n + 1)
    edges = np.arange(0.0, 1.2 * reach + 0.05, 0.05)
    curves = np.array([_bragg_curve(r, edges) for r in ranges]).T
    z = 0.5 * (edges[1:] + edges[:-1])
    curves = curves[(z > reach - width) & (z < reach)]
    weight = np.ones(n + 1)
    for _ in range(500):  # ajuste multiplicativo a una dosis de 1: los pesos nunca se hacen negativos
        weight *= (curves / (curves @ weight)[:, None]).sum(axis=0) / curves.sum(axis=0)
    return EnergySpectrum((ranges / a) ** (1.0 / p), weight / weight.sum())


def _basis(direction) -> np.ndarray:
    """Matriz de filas ``(a, b, w)``: ``w`` es la dirección y ``a`` y ``b``, los ejes del campo."""
    w = np.asarray(direction, float)
    if not np.any(w):
        raise ValueError("la dirección del haz no puede ser nula")
    w = w / np.linalg.norm(w)
    # el primer eje del campo sigue la longitud del cuerpo (x) salvo que el haz vaya justo por ella
    along = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.99 else np.array([0.0, 1.0, 0.0])
    a = along - (along @ w) * w
    a /= np.linalg.norm(a)
    return np.array([a, np.cross(w, a), w])


def _corner(phantom: Phantom3D) -> np.ndarray:
    g = phantom.grid
    return np.array([g.x0, g.y0, g.z0]) - 0.5 * g.dx


def _rows(kind, energy, position, direction, weight, phantom: Phantom3D) -> np.ndarray:
    out = np.empty((len(position), 9))
    out[:, 0], out[:, 1], out[:, 8] = kind, energy, weight
    out[:, 2:5] = 100.0 * (position - _corner(phantom))
    out[:, 5:8] = direction
    return out


@dataclass(frozen=True)
class Beam:
    """Haz que sale de un punto y cubre un campo.

    - ``particle``: ``"foton"``, ``"electron"``, ``"positron"`` o ``"proton"``.
    - ``energy``: en MeV, o un ``EnergySpectrum`` (``linac_spectrum(6)``, ``from_tube(tube_spectrum(120))``).
    - ``target``: punto del cuerpo (m) por el que pasa el eje; ``direction``, hacia dónde va.
    - ``field``: lados del campo en ese punto (m), el primero a lo largo del cuerpo; con un solo número, diámetro.
    - ``distance``: de la fuente a ``target`` (m); ``None`` es un haz paralelo.
    - ``spread``: desviación típica de la energía, relativa. ``spot``: la del punto de partida de cada partícula (m).
    - ``leakage``: fuga del colimador, la fluencia que llega fuera del campo dividida por la de dentro; sale repartida
      por ``leakage_field``, el campo mayor que abre el cabezal (m en el isocentro). La norma IEC 60601-2-1 deja
      hasta 0.002 en los aceleradores de uso clínico. No se endurece el espectro al atravesar el blindaje.
    """

    energy: float | EnergySpectrum
    target: tuple[float, float, float]
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    particle: str = "foton"
    field: tuple[float, float] | float = 0.0
    distance: float | None = 1.0
    spread: float = 0.0
    spot: float = 0.0
    leakage: float = 0.0
    leakage_field: tuple[float, float] | float = 0.4

    per = "partícula"

    def __post_init__(self):
        if self.particle not in PARTICLES:
            raise ValueError(f"partícula desconocida '{self.particle}' (hay: {', '.join(PARTICLES)})")
        if self.distance is not None and self.distance <= 0:
            raise ValueError("distance tiene que ser positiva, o None para un haz paralelo")
        top = self.energy.energy.max() if isinstance(self.energy, EnergySpectrum) else self.energy
        if not ENERGY[0] < top * (1.0 + 4.0 * self.spread) <= ENERGY[-1]:
            raise ValueError(f"energía fuera de rango: {top} MeV (de 0.001 a {ENERGY[-1]:.0f} MeV)")
        if not 0.0 <= self.leakage <= 0.1:
            raise ValueError("leakage es la parte de la fluencia que se escapa fuera del campo: de 0 a 0.1")
        if self.leakage and np.min(np.asarray(self.leakage_field, float)) <= 0:
            raise ValueError("leakage_field, el campo mayor del cabezal, tiene que ser positivo")
        if self.leakage and self._area(self.leakage_field) < self._area(self.field):
            raise ValueError("el campo mayor del cabezal no puede ser menor que el del haz")

    @staticmethod
    def _area(field) -> float:
        """Superficie del campo en el isocentro (m²), cuadrado o redondo."""
        if np.ndim(field):
            return float(np.prod(np.asarray(field, float)))
        return float(0.25 * np.pi * field ** 2)

    def _spread_over(self, n: int, rng: np.random.Generator, field) -> np.ndarray:
        """Puntos repartidos por el campo, en los dos ejes de través (m)."""
        if np.ndim(field):
            return rng.uniform(-0.5, 0.5, (n, 2)) * np.asarray(field, float)
        r, phi = 0.5 * field * np.sqrt(rng.random(n)), 2.0 * np.pi * rng.random(n)
        return np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)

    def sample(self, n: int, rng: np.random.Generator, phantom: Phantom3D) -> np.ndarray:
        axes = _basis(self.direction)
        across = self._spread_over(n, rng, self.field)
        if self.leakage:
            # Cada partícula sale por el campo o por la fuga, con el mismo peso: así la fluencia de fuera del
            # campo queda en la parte pedida de la de dentro, sin que unas partículas pesen más que otras.
            ratio = self.leakage * self._area(self.leakage_field) / max(self._area(self.field), 1e-12)
            leaked = rng.random(n) < ratio / (1.0 + ratio)
            across[leaked] = self._spread_over(int(leaked.sum()), rng, self.leakage_field)
        aim = across @ axes[:2]
        start = rng.normal(0.0, self.spot, (n, 2)) @ axes[:2] if self.spot else 0.0
        if self.distance is None:
            size = max(phantom.grid.nx, phantom.grid.ny, phantom.grid.nz) * phantom.grid.dx
            origin = aim + start - 2.0 * size * axes[2]
            going = np.broadcast_to(axes[2], (n, 3))
        else:
            origin = start - self.distance * axes[2]
            going = aim - origin
            going = going / np.linalg.norm(going, axis=1, keepdims=True)
        origin = np.broadcast_to(origin, (n, 3)) + np.asarray(self.target, float)
        if isinstance(self.energy, EnergySpectrum):
            energy = self.energy.sample(n, rng)
        else:
            energy = np.full(n, float(self.energy))
        if self.spread:
            energy = np.maximum(energy * (1.0 + self.spread * rng.normal(size=n)), ENERGY[0])
        return _rows(PARTICLES[self.particle], energy, origin, going, 1.0, phantom)

    def border(self, points: int = 24) -> tuple[np.ndarray, np.ndarray]:
        """Puntos del borde del campo a la altura de ``target`` (m) y la dirección con la que los cruza el haz.

        De un campo rectangular da las cuatro esquinas; de uno redondo, ``points`` puntos.
        """
        axes = _basis(self.direction)
        if np.ndim(self.field):
            across = 0.5 * np.asarray(self.field, float) * [[1, 1], [1, -1], [-1, -1], [-1, 1]]
        else:
            phi = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
            across = 0.5 * self.field * np.stack([np.cos(phi), np.sin(phi)], axis=1)
        aim = across @ axes[:2]
        going = np.broadcast_to(axes[2], aim.shape) if self.distance is None else aim + self.distance * axes[2]
        return aim + np.asarray(self.target, float), going / np.linalg.norm(going, axis=1, keepdims=True)


def gantry(angle: float) -> tuple[float, float, float]:
    """Dirección del haz con el brazo a ``angle`` grados: 0 entra por delante, 90 por la izquierda del paciente."""
    a = np.deg2rad(angle)
    return 0.0, float(-np.sin(a)), float(np.cos(a))


@dataclass(frozen=True)
class MultiBeam:
    """Varios haces a la vez. ``weights``: qué parte de las partículas sale de cada uno; por defecto, la misma."""

    beams: tuple[Beam, ...]
    weights: tuple[float, ...] | None = None

    per = "partícula"

    def __post_init__(self):
        if not self.beams:
            raise ValueError("hace falta al menos un haz")
        w = self.weights
        if w is not None and (len(w) != len(self.beams) or min(w) < 0 or not any(w)):
            raise ValueError("weights necesita un número no negativo por haz, y alguno mayor que cero")

    def sample(self, n: int, rng: np.random.Generator, phantom: Phantom3D) -> np.ndarray:
        weights = np.ones(len(self.beams)) if self.weights is None else np.asarray(self.weights, float)
        counts = rng.multinomial(n, weights / weights.sum())
        return np.concatenate([beam.sample(k, rng, phantom) for beam, k in zip(self.beams, counts)])


def _emissions(nuclide: Radionuclide, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
    """``(tipo, energía, peso)`` de ``n`` partículas al azar. El peso es cuántas salen por desintegración."""
    lines = [(PHOTON, e, i) for e, i in nuclide.photons]
    betas = []
    if not nuclide.sealed:
        lines += [(ELECTRON, e, i) for e, i in nuclide.electrons]
        betas = list(nuclide.betas)
    chance = np.array([i for *_, i in lines] + [b.intensity for b in betas])
    which = rng.choice(chance.size, n, p=chance / chance.sum())
    kind, energy = np.empty(n), np.empty(n)
    for j, (k, e, _) in enumerate(lines):
        kind[which == j], energy[which == j] = k, e
    for j, beta in enumerate(betas, len(lines)):
        here = which == j
        e, p = beta_spectrum(beta, nuclide.z)
        inside = rng.uniform(-0.5, 0.5, here.sum()) * (e[1] - e[0])
        kind[here] = POSITRON if beta.positron else ELECTRON
        energy[here] = rng.choice(e, here.sum(), p=p) + inside
    return kind, energy, float(chance.sum())


def _isotropic(n: int, rng: np.random.Generator) -> np.ndarray:
    w, phi = rng.uniform(-1.0, 1.0, n), 2.0 * np.pi * rng.random(n)
    r = np.sqrt(1.0 - w ** 2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), w], axis=1)


@dataclass(frozen=True)
class PointSource:
    """Fuente puntual (o varias iguales) en ``positions`` (m): braquiterapia. La dosis sale por desintegración."""

    nuclide: str
    positions: tuple[tuple[float, float, float], ...]

    per = "desintegración"

    def __post_init__(self):
        radionuclide(self.nuclide)
        if np.asarray(self.positions, float).ndim != 2 or np.shape(self.positions)[1] != 3:
            raise ValueError("positions es una lista de puntos (x, y, z)")

    def sample(self, n: int, rng: np.random.Generator, phantom: Phantom3D) -> np.ndarray:
        kind, energy, weight = _emissions(radionuclide(self.nuclide), n, rng)
        where = np.asarray(self.positions, float)[rng.integers(len(self.positions), size=n)]
        return _rows(kind, energy, where, _isotropic(n, rng), weight, phantom)


@dataclass(frozen=True)
class OrganSource:
    """Radiofármaco repartido por igual en unos órganos o tejidos, o según ``activity``. Dosis por desintegración.

    ``organs``: claves de ``phantoms.organs`` en un ``BodyPhantom``, o de tejidos en cualquier otro fantoma.
    ``activity``: en su lugar, un array con la concentración relativa de cada celda (por ejemplo, un PET).
    """

    nuclide: str
    organs: tuple[str, ...] = ()
    activity: np.ndarray | None = field(default=None, repr=False)

    per = "desintegración"

    def __post_init__(self):
        radionuclide(self.nuclide)
        if bool(self.organs) == (self.activity is not None):
            raise ValueError("indica organs o activity, y sólo uno de los dos")

    def _cells(self, phantom: Phantom3D) -> tuple[np.ndarray, np.ndarray | None]:
        """``(celdas con actividad, probabilidad acumulada)``; sin la segunda, todas valen lo mismo."""
        if self.activity is not None:
            if self.activity.shape != phantom.grid.shape or self.activity.min() < 0 or not self.activity.any():
                raise ValueError("activity tiene que tener la forma del fantoma y valores positivos")
            cells = np.flatnonzero(self.activity)
            total = np.cumsum(self.activity.ravel()[cells], dtype=float)
            return cells, total / total[-1]
        cells = np.flatnonzero(region_mask(phantom, self.organs))
        if not cells.size:
            raise ValueError(f"en este fantoma no hay {', '.join(self.organs)}")
        return cells, None

    def sample(self, n: int, rng: np.random.Generator, phantom: Phantom3D) -> np.ndarray:
        kind, energy, weight = _emissions(radionuclide(self.nuclide), n, rng)
        cells, chance = self._cells(phantom)
        pick = rng.integers(cells.size, size=n) if chance is None else np.searchsorted(chance, rng.random(n))
        k, j, i = np.unravel_index(cells[pick], phantom.grid.shape)
        g = phantom.grid
        where = np.stack([g.x[i], g.y[j], g.z[k]], axis=1) + rng.uniform(-0.5, 0.5, (n, 3)) * g.dx
        return _rows(kind, energy, where, _isotropic(n, rng), weight, phantom)


Source = Beam | MultiBeam | PointSource | OrganSource


def region_mask(phantom: Phantom3D, keys: tuple[str, ...]) -> np.ndarray:
    """Celdas de esos órganos, o de esos tejidos si el fantoma no distingue órganos. También vale una máscara suya."""
    out = np.zeros(phantom.grid.shape, dtype=bool)
    for k in keys:
        if k in phantom.masks:
            out |= phantom.masks[k]
    keys = tuple(k for k in keys if k not in phantom.masks)
    if hasattr(phantom, "organ_mask"):
        return out | phantom.organ_mask(*keys)
    present = phantom.present_tissues()
    unknown = [k for k in keys if k not in present]
    if unknown:
        raise ValueError(f"en este fantoma no hay {', '.join(unknown)} (hay: {', '.join(present)})")
    for k in keys:
        out |= phantom.mask(k)
    return out
