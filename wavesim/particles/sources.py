"""De dónde salen las partículas: haces de radioterapia, fuentes puntuales y radiofármacos en los órganos.

Cada fuente tiene ``sample(n, rng, phantom)``, que devuelve ``n`` partículas listas para el núcleo (tipo, energía en
MeV, posición en cm desde la esquina de la malla, dirección y peso). Las posiciones que da el usuario van en metros, en
las coordenadas del fantoma.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from ..phantoms.limb3d import Phantom3D
from ._transport import ELECTRON, PHOTON, POSITRON, PROTON
from .atoms import ENERGY, MEC2, N_A, atomic_data, compound, photon_cross_sections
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


#: Metales con los que se filtra el haz en el cabezal: los que hay en las tablas de rayos X.
FILTERS = ("copper", "tungsten", "aluminum")


@lru_cache(maxsize=len(FILTERS))
def _attenuation(material: str) -> np.ndarray:
    """Lo que atenúa un metal del cabezal, en 1/m, para cada energía de ``ENERGY``."""
    metal = compound(material)
    section = np.array([sum(photon_cross_sections(int(z)).values()) for z in metal.z])  # cm² por átomo
    return 100.0 * metal.density * (metal.n @ section)  # cm²/g · g/cm³ · 100 cm/m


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
class Segment:
    """Una apertura de las láminas y las unidades de monitor que se dan con ella.

    ``leaves``: como en ``Beam``. ``weight``: respecto al haz sin segmentar; con 1, por la abertura sale la misma
    fluencia que daría ese haz.
    """

    leaves: tuple[tuple[float, float], ...]
    weight: float = 1.0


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
    - ``wedge``: cuña del cabezal, el metal que pone en el borde grueso del campo (m). De ahí baja a nada en el borde
      de enfrente, así que la dosis queda inclinada; como cubre el campo entero, el mismo valor inclina igual sea cual
      sea el campo, como hacen las cuñas motorizadas. ``wedge_axis``: el eje del campo por el que engorda, 0 el primero
      y 1 el segundo. En positivo engorda hacia donde ese eje crece, y la dosis sube hacia el otro lado; en negativo,
      al revés. ``wedge_material``: uno de ``FILTERS``. Cada energía se
      atenúa lo suyo, así que el haz sale endurecido; lo que la cuña dispersa hacia el campo no se cuenta.
    - ``leaves``: apertura ``(de, a)`` de cada lámina del colimador multiláminas, en el segundo eje del campo (m en el
      isocentro). Se apilan por el primero, cada una de ``leaf_width`` de ancho, centradas en el eje, y el campo de las
      mordazas las recorta. ``leaf_transmission``: lo que pasa por donde están cerradas, en parte de lo que pasa por la
      abertura; en un acelerador real, de 0.015 a 0.02.
    - ``segments``: en lugar de ``leaves``, varias aperturas una tras otra (``Segment``), cada una con sus unidades de
      monitor: la fluencia de cada punto es la suma de las de los segmentos que lo ven, que es como se modula la
      intensidad paso a paso. La fuga crece con las unidades de monitor que suman. Lo que emite cada haz lo da
      ``flux``; las partículas de un ``MultiBeam`` se reparten por sus ``weights``, no por él.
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
    wedge: float = 0.0
    wedge_axis: int = 0
    wedge_material: str = "copper"
    leaves: tuple[tuple[float, float], ...] | None = None
    leaf_width: float = 0.01
    leaf_transmission: float = 0.0
    segments: tuple[Segment, ...] | None = None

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
        if self.wedge_axis not in (0, 1):
            raise ValueError("wedge_axis es 0 (el primer eje del campo) o 1 (el segundo)")
        if self.wedge:
            if self.particle != "foton":
                raise ValueError("la cuña filtra fotones; a las demás partículas las pararía")
            if abs(self.wedge) > 0.2:
                raise ValueError("wedge es el metal de la cuña en el borde grueso: hasta 0.2 m")
            if self.wedge_material not in FILTERS:
                raise ValueError(f"no hay cuñas de '{self.wedge_material}' (hay de {', '.join(FILTERS)})")
            if self._width(self.wedge_axis) <= 0:
                raise ValueError("la cuña necesita un campo: sin él no hay a lo ancho de qué engordar")
        if self.leaves is not None and self.segments is not None:
            raise ValueError("o leaves, una apertura, o segments, varias: no las dos cosas")
        if self.segments is not None and not self.segments:
            raise ValueError("segments necesita al menos un segmento")
        if self.leaves is not None or self.segments is not None:
            apertures = self._apertures()
            if any(weight < 0 for _, weight in apertures) or not any(weight for _, weight in apertures):
                raise ValueError("cada segmento lleva unas unidades de monitor no negativas, y alguna mayor que cero")
            if any(not leaves for leaves, _ in apertures):
                raise ValueError("leaves necesita la apertura de al menos una lámina")
            if any(len(pair) != 2 or pair[1] < pair[0] for leaves, _ in apertures for pair in leaves):
                raise ValueError("cada lámina es (de, a), con «a» al menos tan grande como «de»")
            if self.leaf_width <= 0:
                raise ValueError("leaf_width, el ancho de cada lámina, tiene que ser positivo")
            if not 0.0 <= self.leaf_transmission <= 0.1:
                raise ValueError("leaf_transmission es lo que pasa por las láminas cerradas: de 0 a 0.1")
            if not np.ndim(self.field) or min(np.asarray(self.field, float)) <= 0:
                raise ValueError("las láminas van dentro de un campo rectangular: «field» son sus dos lados")
            self._boxes()  # que se vea al montar el haz, no al tirar la primera partícula, si no abren nada

    @staticmethod
    def _area(field) -> float:
        """Superficie del campo en el isocentro (m²), cuadrado o redondo."""
        if np.ndim(field):
            return float(np.prod(np.asarray(field, float)))
        return float(0.25 * np.pi * field ** 2)

    def _width(self, axis: int) -> float:
        """Lo que mide el campo en uno de sus dos ejes (m): el lado, o el diámetro si es redondo."""
        return float(np.asarray(self.field, float)[axis] if np.ndim(self.field) else self.field)

    def _apertures(self) -> list[tuple[tuple[tuple[float, float], ...], float]]:
        """``(láminas, unidades de monitor)`` de cada segmento; sin láminas, ninguno."""
        if self.segments is not None:
            return [(segment.leaves, segment.weight) for segment in self.segments]
        return [] if self.leaves is None else [(self.leaves, 1.0)]

    def _bands(self, leaves) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """Por cada lámina que las mordazas dejan ver, lo que ocupa y lo que abre, recortados por ellas (m).

        Una lámina cerrada abre un hueco de anchura cero, donde se tocan las dos mitades.
        """
        half = 0.5 * np.asarray(self.field, float)
        edge = 0.5 * len(leaves) * self.leaf_width
        out = []
        for i, (low, high) in enumerate(leaves):
            band = (max(i * self.leaf_width - edge, -half[0]), min((i + 1) * self.leaf_width - edge, half[0]))
            if band[1] <= band[0]:
                continue  # esta lámina se queda fuera de lo que abren las mordazas
            gap = (max(low, -half[1]), min(high, half[1]))
            if gap[1] <= gap[0]:
                shut = float(np.clip(0.5 * (low + high), -half[1], half[1]))
                gap = (shut, shut)
            out.append((band, gap))
        return out

    def _boxes(self) -> tuple[np.ndarray, np.ndarray]:
        """Rectángulos por los que sale el haz y la fluencia que cruza cada uno, con 1 la del haz abierto.

        De cada segmento, uno por lámina abierta y los dos trozos cerrados de cada lámina, si dejan pasar algo. Las
        esquinas van en los dos ejes del campo (m): ``[[bajo, bajo], [alto, alto]]``.
        """
        half = 0.5 * np.asarray(self.field, float)
        boxes, share = [], []
        for leaves, weight in self._apertures():
            for band, gap in self._bands(leaves) if weight else ():
                if gap[1] > gap[0]:
                    boxes.append([[band[0], gap[0]], [band[1], gap[1]]])
                    share.append(weight)
                if self.leaf_transmission:
                    for low, high in ((-half[1], gap[0]), (gap[1], half[1])):
                        if high > low:
                            boxes.append([[band[0], low], [band[1], high]])
                            share.append(weight * self.leaf_transmission)
        if not boxes:
            raise ValueError("las láminas y las mordazas no dejan ninguna abertura")
        return np.array(boxes), np.array(share)

    def aperture(self) -> list[np.ndarray]:
        """Contorno escalonado de lo que abren las láminas, a la altura de ``target`` y en coordenadas del cuerpo (m).

        Un contorno por cada grupo de láminas abiertas seguidas de cada segmento; sin láminas, ninguno.
        """
        axes, out = _basis(self.direction), []
        for leaves, _ in self._apertures():
            group = []
            for band, gap in [*self._bands(leaves), ((0.0, 0.0), (0.0, 0.0))]:  # el último cierra el grupo abierto
                if gap[1] > gap[0]:
                    group.append((band, gap))
                    continue
                if group:  # de ida por el lado de abajo, lámina a lámina, y de vuelta por el de arriba
                    side = [point for at, hole in group for point in ([at[0], hole[0]], [at[1], hole[0]])]
                    side += [point for at, hole in reversed(group) for point in ([at[1], hole[1]], [at[0], hole[1]])]
                    out.append(np.array(side) @ axes[:2] + np.asarray(self.target, float))
                group = []
        return out

    def flux(self) -> float:
        """Lo que sale del cabezal, en m² de haz abierto: por el campo o las láminas, y por la fuga.

        Con ello se reparten las partículas entre haces sin que uno segmentado salga más intenso por la abertura.
        """
        if self._apertures():
            boxes, share = self._boxes()
            inside = float((np.prod(boxes[:, 1] - boxes[:, 0], axis=1) * share).sum())
        else:
            inside = self._area(self.field)
        return inside + self._leak()

    def _leak(self) -> float:
        """Fluencia que se escapa del cabezal, en m² de haz abierto: crece con las unidades de monitor."""
        if not self.leakage:
            return 0.0
        monitor = sum(weight for _, weight in self._apertures()) or 1.0
        return self.leakage * monitor * self._area(self.leakage_field)

    def _through_leaves(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        """Puntos repartidos por las aberturas de las láminas, y la fluencia que suman (m²)."""
        boxes, share = self._boxes()
        flux = np.prod(boxes[:, 1] - boxes[:, 0], axis=1) * share
        pick = rng.choice(len(boxes), n, p=flux / flux.sum())
        corner, size = boxes[pick, 0], boxes[pick, 1] - boxes[pick, 0]
        return corner + rng.random((n, 2)) * size, float(flux.sum())

    def _through_wedge(self, across: np.ndarray, energy: np.ndarray) -> np.ndarray:
        """Parte de los fotones que cruza la cuña en cada punto del campo."""
        half = 0.5 * self._width(self.wedge_axis)
        thin = -half if self.wedge > 0 else half  # el borde en el que la cuña no tiene espesor
        thickness = abs(self.wedge) * np.clip(np.abs(thin - across) / (2.0 * half), 0.0, 1.0)
        mu = np.interp(np.log(energy), np.log(ENERGY), _attenuation(self.wedge_material))
        return np.exp(-mu * thickness)

    def _spread_over(self, n: int, rng: np.random.Generator, field) -> np.ndarray:
        """Puntos repartidos por el campo, en los dos ejes de través (m)."""
        if np.ndim(field):
            return rng.uniform(-0.5, 0.5, (n, 2)) * np.asarray(field, float)
        r, phi = 0.5 * field * np.sqrt(rng.random(n)), 2.0 * np.pi * rng.random(n)
        return np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)

    def sample(self, n: int, rng: np.random.Generator, phantom: Phantom3D) -> np.ndarray:
        axes = _basis(self.direction)
        if self._apertures():
            across, inside = self._through_leaves(n, rng)
        else:
            across, inside = self._spread_over(n, rng, self.field), self._area(self.field)
        if self.leakage:
            # Cada partícula sale por el campo o por la fuga, con el mismo peso: así la fluencia de fuera del
            # campo queda en la parte pedida de la de dentro, sin que unas partículas pesen más que otras.
            ratio = self._leak() / max(inside, 1e-12)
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
        # La cuña no para fotones: les baja el peso, y como cada energía se atenúa lo suyo, el haz sale endurecido
        weight = self._through_wedge(across[:, self.wedge_axis], energy) if self.wedge else 1.0
        return _rows(PARTICLES[self.particle], energy, origin, going, weight, phantom)

    def project(self, points) -> np.ndarray:
        """Dónde se ve cada punto del cuerpo (m) en el plano del campo, en sus dos ejes (m)."""
        axes = _basis(self.direction)
        at = np.asarray(points, float).reshape(-1, 3) - np.asarray(self.target, float)
        across = at @ axes[:2].T
        if self.distance is None:
            return across
        depth = at @ axes[2]
        if np.any(depth <= -self.distance):
            raise ValueError("hay blanco por detrás de la fuente del haz")
        return across * (self.distance / (self.distance + depth))[:, None]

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


def conform(beam: Beam, target, width: float, margin: float = 0.005, transmission: float = 0.02) -> Beam:
    """El mismo haz con las láminas puestas sobre lo que se ve del blanco desde la fuente.

    ``target``: los puntos del blanco (m, uno por fila), como los centros de las celdas de una lesión. ``width`` es el
    ancho de cada lámina y ``margin``, lo que se abre de más alrededor del blanco, los dos medidos en el isocentro.
    Cada lámina se abre de lado a lado de lo que ve de él, así que un blanco cóncavo visto de canto sale cubierto.
    """
    seen = beam.project(target)
    if not len(seen):
        raise ValueError("el blanco no tiene ninguna celda que conformar")
    if width <= 0:
        raise ValueError("el ancho de las láminas tiene que ser positivo")
    reach = float(np.abs(seen[:, 0]).max()) + margin
    count = max(int(np.ceil(2.0 * reach / width)), 1)
    edge = 0.5 * count * width
    leaves = []
    for i in range(count):
        low, high = i * width - edge, (i + 1) * width - edge
        here = seen[(seen[:, 0] >= low - margin) & (seen[:, 0] <= high + margin), 1]
        leaves.append((float(here.min()) - margin, float(here.max()) + margin) if len(here) else (0.0, 0.0))
    return replace(beam, leaves=tuple(leaves), leaf_width=width, leaf_transmission=transmission)


def _clear(opening: tuple[float, float], shadow: np.ndarray, margin: float, gap: float) -> list[tuple[float, float]]:
    """Trozos de ``opening`` que quedan fuera de los puntos de ``shadow``, cada uno ensanchado ``margin``.

    Dos manchas entre las que, ya ensanchadas, no queda un hueco de ``gap`` cuentan como una: uno más estrecho no
    sirve, y las celdas proyectadas, que se separan algo más que su tamaño, dejarían la sombra a rayas.
    """
    low, high = opening
    if high <= low:
        return []
    if not len(shadow):
        return [opening]
    values = np.sort(shadow)
    pieces = []
    for spot in np.split(values, np.flatnonzero(np.diff(values) > gap + 2.0 * margin) + 1):
        if spot[0] - margin > low:
            pieces.append((low, float(min(spot[0] - margin, high))))
        low = max(low, float(spot[-1] + margin))
    if high > low:
        pieces.append((low, high))
    return [(a, b) for a, b in pieces if b > a]


def shield(beam: Beam, organ, keep: float, margin: float = 0.0) -> Beam:
    """El haz conformado, repartido en segmentos para que a la sombra de ``organ`` llegue ``keep`` de la fluencia.

    Es la planificación directa «campo dentro de campo»: un segmento abre todo lo conformado con ``keep`` unidades de
    monitor y los demás abren lo que queda a los lados de la sombra con el resto. Fuera de la sombra la fluencia es la
    del haz sin segmentar. Como una lámina sólo abre un hueco, hacen falta tantos segmentos como trozos libres tenga la
    lámina que más: dos con un órgano en medio y tres con dos. ``organ``: sus puntos (m), como en ``conform``;
    ``margin``, lo que se ensancha la sombra, medido en el isocentro. Si no pisa la abertura, devuelve el haz tal cual.
    """
    if beam.leaves is None:
        raise ValueError("primero hay que conformar el haz: shield reparte la abertura de sus láminas")
    if not 0.0 <= keep <= 1.0:
        raise ValueError("keep es la parte de la fluencia que llega a la sombra: de 0 a 1")
    seen = beam.project(organ)
    edge = 0.5 * len(beam.leaves) * beam.leaf_width
    pieces = []
    for i, opening in enumerate(beam.leaves):
        start = i * beam.leaf_width - edge
        near = (seen[:, 0] >= start - margin) & (seen[:, 0] <= start + beam.leaf_width + margin)
        pieces.append(_clear(opening, seen[near, 1], margin, beam.leaf_width))
    touched = any(free != [opening] for free, opening in zip(pieces, beam.leaves) if opening[1] > opening[0])
    if not touched or keep == 1.0:
        return beam
    parts = [(beam.leaves, keep)]
    for k in range(max(len(free) for free in pieces)):  # la lámina que ya no tiene más trozos se cierra
        leaves = tuple(free[k] if k < len(free) else (opening[0], opening[0])
                       for free, opening in zip(pieces, beam.leaves))
        parts.append((leaves, 1.0 - keep))
    segments = tuple(Segment(leaves, weight) for leaves, weight in parts if weight > 0)
    if not segments:
        raise ValueError("la sombra del órgano tapa toda la abertura y no se deja pasar nada")
    return replace(beam, leaves=None, segments=segments)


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
