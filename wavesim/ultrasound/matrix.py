"""Ecografía en volumen: sonda matricial, propagación elástica 3D y formación de imagen en tres dimensiones.

Es el camino de ``scan.py`` llevado a 3D. Una sonda de elementos en cuadrícula emite una onda plana o divergente que
ilumina todo el volumen de una vez, todos los elementos escuchan y cada vóxel se reconstruye retardando y sumando los
canales (Provost et al., Phys Med Biol 59:L1, 2014). Cada emisión es una simulación con ``ElasticSolver3D``.

Los ejes son los de la sonda: x e y a lo largo de sus dos lados y z en profundidad, con el cero en el centro de su
superficie. El fantoma tiene que venir en esos ejes, con algo de gel por encima (z < 0) para la capa absorbente.

Los elementos empujan (fuerza en z) en vez de crear presión. Así radian como un pistón de verdad, con el coseno del
ángulo, y nada a lo largo de la sonda: con fuentes de presión, la onda que va de un lado a otro de la superficie tapa
los ecos de los primeros milímetros, que son unas diez mil veces más débiles.

El moteado sale de una fluctuación de la densidad celda a celda (``speckle_density``), como en 2D, pero aquí su nivel se
puede contrastar: es el coeficiente de retrodispersión del tejido, en m⁻¹ sr⁻¹ (``backscatter_coefficient``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from ..core.grid3d import Grid3D
from ..core.progress import Progress
from ..core.signals import analytic_signal, gaussian_pulse, pulse_duration, pulse_peak_time
from ..materials.acoustic import ACOUSTIC
from ..phantoms.limb3d import Phantom3D
from .elastic3d import ElasticMedium3D, ElasticSolver3D, Receiver3D, Source3D, elastic_medium_3d
from .fmc import band_noise
from .medium import (DEFAULT_EXPONENT, DX_REF, F_REF, SCATTER_EXPONENT, SCATTER_STRENGTH, default_mechanisms,
                     scatter_level, scatter_texture)
from .scan import receive_band
from .transducer import window_function

#: Formadores de haz que se pueden calcular vóxel a vóxel sin guardar todos los canales.
METHODS = ("das", "cf", "dmas")
_SLOWEST = 1400.0  # m/s: con ella se calcula cuánto hay que esperar al último eco


@dataclass(frozen=True)
class MatrixArray:
    """Sonda de ``elements`` = (en x, en y) elementos cuadrados separados ``pitch`` metros, centrada en el origen."""

    elements: tuple[int, int] = (32, 32)
    pitch: float = 0.5e-3
    width: float | None = None  # lado de cada elemento; por defecto, el 85 % del paso
    f0: float = 1.5e6
    bandwidth: float = 0.6
    pressure: float = 1e5  # Pa en su superficie; si la propagación es lineal, sólo es una escala

    @property
    def x(self) -> np.ndarray:
        return (np.arange(self.elements[0]) - (self.elements[0] - 1) / 2) * self.pitch

    @property
    def y(self) -> np.ndarray:
        return (np.arange(self.elements[1]) - (self.elements[1] - 1) / 2) * self.pitch

    @property
    def size(self) -> tuple[float, float]:
        return self.elements[0] * self.pitch, self.elements[1] * self.pitch

    def cells(self, grid: Grid3D) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Celdas ``(k, j, i)`` de la superficie de la sonda y el elemento de cada una, ``[y, x]`` por filas."""
        half = 0.5 * (self.width or 0.85 * self.pitch) + 1e-9
        k = grid.index_of(0.0, 0.0, 0.0)[0]
        owner = []
        for centers, axis in ((self.y, grid.y), (self.x, grid.x)):
            nearest = np.abs(axis[:, None] - centers).argmin(axis=1)
            inside = np.abs(axis - centers[nearest]) <= half
            owner.append((np.nonzero(inside)[0], nearest[inside]))
            if np.unique(nearest[inside]).size < centers.size:
                raise ValueError(f"los elementos ({2e3 * half:.2g} mm) son más estrechos que una celda "
                                 f"({1e3 * grid.dx:.2g} mm)")
        (j, row), (i, column) = owner
        j, i = np.meshgrid(j, i, indexing="ij")
        element = (row[:, None] * self.elements[0] + column).ravel()
        return np.full(j.size, k), j.ravel(), i.ravel(), element


@dataclass(frozen=True)
class Emission:
    """Una onda plana, una divergente o un haz con foco.

    ``tilt``: inclinación, en grados, hacia x y hacia y. ``source``: distancia (m) por detrás de la sonda del punto del
    que saldría la onda divergente. ``focus``: punto (x, y, z) en el que se juntan los pulsos de todos los elementos;
    después el frente se vuelve a abrir desde él. ``center`` y ``aperture``: sólo emiten los elementos que caen en el
    cuadrado de ese lado (m) alrededor de ese punto de la cara de la sonda, que es de donde parte la onda; es lo que
    hace falta para la apertura sintética. Con foco emite la sonda entera.
    """

    tilt: tuple[float, float] = (0.0, 0.0)
    source: float | None = None
    focus: tuple[float, float, float] | None = None
    center: tuple[float, float] = (0.0, 0.0)
    aperture: float | None = None

    def __post_init__(self):
        if self.source is not None and self.source <= 0:
            raise ValueError("el origen de una onda divergente está detrás de la sonda: source > 0")
        if self.focus is not None and (self.source is not None or self.focus[2] <= 0):
            raise ValueError("el foco está delante de la sonda, y la onda no puede ser a la vez divergente")
        if self.focus is not None and (self.aperture is not None or any(self.center)):
            raise ValueError("con foco emite la sonda entera: sobran center y aperture")

    @property
    def way(self) -> np.ndarray:
        v = np.array(self.focus if self.focus is not None else [*np.tan(np.radians(self.tilt)), 1.0], float)
        return v / np.linalg.norm(v)

    def active(self, x, y) -> np.ndarray:
        """¿Emite un elemento que está en ese punto de la cara de la sonda?"""
        off = np.maximum(np.abs(x - self.center[0]), np.abs(y - self.center[1]))
        return off <= (np.inf if self.aperture is None else 0.5 * self.aperture + 1e-9)

    def path(self, x, y, z, array: MatrixArray | None = None) -> np.ndarray:
        """Camino (m) que ha hecho el frente al llegar a un punto, salvo una constante.

        Con foco, el frente es una esfera que se cierra hasta él y después se abre. Junto al foco no llega a cerrarse
        en un punto, sino que pasa plano: con ``array`` se tiene en cuenta como en un haz gaussiano, cuyo radio de
        curvatura a una distancia ``s`` es ``s + r² / s`` (``r``, la distancia de Rayleigh).
        """
        if self.focus is not None:
            f = np.array(self.focus)
            u, v, w = x - f[0], y - f[1], z - f[2]
            s = u * self.way[0] + v * self.way[1] + w * self.way[2]
            aside = np.maximum(u**2 + v**2 + w**2 - s**2, 0.0)
            flat = 0.0 if array is None else 4 * 1540.0 / array.f0 * (f @ f) / (np.pi * np.prod(array.size))
            return s * np.sqrt(1.0 + aside / np.maximum(s**2 + flat**2, 1e-18))
        a, b, c = self.way
        x, y = x - self.center[0], y - self.center[1]
        if self.source is None:
            return a * x + b * y + c * z
        r = self.source
        return np.sqrt((x + r * a) ** 2 + (y + r * b) ** 2 + (z + r * c) ** 2)

    def start(self, array: MatrixArray, depth: float = 0.0) -> np.ndarray:
        """Camino que lleva de adelanto cada elemento ``[y, x]`` respecto al primero que emite; infinito si no emite."""
        x, y = np.meshgrid(array.x, array.y)
        way = np.where(self.active(x, y), self.path(x, y, depth), np.inf)
        if not np.isfinite(way).any():
            raise ValueError("ningún elemento de la sonda cae en la apertura que emite")
        return way - way.min()

    def reaches(self, x, y, z, array: MatrixArray) -> np.ndarray:
        """¿Ilumina el haz un punto? Una onda plana o divergente lo ilumina todo; con foco, un doble cono."""
        if self.focus is None:
            return np.ones(np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z)), bool)
        inside = True
        for at, to, side in ((x, self.focus[0], array.size[0]), (y, self.focus[1], array.size[1])):
            half = 0.5 * np.maximum(side * np.abs(z / self.focus[2] - 1.0), self.spot(array, side))
            inside = inside & (np.abs(at - to * z / self.focus[2]) <= half)
        return inside

    def spot(self, array: MatrixArray, side: float) -> float:
        """Anchura (m) del haz en el foco, en el lado de la sonda que mide ``side``: longitud de onda por número f."""
        return 1540.0 / array.f0 * self.focus[2] / side


@dataclass
class VolumeScan:
    """Imagen compleja ``iq[z, y, x]`` (sin compensar la atenuación), su envolvente compensada y lo registrado."""

    envelope: np.ndarray
    iq: np.ndarray
    grid: Grid3D
    t: np.ndarray
    rf: list[np.ndarray]  # una por emisión, (elementos en y, elementos en x, nt)
    array: MatrixArray
    emissions: tuple[Emission, ...]
    snapshots: list[np.ndarray] = field(default_factory=list)  # presión en el plano y = 0, primera emisión
    snapshot_times: list[float] = field(default_factory=list)
    noise_rms: float = 0.0
    elapsed_s: float = 0.0


# ----------------------------------------------------------------------------
# Moteado
# ----------------------------------------------------------------------------
def speckle_density(phantom: Phantom3D, medium: ElasticMedium3D, scattering: float = 1.0,
                    rng: np.random.Generator | None = None, heard: float | None = None) -> ElasticMedium3D:
    """El medio con la densidad de cada celda movida al azar según lo que dispersa su tejido (``scatter_texture``).

    Una celda dispersa algo menos que un punto, porque la densidad se promedia entre vecinas para mover el tejido: se
    compensa a la frecuencia que se escucha (``heard``; por defecto, la del medio).
    """
    rng = rng or np.random.default_rng(0)
    seen = 0.5 * (1.0 + np.cos(2 * np.pi * (heard or medium.f0) / 1540.0 * phantom.grid.dx))
    strength = phantom.property_map(lambda k: scatter_level(k, 3)) * np.float32(scattering / seen)
    texture = scatter_texture(phantom, rng.standard_normal(phantom.grid.shape, dtype=np.float32))
    return replace(medium, rho=medium.rho * (1.0 + strength * texture))


def backscatter_coefficient(tissue: str, f: float, scattering: float = 1.0) -> float:
    """Potencia que devuelve un tejido por unidad de volumen, ángulo sólido e intensidad incidente (m⁻¹ sr⁻¹).

    Aproximación de Born para celdas mucho menores que la onda en las que cambia la densidad y no la velocidad: la
    impedancia cambia lo mismo que ella, y lo dispersado hacia atrás es ``k⁴ (2s)² V / 16 π²`` a la frecuencia de
    referencia. A las demás crece con el exponente del tejido (``SCATTER_EXPONENT``).
    """
    k = 2 * np.pi * F_REF / ACOUSTIC[tissue].c_p
    s = scattering * SCATTER_STRENGTH.get(tissue, 0.0)
    growth = (f / F_REF) ** SCATTER_EXPONENT.get(tissue, DEFAULT_EXPONENT)
    return float(k**4 * (2 * s) ** 2 * DX_REF**3 / (16 * np.pi**2) * growth)


# ----------------------------------------------------------------------------
# Formación de imagen
# ----------------------------------------------------------------------------
def beamform(rf: Sequence[np.ndarray], t: np.ndarray, array: MatrixArray, emissions: Sequence[Emission],
             grid: Grid3D, c0: float = 1540.0, f_number: float = 1.5, window: str = "hann", method: str = "das",
             lead: float = 0.0, backend: str = "auto") -> np.ndarray:
    """Imagen compleja en los vóxeles de ``grid`` a partir de los canales ``rf`` de cada emisión.

    ``method``: "das" (retardar y sumar), "cf" (lo mismo por el factor de coherencia de los canales) o "dmas"
    (retardar, multiplicar por parejas y sumar), con las definiciones de ``beamforming.combine_channels``. La apertura
    que recibe cada vóxel es un cuadrado de lado ``z / f_number`` con la ventana en cada eje. ``lead``: profundidad (m)
    desde la que emiten los elementos, si no es la misma en la que escuchan.
    """
    if method not in METHODS:
        raise ValueError(f"Formador de haz desconocido: {method!r} (opciones: {', '.join(METHODS)})")
    x, y, z = (a.astype(np.float64) for a in (grid.x, grid.y, grid.z))
    ex, ey = array.x, array.y
    iq = np.stack([analytic_signal(np.asarray(a, float), axis=-1) for a in rf]).astype(np.complex64)
    half = np.maximum(z, 1e-6) / (2.0 * f_number)
    wx, wy = (window_function(np.abs(at[:, None] - e) / half[:, None, None], window).astype(np.float32)
              for at, e in ((x, ex), (y, ey)))
    start = array_peak(array) - t[0]
    out_way = np.empty((len(emissions), *grid.shape), np.float32)
    seen = np.zeros(grid.shape, np.float32)
    voxels = x, y[:, None], z[:, None, None]
    corners = np.meshgrid(ex, ey)
    for n, em in enumerate(emissions):
        first = em.path(*corners, lead)[em.active(*corners)].min()
        inside = em.reaches(*voxels, array)
        # Donde no llega el haz sólo hay ruido: se le da un tiempo que no está en la señal, y no suma
        out_way[n] = np.where(inside, (em.path(*voxels, array) - first) / c0 + start, 10.0 * abs(t[-1]) + 1.0)
        seen += inside
    dt = float(t[1] - t[0])
    if backend != "numpy":
        try:
            from ._numba_matrix import delay_and_sum
        except ImportError:
            if backend == "numba":
                raise
        else:
            image = delay_and_sum(iq, dt, ex, ey, out_way, x, y, z, wx, wy, c0, METHODS.index(method))
            return image * (len(emissions) / np.maximum(seen, 1.0))
    image = _delay_and_sum(iq, dt, ex, ey, out_way, x, y, z, wx, wy, c0, method)
    return image * (len(emissions) / np.maximum(seen, 1.0))


def array_peak(array: MatrixArray) -> float:
    """Instante (s) del centro del pulso que emite un elemento sin retardo."""
    return pulse_peak_time(array.f0, array.bandwidth)


def _delay_and_sum(iq, dt, ex, ey, out_way, x, y, z, wx, wy, c0, method) -> np.ndarray:
    """Lo mismo que ``_numba_matrix.delay_and_sum``, elemento a elemento, para cuando no hay Numba."""
    shape = out_way.shape[1:]
    total, plain, extra = (np.zeros(shape, np.complex128) for _ in range(3))
    weight, squares, energy, count = (np.zeros(shape) for _ in range(4))
    last = iq.shape[-1] - 2
    for row, column in np.ndindex(ey.size, ex.size):
        w = wy[:, :, None, row] * wx[:, None, :, column]
        used = w > 0
        if not used.any():
            continue
        back = np.sqrt((x - ex[column]) ** 2 + (y[:, None] - ey[row]) ** 2 + z[:, None, None] ** 2) / c0
        s = np.zeros(shape, np.complex128)
        for trace, way in zip(iq[:, row, column], out_way):
            at = (way + back) / dt
            n = np.floor(at).astype(int)
            here = np.clip(n, 0, last)
            f = at - n
            s += np.where((n >= 0) & (n <= last), trace[here] * (1 - f) + trace[here + 1] * f, 0.0)
        s = np.where(used, s, 0.0)
        weight += w
        squares += w * w
        count += used
        energy += np.abs(s) ** 2
        plain += s
        if method == "dmas":
            s = s / np.sqrt(np.maximum(np.abs(s), 1e-30))
            extra += (w * s) ** 2
        total += w * s
    if method == "dmas":
        return ((total**2 - extra) / np.maximum(weight**2 - squares, 1e-12)).astype(np.complex64)
    out = total / np.maximum(weight, 1e-12)
    if method == "cf":
        out = out * np.abs(plain) ** 2 / np.maximum(count * energy, 1e-300)
    return out.astype(np.complex64)


# ----------------------------------------------------------------------------
# Exploración completa
# ----------------------------------------------------------------------------
def scan_duration(array: MatrixArray, emissions: Sequence[Emission], depth: float, f_number: float = 1.5) -> float:
    """Tiempo (s) hasta que vuelve el último eco de ``depth``: pulso, retardos y la ida y vuelta más larga."""
    late = max(np.ptp(v[np.isfinite(v)]) for v in (em.start(array) for em in emissions)) / 1540.0
    corners = np.meshgrid(array.x[[0, -1]], array.y[[0, -1]])
    slant = max(1.0 / em.way[2] for em in emissions)
    # Si emite sólo una parte de la sonda, lo que más tarda en iluminar es la esquina opuesta
    slant = max([slant, *(np.hypot(np.hypot(corners[0] - em.center[0], corners[1] - em.center[1]), depth).max() / depth
                          for em in emissions if em.aperture is not None)])
    reach = min(np.hypot(*array.size), np.sqrt(2.0) * depth / f_number)  # del vóxel al elemento más lejano que lo oye
    return pulse_duration(array.f0, array.bandwidth) + late + (slant * depth + np.hypot(depth, reach)) / _SLOWEST


def simulate_volume(phantom: Phantom3D, array: MatrixArray, emissions: Sequence[Emission] = (Emission(),),
                    image: Grid3D | None = None, c0: float = 1540.0, npml: int = 16, n_mechanisms: int | None = None,
                    scattering: float = 1.0, medium: ElasticMedium3D | None = None, f_number: float = 1.5,
                    window: str = "hann", beamformer: str = "das", tgc_db_per_cm: float | None = None,
                    noise_db: float | None = None, rng: np.random.Generator | None = None, backend: str = "auto",
                    snapshot_every: int | None = None, progress: Progress = False,
                    harmonic: bool = False) -> VolumeScan:
    """Simula una ecografía en volumen y reconstruye la imagen.

    ``phantom``: en los ejes de la sonda, con al menos ``npml + 2`` celdas por encima de z = 0. ``image``: vóxeles de la
    imagen; por defecto, los que quedan justo debajo de la sonda, cada cuarto de onda. ``medium``: el medio, si no es
    el del fantoma con su moteado (``speckle_density``). ``noise_db``: ruido de cada canal, respecto a la presión que
    emite la sonda. ``tgc_db_per_cm``: por defecto 0.5 dB/cm y MHz, ida y vuelta.
    ``harmonic``: imagen armónica por inversión de pulso, como en ``scan.simulate_scan``. La propagación es no lineal:
    importa ``array.pressure``, la malla tiene que resolver ``2 f0`` y cada emisión se simula dos veces.
    """
    g, f0 = phantom.grid, array.f0
    order = 2 if harmonic else 1  # armónico que se escucha
    if g.z0 > -(npml + 2) * g.dx:
        raise ValueError(f"hacen falta {npml + 2} celdas por encima de la sonda, que está en z = 0")
    rng = rng or np.random.default_rng(0)
    if medium is None:
        n_mechanisms = default_mechanisms(harmonic) if n_mechanisms is None else n_mechanisms
        medium = speckle_density(phantom, elastic_medium_3d(phantom, f0, n_mechanisms, nonlinear=harmonic), scattering,
                                 rng, order * f0)
    if image is None:
        image = image_grid(array, g.z0 + (g.nz - 1 - npml) * g.dx, c0, f=order * f0)
    duration = scan_duration(array, emissions, float(image.z[-1]), f_number)
    k, j, i, element = array.cells(g)
    rows, columns = array.elements[::-1]
    lead = 0.5 * g.dx  # la fuerza se aplica entre dos celdas, y la presión se mide en su centro
    impedance = float(medium.rho[k, j, i].mean() * medium.cp[k, j, i].mean())
    scan = VolumeScan(np.empty(0), np.empty(0), image, np.empty(0), [], array, tuple(emissions))
    signs = (1.0, -1.0) if harmonic else (1.0,)  # inversión de pulso
    shots, heard = [(em, sign) for em in emissions for sign in signs], 0.0
    for n, (em, sign) in enumerate(shots):
        solver = ElasticSolver3D(phantom, f0, npml=npml, medium=medium, backend=backend, dispersion_correction=True,
                                 reference_speed=c0, nonlinear=harmonic)
        steps = int(np.ceil(duration / solver.dt))
        t = solver.time_axis(steps)
        late = em.start(array, lead).ravel() / c0
        on = np.isfinite(late)
        signals = np.zeros((late.size, steps))
        signals[on] = sign * array.pressure / impedance * gaussian_pulse(t - late[on, None], f0, array.bandwidth)
        # Un elemento que no emite tampoco oye nada útil mientras le pasa por delante la onda de los que sí
        across = np.hypot(*((a.ravel()[:, None] - a.ravel()[on]) for a in np.meshgrid(array.x, array.y)))
        late = (late[on] + across / c0).min(axis=1)
        solver.add_source(Source3D(k, j, i, element, signals, "force_z"))
        solver.add_receiver("rf", Receiver3D(k, j, i, element, rows * columns))
        part = (lambda done, n=n: progress((n + done) / len(shots))) if callable(progress) else progress
        r = solver.run(steps, snapshot_every=snapshot_every if n == 0 else None,
                       snapshot_plane=("y", g.index_of(0.0, 0.0, 0.0)[1]), progress=part)
        scan.elapsed_s += r.elapsed_s
        dt = solver.dt
        del solver  # si no, el de la emisión siguiente se monta con éste aún en la memoria
        if n == 0:
            scan.t, scan.snapshots, scan.snapshot_times = t, r.snapshots, r.snapshot_times
        rf = r.traces["rf"]
        if noise_db is not None:
            scan.noise_rms = array.pressure * 10.0 ** (noise_db / 20.0)
            rf = rf + scan.noise_rms * band_noise(rf.shape, dt, order * f0, array.bandwidth, rng)
        heard = heard + rf / len(signs)
        if sign != signs[-1]:
            continue
        rf, heard = heard, 0.0
        if harmonic:
            rf = receive_band(rf, dt, order * f0, array.bandwidth)
        # Mientras un elemento emite no escucha
        rf[t < late[:, None] + array_peak(array) + 0.6 * pulse_duration(f0, array.bandwidth)] = 0.0
        scan.rf.append(rf.reshape(rows, columns, steps))
    scan.iq = beamform(scan.rf, scan.t, array, emissions, image, c0, f_number, window, beamformer, lead)
    # La ida va a f0 y la vuelta a la frecuencia que se escucha
    tgc = 0.25 * (1 + order) * f0 / 1e6 if tgc_db_per_cm is None else tgc_db_per_cm
    scan.envelope = np.abs(scan.iq) * (10 ** (tgc * 100 * image.z / 20)).astype(np.float32)[:, None, None]
    return scan


def image_grid(array: MatrixArray, depth: float, c0: float = 1540.0, half: tuple[float, float] | None = None,
               f: float | None = None) -> Grid3D:
    """Vóxeles hasta ``depth`` y a ``half`` (m) del eje en x e y (los que cubre la sonda).

    Miden un cuarto de onda a la frecuencia que se escucha, ``f`` (por defecto, la que se emite).
    """
    px = c0 / (f or array.f0) / 4.0
    half = half or tuple(0.5 * (s - array.pitch) for s in array.size)
    nx, ny = (2 * int(h / px + 1e-6) + 1 for h in half)
    nz = int((depth - 2 * px) / px + 1e-6) + 1
    return Grid3D(nx, ny, nz, px, -0.5 * (nx - 1) * px, -0.5 * (ny - 1) * px, 2 * px)
