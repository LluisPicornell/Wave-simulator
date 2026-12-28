"""Doppler de la ecografía: la sangre se mueve entre emisiones y el eco vuelve con otra fase.

El moteado de la sangre son los glóbulos rojos (``medium.SCATTER_STRENGTH``), y aquí se desplaza entre una emisión y la
siguiente lo que ha corrido la sangre en ese tiempo, ``speed / prf``. El resto del fantoma se queda quieto, así que la
pared del vaso y los tejidos dan el eco fijo que luego quita el filtro de pared.

El desplazamiento se hace por fase en el espacio de Fourier, que es exacto y no cambia la estadística del moteado (una
interpolación lo suavizaría y bajaría su varianza). Con el perfil de Poiseuille cada lámina del vaso corre a su
velocidad, así que las celdas se reparten en ``bands`` grupos y cada uno lleva su propio desplazamiento.

La velocidad sale del estimador de autocorrelación de Kasai (Kasai et al., *IEEE Trans Sonics Ultrason* 32:458, 1985):
la fase media entre emisiones consecutivas da la velocidad a lo largo del haz, y el módulo de esa autocorrelación, lo
ancho que es el espectro. Como cualquier Doppler pulsado, no distingue velocidades mayores que la de Nyquist,
``c · prf / (4 f0)``: por encima, el signo se da la vuelta.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core.progress import Progress, report
from ..phantoms.phantom import TISSUE_INDEX, Phantom
from .medium import ElasticMedium, elastic_medium
from .scan import simulate_scan

PROFILES = ("poiseuille", "tapon")


@dataclass(frozen=True)
class BloodFlow:
    """Sangre que corre por los vasos del fantoma.

    - ``speed``: la velocidad en el eje del vaso (m/s), que con ``profile="poiseuille"`` es la del centro y el doble de
      la media.
    - ``direction``: hacia dónde va, como ``(x, z)``; se normaliza. El Doppler sólo mide la componente a lo largo del
      haz, es decir la de ``z`` en una sonda plana, y positiva es la que se acerca a la sonda.
    - ``profile``: ``"poiseuille"``, el perfil parabólico de un tubo largo, o ``"tapon"``, la misma velocidad en toda
      la sección, que es lo que se ve en la sístole de una arteria grande.
    - ``tissue``: qué tejido se mueve.
    - ``bands``: en cuántos grupos de velocidad se reparten las celdas del perfil parabólico.
    """

    speed: float
    direction: tuple[float, float] = (1.0, 0.0)
    profile: str = "poiseuille"
    tissue: str = "blood"
    bands: int = 8

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ValueError(f"perfil desconocido: {self.profile!r} (opciones: {', '.join(PROFILES)})")
        if np.linalg.norm(self.direction) == 0:
            raise ValueError("la dirección del flujo no puede ser cero")
        if self.bands < 1:
            raise ValueError("bands tiene que ser 1 o más")

    @property
    def unit(self) -> np.ndarray:
        """La dirección, normalizada, como ``(x, z)``."""
        way = np.array(self.direction, float)
        return way / np.linalg.norm(way)

    def nyquist(self, f0: float, prf: float, c0: float = 1540.0) -> float:
        """La velocidad axial mayor que se puede medir sin que el signo se dé la vuelta (m/s)."""
        return c0 * prf / (4.0 * f0)


def _depth(mask: np.ndarray) -> np.ndarray:
    """Distancia euclídea, en celdas, de cada celda de ``mask`` a la de fuera más cercana (0 fuera).

    Es la transformada de distancia separable: primero el eje 0 columna a columna y luego la envolvente de los
    cuadrados, que es exacta. El borde del array cuenta como exterior.
    """
    nz, nx = mask.shape
    near = np.where(np.pad(mask, 1), float(nz + nx), 0.0)
    for _ in range(2):  # dos pasadas, una en cada sentido, dan la distancia a lo largo del eje 0
        for k in range(1, near.shape[0]):
            np.minimum(near[k], near[k - 1] + 1.0, out=near[k])
        near = near[::-1]
    rows, square = np.arange(near.shape[0]), near**2
    out = np.empty(near.shape)
    for k in range(near.shape[0]):
        out[k] = np.min(square + (rows[:, None] - k) ** 2, axis=0)
    return np.sqrt(out)[1:-1, 1:-1]


def flow_fraction(phantom: Phantom, flow: BloodFlow) -> np.ndarray:
    """Parte de ``speed`` que lleva cada celda: 1 en el eje del vaso y 0 en la pared."""
    inside = phantom.labels == TISSUE_INDEX[flow.tissue]
    if not inside.any():
        raise ValueError(f"el fantoma no tiene {flow.tissue}: no hay nada que se mueva")
    if flow.profile == "tapon":
        return inside.astype(np.float32)
    deep = _depth(inside)
    radius = float(deep.max()) + 0.5  # la pared pasa por media celda antes de la primera de sangre
    part = (deep + 0.5) / radius
    return np.where(inside, part * (2.0 - part), 0.0).astype(np.float32)  # v(r) = vmax (1 - (r/R)^2)


def moved_noise(phantom: Phantom, flow: BloodFlow, delay: float, fraction: np.ndarray | None = None) -> np.ndarray:
    """El ruido del moteado con el de la sangre corrido lo que avanza en ``delay`` segundos.

    ``fraction``: la de :func:`flow_fraction`, para no volver a calcularla en cada emisión.
    """
    if phantom.heterogeneity is None:
        raise ValueError("el fantoma no tiene moteado: el Doppler necesita los ecos de la sangre")
    noise = phantom.heterogeneity
    fraction = flow_fraction(phantom, flow) if fraction is None else fraction
    out = noise.copy()
    edges = np.linspace(0.0, 1.0, flow.bands + 1)
    for lo, hi in zip(edges, edges[1:]):
        here = (fraction > lo) & (fraction <= hi)
        if not here.any():
            continue
        step = flow.speed * delay * 0.5 * (lo + hi)
        if step == 0.0:
            continue
        out[here] = _shifted(noise, phantom.grid.dx, step * flow.unit)[here]
    return out


def _shifted(noise: np.ndarray, dx: float, offset: np.ndarray) -> np.ndarray:
    """``noise`` corrido ``offset`` metros ``(x, z)``, por fase en Fourier: exacto hasta la celda y sin suavizar."""
    turn = np.fft.rfftn(noise)
    waves = [2j * np.pi * np.fft.fftfreq(n, dx) for n in noise.shape[:-1]]
    waves.append(2j * np.pi * np.fft.rfftfreq(noise.shape[-1], dx))
    grid = np.meshgrid(*waves, indexing="ij", sparse=True)
    phase = sum(g * o for g, o in zip(grid, offset[::-1]))  # los ejes del fantoma van (z, x) y el offset, (x, z)
    axes = tuple(range(noise.ndim))
    return np.fft.irfftn(turn * np.exp(-phase), noise.shape, axes).astype(noise.dtype)


def flow_medium(phantom: Phantom, f0: float, flow: BloodFlow, delay: float,
                fraction: np.ndarray | None = None, **kwargs) -> ElasticMedium:
    """El medio elástico del fantoma con la sangre ya corrida ``delay`` segundos (``medium.elastic_medium``)."""
    moved = moved_noise(phantom, flow, delay, fraction)
    return elastic_medium(replace(phantom, heterogeneity=moved), f0, **kwargs)


def wall_filter(frames: np.ndarray, order: int = 1) -> np.ndarray:
    """Quita de cada píxel el polinomio de grado ``order`` a lo largo de las emisiones: el eco de lo que no se mueve.

    Es el filtro de pared clásico de los equipos (orden 0 es restar la media). Cuanto mayor es el grado, menos señal
    queda de la sangre lenta, y con pocas emisiones el residuo se vuelve de frecuencia alta y empuja la velocidad a
    uno de los extremos de Nyquist: con ocho emisiones, el grado 3 ya se inventa medio Nyquist donde no hay flujo
    (``docs/validacion/doppler.md``). De grado 0 a 2 no se ha visto ese sesgo, así que de ahí no conviene pasar salvo
    con tandas largas.
    """
    iq = np.asarray(frames)
    if iq.shape[0] <= order + 1:
        raise ValueError(f"con grado {order} hacen falta más de {order + 1} emisiones")
    times = np.linspace(-1.0, 1.0, iq.shape[0])
    base = np.polynomial.polynomial.polyvander(times, order)  # (emisiones, grado + 1)
    flat = iq.reshape(iq.shape[0], -1)
    fit, *_ = np.linalg.lstsq(base, flat, rcond=None)
    return (flat - base @ fit).reshape(iq.shape)


@dataclass
class DopplerImage:
    """Mapa de velocidades: ``velocity`` en m/s hacia la sonda, ``power`` la potencia del eco que se mueve."""

    velocity: np.ndarray
    power: np.ndarray
    spread: np.ndarray  # anchura del espectro, en m/s
    x: np.ndarray
    z: np.ndarray
    nyquist: float
    frames: np.ndarray | None = None  # las emisiones ya filtradas, para el espectro de una puerta

    def coloured(self, floor_db: float = 30.0, blank: float = np.nan) -> np.ndarray:
        """La velocidad donde hay eco en movimiento, y ``blank`` donde no llega a ``floor_db`` bajo el máximo."""
        top = float(self.power.max())
        quiet = self.power < top * 10 ** (-floor_db / 10)
        return np.where(quiet, blank, self.velocity)


def velocity_map(frames: np.ndarray, f0: float, prf: float, x: np.ndarray, z: np.ndarray, c0: float = 1540.0,
                 order: int = 1, keep_frames: bool = False) -> DopplerImage:
    """Velocidad, potencia y anchura por píxel, del conjunto de imágenes complejas de cada emisión (Kasai)."""
    iq = wall_filter(frames, order)
    power = np.mean(np.abs(iq) ** 2, axis=0)
    lag1 = np.sum(iq[:-1] * np.conj(iq[1:]), axis=0)
    limit = c0 * prf / (4.0 * f0)
    velocity = -limit / np.pi * np.angle(lag1)  # positiva, hacia la sonda: lo que se aleja tarda más cada vez
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.abs(lag1) / (np.sum(np.abs(iq[:-1]) * np.abs(iq[1:]), axis=0) + 1e-300)
    spread = limit / np.pi * np.sqrt(2.0 * np.maximum(1.0 - ratio, 0.0))
    return DopplerImage(velocity, power, spread, x, z, limit, iq if keep_frames else None)


def gate_spectrum(image: DopplerImage, gate: np.ndarray, window: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Espectro de velocidades de una puerta (``gate``: máscara de píxeles), como en el Doppler pulsado.

    Devuelve las velocidades y la densidad espectral de potencia, con la velocidad de Nyquist en los extremos. Cada
    píxel de la puerta aporta su propio espectro y se promedian las potencias: sumar antes las señales las cancelaría,
    porque el moteado le da a cada punto una fase suya.
    """
    if image.frames is None:
        raise ValueError("hace falta velocity_map(..., keep_frames=True) para el espectro")
    traces = image.frames[:, gate]
    if not traces.size:
        raise ValueError("la puerta no coge ningún píxel")
    if window:
        traces = traces * np.hanning(traces.shape[0])[:, None]
    spectrum = np.fft.fftshift(np.mean(np.abs(np.fft.fft(traces, axis=0)) ** 2, axis=1))
    speeds = np.fft.fftshift(np.fft.fftfreq(traces.shape[0], 0.5 / image.nyquist))
    return speeds, spectrum  # con el mismo signo que el mapa: positiva, hacia la sonda


def doppler_scan(phantom: Phantom, flow: BloodFlow, f0: float = 5e6, prf: float = 4e3, ensemble: int = 12,
                 order: int = 1, c0: float = 1540.0, keep_frames: bool = False, progress: Progress = False,
                 **scan) -> DopplerImage:
    """Una tanda de ``ensemble`` emisiones a ``prf``, cada una con la sangre un poco más adelante, y su Doppler color.

    Los argumentos que sobren van a :func:`scan.simulate_scan`, que por defecto emite una onda plana: así cada emisión
    cubre toda la imagen, como en el Doppler de los equipos rápidos. Con ``mode="focused"`` sale el Doppler línea a
    línea del equipo clásico, mucho más caro (una tanda por línea).
    """
    frames, axes = [], None
    fraction = flow_fraction(phantom, flow)
    for k in range(ensemble):
        medium = flow_medium(phantom, f0, flow, k / prf, fraction, **{
            key: scan[key] for key in ("n_mechanisms", "scattering", "attenuation", "anisotropic_bone") if key in scan})
        out = simulate_scan(phantom, f0=f0, medium=medium, c0=c0, **scan)
        if out.image.iq is None:
            raise ValueError("ese formador de haz no da imagen compleja, y el Doppler la necesita")
        frames.append(out.image.iq)
        axes = (out.image.x, out.image.z)
        report(progress, k + 1, ensemble)
    return velocity_map(np.array(frames), f0, prf, *axes, c0=c0, order=order, keep_frames=keep_frames)


__all__ = ["BloodFlow", "DopplerImage", "PROFILES", "doppler_scan", "flow_fraction", "flow_medium", "gate_spectrum",
           "moved_noise", "velocity_map", "wall_filter"]
