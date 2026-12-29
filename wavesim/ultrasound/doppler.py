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

Pulso cardiaco (:class:`Pulse`): la velocidad del eje sigue la forma de onda de un latido, y entre dos emisiones la
sangre corre la integral de esa velocidad, no ``speed / prf``. Una tanda dura milisegundos y el latido cerca de un
segundo, así que dentro de una tanda la velocidad casi no cambia: el pulso se ve repitiendo la tanda en distintos
puntos del ciclo (``phase``, :func:`cardiac_curve`).

Doppler vectorial (:func:`vector_doppler_scan`): una onda plana inclinada ``theta`` mide la velocidad a lo largo de
la bisectriz entre el haz de emisión y el de recepción, ``½ (v · (sin theta, 1 + cos theta))`` en ejes (x, z hacia
abajo) si la recepción es vertical. Con dos o más ángulos el sistema se resuelve por mínimos cuadrados y da las dos
componentes (Yiu y Yu, *IEEE Trans Ultrason Ferroelectr Freq Control* 63:1733, 2016, que lo hacen con 3 y 5 ángulos).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core.morphology import parabolic_profile
from ..core.progress import Progress, report
from ..phantoms.phantom import TISSUE_INDEX, Phantom
from .medium import ElasticMedium, elastic_medium
from .scan import simulate_scan

PROFILES = ("poiseuille", "tapon")


@dataclass(frozen=True)
class Pulse:
    """Forma de onda de un latido: la velocidad del eje del vaso, relativa a su pico, a lo largo del ciclo.

    - ``rate``: latidos por segundo (1.2 Hz son 72 por minuto).
    - ``shape``: muestras uniformes de un ciclo (de la fase 0 a la 1, sin repetir la última), con 1 en el pico.
    """

    rate: float
    shape: tuple[float, ...]

    def __post_init__(self):
        if self.rate <= 0:
            raise ValueError("el pulso tiene que ser de una frecuencia positiva")
        if len(self.shape) < 8:
            raise ValueError("la forma del pulso necesita al menos 8 muestras")

    @classmethod
    def arterial(cls, rate: float = 1.2, resistive_index: float = 0.7, rise: float = 0.12, decay: float = 0.15,
                 samples: int = 512) -> "Pulse":
        """Un pulso arterial de forma típica, no medido: subida sinusoidal, bajada exponencial y suelo diastólico.

        ``resistive_index``: (pico − velocidad al final de la diástole) / pico. En la carótida común sana se han
        medido valores de 0.56 a 0.75 según el estudio (PMC11805154 y PubMed 25725791), así que el 0.7 por defecto
        cae dentro, pero no es el de ninguna persona. ``rise`` y ``decay`` son fracciones del ciclo: lo que tarda
        en llegar al pico y la constante de la bajada.
        """
        if not 0.0 <= resistive_index < 1.0:
            raise ValueError("el índice de resistencia va de 0 a 1 sin llegar a 1")
        if not 0.0 < rise < 1.0 or decay <= 0.0:
            raise ValueError("rise va entre 0 y 1 y decay tiene que ser positivo")
        phase = np.arange(samples) / samples
        tail = np.exp(-(1.0 - rise) / decay)
        wave = np.where(phase < rise, np.sin(0.5 * np.pi * phase / rise),
                        (np.exp(-(phase - rise) / decay) - tail) / (1.0 - tail))
        floor = 1.0 - resistive_index
        return cls(rate, tuple(float(v) for v in floor + (1.0 - floor) * wave))

    def speed(self, phase: float | np.ndarray) -> np.ndarray:
        """Velocidad relativa al pico en la fase ``phase`` (ciclos; vale cualquier real, es periódica)."""
        table = np.array(self.shape)
        return np.interp(np.asarray(phase) % 1.0, np.arange(table.size + 1) / table.size,
                         np.append(table, table[0]))

    @property
    def mean(self) -> float:
        """Velocidad media del ciclo, relativa al pico."""
        return float(np.mean(self.shape))

    def travel(self, delay: float, phase: float = 0.0) -> float:
        """Lo que avanza el eje en ``delay`` segundos desde la ``phase``, en unidades de (pico · segundo)."""
        table = np.array(self.shape)
        edges = np.arange(table.size + 1) / table.size
        ring = np.append(table, table[0])
        cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (ring[1:] + ring[:-1]) / table.size)])
        total = cumulative[-1]

        def area(ph: float) -> float:
            return np.floor(ph) * total + np.interp(ph % 1.0, edges, cumulative)

        return float((area(phase + delay * self.rate) - area(phase)) / self.rate)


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
    - ``pulse``: el latido (:class:`Pulse`). Con él, ``speed`` es la velocidad del eje en el pico y la sangre no corre
      igual en todo el ciclo; sin él, corre siempre a ``speed``.
    """

    speed: float
    direction: tuple[float, float] = (1.0, 0.0)
    profile: str = "poiseuille"
    tissue: str = "blood"
    bands: int = 8
    pulse: Pulse | None = None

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

    def travel(self, delay: float, phase: float = 0.0) -> float:
        """Lo que avanza la sangre del eje en ``delay`` segundos, empezando en la ``phase`` del latido (m)."""
        if self.pulse is None:
            return self.speed * delay
        return self.speed * self.pulse.travel(delay, phase)

    def speed_at(self, phase: float) -> float:
        """Velocidad del eje en la ``phase`` del latido (m/s)."""
        return self.speed if self.pulse is None else self.speed * float(self.pulse.speed(phase))


def flow_fraction(phantom: Phantom, flow: BloodFlow) -> np.ndarray:
    """Parte de ``speed`` que lleva cada celda: 1 en el eje del vaso y 0 en la pared."""
    inside = phantom.labels == TISSUE_INDEX[flow.tissue]
    if not inside.any():
        raise ValueError(f"el fantoma no tiene {flow.tissue}: no hay nada que se mueva")
    if flow.profile == "tapon":
        return inside.astype(np.float32)
    return parabolic_profile(inside)


def moved_noise(phantom: Phantom, flow: BloodFlow, delay: float, fraction: np.ndarray | None = None,
                phase: float = 0.0) -> np.ndarray:
    """El ruido del moteado con el de la sangre corrido lo que avanza en ``delay`` segundos.

    ``fraction``: la de :func:`flow_fraction`, para no volver a calcularla en cada emisión. ``phase``: el punto del
    latido en que está la sangre sin mover (sólo cuenta con pulso).
    """
    if phantom.heterogeneity is None:
        raise ValueError("el fantoma no tiene moteado: el Doppler necesita los ecos de la sangre")
    noise = phantom.heterogeneity
    fraction = flow_fraction(phantom, flow) if fraction is None else fraction
    out = noise.copy()
    edges = np.linspace(0.0, 1.0, flow.bands + 1)
    axis = flow.travel(delay, phase)
    for lo, hi in zip(edges, edges[1:]):
        here = (fraction > lo) & (fraction <= hi)
        if not here.any():
            continue
        step = axis * 0.5 * (lo + hi)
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
                fraction: np.ndarray | None = None, phase: float = 0.0, **kwargs) -> ElasticMedium:
    """El medio elástico del fantoma con la sangre ya corrida ``delay`` segundos (``medium.elastic_medium``)."""
    moved = moved_noise(phantom, flow, delay, fraction, phase)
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


_MEDIUM_OPTIONS = ("n_mechanisms", "scattering", "attenuation", "anisotropic_bone")


def doppler_scan(phantom: Phantom, flow: BloodFlow, f0: float = 5e6, prf: float = 4e3, ensemble: int = 12,
                 order: int = 1, c0: float = 1540.0, keep_frames: bool = False, progress: Progress = False,
                 phase: float = 0.0, **scan) -> DopplerImage:
    """Una tanda de ``ensemble`` emisiones a ``prf``, cada una con la sangre un poco más adelante, y su Doppler color.

    Los argumentos que sobren van a :func:`scan.simulate_scan`, que por defecto emite una onda plana: así cada emisión
    cubre toda la imagen, como en el Doppler de los equipos rápidos. Con ``mode="focused"`` sale el Doppler línea a
    línea del equipo clásico, mucho más caro (una tanda por línea). ``phase``: el punto del latido (0 a 1) en que
    empieza la tanda, si la sangre lleva pulso.
    """
    frames, axes = [], None
    fraction = flow_fraction(phantom, flow)
    for k in range(ensemble):
        medium = flow_medium(phantom, f0, flow, k / prf, fraction, phase,
                             **{key: scan[key] for key in _MEDIUM_OPTIONS if key in scan})
        out = simulate_scan(phantom, f0=f0, medium=medium, c0=c0, **scan)
        if out.image.iq is None:
            raise ValueError("ese formador de haz no da imagen compleja, y el Doppler la necesita")
        frames.append(out.image.iq)
        axes = (out.image.x, out.image.z)
        report(progress, k + 1, ensemble)
    return velocity_map(np.array(frames), f0, prf, *axes, c0=c0, order=order, keep_frames=keep_frames)


def cardiac_curve(phantom: Phantom, flow: BloodFlow, phases, gate=None, floor_db: float = 20.0,
                  progress: Progress = False, **scan) -> np.ndarray:
    """Velocidad hacia la sonda a lo largo del latido: una tanda Doppler en cada ``phases`` (0 a 1) y su mediana.

    ``gate``: función que recibe el :class:`DopplerImage` y devuelve la máscara de píxeles que se promedian; por
    defecto, los que llegan a ``floor_db`` de la potencia máxima (el vaso). Cada fase cuesta una tanda entera, así
    que ocho fases con doce emisiones son noventa y seis simulaciones. El resto de argumentos, como en
    :func:`doppler_scan`.
    """
    if flow.pulse is None:
        raise ValueError("el flujo no lleva pulso: sin él la velocidad es la misma en todo el ciclo")
    out = []
    for n, phase in enumerate(phases):
        image = doppler_scan(phantom, flow, phase=float(phase), **scan)
        mask = gate(image) if gate is not None else image.power >= image.power.max() * 10 ** (-floor_db / 10)
        out.append(float(np.median(image.velocity[mask])))
        report(progress, n + 1, len(phases))
    return np.array(out)


def vector_velocity(velocities: np.ndarray, angles_deg) -> tuple[np.ndarray, np.ndarray]:
    """Componentes ``(lateral, hacia la sonda)`` de las velocidades medidas con ondas planas inclinadas.

    ``velocities``: ``(ángulos, ...)``, la de Kasai de cada ángulo. Cada una es ``½ (-vx sin θ + u (1 + cos θ))`` con
    ``vx`` hacia +x y ``u`` hacia la sonda, si la recepción es vertical. Con más de dos ángulos, mínimos cuadrados.
    """
    theta = np.radians(np.asarray(angles_deg, float))
    system = 0.5 * np.stack([-np.sin(theta), 1.0 + np.cos(theta)], axis=1)
    if theta.size < 2 or np.linalg.matrix_rank(system) < 2:
        raise ValueError("el Doppler vectorial necesita al menos dos ángulos distintos")
    solution = np.linalg.pinv(system) @ np.asarray(velocities).reshape(theta.size, -1)
    shape = np.shape(velocities)[1:]
    return solution[0].reshape(shape), solution[1].reshape(shape)


@dataclass
class VectorDopplerImage:
    """Velocidad de la sangre como vector: ``lateral`` hacia +x y ``axial`` hacia la sonda, en m/s."""

    lateral: np.ndarray
    axial: np.ndarray
    power: np.ndarray
    x: np.ndarray
    z: np.ndarray
    angles: tuple[float, ...]
    nyquist: float  # de la velocidad de cada ángulo, que es la que se envuelve

    @property
    def speed(self) -> np.ndarray:
        return np.hypot(self.lateral, self.axial)

    @property
    def direction(self) -> np.ndarray:
        """Ángulo con el eje de la sonda, en grados: 0 de frente a ella y 90 hacia +x (como ``angulo_flujo``)."""
        return np.degrees(np.arctan2(self.lateral, self.axial))

    def mask(self, floor_db: float = 30.0) -> np.ndarray:
        """Los píxeles que llegan a ``floor_db`` bajo la potencia máxima."""
        return self.power >= self.power.max() * 10 ** (-floor_db / 10)


def vector_doppler_scan(phantom: Phantom, flow: BloodFlow, angles=(-12.0, 12.0), f0: float = 5e6, prf: float = 4e3,
                        ensemble: int = 12, order: int = 1, c0: float = 1540.0, progress: Progress = False,
                        phase: float = 0.0, **scan) -> VectorDopplerImage:
    """Doppler vectorial: la tanda se repite con una onda plana por cada ángulo y se combinan sus velocidades.

    Cuesta ``len(angles) · ensemble`` simulaciones. Los ángulos tienen que ser distintos y, para que el sistema esté
    bien condicionado, de un orden de 10° o más; el resto de argumentos va a :func:`scan.simulate_scan`.
    """
    angles = tuple(float(a) for a in angles)
    vector_velocity(np.zeros((len(angles), 1)), angles)  # comprueba que hay dos ángulos distintos
    frames = [[] for _ in angles]
    axes = None
    fraction = flow_fraction(phantom, flow)
    for k in range(ensemble):
        medium = flow_medium(phantom, f0, flow, k / prf, fraction, phase,
                             **{key: scan[key] for key in _MEDIUM_OPTIONS if key in scan})
        for n, angle in enumerate(angles):
            out = simulate_scan(phantom, f0=f0, medium=medium, c0=c0, angles=(angle,), **scan)
            if out.image.iq is None:
                raise ValueError("ese formador de haz no da imagen compleja, y el Doppler la necesita")
            frames[n].append(out.image.iq)
            axes = (out.image.x, out.image.z)
            report(progress, k * len(angles) + n + 1, ensemble * len(angles))
    maps = [velocity_map(np.array(f), f0, prf, *axes, c0=c0, order=order) for f in frames]
    lateral, axial = vector_velocity(np.array([m.velocity for m in maps]), angles)
    power = np.mean([m.power for m in maps], axis=0)
    return VectorDopplerImage(lateral, axial, power, *axes, angles, maps[0].nyquist)


__all__ = ["BloodFlow", "DopplerImage", "PROFILES", "Pulse", "VectorDopplerImage", "cardiac_curve", "doppler_scan",
           "flow_fraction", "flow_medium", "gate_spectrum", "moved_noise", "vector_doppler_scan", "vector_velocity",
           "velocity_map", "wall_filter"]
