"""Aleatorización del ecógrafo y posprocesado tipo escáner para los datasets de ecografía.

Un dataset entrenado con un único equipo ideal generaliza mal a otros. ``sample_scanner`` sortea los
parámetros que más cambian el aspecto de la imagen (frecuencia, ondas planas, apertura, profundidad, TGC,
ganancia, rango dinámico, ruido electrónico, suavizado de speckle, realce de bordes, curva de
compresión y velocidad del sonido del formador de haz) y ``postprocess_bmode`` aplica los que actúan
sobre la envolvente. Todo lo sorteado se guarda en los metadatos de la muestra.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

#: Velocidad de referencia para la malla del fantoma (la más lenta del cuerpo es ~1450 m/s: grasa).
C_MIN = 1450.0
#: Celdas por longitud de onda de la malla FDTD (como el valor fijo histórico de 3 MHz).
CELLS_PER_WAVELENGTH = 8.0


@dataclass(frozen=True)
class ScannerParams:
    """Parámetros de un ecógrafo (valores por defecto = el generador histórico, reproducible)."""

    f0: float = 3e6
    angles: tuple[float, ...] = (-8.0, 0.0, 8.0)
    c0: float = 1540.0  # velocidad real de emisión (retardos de la onda plana)
    bf_c0: float = 1540.0  # velocidad del formador de haz (distinta de c0 = escáner descalibrado)
    fill: float = 0.85  # fracción del ancho útil que ocupa la sonda
    depth_extra: float = 0.0  # profundidad añadida a la mínima que llega a la médula (m)
    tgc_db_per_cm: float | None = None  # None = 0.5 dB/(cm·MHz)·f0
    gain_db: float = 0.0
    dynamic_range_db: float = 50.0
    gamma: float = 1.0  # curva de compresión: >1 oscurece los ecos débiles, <1 los realza
    channel_snr_db: float | None = None  # ruido electrónico por canal (None = sin ruido)
    noise_bandwidth: float = 0.7
    speckle_sigma_px: float = 0.0  # suavizado gaussiano de la envolvente
    edge_gain: float = 0.0  # realce de bordes (máscara de desenfoque)
    edge_sigma_px: float = 2.0

    @property
    def dx(self) -> float:
        """Paso de la malla FDTD (m): λ/8 con la velocidad más lenta, como en el generador original."""
        return C_MIN / self.f0 / CELLS_PER_WAVELENGTH

    @property
    def pixel(self) -> float:
        """Paso del píxel de la imagen (m): λ/4 con la velocidad real."""
        return self.c0 / self.f0 / 4.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["angles"] = list(self.angles)
        d["dx"] = self.dx
        d["pixel"] = self.pixel
        return d


def sample_scanner(rng: np.random.Generator, f_range: tuple[float, float] = (2.5e6, 5e6)) -> ScannerParams:
    """Ecógrafo aleatorio. El coste FDTD 2D crece como f0³ (malla ∝ f², pasos ∝ f).

    ``f_range`` (2.5-5 MHz por defecto): a 5 MHz una imagen cuesta ~4.6 veces la de 3 MHz;
    7 MHz saldría a ~13 veces (ver ``docs/dataset.md``).
    """
    n_ang = int(rng.choice([1, 3, 5, 7]))
    span = float(rng.uniform(6.0, 16.0))
    angles = tuple(float(a) for a in np.round(np.linspace(-span, span, n_ang), 1)) if n_ang > 1 else (0.0,)
    smooth = bool(rng.random() < 0.5)
    edges = bool(rng.random() < 0.4)
    return ScannerParams(
        f0=float(rng.uniform(*f_range)), angles=angles, c0=1540.0,
        bf_c0=float(1540.0 * rng.uniform(0.97, 1.03)), fill=float(rng.uniform(0.6, 0.95)),
        depth_extra=float(rng.uniform(0.0, 8e-3)), tgc_db_per_cm=float(rng.uniform(0.2, 0.9) * 3.0),
        gain_db=float(rng.uniform(-6.0, 12.0)), dynamic_range_db=float(rng.uniform(40.0, 70.0)),
        gamma=float(np.exp(rng.uniform(np.log(0.7), np.log(1.4)))),
        channel_snr_db=float(rng.uniform(15.0, 45.0)), noise_bandwidth=float(rng.uniform(0.5, 1.0)),
        speckle_sigma_px=float(rng.uniform(0.6, 1.8)) if smooth else 0.0,
        edge_gain=float(rng.uniform(0.3, 1.2)) if edges else 0.0, edge_sigma_px=float(rng.uniform(1.5, 3.0)))


def _gauss_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Desenfoque gaussiano separable (sin SciPy), con borde reflejado."""
    if sigma <= 0:
        return a
    r = max(int(np.ceil(3 * sigma)), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = a
    for ax in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[ax] = (r, r)
        p = np.pad(out, pad, mode="reflect")
        out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), ax, p)
    return out


def postprocess_bmode(envelope: np.ndarray, sp: ScannerParams) -> np.ndarray:
    """Envolvente lineal → imagen en dB en ``[-rango dinámico, 0]`` con el posprocesado del escáner.

    Orden: suavizado de speckle (envolvente), log respecto al máximo + ganancia, realce de
    bordes (en dB), recorte al rango dinámico y curva ``gamma``. Con los parámetros por
    defecto es exactamente ``BModeImage.db``.
    """
    env = _gauss_blur(envelope, sp.speckle_sigma_px) if sp.speckle_sigma_px > 0 else envelope
    env = env / (env.max() + 1e-30)
    db = 20.0 * np.log10(np.maximum(env, 1e-12)) + sp.gain_db
    if sp.edge_gain > 0:
        db = db + sp.edge_gain * (db - _gauss_blur(db, sp.edge_sigma_px))
    dr = sp.dynamic_range_db
    db = np.clip(db, -dr, 0.0)
    if sp.gamma != 1.0:
        db = dr * ((db + dr) / dr) ** sp.gamma - dr
    return db


def channel_noise(sp: ScannerParams, rng: np.random.Generator):
    """``rf_transform`` para ``simulate_scan``: ruido electrónico gaussiano de banda del transductor.

    La amplitud se fija respecto al valor eficaz de la parte no nula del RF de la emisión
    (SNR global de canal), y el ruido se añade antes del beamforming y de la TGC, por lo que
    en profundidad domina.
    """
    from ..ultrasound.fmc import band_noise

    def apply(rf: np.ndarray, dt: float) -> np.ndarray:
        live = rf[rf != 0]
        rms = float(np.sqrt(np.mean(live ** 2))) if live.size else 0.0
        noise = band_noise(rf.shape, dt, sp.f0, sp.noise_bandwidth, rng)
        return rf + noise * rms * 10.0 ** (-sp.channel_snr_db / 20.0)

    return apply
