"""Reconstrucción 3D (DAS) de volúmenes y planos B a partir de las señales de una sonda 3D.

Es el DAS de ``beamforming.bmode_channels`` con tiempos de vuelo 3D: para cada
punto ``(x, y, z)`` y cada elemento se toma la señal analítica en el instante
``t_ida(punto) + |punto − elemento|/c0``, se pondera con la apertura dinámica
de recepción (``F#`` en x y, en la matricial, también en y; ventana
``rx_window``) y se suma sobre elementos y emisiones. Velocidad constante
``c0``, como un ecógrafo.

Emisiones (``Transmit3D``):

- ``"plane"``: onda plana con ``azimuth`` y ``elevation``
  (``transducer3d.plane_wave_direction``): ``t_ida = (r·u − min_e p_e·u)/c0``.
- ``"focused"``: foco ``(x, y, z)``; antes del foco el frente converge y
  después diverge, como en 2D. ``pixel_mask`` limita los puntos que
  reconstruye (la línea de la emisión).
- ``"element"``: emite un solo elemento (STA): ``t_ida = |r − p_e|/c0``.

A todos se suma ``t_peak`` (centro del pulso) y ``probe.tx_offset`` (retardo
de la fila central de la lente de elevación).

``coherence=True`` devuelve además el factor de coherencia de Mallart-Fink
sobre los elementos activos de cada punto (``beamforming.combine_channels``,
método ``"cf"``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.signals import analytic_signal
from .beamforming import BModeImage
from .transducer3d import plane_wave_direction


@dataclass
class Transmit3D:
    """Una emisión para el DAS 3D (ver el docstring del módulo)."""

    kind: str = "plane"
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    focus: tuple[float, float, float] | None = None
    t_focus: float = 0.0
    element: int | None = None
    pixel_mask: np.ndarray | None = None
    weight: float = 1.0


@dataclass
class BModeVolume:
    """Volumen reconstruido: envolvente ``(nz, ny, nx)`` en los ejes ``x``, ``y``, ``z`` y, opcional, el CF."""

    envelope: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    dynamic_range_db: float = 50.0
    iq: np.ndarray | None = None
    coherence: np.ndarray | None = None

    @property
    def db(self) -> np.ndarray:
        env = self.envelope / (self.envelope.max() + 1e-30)
        return 20.0 * np.log10(np.maximum(env, 10 ** (-self.dynamic_range_db / 20)))

    def plane(self, axis: str, value: float) -> BModeImage:
        """Corte del volumen como ``BModeImage``: ``"y"`` = plano B de azimut (x-z), ``"x"`` = de elevación (y-z).

        ``"z"`` da un C-scan (horizontal = x, «vertical» = y). La normalización
        del dB es la del corte.
        """
        if axis == "y":
            j = int(np.argmin(np.abs(self.y - value)))
            env, iq, h, v = self.envelope[:, j, :], _take(self.iq, (slice(None), j)), self.x, self.z
        elif axis == "x":
            i = int(np.argmin(np.abs(self.x - value)))
            env, iq, h, v = self.envelope[:, :, i], _take(self.iq, (slice(None), slice(None), i)), self.y, self.z
        elif axis == "z":
            k = int(np.argmin(np.abs(self.z - value)))
            env, iq, h, v = self.envelope[k], _take(self.iq, (k,)), self.x, self.y
        else:
            raise ValueError(f"Eje desconocido {axis!r} (use 'x', 'y' o 'z')")
        return BModeImage(np.array(env), h, v, self.dynamic_range_db, iq)


def _take(a, idx):
    return None if a is None else np.array(a[idx])


def transmit_time(tx: Transmit3D, probe, X, Y, Z, c0: float, t_peak: float, tof_tx=None) -> np.ndarray:
    """Instante de llegada de la emisión ``tx`` a cada punto (incluye ``t_peak`` y ``probe.tx_offset``)."""
    t0 = t_peak + probe.tx_offset
    if tx.kind == "plane":
        u = plane_wave_direction(tx.azimuth_deg, tx.elevation_deg)
        s_min = float((probe.positions @ u).min())
        return (X * u[0] + Y * u[1] + Z * u[2] - s_min) / c0 + t0
    if tx.kind == "element":
        if tof_tx is not None:
            return tof_tx + t0
        p = probe.positions[tx.element]
        return np.sqrt((X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - p[2]) ** 2) / c0 + t0
    if tx.kind == "focused":
        xf, yf, zf = tx.focus
        r = np.sqrt((X - xf) ** 2 + (Y - yf) ** 2 + (Z - zf) ** 2)
        return t0 + tx.t_focus + np.sign(Z - zf) * r / c0
    raise ValueError(f"Tipo de emisión desconocido: {tx.kind!r}")


def das_3d(rf_list: list[np.ndarray], transmits: list[Transmit3D], t: np.ndarray, probe, X: np.ndarray,
           Y: np.ndarray, Z: np.ndarray, c0: float = 1540.0, f_number: float = 1.5, rx_window: str = "hann",
           coherence: bool = False, tof_cache_mb: float = 256.0) -> tuple[np.ndarray, np.ndarray | None]:
    """DAS 3D en los puntos ``(X, Y, Z)`` (arrays de la misma forma: un volumen, un plano o una lista).

    ``rf_list[k]``: señales ``(n_elementos, nt)`` de la emisión ``transmits[k]``
    (``probe.element_rf``), muestreadas en ``t`` (uniforme). Devuelve la imagen
    compleja ``Σ W·C / Σ W`` (``C`` = canal de cada elemento sumado sobre las
    emisiones) y, con ``coherence``, el factor de coherencia ``|Σ C|²/(N Σ |C|²)``
    sobre los elementos activos (``None`` si no).

    Los tiempos de vuelo de cada elemento se guardan (float32) si caben en
    ``tof_cache_mb``: la STA los necesita para la ida y para la vuelta.
    """
    X, Y, Z = (np.asarray(a, float) for a in (X, Y, Z))
    dt = float(t[1] - t[0])
    nt = t.size
    iqs = [analytic_signal(np.asarray(rf, float), axis=1) for rf in rf_list]
    n_el = probe.n_elements
    pos = probe.positions
    t_peak = probe.pulse_peak_time
    W = probe.rx_weights(X, Y, Z, f_number, rx_window)
    cache = n_el * X.size * 4 <= tof_cache_mb * 2**20
    tofs = None
    if cache:
        tofs = np.empty((n_el, *X.shape), np.float32)
        for e in range(n_el):
            tofs[e] = np.sqrt((X - pos[e, 0]) ** 2 + (Y - pos[e, 1]) ** 2 + (Z - pos[e, 2]) ** 2) / c0

    def tof(e):
        if cache:
            return tofs[e].astype(float)
        return np.sqrt((X - pos[e, 0]) ** 2 + (Y - pos[e, 1]) ** 2 + (Z - pos[e, 2]) ** 2) / c0

    # Las emisiones que no son de un elemento tienen un tiempo de ida común a todos los elementos
    t_common = [None if tx.kind == "element" else transmit_time(tx, probe, X, Y, Z, c0, t_peak) for tx in transmits]
    img = np.zeros(X.shape, complex)
    wsum = np.zeros(X.shape)
    if coherence:
        s_coh, s_tot, n_act = np.zeros(X.shape, complex), np.zeros(X.shape), np.zeros(X.shape)
    for e in range(n_el):
        w = W[e]
        if not np.any(w):
            continue
        tof_e = tof(e)
        ch = np.zeros(X.shape, complex)
        for iq, tx, tc in zip(iqs, transmits, t_common, strict=True):
            if tc is None:
                tc = transmit_time(tx, probe, X, Y, Z, c0, t_peak, tof(tx.element))
            gain = tx.weight if tx.pixel_mask is None else tx.weight * tx.pixel_mask
            if tx.kind == "element":  # el emisor también usa la apertura dinámica (como en 2D)
                gain = gain * W[tx.element]
            idx = (tc + tof_e - t[0]) / dt
            i0 = np.floor(idx).astype(np.int64)
            frac = idx - i0
            valid = (i0 >= 0) & (i0 < nt - 1)
            i0 = np.clip(i0, 0, nt - 2)
            sample = iq[e, i0] * (1 - frac) + iq[e, i0 + 1] * frac
            ch += np.where(valid, gain * sample, 0.0)
        img += w * ch
        wsum += w
        if coherence:
            act = w > 0
            s_coh += np.where(act, ch, 0.0)
            s_tot += np.where(act, np.abs(ch) ** 2, 0.0)
            n_act += act
    img /= np.maximum(wsum, 1e-12)
    if not coherence:
        return img, None
    cf = np.abs(s_coh) ** 2 / np.maximum(np.maximum(n_act, 1) * s_tot, 1e-30)
    return img, cf


def apply_tgc(env: np.ndarray, Z: np.ndarray, array_z: float, tgc_db_per_cm: float) -> np.ndarray:
    """Compensación de ganancia con la profundidad (ida y vuelta), como en ``beamforming.bmode``."""
    if not tgc_db_per_cm:
        return env
    depth_cm = np.maximum(Z - array_z, 0.0) * 100.0
    return env * 10 ** (tgc_db_per_cm * depth_cm / 20.0)


def log_compress(env: np.ndarray, dynamic_range_db: float = 50.0) -> np.ndarray:
    """Envolvente en dB respecto a su máximo, recortada a ``-dynamic_range_db``."""
    e = env / (env.max() + 1e-30)
    return 20.0 * np.log10(np.maximum(e, 10 ** (-dynamic_range_db / 20)))
