"""Captura de matriz completa (FMC) en 3D: cada elemento de una sonda 3D emite solo y todos reciben.

Equivalente 3D de ``fmc.py``. Por linealidad, de una FMC se reconstruye sin
volver a simular cualquier emisión simultánea con retardos (onda plana con
azimut y elevación, focalizada) sumando las emisiones de un elemento
retardadas (``fmc.synthesize_rf``, que se reutiliza tal cual: sólo usa
``rf``, ``tx_elements`` y ``dt``) y cualquier STA de un subconjunto de
emisores y receptores (``sta_image_3d``). El aviso sobre el ruido electrónico
de ``fmc.py`` vale igual: el ruido se añade después de sintetizar cada disparo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..core.signals import analytic_signal
from ..phantoms.limb3d import Phantom3D
from .elastic3d import ElasticMedium3D, ElasticSolver3D, elastic_medium_3d
from .fmc import FMCData
from .transducer import window_function
from .transducer3d import LinearArray3D, MatrixArray


@dataclass
class FMCData3D(FMCData):
    """``FMCData`` con las posiciones 3D de los elementos (``positions``: ``(n_el, 3)``).

    ``element_x`` y ``array_z`` (los del 2D) se rellenan con la x y la z de los
    elementos para que las funciones de ``fmc.py`` que sólo los usan sigan
    valiendo; las que dependen de la distancia entre elementos tienen aquí su
    versión 3D (``blank_direct_3d``).
    """

    positions: np.ndarray | None = None
    lens_offset: float = 0.0  # ``probe.tx_offset``: retardo de la fila central de la lente

    def save(self, path) -> None:
        np.savez_compressed(path, rf=self.rf, t=self.t, tx_elements=self.tx_elements, positions=self.positions,
                            scalars=np.array([self.t_peak, self.pulse_length, self.elapsed_s, self.lens_offset]))

    @classmethod
    def load(cls, path) -> FMCData3D:
        d = np.load(path)
        tp, pl, el, lo = d["scalars"]
        pos = d["positions"]
        return cls(d["rf"], d["t"], d["tx_elements"], pos[:, 0].copy(), float(pos[0, 2]), float(tp), float(pl),
                   float(el), pos, float(lo))


def acquire_fmc_3d(phantom: Phantom3D, probe: LinearArray3D | MatrixArray, f0: float, tx_elements=None,
                   t_end: float | None = None, npml: int | tuple[int, int, int] = 10,
                   medium: ElasticMedium3D | None = None, n_mechanisms: int = 2, anisotropic_bone: bool = False,
                   decimate: int = 1, dt: float | None = None, progress: bool = False) -> FMCData3D:
    """Una simulación ``ElasticSolver3D`` por elemento emisor de ``tx_elements`` (por defecto, todos).

    ``rf[k, j]``: señal del elemento ``j`` (``probe.element_rf``: lente
    deshecha y filtro de recepción) cuando emite ``tx_elements[k]``, sin borrar
    la onda directa. ``t_end``: por defecto, ida y vuelta hasta el fondo útil y
    al elemento más lejano a 1400 m/s (como ``fmc.acquire_fmc``).
    """
    g = phantom.grid
    tx_elements = np.arange(probe.n_elements) if tx_elements is None else np.asarray(tx_elements)
    nz_pml = npml if np.isscalar(npml) else npml[0]
    if t_end is None:
        depth = g.z0 + g.nz * g.dx - nz_pml * g.dx - probe.z
        t_end = probe.pulse_peak_time + probe.pulse_length + (depth + np.hypot(depth, probe.aperture)) / 1400.0
    if medium is None:
        medium = elastic_medium_3d(phantom, f0, n_mechanisms, True, anisotropic_bone)
    rf, t, elapsed = None, None, 0.0
    t0 = time.time()
    for k, e in enumerate(tx_elements):
        solver = ElasticSolver3D(phantom, f0, npml=npml, n_mechanisms=n_mechanisms, medium=medium, dt=dt)
        nt = int(np.ceil(t_end / solver.dt))
        tt = solver.time_axis(nt)
        solver.add_source(probe.single_element_source(g, tt, int(e)))
        solver.add_receiver("rf", probe.receiver(g))
        res = solver.run(nt)
        tr = probe.element_rf(res.traces["rf"], solver.dt)[:, ::decimate]
        if rf is None:
            t = tt[::decimate]
            rf = np.zeros((tx_elements.size, probe.n_elements, t.size), np.float32)
        rf[k] = tr
        elapsed += res.elapsed_s
        if progress:
            print(f"  FMC 3D emisión {k + 1}/{tx_elements.size} ({time.time() - t0:.0f} s)", flush=True)
    pos = probe.positions
    return FMCData3D(rf, t, tx_elements, pos[:, 0].copy(), probe.z, probe.pulse_peak_time, probe.pulse_length,
                     elapsed, pos, probe.tx_offset)


def blank_direct_3d(fmc: FMCData3D, c0: float = 1540.0, extra: float | None = None) -> np.ndarray:
    """Copia de las trazas con la onda directa entre elementos borrada (``fmc.blank_direct`` con distancias 3D)."""
    extra = 0.6 * fmc.pulse_length if extra is None else extra
    pt = fmc.positions[fmc.tx_elements]
    dist = np.linalg.norm(pt[:, None, :] - fmc.positions[None, :, :], axis=2)
    lim = dist / c0 + fmc.t_peak + fmc.lens_offset + extra
    rf = fmc.rf.copy()
    rf[fmc.t[None, None, :] < lim[:, :, None]] = 0.0
    return rf


def element_weights_3d(positions: np.ndarray, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, f_number: float = 1.0,
                       window: str = "rect", elevation: bool = True) -> np.ndarray:
    """Apertura angular de cada elemento: ``|x − x_e| ≤ (z − z_e)/(2F#)`` (y lo mismo en y si ``elevation``)."""
    out = np.empty((positions.shape[0], *X.shape))
    for e, (xe, ye, ze) in enumerate(positions):
        half = np.maximum(Z - ze, 1e-6) / (2.0 * f_number)
        w = window_function(np.abs(X - xe) / half, window)
        if elevation:
            w = w * window_function(np.abs(Y - ye) / half, window)
        out[e] = w
    return out


def sta_image_3d(rf: np.ndarray, fmc: FMCData3D, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, c0: float = 1540.0,
                 tx: np.ndarray | None = None, rx: np.ndarray | None = None, f_number: float = 1.0,
                 window: str = "rect", elevation: bool = True, coherence: bool = False):
    """Imagen STA (DAS, compleja) de los emisores ``tx`` (índices de la FMC) y receptores ``rx`` en ``(X, Y, Z)``.

    Suma ``Σ_k Σ_j w_k w_j · s_kj(t_peak + τ_k + τ_j)`` con la apertura angular
    de los dos elementos (``element_weights_3d``), como ``fmc.delayed_pairs`` +
    ``fmc.pair_image`` en 2D pero sin guardar el cubo de pares (en 3D no cabe).
    Con ``coherence`` devuelve también el factor de coherencia sobre los
    receptores (canal ``j`` sumado sobre los emisores, como ``fmc.pair_coherence``).
    """
    X, Y, Z = (np.asarray(a, float) for a in (X, Y, Z))
    tx = np.arange(fmc.tx_elements.size) if tx is None else np.asarray(tx)
    rx = np.arange(fmc.positions.shape[0]) if rx is None else np.asarray(rx)
    iq = analytic_signal(np.asarray(rf, float), axis=-1)
    t, dt, nt = fmc.t, fmc.dt, fmc.t.size
    pos_t = fmc.positions[fmc.tx_elements[tx]]
    pos_r = fmc.positions[rx]

    def tof(p):
        return np.sqrt((X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - p[2]) ** 2) / c0

    tof_t = [tof(p) for p in pos_t]
    w_t = element_weights_3d(pos_t, X, Y, Z, f_number, window, elevation)
    w_r = element_weights_3d(pos_r, X, Y, Z, f_number, window, elevation)
    img = np.zeros(X.shape, complex)
    if coherence:
        s2 = np.zeros(X.shape)
        n_act = np.zeros(X.shape)
    t_base = fmc.t_peak + fmc.lens_offset - t[0]
    for jr, j in enumerate(rx):
        tof_r = tof(pos_r[jr])
        ch = np.zeros(X.shape, complex)
        for kt, k in enumerate(tx):
            w = w_t[kt] * w_r[jr]
            if not np.any(w):
                continue
            idx = (t_base + tof_t[kt] + tof_r) / dt
            i0 = np.floor(idx).astype(np.int64)
            frac = idx - i0
            valid = (i0 >= 0) & (i0 < nt - 1)
            i0 = np.clip(i0, 0, nt - 2)
            s = iq[k, j, i0] * (1 - frac) + iq[k, j, i0 + 1] * frac
            ch += np.where(valid, w * s, 0.0)
        img += ch
        if coherence:
            act = np.abs(ch) > 0
            s2 += np.abs(ch) ** 2
            n_act += act
    if not coherence:
        return img
    return img, np.abs(img) ** 2 / np.maximum(np.maximum(n_act, 1) * s2, 1e-30)
