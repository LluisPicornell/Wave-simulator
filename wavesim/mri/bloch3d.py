"""Simulador de Bloch espacial 3D: isocromatos en los vóxeles de un ``Phantom3D``, pulsos RF selectivos reales,
gradientes en x/y/z, relajación, T2*, ΔB0 de susceptibilidad y desplazamiento químico, con adquisición de k-space.

A diferencia de ``spatial.py`` (2D, estados de desfase exactos), aquí cada isocromato lleva su vector de
magnetización ``(Mx, My, Mz)`` y se integra paso a paso. La secuencia es una lista de pasos (``dt``, B1 complejo,
gradiente, tipo); en cada paso: rotación exacta alrededor del campo efectivo ``(B1x, B1y, Δω + γ G·r)`` y relajación
(T2 transversal, T1 hacia ``M0``). Convención de ``bloch.py``/``spatial.py``: ``dM/dt = M × b``, ``M_xy = Mx + i My``
precesa como ``exp(-i ω t)``, así que ``S(k) = Σ ρ(r) exp(-2πi k·r)`` y la imagen es la FFT inversa.

**Pulso selectivo.** Sinc con ventana de Hamming discretizado en ``n_pulse`` tramos y gradiente de selección
``G = tbw / (γ̄ · espesor · duración)``, seguido de un lóbulo de reenfoque de área ``-G τ / 2``. Los cortes
desplazados se excitan modulando el B1 con ``exp(-i γ G s0 t)`` (portadora a la frecuencia del corte).

**Secuencias.** ``"GRE"`` (spoiled, ``flip_deg``; la destrucción ideal de ``Mxy`` al final del TR) y ``"SE"``
(90°_y – 180°_x, eco CPMG; el 180 es duro por defecto: un 180 selectivo deja un FID en los bordes del corte, ver
``build_sequence``). El estado estacionario de Mz se calcula de forma exacta por vóxel: con ``Mxy = 0`` al
principio de cada TR la evolución de Mz es afín (``Mz' = A Mz + B``); dos pasadas dan ``A`` y ``B`` y el punto fijo.
Sin inversión-recuperación ni saturación grasa (``NotImplementedError``).

**Adquisición.** Cartesiana: lectura en el eje ``readout`` (muestras cada ``dwell = 1/(BW·n)``, con el prefase al
inicio) y una o dos codificaciones de fase por línea. Cada línea de k-space se simula con su propio gradiente de fase
(no se supone linealidad en el desfase), por lo que los artefactos de off-resonance (distorsión, pérdida de señal,
cambio químico) salen de la física. ``mode="slices"``: 2D multicorte (cada corte con su pulso selectivo, cortes
independientes: no se modela el solape de pulsos entre cortes dentro de un TR); ``mode="3d"``: pulso duro y
codificación de fase en dos ejes.

**Muestreo.** Un isocromato por vóxel del fantoma y por especie (agua y grasa de ``FAT_FRACTION`` con
``chemical_shift``). T2' (``n_sub > 1``) se muestrea con cuantiles de una lorentziana de semianchura ``1/T2'``
(exacta en el límite; con 16 cuantiles el FID sale al ~2 % en ``t < 3 T2'``). En los cortes sólo se simulan los
vóxeles a menos de ``reach`` espesores del centro (los lóbulos del sinc más allá son < 1 %).

Memoria: ``(N isocromatos) × (pasos) × 11`` flotantes por bloque de vóxeles en Numba (decenas de kB por hilo) y
``nblock × líneas × muestras`` complejos de salida.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..materials.mri import FAT_FRACTION, FAT_PEAKS, GAMMA_BAR, MRI
from ..phantoms.limb3d import Phantom3D
from .mri3d import MRI3DPhysics, field_map_hz3d
from .sequences import Sequence, resolve
from .spatial import GAMMA, _resolve_backend

__all__ = ["Bloch3DSequence", "build_sequence", "Isochromats3D", "phantom_isochromats3d", "simulate_kspace",
           "reconstruct3d", "Bloch3DImage", "bloch_scan3d", "slice_profile3d"]

#: eje físico -> columna de posiciones y eje del array ``(nz, ny, nx)``
_COL = {"x": 0, "y": 1, "z": 2}
_ARR = {"x": 2, "y": 1, "z": 0}

# tipos de paso
_FREE, _ADC, _PE, _SPOIL = 0, 1, 2, 3


# ----------------------------------------------------------------------------------------------------------
# Secuencia

@dataclass
class Bloch3DSequence:
    """Programa de pasos de un TR más la geometría de la adquisición.

    ``dt``, ``b1`` (rad/s, complejo), ``g`` ``(S, 3)`` (T/m, ejes físicos x, y, z) y ``kind`` describen los pasos;
    ``gpe`` ``(L, 3)`` es el gradiente de los pasos ``_PE`` en cada línea y ``lines`` ``(L, 2)`` los índices de
    fase ``(kp1, kp2)`` de cada línea (en ``-n/2 … n/2-1``). ``n_run``: pasos hasta el final de la lectura (el resto
    es spoil y recuperación hasta TR, sólo para el estado estacionario).
    """

    dt: np.ndarray
    b1: np.ndarray
    g: np.ndarray
    kind: np.ndarray
    gpe: np.ndarray
    lines: np.ndarray
    n_run: int
    n_read: int
    readout: str
    phase: tuple[str, ...]
    fov: dict
    shape: tuple[int, ...]
    te: float
    te_nominal: float
    seq: Sequence
    slice_axis: str | None
    thickness: float
    grad_slice: float


def _rf_shape(n: int, tbw: float) -> np.ndarray:
    t = (np.arange(n) + 0.5) / n - 0.5
    return np.sinc(tbw * t) * (0.54 + 0.46 * np.cos(2 * np.pi * t))


class _Steps:
    def __init__(self):
        self.rows = []

    def add(self, dt, b1=0j, g=(0.0, 0.0, 0.0), kind=_FREE):
        self.rows.append((float(dt), complex(b1), tuple(g), kind))

    def arrays(self):
        dt = np.array([r[0] for r in self.rows])
        b1 = np.array([r[1] for r in self.rows], complex)
        g = np.array([r[2] for r in self.rows], float).reshape(-1, 3)
        kind = np.array([r[3] for r in self.rows], np.int64)
        return dt, b1, g, kind


def build_sequence(seq: Sequence | str, b0: float, *, mode: str = "slices", fov: dict, shape: tuple[int, ...],
                   readout: str = "x", phase: tuple[str, ...] = ("y",), slice_axis: str | None = "z",
                   thickness: float = 5e-3, slice_offset: float = 0.0, bandwidth: float = 300.0, rf_duration=1e-3,
                   tbw: float = 4.0, n_pulse: int = 24, refocus: str = "hard", crusher_cycles: float = 2.0,
                   max_lines: int | None = None) -> Bloch3DSequence:
    """Construye el programa de pasos de una secuencia ``GRE``/``SE`` (TE y TR de ``Sequence`` están en ms).

    ``fov``: dict ``{eje: m}`` de los ejes de lectura y fase; ``shape`` ``(n_read, n_ph1[, n_ph2])``.
    ``slice_axis=None`` usa pulsos duros (3D, o un vóxel). ``slice_offset``: centro del corte (m) a lo largo del eje.
    ``crusher_cycles``: ciclos de desfase de los crushers del 180 a lo largo del espesor (0 = sin crushers).
    ``refocus``: 180° de la SE, ``"hard"`` (duro de 50 µs en todo el volumen: no deja FID) o ``"selective"``
    (selectivo del mismo espesor: el 180 imperfecto de los bordes del corte deja un FID, independiente de
    la fase codificada, que aparece como una línea central en la imagen incluso con crushers; ver rm3d.md).
    ``max_lines``: sólo para pruebas (recorta las líneas de fase centradas).
    """
    seq = resolve(seq, b0)
    if seq.kind not in ("GRE", "SE"):
        raise NotImplementedError(f"el Bloch 3D sólo simula GRE y SE, no {seq.kind}")
    if mode == "3d" and slice_axis is not None:
        raise ValueError("en modo 3d el pulso es duro (slice_axis=None)")
    n_read = shape[0]
    n_ph = shape[1:]
    if len(n_ph) != len(phase):
        raise ValueError("phase y shape no concuerdan")
    dwell = 1.0 / (bandwidth * n_read)
    t_read = n_read * dwell
    tr, te = seq.tr * 1e-3, seq.te * 1e-3
    selective = slice_axis is not None
    trf = rf_duration if selective else 50e-6
    gs = tbw / (GAMMA_BAR * thickness * trf) if selective else 0.0
    gslice = np.zeros(3)
    if selective:
        gslice[_COL[slice_axis]] = gs
    t_pre = t_read / 2 if seq.kind == "GRE" else min(t_read / 2, 1.5e-3)
    g_ro = 1.0 / (GAMMA_BAR * fov[readout] * dwell)
    ro = np.zeros(3)
    ro[_COL[readout]] = 1.0
    # lóbulo de prefase de lectura: área G·T_read/2; en SE va antes del 180 con el mismo signo (el 180 la invierte)
    g_pre = g_ro * (t_read / 2) / t_pre
    fl = np.radians(seq.flip_deg) if seq.kind == "GRE" else np.pi / 2
    shape_rf = _rf_shape(n_pulse, tbw) if selective else np.ones(n_pulse)
    dt_rf = trf / n_pulse
    amp = 1.0 / (shape_rf.sum() * dt_rf)  # B1 en rad/s para girar 1 rad (en resonancia)
    t_rf = (np.arange(n_pulse) + 0.5) * dt_rf - trf / 2

    def pulse(st, flip, axis_phase, center_offset):
        mod = np.exp(-1j * GAMMA * gs * center_offset * t_rf) if selective else 1.0
        b1 = flip * amp * shape_rf * np.exp(1j * axis_phase) * mod
        for b in b1:
            st.add(dt_rf, b, gslice, _FREE)

    st = _Steps()
    pe_sign = 1.0 if seq.kind == "GRE" else -1.0  # el 180 conjuga la fase codificada
    if seq.kind == "GRE":
        pulse(st, fl, 0.0, slice_offset)
        rew = -gslice * (trf / 2) / t_pre
        st.add(t_pre, 0j, rew + g_pre * ro * -1.0, _PE)  # prefase de lectura: signo opuesto a la lectura
        t_used = trf / 2 + t_pre + t_read / 2
        gap = te - t_used
        if gap < -1e-12:
            te = t_used
            gap = 0.0
        if gap > 0:
            st.add(gap)
        te_eff = te
    else:
        pulse(st, fl, np.pi / 2, slice_offset)
        rew = -gslice * (trf / 2) / t_pre
        st.add(t_pre, 0j, rew + g_pre * ro, _PE)
        # crushers (mismo signo a ambos lados del 180: reenfocan el eco y destruyen el FID del 180 imperfecto)
        sel180 = selective and refocus == "selective"
        t_c = 0.5e-3 if (sel180 and crusher_cycles > 0) else 0.0
        g_c = gslice / gs * (crusher_cycles / (GAMMA_BAR * thickness * t_c)) if t_c else np.zeros(3)
        t_180 = trf if sel180 else 50e-6
        gap1 = te / 2 - trf / 2 - t_pre - t_180 / 2 - t_c
        gap2 = te / 2 - t_180 / 2 - t_read / 2 - t_c
        if gap1 < -1e-12 or gap2 < -1e-12:
            te = max(trf + 2 * t_pre + t_180 + 2 * t_c, t_180 + t_read + 2 * t_c)
            gap1 = te / 2 - trf / 2 - t_pre - t_180 / 2 - t_c
            gap2 = te / 2 - t_180 / 2 - t_read / 2 - t_c
        if gap1 > 0:
            st.add(gap1)
        if t_c:
            st.add(t_c, 0j, g_c)
        if sel180:
            pulse(st, np.pi, 0.0, slice_offset)
        else:
            st.add(50e-6, np.pi / 50e-6, (0.0, 0.0, 0.0))
        if t_c:
            st.add(t_c, 0j, g_c)
        if gap2 > 0:
            st.add(gap2)
        te_eff = te
    for _ in range(n_read):
        st.add(dwell, 0j, g_ro * ro, _ADC)
    n_run = len(st.rows)
    # spoil ideal y recuperación hasta TR para el estado estacionario
    used = sum(r[0] for r in st.rows)
    st.add(max(tr - used, 0.0) if tr > used else 1e-6, 0j, (0.0, 0.0, 0.0), _SPOIL)
    dt, b1, g, kind = st.arrays()

    # líneas de fase
    ks = [np.arange(n) - n // 2 for n in n_ph]
    if max_lines is not None:
        ks = [k[np.abs(k) <= max_lines // 2] if i == 0 else k for i, k in enumerate(ks)]
    grids = np.meshgrid(*ks, indexing="ij")
    lines = np.stack([gr.ravel() for gr in grids], axis=1)
    gpe = np.zeros((lines.shape[0], 3))
    for j, ax in enumerate(phase):
        gpe[:, _COL[ax]] = pe_sign * lines[:, j] / (GAMMA_BAR * fov[ax] * t_pre)
    return Bloch3DSequence(dt, b1, g, kind, gpe, lines, n_run, n_read, readout, tuple(phase), dict(fov),
                           tuple(shape), te_eff, seq.te * 1e-3, seq, slice_axis, thickness, gs)


# ----------------------------------------------------------------------------------------------------------
# Isocromatos

@dataclass
class Isochromats3D:
    """``N`` isocromatos: posición ``r`` ``(N, 3)`` (x, y, z; m), ``m0``, ``t1``, ``t2`` (s) y ``dw`` (rad/s)."""

    r: np.ndarray
    m0: np.ndarray
    t1: np.ndarray
    t2: np.ndarray
    dw: np.ndarray

    @property
    def n(self) -> int:
        return self.r.shape[0]


def phantom_isochromats3d(phantom: Phantom3D, b0: float, physics: MRI3DPhysics | None = None, *,
                          weight: float = 1.0, n_sub: int = 1, center: tuple[float, float, float] | None = None,
                          window: tuple[str, float, float] | None = None) -> Isochromats3D:
    """Isocromatos del fantoma: uno por vóxel y por especie (agua; grasa si ``physics.chemical_shift``).

    ``weight``: volumen de la celda entre el volumen de referencia (para que un tejido uniforme dé su PD).
    ``n_sub``: cuantiles de la lorentziana de T2' por isocromato (1 = sin T2'). ``window = (eje, centro, semianchura)``
    descarta los vóxeles fuera de esa banda. ``center``: origen de coordenadas (por defecto, el centro del dominio).
    """
    physics = physics or MRI3DPhysics()
    g = phantom.grid
    x, y, z = g.x, g.y, g.z
    if center is None:
        center = ((x[0] + x[-1]) / 2, (y[0] + y[-1]) / 2, (z[0] + z[-1]) / 2)
    Z, Y, X = np.meshgrid(z - center[2], y - center[1], x - center[0], indexing="ij")
    field = field_map_hz3d(phantom, b0, physics) * 2 * np.pi
    f0 = GAMMA_BAR * b0 * 1e-6
    peaks = FAT_PEAKS[physics.fat_model] if physics.chemical_shift else ((0.0, 1.0),)
    amps = np.array([a for _, a in peaks], float)
    amps /= amps.sum()
    keep = np.ones(g.shape, bool)
    if window is not None:
        ax, c, half = window
        coord = {"x": X, "y": Y, "z": Z}[ax]
        keep = np.abs(coord - c) <= half
    cols = {k: [] for k in ("r", "m0", "t1", "t2", "dw")}
    u = (np.arange(n_sub) + 0.5) / n_sub
    q = np.tan(np.pi * (u - 0.5)) if n_sub > 1 else np.zeros(1)
    for key in phantom.present_tissues():
        pd, t1, t2, _ = MRI[key].at_field(b0)
        sel = (phantom.labels == _label(key)) & keep
        if pd == 0 or not sel.any():
            continue
        r2p = 1e3 / (MRI[key].t2_prime_15 * 1.5 / b0)
        ff = FAT_FRACTION.get(key, 0.0)
        species = [(1.0 - ff, 0.0)] + ([(ff * a, p) for a, p in zip(amps, [p for p, _ in peaks])] if ff > 0 else [])
        if not physics.chemical_shift:
            species = [(1.0, 0.0)]
        pos = np.stack([X[sel], Y[sel], Z[sel]], axis=1)
        for frac, ppm in species:
            if frac == 0:
                continue
            for qj in q:
                n = pos.shape[0]
                cols["r"].append(pos)
                cols["m0"].append(np.full(n, frac * pd * weight / n_sub))
                cols["t1"].append(np.full(n, t1 * 1e-3))
                cols["t2"].append(np.full(n, t2 * 1e-3))
                cols["dw"].append(field[sel] + 2 * np.pi * ppm * f0 + qj * r2p)
    if not cols["r"]:
        raise ValueError("ningún vóxel con señal de RM en la ventana")
    cat = {k: np.concatenate(v) for k, v in cols.items()}
    return Isochromats3D(np.ascontiguousarray(cat["r"]), cat["m0"], cat["t1"], cat["t2"], cat["dw"])


def _label(key: str) -> int:
    from ..phantoms.phantom import TISSUE_INDEX
    return TISSUE_INDEX[key]


# ----------------------------------------------------------------------------------------------------------
# Núcleos: rotación + relajación por paso

def _step_matrix(wx, wy, wz, dt, e1, e2):
    """Matriz 3×3 (por isocromato) de ``D·R``: rotación exacta de ``-|w| dt`` alrededor de ``w`` y relajación."""
    w = np.sqrt(wx * wx + wy * wy + wz * wz)
    th = w * dt
    inv = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), 0.0)
    nx, ny, nz = wx * inv, wy * inv, wz * inv
    c, s = np.cos(th), np.sin(th)
    # M' = M c + (M × n) s + n (n·M)(1-c), con M × n = (My nz - Mz ny, Mz nx - Mx nz, Mx ny - My nx)
    om = 1 - c
    r = np.empty(wx.shape + (3, 3))
    r[..., 0, 0] = c + nx * nx * om
    r[..., 0, 1] = nx * ny * om + nz * s
    r[..., 0, 2] = nx * nz * om - ny * s
    r[..., 1, 0] = nx * ny * om - nz * s
    r[..., 1, 1] = c + ny * ny * om
    r[..., 1, 2] = ny * nz * om + nx * s
    r[..., 2, 0] = nz * nx * om + ny * s
    r[..., 2, 1] = nz * ny * om - nx * s
    r[..., 2, 2] = c + nz * nz * om
    r[..., 0, :] *= e2[..., None]
    r[..., 1, :] *= e2[..., None]
    r[..., 2, :] *= e1[..., None]
    return r


def _fixed_mz_numpy(iso: Isochromats3D, sq: Bloch3DSequence) -> np.ndarray:
    """Mz estacionario al inicio del TR (Mxy = 0 al final del TR, ``Mz' = A Mz + B``)."""
    out = []
    for start in (0.0, 1.0):
        m = np.zeros((iso.n, 3))
        m[:, 2] = start * iso.m0
        for i in range(sq.dt.size):
            m = _advance(m, iso, sq, i, np.zeros(3))
        out.append(m[:, 2])
    b, a1 = out[0], out[1]
    a = (a1 - b) / iso.m0
    return b / (1 - a)


def _advance(m, iso, sq, i, gpe_line):
    """Un paso del programa para todos los isocromatos (numpy). ``m``: ``(N, 3)``."""
    if sq.kind[i] == _SPOIL:
        # el paso de spoil sólo destruye Mxy y deja recuperar Mz durante ``dt``
        m = m.copy()
        m[:, :2] = 0.0
    g = sq.g[i] + (gpe_line if sq.kind[i] == _PE else 0.0)
    b1 = sq.b1[i]
    bz = iso.dw + GAMMA * (iso.r @ g)
    dt = sq.dt[i]
    e1, e2 = np.exp(-dt / iso.t1), np.exp(-dt / iso.t2)
    r = _step_matrix(np.full(iso.n, b1.real), np.full(iso.n, b1.imag), bz, dt, e1, e2)
    m2 = np.einsum("nij,nj->ni", r, m)
    m2[:, 2] += (1 - e1) * iso.m0
    return m2


def _signal_numpy(iso: Isochromats3D, sq: Bloch3DSequence, mz0: np.ndarray) -> np.ndarray:
    nl = sq.gpe.shape[0]
    out = np.zeros((nl, sq.n_read), complex)
    for ln in range(nl):
        m = np.zeros((iso.n, 3))
        m[:, 2] = mz0
        j = 0
        for i in range(sq.n_run):
            if sq.kind[i] == _ADC:
                out[ln, j] = (m[:, 0] + 1j * m[:, 1]).sum()
                j += 1
            m = _advance(m, iso, sq, i, sq.gpe[ln])
    return out


def _make_numba():
    import numba as nb

    @nb.njit(cache=True, fastmath=True)
    def build(v, r, dwv, t1v, t2v, dt, b1r, b1i, g, kind, e_r):
        s = dt.size
        for i in range(s):
            bz = dwv + GAMMA_C * (g[i, 0] * r[0] + g[i, 1] * r[1] + g[i, 2] * r[2])
            wx, wy = b1r[i], b1i[i]
            w = np.sqrt(wx * wx + wy * wy + bz * bz)
            e1 = np.exp(-dt[i] / t1v)
            e2 = np.exp(-dt[i] / t2v)
            if w > 0:
                nx, ny, nz = wx / w, wy / w, bz / w
            else:
                nx, ny, nz = 0.0, 0.0, 1.0
            th = w * dt[i]
            c, sn = np.cos(th), np.sin(th)
            om = 1 - c
            e_r[i, 0] = (c + nx * nx * om) * e2
            e_r[i, 1] = (nx * ny * om + nz * sn) * e2
            e_r[i, 2] = (nx * nz * om - ny * sn) * e2
            e_r[i, 3] = (nx * ny * om - nz * sn) * e2
            e_r[i, 4] = (c + ny * ny * om) * e2
            e_r[i, 5] = (ny * nz * om + nx * sn) * e2
            e_r[i, 6] = (nz * nx * om + ny * sn) * e1
            e_r[i, 7] = (nz * ny * om - nx * sn) * e1
            e_r[i, 8] = (c + nz * nz * om) * e1
            e_r[i, 9] = e1

    @nb.njit(cache=True, fastmath=True)
    def step(mx, my, mz, e_r, i, m0, spoil):
        if spoil:
            mx, my = 0.0, 0.0
        nmx = e_r[i, 0] * mx + e_r[i, 1] * my + e_r[i, 2] * mz
        nmy = e_r[i, 3] * mx + e_r[i, 4] * my + e_r[i, 5] * mz
        nmz = e_r[i, 6] * mx + e_r[i, 7] * my + e_r[i, 8] * mz + (1.0 - e_r[i, 9]) * m0
        return nmx, nmy, nmz

    @nb.njit(parallel=True, cache=True, fastmath=True)
    def run(r, dwv, m0, t1, t2, dt, b1r, b1i, g, kind, gpe, n_run, n_read, mz0, nblock, fixed):
        n = r.shape[0]
        nl = gpe.shape[0]
        s = dt.size
        out = np.zeros((nblock, nl, n_read), np.complex128)
        mzf = np.zeros(n)
        chunk = (n + nblock - 1) // nblock
        for blk in nb.prange(nblock):
            e_r = np.empty((s, 10))
            for v in range(blk * chunk, min(n, (blk + 1) * chunk)):
                build(v, r[v], dwv[v], t1[v], t2[v], dt, b1r, b1i, g, kind, e_r)
                if fixed:
                    res = np.zeros(2)
                    for k in range(2):
                        mx, my, mz = 0.0, 0.0, k * m0[v]
                        for i in range(s):
                            mx, my, mz = step(mx, my, mz, e_r, i, m0[v], kind[i] == 3)
                        res[k] = mz
                    a = (res[1] - res[0]) / m0[v]
                    mzf[v] = res[0] / (1.0 - a)
                    continue
                for ln in range(nl):
                    mx, my, mz = 0.0, 0.0, mz0[v]
                    j = 0
                    for i in range(n_run):
                        if kind[i] == 1:
                            out[blk, ln, j] += mx + 1j * my
                            j += 1
                        if kind[i] == 2:
                            # paso con fase codificada: sólo cambia la rotación en z
                            bz = dwv[v] + GAMMA_C * ((g[i, 0] + gpe[ln, 0]) * r[v, 0] + (g[i, 1] + gpe[ln, 1])
                                                    * r[v, 1] + (g[i, 2] + gpe[ln, 2]) * r[v, 2])
                            th = bz * dt[i]
                            c, sn = np.cos(th), np.sin(th)
                            e2 = np.exp(-dt[i] / t2[v])
                            e1 = e_r[i, 9]
                            nmx = e2 * (c * mx + sn * my)
                            nmy = e2 * (-sn * mx + c * my)
                            mx, my = nmx, nmy
                            mz = e1 * mz + (1.0 - e1) * m0[v]
                        else:
                            mx, my, mz = step(mx, my, mz, e_r, i, m0[v], False)
        return out, mzf

    return run


GAMMA_C = GAMMA
_NUMBA_RUN = None


def _get_numba_run():
    global _NUMBA_RUN
    if _NUMBA_RUN is None:
        _NUMBA_RUN = _make_numba()
    return _NUMBA_RUN


def simulate_kspace(iso: Isochromats3D, sq: Bloch3DSequence, backend: str = "auto") -> np.ndarray:
    """K-space ``(L, n_read)`` de todas las líneas del programa (suma de la señal de los isocromatos)."""
    backend = _resolve_backend(backend)
    if backend == "numpy":
        mz0 = _fixed_mz_numpy(iso, sq)
        return _signal_numpy(iso, sq, mz0)
    run = _get_numba_run()
    nblock = int(min(max(iso.n // 64, 1), 256))
    args = (iso.r, iso.dw, iso.m0, iso.t1, iso.t2, sq.dt, np.ascontiguousarray(sq.b1.real),
            np.ascontiguousarray(sq.b1.imag), sq.g, sq.kind, sq.gpe, sq.n_run, sq.n_read)
    _, mzf = run(*args, np.zeros(iso.n), nblock, True)
    out, _ = run(*args, mzf, nblock, False)
    return out.sum(axis=0)


def reconstruct3d(kspace: np.ndarray) -> np.ndarray:
    """FFT inversa centrada (x = 0 en el índice ``n/2``) de un k-space ``(…, n_read)``."""
    axes = tuple(range(kspace.ndim))
    return np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(kspace, axes=axes), axes=axes), axes=axes)


# ----------------------------------------------------------------------------------------------------------
# Imagen

@dataclass
class Bloch3DImage:
    """Volumen de RM del Bloch 3D: ``volume`` complejo con ejes ``(slice|ph2, ph1, read)`` y metadatos."""

    volume: np.ndarray
    kspace: np.ndarray
    sequence: Bloch3DSequence
    mode: str
    centers: list
    n_isochromats: int
    timings: dict = field(default_factory=dict)

    @property
    def magnitude(self) -> np.ndarray:
        return np.abs(self.volume)


def bloch_scan3d(phantom: Phantom3D, sequence: Sequence | str = "GRE", b0: float = 1.5, *, mode: str = "slices",
                 matrix: tuple[int, int] = (32, 32), n_slices: int = 3, thickness: float = 5e-3,
                 slice_gap: float = 0.0, slice_axis: str = "z", readout: str = "x", phase: str = "y",
                 bandwidth: float = 300.0, physics: MRI3DPhysics | None = None, n_sub: int = 1,
                 reach: float = 2.5, fov: tuple[float, float] | None = None, max_lines: int | None = None,
                 refocus: str = "hard", backend: str = "auto") -> Bloch3DImage:
    """Adquisición de Bloch 3D del fantoma.

    ``mode="slices"``: ``n_slices`` cortes de ``thickness`` perpendiculares a ``slice_axis`` (centrados en el
    fantoma, separados ``thickness (1 + slice_gap)``) y matriz ``(n_phase, n_read)``; el volumen resultante es
    ``(n_slices, n_phase, n_read)``. ``mode="3d"``: ``matrix = (n_ph2, n_ph1, n_read)`` con pulso duro, fase en los dos
    ejes que no son la lectura (``phase`` y el restante). ``fov = (fov_phase, fov_read)`` en m (por defecto el
    fantoma entero). ``refocus``: pulso de 180° de la SE por cortes, ``"hard"`` (duro, recomendado) o ``"selective"``
    (ver ``build_sequence``). El volumen está en las unidades de PD (un tejido uniforme da ~ ``tissue_signal``).
    """
    t0 = time.perf_counter()
    physics = physics or MRI3DPhysics()
    g = phantom.grid
    extent = {"x": g.nx * g.dx, "y": g.ny * g.dx, "z": g.nz * g.dx}
    if mode == "slices":
        ph = (phase,)
        shape = (matrix[1], matrix[0])
        fov_d = {readout: extent[readout] if fov is None else fov[1], phase: extent[phase] if fov is None else fov[0]}
        pix = {readout: fov_d[readout] / shape[0], phase: fov_d[phase] / shape[1]}
        weight = g.dx**3 / (pix[readout] * pix[phase] * thickness)
    else:
        rest = [a for a in "xyz" if a != readout]
        ph = (phase, [a for a in rest if a != phase][0])
        shape = (matrix[2], matrix[1], matrix[0])
        fov_d = {readout: extent[readout], ph[0]: extent[ph[0]], ph[1]: extent[ph[1]]}
        weight = g.dx**3 / (fov_d[readout] / shape[0] * fov_d[ph[0]] / shape[1] * fov_d[ph[1]] / shape[2])
    center = ((g.x[0] + g.x[-1]) / 2, (g.y[0] + g.y[-1]) / 2, (g.z[0] + g.z[-1]) / 2)
    # el píxel p de la imagen centrada cae en (p - n/2)·pix: se desplaza medio píxel para que coincida con el vóxel
    shift = {a: 0.0 for a in "xyz"}
    for a, n in zip((readout,) + ph, shape):
        shift[a] = fov_d[a] / n / 2
    centers_s = []
    if mode == "slices":
        centers_s = [(i - (n_slices - 1) / 2) * thickness * (1 + slice_gap) for i in range(n_slices)]
    t_build = time.perf_counter()
    vols, ks = [], []
    n_iso = 0
    if mode == "slices":
        for c in centers_s:
            sq = build_sequence(sequence, b0, mode="slices", fov=fov_d, shape=shape, readout=readout, phase=ph,
                                slice_axis=slice_axis, thickness=thickness, slice_offset=c, bandwidth=bandwidth,
                                refocus=refocus, max_lines=max_lines)
            try:
                iso = phantom_isochromats3d(phantom, b0, physics, weight=weight, n_sub=n_sub, center=center,
                                            window=(slice_axis, c, reach * thickness))
            except ValueError:  # corte sin ningún tejido con señal (aire): imagen vacía
                ks.append(np.zeros((shape[1], shape[0]), complex))
                vols.append(np.zeros((shape[1], shape[0]), complex))
                continue
            iso.r = np.ascontiguousarray(iso.r - np.array([shift["x"], shift["y"], shift["z"]]))
            n_iso += iso.n
            k = simulate_kspace(iso, sq, backend)
            k = k.reshape(shape[1], shape[0])
            ks.append(k)
            vols.append(reconstruct3d(k))
    else:
        sq = build_sequence(sequence, b0, mode="3d", fov=fov_d, shape=shape, readout=readout, phase=ph,
                            slice_axis=None, bandwidth=bandwidth, max_lines=max_lines)
        iso = phantom_isochromats3d(phantom, b0, physics, weight=weight, n_sub=n_sub, center=center)
        iso.r = np.ascontiguousarray(iso.r - np.array([shift["x"], shift["y"], shift["z"]]))
        n_iso = iso.n
        k = simulate_kspace(iso, sq, backend).reshape(shape[1], shape[2], shape[0]).transpose(1, 0, 2)
        ks.append(k)
        vols.append(reconstruct3d(k))
    t1 = time.perf_counter()
    return Bloch3DImage(np.stack(vols) if mode == "slices" else vols[0], np.stack(ks) if mode == "slices" else ks[0],
                        sq, mode, centers_s, n_iso, {"construccion": t_build - t0, "simulacion": t1 - t_build,
                                                     "total": t1 - t0})


def slice_profile3d(thickness: float = 5e-3, flip: float = np.pi / 2, n: int = 241, extent: float = 4.0,
                    tbw: float = 4.0, duration: float = 1e-3, n_pulse: int = 24, backend: str = "auto"):
    """Perfil de corte ``|M_xy(s)|`` del motor 3D (un isocromato por posición ``s`` tras el reenfoque)."""
    s = np.linspace(-extent * thickness, extent * thickness, n)
    r = np.zeros((n, 3))
    r[:, 2] = s
    iso = Isochromats3D(r, np.ones(n), np.full(n, 10.0), np.full(n, 10.0), np.zeros(n))
    shape_rf = _rf_shape(n_pulse, tbw)
    dt = duration / n_pulse
    gs = tbw / (GAMMA_BAR * thickness * duration)
    amp = flip / (shape_rf.sum() * dt)
    steps = _Steps()
    for v in shape_rf * amp:
        steps.add(dt, v, (0.0, 0.0, gs), _FREE)
    steps.add(duration / 2, 0j, (0.0, 0.0, -gs), _FREE)
    d, b1, g, kind = steps.arrays()
    m = np.zeros((n, 3))
    m[:, 2] = 1.0
    sq = Bloch3DSequence(d, b1, g, kind, np.zeros((1, 3)), np.zeros((1, 2)), d.size, 1, "x", (), {}, (), 0.0, 0.0,
                         resolve("GRE", 1.5), "z", thickness, gs)
    del backend
    for i in range(d.size):
        m = _advance(m, iso, sq, i, np.zeros(3))
    return s, np.hypot(m[:, 0], m[:, 1])
