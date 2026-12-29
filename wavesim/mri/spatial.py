"""Simulador de Bloch espacial: isocromatos en el corte y secuencia como lista de eventos.

Cada celda del fantoma aporta uno o varios **isocromatos** (agua y grasa de
cada tejido) en su centro, con su PD, T1, T2, T2' y frecuencia propia. Un
vóxel de la imagen contiene varias celdas, de modo que el desfase entre
ellas (por un campo B0 no uniforme o por la mezcla de agua y grasa) se
produce solo al sumar la señal, como en KomaMRI o JEMRIS.

**Secuencia por eventos.** Un TR es una lista de eventos (``RF``, ``Free``,
``ADC``, ``Spoil``, ``SpectralSat``). Entre eventos la evolución se aplica
de forma exacta, sin integrar paso a paso:

- un pulso duro es una rotación instantánea exacta; uno con forma se
  compone segmento a segmento (rotación exacta alrededor del campo efectivo
  ``(B1x, B1y, Δω/γ)`` de cada tramo constante);
- la precesión libre es una rotación alrededor de z por la fase acumulada y
  la relajación, dos exponenciales. Un lóbulo de gradiente sólo cambia la
  fase por su área (rotación en z y relajación conmutan), así que ``Free``
  lleva el momento de gradiente y no su forma;
- la lectura (``ADC``) con gradiente constante: la muestra ``k`` es
  ``sum_j c_j M_j z_j**k`` con ``z_j = exp(-(i w_j + 1/T2) dt)``.

**Desfase microscópico (T2').** La dispersión de frecuencias dentro de cada
celda (estructura no resuelta) se modela con una distribución lorentziana
de semianchura ``1/T2'`` *de forma exacta*, sin muestrearla con
isocromatos: la magnetización de la celda, en función del desvío ``δ`` de
frecuencia, es una suma finita de "estados de desfase"
``M_xy(δ) = sum_τ F_τ exp(-i δ τ)`` (``τ`` = tiempo neto de desfase; un
pulso de 180° lo cambia de signo), y la media lorentziana de cada término es
``F_τ exp(-|τ|/T2')``. Es la teoría de grafos de fase (EPG) con tiempos
arbitrarios; con pulsos duros el resultado es exacto para cualquier ángulo.
Una lorentziana muestreada con isocromatos necesita cientos por celda para
llegar al 1 % (su FID tiene un pico en t = 0; ver ``docs/validacion/rm.md``).

**Estado estacionario exacto.** Con destrucción ideal de la coherencia
transversal al final del TR (``Spoil``), el Mz al principio de un TR es
función afín del anterior, ``Mz' = A Mz + B``; dos simulaciones del TR dan
``A`` y ``B`` y el punto fijo ``B / (1 - A)`` es el estado estacionario
exacto (sin TR de preparación). Como la codificación de fase se aplica
después del último pulso, todas las líneas parten del mismo estado salvo la
fase ``exp(-i k_y y)``: el k-space completo sale de **una** lectura por
isocromato agrupada por filas de la codificación de fase (modo
``"steady"``). El modo ``"events"`` simula TR a TR y línea a línea (con
transitorio si se pide), y sirve para comprobar el primero.

**Artefactos** (``BlochPhysics``; ``bloch_scan`` los incluye todos por
defecto): desplazamiento químico de la grasa (uno o seis picos) en la
dirección de lectura, ``Δf / BW`` píxeles; campo ΔB0 de la susceptibilidad
de los tejidos (``susceptibility.py``), que distorsiona la lectura y, al
sumar las celdas de un vóxel, hace perder señal en GRE (no en espín-eco,
que lo reenfoca) y deja grasa sin saturar en la saturación espectral;
sensibilidad de recepción no uniforme y ruido gaussiano complejo en el
k-space.

Convenciones: SI (s, T, m, rad/s); ``M_xy = Mx + i My`` precesa como
``exp(-i w t)`` (γ > 0, ``dM/dt = γ M × B``), como ``bloch.py``. Los
tiempos de ``Sequence`` siguen en ms.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..core.morphology import parabolic_profile
from ..materials import porous
from ..materials.mri import FAT_FRACTION, FAT_PEAKS, GAMMA_BAR, MRI
from ..phantoms.phantom import TISSUE_INDEX, Phantom
from .dynamics import Flow, Motion, inflow_magnetization, velocity_from_phase
from .imaging import MRIImage
from .sequences import Sequence, resolve, tissue_signal, unweighted

#: Razón giromagnética del protón (rad/(s·T)).
GAMMA = 2.0 * np.pi * GAMMA_BAR

#: Resolución con la que se identifican los tiempos de desfase de los estados (s).
_TAU_RES = 1e-12

#: Banda (ppm respecto al agua) del pulso de saturación grasa espectral ideal:
#: cubre los picos de -3.8, -3.4 y -2.6 ppm de la grasa, no el agua.
FAT_SAT_BAND_PPM = (-4.4, -2.4)

#: Desplazamiento químico de la grasa que ve el pulso de saturación (ppm).
FAT_PPM = -3.4


def _resolve_backend(backend: str) -> str:
    """``"auto"`` → Numba si está instalado; ``"numba"`` lo exige; ``"numpy"`` nunca lo usa."""
    if backend not in ("auto", "numpy", "numba"):
        raise ValueError(f"backend desconocido '{backend}' (use 'auto', 'numpy' o 'numba')")
    if backend == "numpy":
        return "numpy"
    try:
        import numba  # noqa: F401
    except ImportError:
        if backend == "numba":
            raise ImportError(
                "El backend 'numba' requiere Numba: instálalo con `pip install wavesim[fast]` "
                "o usa backend='numpy'."
            ) from None
        return "numpy"
    return "numba"


# --------------------------------------------------------------------------
# Eventos de la secuencia
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RF:
    """Pulso de radiofrecuencia: ``flip`` (rad) alrededor de un eje del plano transversal a ``phase`` (rad) de x.

    ``duration = 0``: pulso duro (rotación instantánea exacta). Con
    ``duration > 0`` es un pulso de duración finita con forma ``shape``
    (muestras complejas equiespaciadas de B1, en unidades arbitrarias; por
    defecto rectangular), escalado para girar ``flip`` en resonancia; ``gx``,
    ``gz``, ``gy`` (T/m) son gradientes durante el pulso, y ``center``, el ``y``
    (m) que excita sin desvío. Cada tramo se aplica como rotación exacta
    alrededor de su campo efectivo (incluido el desvío de frecuencia de cada isocromato); la relajación y el
    desfase lorentziano microscópico se aplican medio antes y medio después
    del pulso, con un error proporcional a ``duración/T2``: un 0.3 % en un
    pulso de 90° de 3 ms con T2 = 50 ms, y un 1.2 % con T2 = 10 ms.
    """

    flip: float
    phase: float = 0.0
    duration: float = 0.0
    shape: np.ndarray | None = field(default=None, compare=False)
    gx: float = 0.0
    gz: float = 0.0
    gy: float = 0.0
    center: float = 0.0


@dataclass(frozen=True)
class SpectralSat:
    """Pulso espectralmente selectivo ideal: gira ``flip`` sólo los isocromatos con frecuencia en ``[f_lo, f_hi]`` Hz.

    La frecuencia es ``Isochromats.sel_dw`` (desplazamiento químico + ΔB0),
    así que un B0 no uniforme deja grasa sin saturar y satura agua, como en
    la realidad. Se suele seguir de ``Spoil``.
    """

    flip: float
    f_lo: float
    f_hi: float


@dataclass(frozen=True)
class Free:
    """Precesión libre durante ``duration`` (s) con un momento de gradiente ``(area_x, area_z, area_y)`` (T·s/m)."""

    duration: float
    area_x: float = 0.0
    area_z: float = 0.0
    area_y: float = 0.0


@dataclass(frozen=True)
class ADC:
    """Lectura de ``n`` muestras separadas ``dwell`` (s) con gradiente constante ``(gx, gz)`` (T/m).

    La muestra ``k`` se toma en ``t0 + k·dwell``; al acabar, el estado está en ``t0 + n·dwell``.
    """

    n: int
    dwell: float
    gx: float = 0.0
    gz: float = 0.0

    @property
    def duration(self) -> float:
        return self.n * self.dwell


@dataclass(frozen=True)
class Spoil:
    """Destrucción ideal de la coherencia: anula la magnetización transversal y los Mz con desfase.

    Es la hipótesis de las ecuaciones de señal de ``sequences.py`` (spoiling
    perfecto); en un equipo la producen gradientes de destrucción y la
    fase de RF variable.
    """


@dataclass(frozen=True)
class EchoOnly:
    """Detrás de un pulso de 180°: deja sólo la magnetización que ese pulso reenfoca.

    Es lo que hacen los dos desfasadores que lo rodean. Un pulso con forma no gira 180° en los bordes del corte, y sin
    ellos la magnetización que no invierte, y la que tumba él mismo, se sumarían al eco.
    """


# --------------------------------------------------------------------------
# Isocromatos
# --------------------------------------------------------------------------
@dataclass
class Isochromats:
    """Conjunto de ``N`` isocromatos (todos los campos se convierten a vectores de longitud ``N``).

    - ``x``, ``z``, ``y``: posición (m); ``m0``: magnetización de equilibrio (puede
      ser negativa: los pesos de la mezcla porosa lineal lo son a veces);
    - ``t1``, ``t2`` (s); ``r2p = 1/T2'`` (1/s) del desfase lorentziano
      microscópico (0 = sin desfase);
    - ``dw``: desvío de frecuencia (rad/s) que se aplica en la precesión;
    - ``sel_dw``: frecuencia que ve un pulso espectralmente selectivo (rad/s;
      por defecto ``dw``);
    - ``coil``: sensibilidad compleja de recepción (B1-); ``b1``: escala de
      la amplitud de transmisión (B1+);
    - ``blood``: en la sangre, que se mueve (``dynamics.Flow``), la parte de la velocidad del eje que lleva cada uno en
      un perfil parabólico; 0 en lo demás.
    """

    x: np.ndarray
    z: np.ndarray
    m0: np.ndarray
    t1: np.ndarray
    t2: np.ndarray
    r2p: np.ndarray | float = 0.0
    dw: np.ndarray | float = 0.0
    sel_dw: np.ndarray | float | None = None
    coil: np.ndarray | complex = 1.0
    b1: np.ndarray | float = 1.0
    y: np.ndarray | float = 0.0
    blood: np.ndarray | float = 0.0

    def __post_init__(self):
        self.x = np.ascontiguousarray(np.asarray(self.x, dtype=float).ravel())
        n = self.x.size

        def vec(v, dtype=float):
            # Copia propia y escribible (broadcast_to devuelve una vista de sólo lectura)
            v = np.asarray(v, dtype=dtype)
            return np.array(np.broadcast_to(v.ravel() if v.ndim else v, (n,)), dtype=dtype)

        self.z, self.m0, self.t1, self.t2 = (vec(v) for v in (self.z, self.m0, self.t1, self.t2))
        self.r2p, self.dw, self.b1, self.y = vec(self.r2p), vec(self.dw), vec(self.b1), vec(self.y)
        self.sel_dw = self.dw.copy() if self.sel_dw is None else vec(self.sel_dw)
        self.coil = vec(self.coil, complex)
        self.blood = vec(self.blood)

    @property
    def n(self) -> int:
        return self.x.size

    @property
    def uniform_b1(self) -> bool:
        return bool(np.all(self.b1 == 1.0))


class _State:
    """Estados de desfase: ``M_xy(δ) = sum F_τ e^{-iδτ}`` y ``Mz(δ) = sum Z_τ e^{-iδτ}`` (``Z_-τ = conj Z_τ``)."""

    __slots__ = ("tf", "f", "tz", "z")

    def __init__(self, tf, f, tz, z):
        self.tf, self.f, self.tz, self.z = tf, f, tz, z

    @classmethod
    def longitudinal(cls, mz: np.ndarray) -> "_State":
        mz = np.asarray(mz, dtype=complex)
        return cls(np.zeros(0), np.zeros((0, mz.size), complex), np.zeros(1), mz[None, :].copy())

    def copy(self) -> "_State":
        return _State(self.tf.copy(), self.f.copy(), self.tz.copy(), self.z.copy())

    def mz(self) -> np.ndarray:
        """Mz de la celda (media sobre la distribución microscópica: sólo cuenta ``Z_0``)."""
        i0 = np.flatnonzero(_key(self.tz) == 0)
        return self.z[i0[0]].real.copy() if i0.size else np.zeros(self.z.shape[1])


def _key(t) -> np.ndarray:
    return np.round(np.asarray(t, dtype=float) / _TAU_RES).astype(np.int64)


def _rotation(ux, uy, uz, angle) -> np.ndarray:
    """Matriz ``(..., 3, 3)`` de la rotación de Bloch (γ > 0) de ángulo ``angle`` alrededor de ``u``.

    ``dM/dt = γ M × B`` gira M en sentido horario visto desde la punta de B:
    es la rotación de Rodrigues de ángulo ``-angle``. Con ``u = x`` y 90°,
    ``Mz = 1`` pasa a ``My = 1`` (la convención de ``bloch.rotate_x``).
    """
    ux, uy, uz, angle = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (ux, uy, uz, angle)))
    c, s = np.cos(angle), np.sin(angle)
    k = 1.0 - c
    r = np.empty(angle.shape + (3, 3))
    r[..., 0, 0] = c + k * ux * ux
    r[..., 0, 1] = k * ux * uy + s * uz
    r[..., 0, 2] = k * ux * uz - s * uy
    r[..., 1, 0] = k * uy * ux - s * uz
    r[..., 1, 1] = c + k * uy * uy
    r[..., 1, 2] = k * uy * uz + s * ux
    r[..., 2, 0] = k * uz * ux + s * uy
    r[..., 2, 1] = k * uz * uy - s * ux
    r[..., 2, 2] = c + k * uz * uz
    return r


def _coefficients(r: np.ndarray):
    """Acción de la rotación ``r`` sobre ``(M+, M-, Mz)``.

    ``M+' = a M+ + b M- + g Mz`` y ``Mz' = d M+ + d* M- + r22 Mz``.
    """
    p0 = r[..., 0, 0] + 1j * r[..., 1, 0]
    p1 = r[..., 0, 1] + 1j * r[..., 1, 1]
    a = 0.5 * (p0 - 1j * p1)
    b = 0.5 * (p0 + 1j * p1)
    g = r[..., 0, 2] + 1j * r[..., 1, 2]
    d = 0.5 * (r[..., 2, 0] - 1j * r[..., 2, 1])
    return a, b, g, d, r[..., 2, 2]


def _apply_rotation(st: _State, coefs, tol: float) -> None:
    """Aplica una rotación instantánea a todos los estados de desfase.

    ``M-(δ) = conj M+(δ)`` tiene los coeficientes ``conj F_{-τ}``: el pulso
    mezcla el estado ``τ`` con el ``-τ`` (así reenfoca un 180°).
    """
    a, b, g, d, r22 = coefs
    n = st.z.shape[1]
    kf, kz = _key(st.tf), _key(st.tz)
    keys = np.unique(np.concatenate([kf, -kf, kz]))
    m = keys.size
    f_tau = np.zeros((m, n), complex)
    f_neg = np.zeros((m, n), complex)
    z_tau = np.zeros((m, n), complex)
    if kf.size:
        f_tau[np.searchsorted(keys, kf)] = st.f
        f_neg[np.searchsorted(keys, -kf)] = np.conj(st.f)
    z_tau[np.searchsorted(keys, kz)] = st.z
    f_new = a * f_tau + b * f_neg + g * z_tau
    z_new = d * f_tau + np.conj(d) * f_neg + r22 * z_tau
    taus = keys * _TAU_RES
    keep_f = np.abs(f_new).max(axis=1, initial=0.0) > tol
    keep_z = (np.abs(z_new).max(axis=1, initial=0.0) > tol) | (keys == 0)
    st.tf, st.f = taus[keep_f], f_new[keep_f]
    st.tz, st.z = taus[keep_z], z_new[keep_z]


def _hard_coefficients(iso: Isochromats, flip: float, phase: float):
    ux, uy = np.cos(phase), np.sin(phase)
    angle = flip if iso.uniform_b1 else flip * iso.b1
    return _coefficients(_rotation(ux, uy, 0.0, angle))


_TABLE_STEP = 0.01  # rad entre dos puntos de la tabla
_PAGE = 1024  # puntos de cada página


def _shaped_coefficients(iso: Isochromats, ev: RF):
    """Rotación de un pulso con forma: depende sólo de la frecuencia (y de B1), así que con muchos isocromatos y B1
    uniforme se interpola en una tabla con un punto cada 0.01 rad de fase (error de 1e-5)."""
    wz = iso.dw + GAMMA * (ev.gx * iso.x + ev.gz * iso.z + ev.gy * (iso.y - ev.center))
    if iso.uniform_b1 and iso.n:
        step = _TABLE_STEP / ev.duration
        low, high = float(wz.min()) / step, float(wz.max()) / step
        if high - low + 2 < iso.n:
            first, last = math.floor(low / _PAGE), math.floor((high + 1) / _PAGE)
            shape = None if ev.shape is None else np.asarray(ev.shape, complex).tobytes()
            pages = [_rotation_page(ev.flip, ev.phase, ev.duration, shape, k) for k in range(first, last + 1)]
            at = np.arange(first * _PAGE, (last + 1) * _PAGE) * step
            return [np.interp(wz, at, np.concatenate(c)) for c in zip(*pages)]
    return _pulse_rotation(ev, wz, iso.b1)


@lru_cache(maxsize=256)
def _rotation_page(flip: float, phase: float, duration: float, shape: bytes | None, page: int):
    """Un trozo de la tabla de ``_shaped_coefficients``: los cortes de un mismo cálculo se reparten unas pocas páginas,
    y hacer una cuesta más que usarla."""
    at = np.arange(page * _PAGE, (page + 1) * _PAGE) * _TABLE_STEP / duration
    return _pulse_rotation(RF(flip, phase, duration, None if shape is None else np.frombuffer(shape, complex)), at, 1.0)


def _pulse_rotation(ev: RF, wz: np.ndarray, b1: np.ndarray | float):
    shape = np.asarray(ev.shape if ev.shape is not None else [1.0], dtype=complex).ravel()
    dt = ev.duration / shape.size
    area = shape.sum()
    if abs(area) == 0:
        raise ValueError("la forma del pulso tiene área nula: no se puede escalar a un ángulo")
    w1 = ev.flip * shape / (dt * abs(area)) * np.exp(1j * ev.phase) * (np.conj(area) / abs(area))
    r = np.broadcast_to(np.eye(3), (wz.size, 3, 3)).copy()
    for w in w1:
        bx, by = w.real * b1, w.imag * b1
        norm = np.sqrt(bx * bx + by * by + wz * wz)
        safe = np.where(norm > 0, norm, 1.0)
        rm = _rotation(bx / safe, by / safe, np.where(norm > 0, wz / safe, 1.0), norm * dt)
        r = np.matmul(rm, r)
    return _coefficients(r)


def _free(st: _State, iso: Isochromats, duration: float, area_x: float = 0.0, area_z: float = 0.0,
          area_y: float = 0.0, precess: bool = True) -> None:
    """Precesión libre exacta: fase ``dw·t + γ (A_x x + A_z z)``, relajación T2 y recuperación T1."""
    if duration < 0:
        raise ValueError(f"duración negativa en la secuencia ({duration * 1e3:.3f} ms)")
    if st.f.shape[0]:
        if precess:
            phase = iso.dw * duration
            if area_x or area_z or area_y:
                phase = phase + GAMMA * (area_x * iso.x + area_z * iso.z + area_y * iso.y)
            st.f *= np.exp(-1j * phase - duration / iso.t2)
        elif duration:
            st.f *= np.exp(-duration / iso.t2)
        st.tf = st.tf + duration
    if duration > 0:
        e1 = np.exp(-duration / iso.t1)
        st.z *= e1
        k = _key(st.tz)
        i0 = np.flatnonzero(k == 0)
        if not i0.size:
            st.tz = np.concatenate([st.tz, [0.0]])
            st.z = np.vstack([st.z, np.zeros((1, st.z.shape[1]), complex)])
            i0 = [st.z.shape[0] - 1]
        st.z[i0[0]] += iso.m0 * (1.0 - e1)


def _spoil(st: _State) -> None:
    n = st.z.shape[1]
    i0 = np.flatnonzero(_key(st.tz) == 0)
    st.f, st.tf = np.zeros((0, n), complex), np.zeros(0)
    st.z = st.z[i0[:1]].real.astype(complex) if i0.size else np.zeros((1, n), complex)
    st.tz = np.zeros(1)


def _readout_numpy(w, taus, r2p, zfac, rows, n_rows, n_samples, dwell):
    """``out[r, k] = sum_{j en r} sum_s w[s, j] exp(-r2p_j |τ_s + k dt|) zfac_j**k``."""
    out = np.zeros((n_rows, n_samples), complex)
    zk = np.ones(zfac.size, complex)
    lorentz = bool(np.any(r2p))
    plain = w.sum(axis=0) if not lorentz else None
    for k in range(n_samples):
        if lorentz:
            acc = np.einsum("sj,sj->j", w, np.exp(-np.abs(taus + k * dwell)[:, None] * r2p[None, :]))
        else:
            acc = plain
        v = acc * zk
        if n_rows == 1:
            out[0, k] = v.sum()
        else:
            out[:, k] = np.bincount(rows, v.real, n_rows) + 1j * np.bincount(rows, v.imag, n_rows)
        zk *= zfac
    return out


def _readout(st: _State, iso: Isochromats, adc: ADC, rows: np.ndarray | None, n_rows: int,
             backend: str) -> np.ndarray:
    """Señal de una lectura agrupada por filas (``rows``), sin modificar el estado."""
    n_samples = adc.n
    if not st.f.shape[0]:
        return np.zeros((n_rows, n_samples), complex)
    w = np.ascontiguousarray(st.f * iso.coil[None, :])
    omega = iso.dw + GAMMA * (adc.gx * iso.x + adc.gz * iso.z)
    zfac = np.exp(-(1j * omega + 1.0 / iso.t2) * adc.dwell)
    rows = np.zeros(iso.n, np.int64) if rows is None else np.ascontiguousarray(rows, dtype=np.int64)
    if backend == "numba":
        from . import _numba_kernels as nk

        return nk.readout_rows(w, np.ascontiguousarray(st.tf), iso.r2p, zfac, rows, n_rows, n_samples,
                               float(adc.dwell))
    return _readout_numpy(w, st.tf, iso.r2p, zfac, rows, n_rows, n_samples, adc.dwell)


def _tolerance(iso: Isochromats) -> float:
    return 1e-12 * max(float(np.abs(iso.m0).max(initial=0.0)), 1e-300)


def _apply(st: _State, iso: Isochromats, ev, tol: float, cache: dict) -> None:
    """Aplica un evento que no es una lectura (las lecturas las gestiona quien llama)."""
    if isinstance(ev, Free):
        _free(st, iso, ev.duration, ev.area_x, ev.area_z, ev.area_y)
    elif isinstance(ev, RF):
        if ev.duration > 0:
            coefs = cache.get(id(ev))
            if coefs is None:
                coefs = cache[id(ev)] = _shaped_coefficients(iso, ev)
            _free(st, iso, ev.duration / 2, precess=False)
            _apply_rotation(st, coefs, tol)
            _free(st, iso, ev.duration / 2, precess=False)
        else:
            _apply_rotation(st, _hard_coefficients(iso, ev.flip, ev.phase), tol)
    elif isinstance(ev, SpectralSat):
        f = iso.sel_dw / (2 * np.pi)
        sel = (f >= ev.f_lo) & (f <= ev.f_hi)
        a, b, g, d, r22 = _coefficients(_rotation(1.0, 0.0, 0.0, np.where(sel, ev.flip, 0.0)))
        _apply_rotation(st, (a, b, g, d, r22), tol)
    elif isinstance(ev, Spoil):
        _spoil(st)
    elif isinstance(ev, EchoOnly):
        echo = _key(st.tf) < 0
        st.tf, st.f = st.tf[echo], st.f[echo]
    elif isinstance(ev, ADC):
        _free(st, iso, ev.duration, ev.gx * ev.duration, ev.gz * ev.duration)
    else:
        raise TypeError(f"evento desconocido: {ev!r}")


def simulate(iso: Isochromats, events, state: _State | None = None, backend: str = "auto"):
    """Simula una lista de eventos. Devuelve ``(señales, estado)``.

    ``señales`` es una lista con un vector complejo por cada ``ADC``: la
    suma de ``coil · M_xy`` de todos los isocromatos (con la media
    lorentziana de cada uno). ``state`` permite encadenar TR; por defecto se
    parte del equilibrio ``Mz = m0``.
    """
    be = _resolve_backend(backend)
    st = state.copy() if state is not None else _State.longitudinal(iso.m0)
    tol = _tolerance(iso)
    cache: dict = {}
    signals = []
    for ev in events:
        if isinstance(ev, ADC):
            signals.append(_readout(st, iso, ev, None, 1, be)[0])
        _apply(st, iso, ev, tol, cache)
    return signals, st


def _recovery(iso: Isochromats, tr_events) -> tuple[np.ndarray, np.ndarray]:
    """``A`` y ``B`` de lo que hace un TR con la magnetización de cada isocromato, ``Mz_fin = A Mz_ini + B``.

    El TR debe terminar en un estado puramente longitudinal: un ``Spoil`` seguido, si acaso, de precesión libre.
    """
    tol = _tolerance(iso)
    cache: dict = {}
    ends = []
    for start in (np.zeros(iso.n), np.ones(iso.n)):
        st = _State.longitudinal(start)
        for ev in tr_events:
            _apply(st, iso, ev, tol, cache)
        if st.f.shape[0] or np.any(_key(st.tz) != 0):
            raise ValueError("el TR no acaba en un estado longitudinal: añade Spoil antes del final")
        ends.append(st.mz())
    return ends[1] - ends[0], ends[0]


def steady_state_mz(iso: Isochromats, tr_events) -> np.ndarray:
    """Mz exacto al inicio de cada TR en el estado estacionario: el punto fijo ``B / (1 - A)`` de :func:`_recovery`."""
    a, b = _recovery(iso, tr_events)
    den = 1.0 - a
    ok = np.abs(den) > 1e-14
    return np.where(ok, b / np.where(ok, den, 1.0), iso.m0)


def starting_state(iso: Isochromats, tr_events, seq: Sequence, flow: Flow | None = None) -> _State:
    """Estado al empezar un TR cualquiera: el estacionario, y en la sangre que se mueve, la media de lo que cruza."""
    mz = steady_state_mz(iso, tr_events)
    if flow is not None and flow.speed and iso.blood.any():
        # la que llega sólo ha visto los pulsos que actúan en todo el cuerpo: los de inversión
        fresh = steady_state_mz(iso, [RF(np.pi), Spoil(), Free(seq.tr * 1e-3)]) if seq.kind == "IR" else iso.m0
        share = flow.share(iso.blood)
        reach = flow.thickness * flow.staying(share, seq.te * 1e-3, seq.kind != "GRE")
        turnover = np.where(reach > 0, abs(flow.speed) * share * seq.tr * 1e-3 / np.where(reach > 0, reach, 1.0), 1.0)
        moving = inflow_magnetization(*_recovery(iso, tr_events), fresh, turnover)
        mz = np.where(iso.blood, moving, mz)
    return _State.longitudinal(mz)


def carry_blood(st: _State, iso: Isochromats, seq: Sequence, flow: Flow | None, phase: float) -> None:
    """Quita la señal de la sangre que ya ha salido del corte y le pone la fase de su velocidad.

    ``phase``: la de la sangre que va a ``flow.speed``; la de cada isocromato es en proporción a la suya.
    """
    if flow is not None and iso.blood.any():
        share = flow.share(iso.blood)
        left = flow.staying(share, seq.te * 1e-3, seq.kind != "GRE") * np.exp(1j * phase * share)
        st.f = st.f * np.where(iso.blood, left, 1.0)


# --------------------------------------------------------------------------
# Secuencias cartesianas 2D
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CartesianSequence:
    """TR de una secuencia cartesiana 2D: ``pre`` + desfasador y codificación de fase + ``adc`` + ``post``.

    ``shape = (n_pe, n_read)``, ``fov = (fov_pe, fov_read)`` (m). La línea
    ``p`` tiene ``k_pe[p] = (p - n_pe/2) 2π/fov_pe`` y la muestra ``n`` de la
    lectura ``k_read = (n - n_read/2) 2π/fov_read``: el centro del k-space
    (``n = n_read/2``) se lee en TE.
    """

    sequence: Sequence
    pre: tuple
    pe_delay: float
    adc: ADC
    post: tuple
    prephase: float
    readout: str
    shape: tuple[int, int]
    fov: tuple[float, float]
    bandwidth: float
    te: float
    tr: float

    @property
    def k_pe(self) -> np.ndarray:
        return (np.arange(self.shape[0]) - self.shape[0] // 2) * (2 * np.pi / self.fov[0])

    @property
    def k_read(self) -> np.ndarray:
        return (np.arange(self.shape[1]) - self.shape[1] // 2) * (2 * np.pi / self.fov[1])

    def pe_event(self, line: int | None) -> Free:
        """Intervalo del desfasador de lectura y de la codificación de fase de la línea ``line`` (None = sin fase)."""
        area_pe = 0.0 if line is None else self.k_pe[line] / GAMMA
        if self.readout == "x":
            return Free(self.pe_delay, self.prephase, area_pe)
        return Free(self.pe_delay, area_pe, self.prephase)

    def events(self, line: int | None = None) -> list:
        return [*self.pre, self.pe_event(line), self.adc, *self.post]


@dataclass(frozen=True)
class SliceSelection:
    """Pulsos que sólo excitan un corte de ``thickness`` m centrado en ``y = 0``: un seno cardinal con ventana de
    Hamming y un gradiente a la vez.

    ``duration``: del pulso (s). ``lobes``: su duración por su ancho de banda; con más, los bordes son más nítidos.
    ``refocusing``: cuánto más ancho es el corte del pulso de 180°. Con el mismo ancho, el eco saldría de un corte un
    30 % más fino que el pedido; con 2.5 veces, del pedido (5.02 mm con 5).
    """

    thickness: float
    duration: float = 2.56e-3
    lobes: float = 4.0
    refocusing: float = 2.5

    def pulse(self, flip: float, phase: float = 0.0, wider: float = 1.0) -> RF:
        t = (np.arange(64) + 0.5) / 64 - 0.5
        shape = np.sinc(self.lobes * t) * (0.54 + 0.46 * np.cos(2 * np.pi * t))
        gradient = self.lobes / (GAMMA_BAR * self.duration * self.thickness * wider)
        return RF(flip, phase, self.duration, shape, gy=gradient)


def preparation(seq: Sequence, b0: float, selection: SliceSelection | None = None) -> tuple[list, float, float]:
    """Parte del TR común a todas las lecturas: ``(eventos hasta el último pulso, tiempo de ahí a TE, inversión)``.

    La inversión es el tiempo entre el principio del TR y la excitación (TI, o 0), en s. Los tiempos se cuentan desde
    el centro de los pulsos: con ``selection`` se añade medio pulso.

    - SE: 90°x - TE/2 - 180°y.
    - IR: 180° - spoil - TI - SE como arriba (la inversión en t = 0).
    - GRE: α.

    Con ``fat_sat``, un pulso espectral ideal (``SpectralSat``) en la banda
    ``FAT_SAT_BAND_PPM`` con ``cos(flip) = fat_sat_residual`` y spoil, justo
    antes de la excitación: reproduce el residuo de ``tissue_signal``.

    Con ``selection``, los pulsos de excitación y de eco seleccionan un corte; los de inversión y saturación, no.
    """
    te, exc = seq.te * 1e-3, np.radians(seq.flip_deg)
    pre: list = []
    if seq.fat_sat:
        f0 = GAMMA_BAR * b0 * 1e-6
        pre += [SpectralSat(float(np.arccos(seq.fat_sat_residual)), FAT_SAT_BAND_PPM[0] * f0,
                            FAT_SAT_BAND_PPM[1] * f0), Spoil()]
    excitation, echo, half = [RF(exc)], [Free(te / 2), RF(np.pi, np.pi / 2)], 0.0
    if selection is not None:
        pulse, half = selection.pulse(exc), 0.5 * selection.duration
        # el gradiente también gira lo ya excitado en la segunda mitad del pulso: hay que deshacerlo
        excitation = [pulse, Free(0.0, area_y=-pulse.gy * half)]
        echo = [Free(te / 2 - 2 * half), selection.pulse(np.pi, np.pi / 2, selection.refocusing), EchoOnly()]
    if seq.kind == "GRE":
        return [*pre, *excitation], te - half, half
    if seq.kind == "SE":
        return [*pre, *excitation, *echo], te / 2 - half, half
    if seq.kind == "IR":
        ti = seq.ti * 1e-3
        return [*pre, RF(np.pi), Spoil(), Free(ti - half), *excitation, *echo], te / 2 - half, ti
    raise ValueError(f"tipo de secuencia desconocido: {seq.kind}")


def cartesian_sequence(sequence: Sequence | str, b0: float, shape: tuple[int, int], fov: tuple[float, float],
                       bandwidth: float = 130.0, readout: str = "x",
                       selection: SliceSelection | None = None) -> CartesianSequence:
    """Construye el TR de una secuencia ``"SE"``, ``"IR"`` o ``"GRE"`` de ``sequences.SEQUENCES``.

    ``bandwidth``: ancho de banda de lectura por píxel (Hz/píxel). Fija el
    tiempo de lectura ``1/bandwidth`` y el gradiente ``bandwidth/(γ̄ Δx)``.

    Los pulsos de cada una están en ``preparation``. Después van el desfasador
    y la codificación de fase, la lectura centrada en TE y el spoil ideal.
    """
    seq = resolve(sequence, b0)
    if readout not in ("x", "z"):
        raise ValueError("readout debe ser 'x' o 'z'")
    n_pe, n_read = (int(v) for v in shape)
    if n_pe < 2 or n_read < 2 or n_pe % 2 or n_read % 2:
        raise ValueError(f"la matriz debe tener tamaños pares >= 2 (se pidió {shape})")
    fov_pe, fov_read = (float(v) for v in fov)
    dwell = 1.0 / (bandwidth * n_read)
    t_acq = n_read * dwell
    g_read = 2 * np.pi / (GAMMA * fov_read * dwell)
    prephase = -g_read * (n_read // 2) * dwell
    tr, te = seq.tr * 1e-3, seq.te * 1e-3
    adc = ADC(n_read, dwell, g_read if readout == "x" else 0.0, g_read if readout == "z" else 0.0)
    pre, gap, before = preparation(seq, b0, selection)
    pe_delay, t_end = gap - t_acq / 2, before + te + t_acq / 2
    if pe_delay < 0:
        raise ValueError(
            f"{seq.name}: la lectura ({t_acq * 1e3:.2f} ms a {bandwidth:g} Hz/píxel) no cabe con TE = {seq.te:g} ms; "
            + (f"sube el ancho de banda por encima de {1 / (2 * gap):.0f} Hz/píxel" if gap > 0 else
               "el pulso que selecciona el corte dura demasiado")
            + (" (el UTE necesita lectura radial: trajectory='radial')" if seq.te < 1 else "")
        )
    if tr < t_end:
        raise ValueError(f"{seq.name}: TR = {seq.tr:g} ms es más corto que la lectura ({t_end * 1e3:.1f} ms)")
    post = (Spoil(), Free(tr - t_end))
    return CartesianSequence(seq, tuple(pre), pe_delay, adc, post, prephase, readout, (n_pe, n_read),
                             (fov_pe, fov_read), float(bandwidth), te, tr)


def acquire(iso: Isochromats, cseq: CartesianSequence, mode: str = "steady", backend: str = "auto",
            n_dummy: int | None = None, *, motion: Motion | None = None, lag: float = 0.0, flow: Flow | None = None,
            blood_phase: float = 0.0, after=None) -> np.ndarray:
    """k-space ``(n_pe, n_read)`` de la secuencia.

    - ``mode="steady"``: estado estacionario exacto y una sola lectura por
      isocromato, agrupada por su coordenada de codificación de fase.
    - ``mode="events"``: TR a TR, línea a línea. ``n_dummy=None`` parte del
      estado estacionario exacto (debe coincidir con ``"steady"``); un entero
      parte del equilibrio y simula esos TR de preparación (transitorio).

    Sólo en ``"steady"``: ``motion`` mueve el cuerpo de una línea a otra (``lag``: cuándo empieza la primera, en TR);
    ``flow``, la sangre, con ``blood_phase`` (rad) por su velocidad; y ``after(t)`` da los eventos entre el final de la
    lectura, en el instante ``t`` del TR, y el del TR (los pulsos de otros cortes).
    """
    be = _resolve_backend(backend)
    if mode == "steady":
        done = cseq.tr - cseq.post[-1].duration
        events = cseq.events(None) if after is None else [*cseq.pre, cseq.pe_event(None), cseq.adc, *after(done)]
        st = starting_state(iso, events, cseq.sequence, flow)
        tol = _tolerance(iso)
        cache: dict = {}
        for ev in (*cseq.pre, cseq.pe_event(None)):
            _apply(st, iso, ev, tol, cache)
        carry_blood(st, iso, cseq.sequence, flow, blood_phase)
        coord = iso.z if cseq.readout == "x" else iso.x
        levels, rows = np.unique(coord, return_inverse=True)
        per_row = _readout(st, iso, cseq.adc, rows.ravel(), levels.size, be)
        if motion is None:
            return np.exp(-1j * np.outer(cseq.k_pe, levels)) @ per_row
        moved = motion.displacement((np.arange(cseq.shape[0]) + lag) * cseq.tr)
        if cseq.readout == "x":
            place = levels + np.outer(moved, motion.share(levels))
            return np.exp(-1j * cseq.k_pe[:, None] * place) @ per_row
        if motion.kind == "breathing":
            raise ValueError("la respiración mueve el cuerpo en z, que debe ser la dirección de fase (readout='x')")
        return np.exp(-1j * np.outer(cseq.k_pe, levels)) @ per_row * np.exp(-1j * np.outer(moved, cseq.k_read))
    if motion is not None or flow is not None or after is not None:
        raise ValueError("el movimiento, el flujo y los cortes vecinos sólo se calculan con mode='steady'")
    if mode == "events":
        if n_dummy is None:
            st = _State.longitudinal(steady_state_mz(iso, cseq.events(None)))
        else:
            _, st = simulate(iso, cseq.events(None) * int(n_dummy), backend=be)
        out = np.zeros(cseq.shape, complex)
        for p in range(cseq.shape[0]):
            sig, st = simulate(iso, cseq.events(p), st, be)
            out[p] = sig[0]
        return out
    raise ValueError(f"modo desconocido '{mode}' (use 'steady' o 'events')")


def reconstruct(kspace: np.ndarray, cseq: CartesianSequence, origin: tuple[float, float]) -> np.ndarray:
    """Imagen compleja ``(nz, nx)`` por FFT inversa.

    ``origin = (q0, r0)``: coordenada del centro del primer píxel en la
    dirección de fase y en la de lectura. El factor ``exp(i k·origin)``
    lleva la fase de los gradientes (referida al isocentro x = z = 0) a la
    malla de la imagen.
    """
    q0, r0 = origin
    s = kspace * np.exp(1j * (cseq.k_pe[:, None] * q0 + cseq.k_read[None, :] * r0))
    img = np.fft.ifft2(np.fft.ifftshift(s))
    return img if cseq.readout == "x" else img.T


# --------------------------------------------------------------------------
# Del fantoma a los isocromatos
# --------------------------------------------------------------------------
def tissue_weights(phantom: Phantom) -> dict[str, np.ndarray]:
    """Peso de cada tejido en cada celda (mapas ``(nz, nx)``).

    1 en las celdas de ese tejido; en las porosas, los pesos de la mezcla
    lineal de la RM de ``materials.porous`` (la señal de una celda es la suma
    de la de cada fracción de volumen, como en ``mri_scan``). Pueden salir
    negativos: el contenido de los espacios trabeculares se deduce de la
    tabla restando la matriz.
    """
    keys = phantom.property_tissues()
    w = {k: (phantom.labels == TISSUE_INDEX[k]).astype(float) for k in keys}
    if phantom.porosity is not None:
        for t in porous.POROUS_TISSUES:
            cells = (phantom.labels == TISSUE_INDEX[t]) & np.isfinite(phantom.porosity)
            if not cells.any():
                continue
            phi = phantom.porosity[cells]
            for k in keys:
                w[k][cells] = porous.porous_values(t, phi, lambda q, k=k: float(q == k), "mri", phantom.pore_fill)
    return w


def phantom_isochromats(phantom: Phantom, b0: float, texture: float = 0.02, cell_weight: float = 1.0,
                        chemical_shift: bool = False, fat_peaks: tuple = ((FAT_PPM, 1.0),),
                        field_hz: np.ndarray | None = None, coil: np.ndarray | None = None,
                        t2_prime: bool = True, diffusion: Sequence | None = None) -> Isochromats:
    """Isocromatos del corte: uno por celda y por componente (agua y cada pico de grasa) de cada tejido.

    - ``cell_weight``: área de la celda entre área del vóxel de la imagen,
      para que la imagen de un tejido uniforme valga su señal por unidad de
      PD (la de ``tissue_signal``).
    - ``texture``: variación de PD con ``phantom.heterogeneity`` (como en ``mri_scan``).
    - ``chemical_shift``: si la grasa precesa a su frecuencia (si no, sólo
      la ve el pulso de saturación grasa).
    - ``field_hz``: mapa ``(nz, nx)`` de ΔB0 en Hz (susceptibilidad).
    - ``coil``: mapa ``(nz, nx)`` complejo de sensibilidad de recepción.
    - ``t2_prime``: desfase lorentziano microscópico con el T2' de la tabla.
    - ``diffusion``: la secuencia, si lleva gradientes de difusión (``b``):
      quita a cada tejido lo que se lleva el agua que se mueve.

    Agua y grasa de un mismo tejido comparten T1 y T2 (los de la tabla, que
    describen el tejido entero); así un tejido uniforme sin desplazamiento
    químico da exactamente ``tissue_signal``.
    """
    g = phantom.grid
    X, Z = g.meshgrid()
    tex = np.ones(g.shape)
    if texture and phantom.heterogeneity is not None:
        tex = 1.0 + texture * np.clip(phantom.heterogeneity, -3, 3)
    f0 = GAMMA_BAR * b0 * 1e-6  # Hz por ppm
    amps = np.array([a for _, a in fat_peaks], dtype=float)
    amps = amps / amps.sum()
    ppms = np.array([p for p, _ in fat_peaks], dtype=float)
    flowing = parabolic_profile(phantom.labels == TISSUE_INDEX["blood"])  # sólo la de los vasos, no la de los poros
    cols = {k: [] for k in ("x", "z", "m0", "t1", "t2", "r2p", "dw", "sel", "coil", "blood")}
    for k, wk in tissue_weights(phantom).items():
        pd, t1, t2, _ = MRI[k].at_field(b0)
        if diffusion is not None and diffusion.b:  # basta con rebajar la magnetización de partida (``sequences``)
            pd = pd * MRI[k].diffusion_left(diffusion.b, diffusion.diffusion_model, diffusion.gradient)
        cells = wk != 0
        if pd == 0 or not cells.any():
            continue
        r2p = 1e3 / (MRI[k].t2_prime_15 * 1.5 / b0) if t2_prime else 0.0
        m = wk[cells] * pd * cell_weight * tex[cells]
        db = field_hz[cells] if field_hz is not None else 0.0
        ff = FAT_FRACTION.get(k, 0.0)
        species = [(1.0 - ff, 0.0)] + ([(ff * a, p) for a, p in zip(amps, ppms)] if ff > 0 else [])
        for frac, ppm in species:
            if frac == 0:
                continue
            n = m.size
            cols["x"].append(X[cells])
            cols["z"].append(Z[cells])
            cols["m0"].append(frac * m)
            cols["t1"].append(np.full(n, t1 * 1e-3))
            cols["t2"].append(np.full(n, t2 * 1e-3))
            cols["r2p"].append(np.full(n, r2p))
            cs = ppm * f0
            cols["dw"].append(2 * np.pi * (db + (cs if chemical_shift else 0.0)) * np.ones(n))
            cols["sel"].append(2 * np.pi * (db + cs) * np.ones(n))
            cols["coil"].append(coil[cells] if coil is not None else np.ones(n, complex))
            cols["blood"].append(flowing[cells] if k == "blood" else np.zeros(n))
    if not cols["x"]:
        raise ValueError("el fantoma no tiene ningún tejido con señal de RM")
    cat = {k: np.concatenate(v) for k, v in cols.items()}
    return Isochromats(cat["x"], cat["z"], cat["m0"], cat["t1"], cat["t2"], cat["r2p"], cat["dw"], cat["sel"],
                       cat["coil"], blood=cat["blood"])


# --------------------------------------------------------------------------
# Física de los artefactos e imagen de un fantoma
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SurfaceCoil:
    """Bobina de recepción de superficie: espira de radio ``radius`` centrada en ``center = (x, z)`` (m).

    Sensibilidad ``(R² / (R² + d²))^(3/2)``, con ``d`` la distancia al
    centro de la espira: la ley del campo en el eje de una espira circular,
    aplicada con la distancia. Es un modelo simple de la caída de la señal
    con la profundidad (la bobina de superficie típica de las
    extremidades), no un cálculo de Biot-Savart.
    """

    center: tuple[float, float]
    radius: float

    def sensitivity(self, X: np.ndarray, Z: np.ndarray) -> np.ndarray:
        d2 = (X - self.center[0]) ** 2 + (Z - self.center[1]) ** 2
        return (self.radius**2 / (self.radius**2 + d2)) ** 1.5


@dataclass(frozen=True)
class BlochPhysics:
    """Qué física de artefactos incluye ``bloch_scan`` (por defecto, toda).

    - ``chemical_shift``: la grasa precesa a su frecuencia (``fat_model``
      ``"single"``: -3.4 ppm; ``"multipeak"``: los seis picos de
      ``materials.mri.FAT_PEAKS``). Se desplaza en la lectura
      ``Δf / BW`` píxeles.
    - ``susceptibility``: campo ΔB0 del mapa de χ con el núcleo dipolar
      (``mri.susceptibility``); ``b0_direction``: ``"x"``, ``"z"`` (en el
      plano), ``"y"`` (perpendicular al corte), un vector o ``"auto"``: la
      geometría de un equipo de túnel con la extremidad a lo largo de B0
      (``"y"`` en el corte transversal, ``"x"`` —el eje del hueso— en el
      longitudinal; ``"z"`` si el fantoma no dice qué corte es).
      ``center_frequency``: resta la mediana de ΔB0 en los tejidos acuosos
      (el ajuste de frecuencia del equipo). ``field_padding``: ver
      ``susceptibility.dipole_field``.
    - ``t2_prime``: desfase microscópico lorentziano con el T2' de la tabla
      (el T2* de las ecuaciones analíticas). El desfase entre las celdas de
      un vóxel por el campo calculado se suma solo.
    - ``coil``: sensibilidad de recepción: ``None`` (uniforme), una
      ``SurfaceCoil``, un mapa ``(nz, nx)`` o una función ``(X, Z) -> mapa``.
    """

    chemical_shift: bool = True
    fat_model: str = "single"
    susceptibility: bool = True
    b0_direction: str | tuple = "auto"
    center_frequency: bool = True
    field_padding: float = 1.0
    t2_prime: bool = True
    coil: object = None

    @classmethod
    def none(cls) -> "BlochPhysics":
        """Sin artefactos: ni desplazamiento químico ni B0 no uniforme (se conserva el T2' de la tabla)."""
        return cls(chemical_shift=False, susceptibility=False)

    def direction(self, phantom: Phantom):
        if not (isinstance(self.b0_direction, str) and self.b0_direction == "auto"):
            return self.b0_direction
        view = phantom.meta.get("view")
        return {"cross_section": "y", "longitudinal": "x"}.get(view, "z")


#: Tejidos cuya frecuencia ajusta el equipo (agua libre o de tejido blando, sin grasa ni hueso).
_WATER_TISSUES = ("muscle", "skin", "blood", "edema", "hematoma", "water", "fascia", "periosteum",
                  "soft_callus")


def field_map_hz(phantom: Phantom, b0: float, physics: BlochPhysics) -> np.ndarray:
    """ΔB0 en Hz en cada celda del fantoma (0 si ``physics.susceptibility`` es falso)."""
    if not physics.susceptibility:
        return np.zeros(phantom.grid.shape)
    from .susceptibility import dipole_field, susceptibility_map

    ppm = dipole_field(susceptibility_map(phantom), physics.direction(phantom), padding=physics.field_padding)
    hz = ppm * 1e-6 * GAMMA_BAR * b0
    if physics.center_frequency:
        water = np.isin(phantom.labels, [TISSUE_INDEX[k] for k in _WATER_TISSUES])
        if not water.any():
            water = phantom.property_map(lambda k: MRI[k].pd) > 0
        if water.any():
            hz = hz - np.median(hz[water])
    return hz


def _coil_map(phantom: Phantom, coil) -> np.ndarray | None:
    if coil is None:
        return None
    X, Z = phantom.grid.meshgrid()
    if isinstance(coil, SurfaceCoil):
        return coil.sensitivity(X, Z).astype(complex)
    if callable(coil):
        return np.asarray(coil(X, Z), dtype=complex)
    m = np.asarray(coil, dtype=complex)
    if m.shape != phantom.grid.shape:
        raise ValueError(f"el mapa de bobina debe tener la forma del fantoma {phantom.grid.shape}")
    return m


@dataclass
class BlochImage(MRIImage):
    """Imagen del simulador de Bloch espacial (``ideal`` = magnitud sin ruido).

    ``field_hz``: ΔB0 (Hz) en la malla del fantoma; ``fat_shift_px``:
    desplazamiento químico esperado de la grasa a -3.4 ppm en la lectura,
    ``Δf / bandwidth`` (negativo = hacia coordenadas menores). En la lectura
    radial es el radio del emborronamiento; en la espiral no se da (NaN), ni
    ``bandwidth``. ``kspace`` es ``(fase, lectura)`` o ``(disparos, muestras)``.
    ``velocity``: la de la sangre (m/s), si se pidió ``venc``.
    """

    complex_image: np.ndarray | None = None
    kspace: np.ndarray | None = None
    bandwidth: float = 0.0
    readout: str = "x"
    n_isochromats: int = 0
    timings: dict = field(default_factory=dict)
    field_hz: np.ndarray | None = None
    fat_shift_px: float = 0.0
    physics: BlochPhysics | None = None
    trajectory: object = None  # ``noncartesian.Trajectory`` en las lecturas radial y espiral
    velocity: np.ndarray | None = None


def _even(v: float, lo: int, hi: int) -> int:
    n = int(np.clip(round(v / 2.0) * 2, lo, hi))
    return n - (n % 2)


def bloch_scan(phantom: Phantom, sequence: Sequence | str = "T2", b0: float = 1.5, voxel: float = 0.4e-3,
               snr: float = 40.0, texture: float = 0.02, rng: np.random.Generator | None = None, *,
               matrix: tuple[int, int] | None = None, fov: tuple[float, float] | None = None,
               bandwidth: float | None = None, readout: str = "x", physics: BlochPhysics | None = None,
               mode: str = "steady", backend: str = "auto", trajectory: str | None = None,
               shots: int | None = None, correct_field: bool = False, motion: Motion | None = None,
               flow: Flow | None = None, venc: float | None = None) -> BlochImage:
    """Imagen de RM 2D del corte con el simulador de Bloch espacial.

    Los cuatro primeros argumentos y ``snr``, ``texture`` y ``rng`` son los
    de ``mri_scan``. ``snr``: señal del músculo (analítica) entre la
    desviación del ruido gaussiano complejo de la imagen, que se añade en el
    k-space (0 = sin ruido). ``matrix = (nz, nx)`` (pares; por defecto el FOV
    entre ``voxel``), ``fov = (fov_z, fov_x)`` en m (por defecto, el fantoma
    entero; centrado en él si es menor, y lo que quede fuera se pliega).
    ``bandwidth``: Hz/píxel de la lectura (130, y en los ecos ultracortos el
    que da el gradiente máximo); ``readout``: su dirección ("x" o "z").
    ``trajectory``: ``"cartesian"``, ``"radial"``, ``"spiral"`` o ``"epi"``
    (``mri.noncartesian``); por defecto cartesiana, y radial con TE < 1 ms. La
    eco-planar tiene la fase en ``z`` y no admite ``readout`` ni ``shots``.
    ``shots``: diámetros o espirales de radial y espiral (por defecto, los que
    llenan el espacio k y 16). ``physics``: artefactos incluidos (``BlochPhysics``; por
    defecto todos). ``correct_field``: deshace en la radial y la espiral el
    emborronamiento del campo, con el mapa exacto de ΔB0. ``motion`` y
    ``flow``: ver ``mri.dynamics``; con ``venc`` (m/s) se leen dos imágenes
    y se obtiene la velocidad. Los ejes siguen el convenio de ``mri_scan``: con el FOV por
    defecto los píxeles caen en ``x0 + i·W/nx``.
    """
    t0 = time.perf_counter()
    physics = physics or BlochPhysics()
    g = phantom.grid
    seq = resolve(sequence, b0)
    rng = rng or np.random.default_rng(0)
    fov_z, fov_x = fov if fov is not None else (g.depth, g.width)
    if matrix is None:
        matrix = (_even(fov_z / voxel, 8, max(g.nz - g.nz % 2, 8)), _even(fov_x / voxel, 8, max(g.nx - g.nx % 2, 8)))
    nz, nx = matrix
    dz_img, dx_img = fov_z / nz, fov_x / nx
    x_first = g.x0 + (g.width - fov_x) / 2
    z_first = g.z0 + (g.depth - fov_z) / 2
    if physics.fat_model not in FAT_PEAKS:
        raise ValueError(f"modelo de grasa desconocido '{physics.fat_model}' (use {', '.join(FAT_PEAKS)})")
    field_hz = field_map_hz(phantom, b0, physics)
    t_field = time.perf_counter()
    iso = phantom_isochromats(phantom, b0, texture, g.dx**2 / (dz_img * dx_img), physics.chemical_shift,
                              FAT_PEAKS[physics.fat_model], field_hz if physics.susceptibility else None,
                              _coil_map(phantom, physics.coil), physics.t2_prime, seq)
    t1 = time.perf_counter()
    x = x_first + np.arange(nx) * dx_img
    z = z_first + np.arange(nz) * dz_img
    if trajectory is None:
        trajectory = "radial" if seq.te < 1 else "cartesian"
    if trajectory not in ("cartesian", "radial", "spiral", "epi"):
        raise ValueError(f"trayectoria desconocida '{trajectory}' (use 'cartesian', 'radial', 'spiral' o 'epi')")
    path = None
    if trajectory != "cartesian":
        from . import noncartesian as nc

        if mode != "steady":
            raise ValueError("las lecturas radial, espiral y EPI sólo se calculan en el estado estacionario "
                             "(mode='steady')")
        path, bandwidth = nc.plan(trajectory, seq, b0, (fov_z, fov_x), float(np.sqrt(dz_img * dx_img)), bandwidth,
                                  shots)
    elif shots is not None:
        raise ValueError("«shots» es de las lecturas radial y espiral: en la cartesiana lo fija «matrix»")
    elif correct_field:
        raise ValueError("«correct_field» es para las lecturas radial y espiral")
    if correct_field and trajectory == "epi":
        raise ValueError("«correct_field» es para las lecturas radial y espiral: en la EPI el campo desplaza, y la "
                         "fase conjugada no lo deshace")
    if venc is not None and (flow is None or venc <= 0):
        raise ValueError("«venc» necesita un «flow» y ser positiva")
    if bandwidth is None:
        bandwidth = 130.0
    if path is not None:
        cseq = origin = None
    elif readout == "x":
        cseq = cartesian_sequence(seq, b0, (nz, nx), (fov_z, fov_x), bandwidth, "x")
        origin = (z_first, x_first)
    else:
        cseq = cartesian_sequence(seq, b0, (nx, nz), (fov_x, fov_z), bandwidth, "z")
        origin = (x_first, z_first)

    def measure(phase: float) -> np.ndarray:
        moving = dict(motion=motion, flow=flow, blood_phase=phase)
        return (acquire(iso, cseq, mode, backend, **moving) if path is None
                else nc.acquire(iso, seq, b0, path, **moving))

    half_turn = 0.0 if venc is None else 0.5 * np.pi * flow.speed / venc
    k = measure(half_turn)
    opposite = None if venc is None else measure(-half_turn)
    t2 = time.perf_counter()
    seen = nc.at_pixels(field_hz, g.x, g.z, x, z) if correct_field else None

    def build(data):
        return reconstruct(data, cseq, origin) if path is None else nc.reconstruct(data, path, x, z, seen)

    img = build(k)
    ideal = np.abs(img)
    if snr:
        present = phantom.present_tissues()
        plain = unweighted(seq)  # el ruido no depende del peso de difusión
        ref = (tissue_signal("muscle", plain, b0) if "muscle" in present
               else max(tissue_signal(t, plain, b0) for t in present))
        # La FFT inversa normalizada reparte el ruido de las N muestras: sigma_img = sigma_k / sqrt(N)
        sigma = ref / snr * np.sqrt(k.size) if path is None else ref / snr / nc.image_noise(path, x, z)
        k = k + rng.normal(0, sigma, k.shape) + 1j * rng.normal(0, sigma, k.shape)
        img = build(k)
        if venc is not None:
            opposite = opposite + rng.normal(0, sigma, k.shape) + 1j * rng.normal(0, sigma, k.shape)
    extent = ((x[0] - dx_img / 2) * 1e3, (x[-1] + dx_img / 2) * 1e3, (z[-1] + dz_img / 2) * 1e3,
              (z[0] - dz_img / 2) * 1e3)
    timings = {"campo": t_field - t0, "isocromatos": t1 - t_field, "simulacion": t2 - t1,
               "total": time.perf_counter() - t0}
    shift = FAT_PPM * 1e-6 * GAMMA_BAR * b0 / bandwidth
    return BlochImage(np.abs(img), ideal, seq, b0, dx_img, extent, snr, x, z, img, k, float(bandwidth), readout,
                      iso.n, timings, field_hz, shift, physics, path,
                      None if venc is None else velocity_from_phase(img, build(opposite), venc))
