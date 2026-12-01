"""No linealidad acústica: soluciones de referencia y utilidades de imagen armónica.

El término no lineal está en el propio solver (``ElasticSolver(nonlinear=True)``,
ecuación de estado cuadrática con ``beta = 1 + B/(2A)`` en los fluidos). Aquí
van las referencias con que se valida y las herramientas de imagen:

- :func:`fubini_harmonics`: solución de Fubini (onda plana sin pérdidas antes
  del choque, ``sigma < 1``) para la amplitud de cada armónico.
- :func:`burgers_march`: referencia numérica propia de la ecuación de Burgers
  generalizada en tiempo retardado, ``dp/dz = beta/(rho c³) p dp/dtau`` más
  la propagación lineal exacta de cada frecuencia (atenuación y dispersión del
  modelo que se quiera), integrada por pasos fraccionados (Strang) con
  derivadas espectrales. Parte de una forma de onda medida, así que no
  necesita que la fuente sea un seno puro.
- :func:`plane_wave_strip`: onda plana 1D con el solver 2D (una franja
  estrecha uniforme en x: con un campo invariante en x las derivadas en x son
  nulas también dentro de la CPML lateral, que no actúa).
- :func:`harmonic_bandpass` y :func:`pulse_inversion`: imagen armónica de tejido.

Referencias: Hamilton & Blackstock (eds.), *Nonlinear Acoustics* (Academic
Press, 1998), cap. 4 (solución de Fubini, distancia de choque
``x_sh = 1/(beta eps k)``, ``eps = u0/c0``), y Szabo, *Diagnostic Ultrasound
Imaging* (2004), cap. 12 (imagen armónica e inversión de pulso).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.grid import Grid2D
from ..materials.acoustic import ACOUSTIC
from ..phantoms.phantom import TISSUE_INDEX, Phantom
from .elastic_fdtd import ElasticSolver, Receiver, Source


# ---------------------------------------------------------------------------
# Soluciones analíticas
# ---------------------------------------------------------------------------
def bessel_j(n: int, x, n_quad: int = 256) -> np.ndarray:
    """Función de Bessel ``J_n(x)`` de orden entero por la integral de Bessel (sin SciPy).

    ``J_n(x) = (1/pi) int_0^pi cos(n t - x sin t) dt``. El integrando es suave y
    periódico, así que la regla del trapecio converge exponencialmente: con 256
    nodos el error es < 1e-14 para ``|x| < 20``.
    """
    x = np.asarray(x, float)
    t = np.linspace(0.0, np.pi, n_quad + 1)
    w = np.full(t.size, np.pi / n_quad)
    w[[0, -1]] *= 0.5
    vals = np.cos(n * t - x[..., None] * np.sin(t))
    return np.sum(vals * w, axis=-1) / np.pi


def fubini_harmonics(sigma, n_max: int = 5) -> np.ndarray:
    """Amplitudes ``B_n / p0`` de los armónicos 1..``n_max`` de la solución de Fubini.

    ``B_n = 2 J_n(n sigma) / (n sigma)``, válida para ``0 < sigma < 1``. Devuelve
    ``(n_max, *sigma.shape)``. Para ``sigma -> 0``, ``B_2 ≈ sigma/2``.
    """
    s = np.maximum(np.asarray(sigma, float), 1e-12)
    return np.stack([2.0 * bessel_j(n, n * s) / (n * s) for n in range(1, n_max + 1)])


def shock_distance(p0: float, f0: float, rho: float, c: float, beta: float) -> float:
    """Distancia de formación del choque de una onda plana: ``x_sh = rho c³ / (beta omega p0)``."""
    return rho * c**3 / (beta * 2.0 * np.pi * f0 * p0)


def burgers_march(
    p: np.ndarray,
    dt: float,
    distance: float,
    rho: float,
    c0: float,
    beta: float,
    linear: callable | None = None,
    n_steps: int = 400,
) -> np.ndarray:
    """Propaga la forma de onda ``p(tau)`` una ``distance`` con la ecuación de Burgers generalizada.

    En tiempo retardado ``tau = t - z/c0``: ``dp/dz = beta/(rho c0³) p dp/dtau``
    (no lineal) y, para cada frecuencia, ``P(z, f) = P(0, f) exp(-i (k(f) - 2 pi f/c0) z)``
    (lineal; convención ``e^{i omega t}``). ``linear(f)`` devuelve ``k(f)``
    complejo (``Re k = omega/c_fase``, ``Im k = -alpha``); ``None`` = sin
    pérdidas ni dispersión. La señal se trata como periódica: debe ir rellena
    de ceros a los dos lados. Pasos de Strang (medio lineal, RK4 no lineal con
    derivada espectral y antialias 2/3, medio lineal). Válida antes del choque
    o con pérdidas que lo eviten; con un choque sin pérdidas aparece Gibbs.
    """
    p = np.asarray(p, float).copy()
    n = p.size
    f = np.fft.rfftfreq(n, dt)
    w = 2.0 * np.pi * f
    dz = distance / n_steps
    if linear is None:
        half = np.ones(f.size, complex)
    else:
        k = np.asarray(linear(f), complex)
        k[0] = 0.0
        half = np.exp(-1j * (k - w / c0) * dz / 2.0)
    keep = f < (2.0 / 3.0) * f[-1]
    coef = beta / (rho * c0**3)

    def rhs(spec):
        q = np.fft.irfft(spec, n)
        return coef * 1j * w * np.fft.rfft(0.5 * q * q) * keep

    spec = np.fft.rfft(p)
    for _ in range(n_steps):
        spec = spec * half
        k1 = rhs(spec)
        k2 = rhs(spec + 0.5 * dz * k1)
        k3 = rhs(spec + 0.5 * dz * k2)
        k4 = rhs(spec + dz * k3)
        spec = spec + dz / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        spec = spec * half
    return np.fft.irfft(spec, n)


def harmonic_amplitudes(signal: np.ndarray, dt: float, f0: float, n_max: int = 5,
                        t_start: float = 0.0, n_periods: int | None = None) -> np.ndarray:
    """Amplitud de pico de los armónicos ``n f0`` (n = 1..``n_max``) en una ventana de periodos enteros.

    La ventana empieza en ``t_start`` (relativo al inicio de ``signal``) y dura
    ``n_periods`` periodos de ``f0`` (por defecto, todos los que caben): con un
    número entero de periodos de una señal periódica la DFT no tiene fugas.
    """
    signal = np.asarray(signal, float)
    t = np.arange(signal.size) * dt
    if n_periods is None:
        n_periods = int((t[-1] - t_start) * f0)
    sel = (t >= t_start) & (t < t_start + n_periods / f0)
    tt, x = t[sel], signal[sel]
    span = tt.size * dt
    return np.array([2.0 * np.abs(np.sum(x * np.exp(-2j * np.pi * k * f0 * tt))) * dt / span
                     for k in range(1, n_max + 1)])


# ---------------------------------------------------------------------------
# Onda plana 1D con el solver 2D
# ---------------------------------------------------------------------------
def tone_burst(t: np.ndarray, f0: float, n_cycles: float, ramp_cycles: float = 2.0) -> np.ndarray:
    """Tren de ``n_cycles`` ciclos de seno con rampas de Hann de ``ramp_cycles`` ciclos al principio y al final."""
    total = n_cycles / f0
    ramp = ramp_cycles / f0
    up = 0.5 * (1.0 - np.cos(np.pi * np.clip(t / ramp, 0.0, 1.0)))
    down = 0.5 * (1.0 - np.cos(np.pi * np.clip((total - t) / ramp, 0.0, 1.0)))
    return np.where((t >= 0) & (t <= total), up * down, 0.0) * np.sin(2.0 * np.pi * f0 * t)


@dataclass
class PlaneWaveRun:
    """Trazas de presión ``traces[k]`` a las distancias ``distances[k]`` de la fuente (m)."""

    t: np.ndarray
    dt: float
    distances: np.ndarray
    traces: np.ndarray
    solver: ElasticSolver
    elapsed_s: float


def plane_wave_strip(
    tissue: str,
    f0: float,
    p0: float,
    dx: float,
    distances,
    n_cycles: float = 10.0,
    nonlinear: bool = True,
    attenuation: bool = False,
    n_mechanisms: int = 3,
    npml: int = 10,
    backend: str = "numpy",
    beta: float | None = None,
    t_extra: float = 0.0,
    cfl: float = 0.9,
) -> PlaneWaveRun:
    """Onda plana de un tren de ``n_cycles`` ciclos y amplitud ``p0`` en un medio homogéneo ``tissue``.

    La franja tiene ``2 npml + 6`` columnas; la fuente de presión cubre todas
    (también las de la CPML lateral) y el campo queda exactamente invariante en
    x, así que el problema es 1D. La fuente aditiva emite ``p0`` hacia cada
    lado; la onda que sube se absorbe en la CPML superior. ``distances``:
    profundidades de los receptores bajo la fuente. ``backend`` es "numpy" por
    defecto: con filas de ~26 celdas el reparto en hilos de Numba cuesta más
    que el cálculo (medido: 0.9 s con NumPy frente a 1.2 s con Numba en un
    hilo y 20-24 s con 4 hilos en una máquina cargada).
    """
    distances = np.asarray(distances, float)
    nx = 2 * npml + 6
    j_src = npml + 4
    nz = j_src + int(np.ceil(distances.max() / dx)) + npml + 8
    grid = Grid2D(nx=nx, nz=nz, dx=dx)
    labels = np.full(grid.shape, TISSUE_INDEX[tissue], dtype=np.int32)
    ph = Phantom(grid, labels)
    solver = ElasticSolver(ph, f0, npml=npml, n_mechanisms=n_mechanisms, attenuation=attenuation, scattering=0.0,
                           backend=backend, nonlinear=nonlinear, beta=beta, cfl=cfl)
    c = ACOUSTIC[tissue].c_p
    t_end = n_cycles / f0 + distances.max() / c + t_extra
    nt = int(np.ceil(t_end / solver.dt))
    t = solver.time_axis(nt)
    i = np.arange(nx)
    sig = (p0 * tone_burst(t, f0, n_cycles))[None, :]
    solver.add_source(Source(np.full(nx, j_src), i, np.zeros(nx, int), sig, "pressure"))
    js = j_src + np.rint(distances / dx).astype(int)
    ic = np.arange(npml, nx - npml)
    jj = np.repeat(js, ic.size)
    ii = np.tile(ic, js.size)
    ch = np.repeat(np.arange(js.size), ic.size)
    solver.add_receiver("p", Receiver(jj, ii, ch, js.size, "p"))
    res = solver.run(nt, track_peak=False)
    return PlaneWaveRun(t, solver.dt, (js - j_src) * dx, res.traces["p"], solver, res.elapsed_s)


def medium_wavenumber(solver: ElasticSolver, cell: tuple[int, int] = (0, 0)):
    """``k(f)`` complejo del modelo de atenuación del solver en ``cell`` (para :func:`burgers_march`).

    Con ``n_mechanisms = 0`` (sin atenuación) devuelve ``2 pi f / c``.
    """
    m = solver.medium
    j, i = cell
    c0 = float(m.cp[j, i])
    if not solver.n_mech:
        return lambda f: 2.0 * np.pi * np.asarray(f) / c0
    from . import attenuation as att

    w = m.weights("p")[:, j, i]

    def k_of(f):
        f = np.asarray(f, float)
        c_ph, alpha = att.model_wave(c0, w, m.tau_sigma, solver.f0, np.maximum(f, 1.0))
        return 2.0 * np.pi * f / c_ph - 1j * alpha

    return k_of


# ---------------------------------------------------------------------------
# Imagen armónica
# ---------------------------------------------------------------------------
def harmonic_bandpass(rf: np.ndarray, dt: float, fc: float, rel_bandwidth: float = 0.6) -> np.ndarray:
    """Filtro paso banda gaussiano de fase cero centrado en ``fc`` (ancho a -6 dB = ``rel_bandwidth`` fc).

    Se aplica en frecuencia sobre el último eje, sin retardo (la imagen no se desplaza).
    """
    rf = np.asarray(rf, float)
    n = rf.shape[-1]
    f = np.fft.rfftfreq(n, dt)
    sigma = rel_bandwidth * fc / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    h = np.exp(-0.5 * ((f - fc) / sigma) ** 2)
    return np.fft.irfft(np.fft.rfft(rf, axis=-1) * h, n, axis=-1)


def pulse_inversion(rf_pos: np.ndarray, rf_neg: np.ndarray) -> np.ndarray:
    """Suma de los ecos de dos emisiones de polaridad opuesta.

    La parte lineal (y todos los armónicos impares) se cancela; quedan los
    pares, sobre todo el 2.º armónico y la componente de baja frecuencia
    (diferencia). En un medio lineal la suma es cero exacto: el solver es
    lineal e impar en la fuente también en coma flotante.
    """
    return np.asarray(rf_pos, float) + np.asarray(rf_neg, float)
