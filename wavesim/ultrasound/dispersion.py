"""Corrección de la dispersión numérica de los solvers FDTD elásticos (2D y 3D).

El salto temporal leapfrog es de 2.º orden: una oscilación de pulsación ``w`` del
problema semidiscreto (exacto en el tiempo) sale en la simulación con la pulsación
``w'`` que cumple ``w = (2/dt) sin(w' dt/2)``. Es un error que sólo depende de ``w`` y
de ``dt``, no del medio ni del camino: las ondas llegan antes (``(w dt)²/8`` en
velocidad de grupo; un 0.6 % con CFL 0.9 y 15 puntos por longitud de onda) y el pulso
se deforma más cuanto más lejos viaja.

Por eso se puede quitar sin tocar el solver ni reducir el paso, cambiando de escala el
eje de frecuencias de las señales de la fuente antes de simular (:func:`predistort`) y
el de las trazas después (:func:`correct`): Stork, 75th EAGE Conf., 2013; Wang & Xu,
Geophysics 80:WA95, 2015; Koene et al., Geophys J Int 213:1192, 2018.

Queda el error espacial (4.º orden, ``-3 (k dx)⁴/640`` en velocidad de fase), de signo
contrario: retrasa las ondas. Con hueso en el dominio el paso de tiempo es corto y, a
8-12 puntos por longitud de onda, los dos errores se compensan en parte en el tejido
blando, así que quitar sólo el temporal empeora la imagen. El espacial depende del
camino y no se puede quitar en general, pero sí para una onda de velocidad ``c`` que
viaje por un eje de la malla, con el mismo cambio de escala: es lo que hace ``spacing=(dx,
c)``. Para otras velocidades queda la fracción ``1 - (c/c')⁴`` de su error (-27 % en grasa con
la referencia a 1540 m/s) y en diagonal la referencia sobrecorrige, porque allí el
error es la cuarta parte. En la cortical (más del doble de rápida) su error propio es
despreciable y aparece el de la referencia: para una onda que viaja sobre todo por el
hueso conviene sólo la corrección temporal.

La correspondencia es exacta para la parte elástica. En las memorias viscoelásticas
(Crank-Nicolson) el símbolo es ``tan`` en vez de ``sin``: queda un error relativo de
``(w dt)²/8`` sobre la atenuación, no sobre la velocidad.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .analytic import _stencil

#: Contenido (relativo al máximo) que se da por nulo: el redondeo de los campos float32 está en ~1e-7
_FLOOR = 1e-7
#: Anchura del núcleo de Kaiser-Bessel de ``_fourier_at``: con sobremuestreo 2 y 14 puntos el error es ~1e-12
_KERNEL = 14


def _frequency_maps(dt: float, spacing: tuple[float, float] | None):
    """``(exacta, simulada, límite)``: la pulsación exacta de la que sale simulada como ``w'``, su inversa y la
    mayor pulsación exacta que la malla propaga."""
    half = 0.5 * dt
    if spacing is None:
        return (lambda w: np.sin(w * half) / half, lambda w: np.arcsin(np.minimum(w * half, 1.0)) / half, 1.0 / half)
    dx, c = spacing
    k = np.linspace(0.0, np.pi / dx, 4097)
    exact, discrete = c * k, 2.0 * c / dx * _stencil(k, dx)
    return (lambda w: np.interp(np.sin(w * half) / half, discrete, exact, right=np.inf),
            lambda w: np.arcsin(np.minimum(np.interp(w, exact, discrete) * half, 1.0)) / half, exact[-1])


def predistort(signals: np.ndarray, dt: float, offset: float, spacing: tuple[float, float] | None = None) -> np.ndarray:
    """Señales de fuente ``(canales, nt)`` que dan en la simulación la respuesta a ``signals`` sin dispersión.

    ``signals[:, n]`` es el valor en ``(n + 1) dt``, como en ``time_axis``. ``offset`` es el adelanto,
    en pasos, del incremento del solver respecto a ese instante: 0.5 en las fuentes de presión (el paso
    ``n`` integra de ``n dt`` a ``(n + 1) dt``) y 1 en las de fuerza (de ``(n - 1/2) dt`` a ``(n + 1/2) dt``).
    ``spacing``: ``(dx, c)`` para quitar también el error espacial de una onda axial de velocidad ``c``.
    """
    out = _rescale(signals, dt, _frequency_maps(dt, spacing)[0], 0.0, offset)
    # Sin esto las colas de redondeo obligarían al solver a aplicar la fuente en todos los pasos
    out[np.abs(out) < _FLOOR * np.abs(out).max(initial=0.0)] = 0.0
    return out


def correct(traces: np.ndarray, dt: float, offset: float, spacing: tuple[float, float] | None = None) -> np.ndarray:
    """Trazas ``(canales, nt)`` sin dispersión, en los instantes ``(n + 1) dt``.

    ``offset``: adelanto, en pasos, con que el solver registra la magnitud: 0 en la presión y 0.5 en las
    velocidades, que viven en ``(n + 1/2) dt``. ``spacing``: como en :func:`predistort`.
    """
    _, simulated, limit = _frequency_maps(dt, spacing)
    return _rescale(traces, dt, simulated, offset, 0.0, w_limit=limit)


@contextmanager
def predistorted(sources, nt: int, dt: float, spacing: tuple[float, float] | None = None):
    """Durante el ``with``, las señales de ``sources`` (``Source`` o ``Source3D``) son las de :func:`predistort`."""
    originals = [s.signals for s in sources]
    try:
        for s in sources:
            s.signals = predistort(s.signals[:, :nt], dt, 0.5 if s.kind == "pressure" else 1.0, spacing)
        yield
    finally:
        for s, signals in zip(sources, originals):
            s.signals = signals


def _fourier_at(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """``sum_n x[..., n] exp(-i theta_k n)`` en frecuencias ``theta`` (rad por muestra) que no están igual de separadas.

    Es una transformada rápida con sobremuestreo e interpolación (NUFFT de tipo 2; Fessler & Sutton, IEEE Trans.
    Signal Process. 51:560, 2003): la suma directa tardaba tanto como la propia simulación.
    """
    n = x.shape[-1]
    m, half = max(2 * n, 2 * _KERNEL), n // 2
    beta = np.pi * _KERNEL * (1.0 - 0.5 * n / m)
    centered = np.arange(n) - half  # el núcleo sólo es preciso si las muestras están centradas en 0
    root = np.sqrt(beta**2 - (np.pi * _KERNEL * centered / m) ** 2)
    padded = np.zeros((*x.shape[:-1], m))
    padded[..., centered % m] = x * root / (_KERNEL * np.sinh(root))
    fine = np.fft.fft(padded, axis=-1)
    u = theta * m / (2.0 * np.pi)
    first = np.floor(u).astype(int) - _KERNEL // 2 + 1
    out = np.zeros((*x.shape[:-1], theta.size), complex)
    for j in range(_KERNEL):
        s = 2.0 * (u - first - j) / _KERNEL
        out += fine[..., (first + j) % m] * np.i0(beta * np.sqrt(np.maximum(1.0 - s**2, 0.0)))
    return out * np.exp(-1j * theta * half)


def _rescale(x: np.ndarray, dt: float, source_omega, offset_in: float, offset_out: float,
             w_limit: float = np.inf) -> np.ndarray:
    """``y`` con espectro ``Y(w) = X(source_omega(w))``.

    ``x[:, n]`` está en ``(n + 1 - offset_in) dt`` e ``y[:, n]`` en ``(n + 1 - offset_out) dt``. Sólo se calcula
    la banda con contenido.
    """
    x = np.asarray(x, float)
    nt = x.shape[-1]
    size = np.abs(x).max(axis=0)
    if not size.any():
        return np.zeros_like(x)
    n_used = np.nonzero(size > _FLOOR * size.max())[0][-1] + 1  # en una fuente, sólo la duración del pulso
    m = 2 * nt  # el doble de longitud: lo que se retrasa no da la vuelta
    w = 2.0 * np.pi * np.fft.rfftfreq(m, dt)
    amp = np.abs(np.fft.rfft(x, m, axis=-1)).max(axis=0)
    w_top = w[np.nonzero(amp > _FLOOR * amp.max())[0][-1]]
    w_in = source_omega(w)
    keep = np.nonzero((w_in <= w_top) & (w < w_limit))[0]
    spec = np.zeros((*x.shape[:-1], w.size), complex)
    # La muestra 0 está en (1 - offset_in) dt
    spec[..., keep] = _fourier_at(x[..., :n_used], w_in[keep] * dt) * np.exp(-1j * w_in[keep] * (1 - offset_in) * dt)
    spec *= np.exp(-1j * w * offset_out * dt)
    return np.fft.irfft(spec, m, axis=-1)[..., 1:nt + 1]
