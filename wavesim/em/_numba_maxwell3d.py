"""Kernels Numba del FDTD de Maxwell en 3D (``em.maxwell3d``). Cada celda sólo escribe en sí misma."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def step_h(ex, ey, ez, hx, hy, hz, ch):
    """``H -= ch * rot(E)``, con diferencias hacia delante."""
    nz, ny, nx = ex.shape
    for kp in prange(nz - 1):
        k = np.int64(kp)  # el índice de prange es uint64: al restarle un entero saldría un real
        for j in range(ny - 1):
            for i in range(nx - 1):
                hx[k, j, i] -= ch * (ez[k, j + 1, i] - ez[k, j, i] - ey[k + 1, j, i] + ey[k, j, i])
                hy[k, j, i] -= ch * (ex[k + 1, j, i] - ex[k, j, i] - ez[k, j, i + 1] + ez[k, j, i])
                hz[k, j, i] -= ch * (ey[k, j, i + 1] - ey[k, j, i] - ex[k, j + 1, i] + ex[k, j, i])


@njit(cache=True, parallel=True)
def step_e(ex, ey, ez, hx, hy, hz, ax, ay, az, bx, by, bz):
    """``E = a * E + b * rot(H)``, con diferencias hacia atrás. En las caras de la malla E sigue siendo cero."""
    nz, ny, nx = ex.shape
    for kp in prange(1, nz - 1):
        k = np.int64(kp)
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                ex[k, j, i] = ax[k, j, i] * ex[k, j, i] + bx[k, j, i] * (
                    hz[k, j, i] - hz[k, j - 1, i] - hy[k, j, i] + hy[k - 1, j, i])
                ey[k, j, i] = ay[k, j, i] * ey[k, j, i] + by[k, j, i] * (
                    hx[k, j, i] - hx[k - 1, j, i] - hz[k, j, i] + hz[k, j, i - 1])
                ez[k, j, i] = az[k, j, i] * ez[k, j, i] + bz[k, j, i] * (
                    hy[k, j, i] - hy[k, j, i - 1] - hx[k, j, i] + hx[k, j - 1, i])


# Capas absorbentes. La derivada de ``g`` a lo largo de ``axis`` (0 = z, 1 = y, 2 = x) lleva la corrección
# ``psi <- b psi + a dg`` dentro de la capa, que empieza en la celda ``first``, y ``f`` se corrige con ella.


@njit(cache=True, parallel=True)
def absorb_h(f, c, g, psi, a, b, axis, first):
    """``f += c * psi`` con la derivada hacia delante."""
    nz, ny, nx = f.shape
    dk, dj, di = np.int64(axis == 0), np.int64(axis == 1), np.int64(axis == 2)
    last = min(first + a.size, f.shape[axis] - 1)
    k0, k1 = (first, last) if axis == 0 else (0, nz)
    j0, j1 = (first, last) if axis == 1 else (0, ny)
    i0, i1 = (first, last) if axis == 2 else (0, nx)
    for kp in prange(k0, k1):
        k = np.int64(kp)
        for j in range(j0, j1):
            n = k - k0 if axis == 0 else j - j0
            for i in range(i0, i1):
                m = i - i0 if axis == 2 else n
                d = g[k + dk, j + dj, i + di] - g[k, j, i]
                v = b[m] * psi[k - k0, j - j0, i - i0] + a[m] * d
                psi[k - k0, j - j0, i - i0] = v
                f[k, j, i] += c * v


@njit(cache=True, parallel=True)
def absorb_e(f, sign, coef, g, psi, a, b, axis, first):
    """``f += sign * coef * psi`` con la derivada hacia atrás, sin tocar las caras de la malla."""
    nz, ny, nx = f.shape
    dk, dj, di = np.int64(axis == 0), np.int64(axis == 1), np.int64(axis == 2)
    low, last = max(first, 1), min(first + a.size, f.shape[axis] - 1)
    k0, k1 = (low, last) if axis == 0 else (1, nz - 1)
    j0, j1 = (low, last) if axis == 1 else (1, ny - 1)
    i0, i1 = (low, last) if axis == 2 else (1, nx - 1)
    skip = low - first
    for kp in prange(k0, k1):
        k = np.int64(kp)
        for j in range(j0, j1):
            n = (k - k0 if axis == 0 else j - j0) + skip
            for i in range(i0, i1):
                m = i - i0 + skip if axis == 2 else n
                d = g[k, j, i] - g[k - dk, j - dj, i - di]
                v = b[m] * psi[k - k0, j - j0, i - i0] + a[m] * d
                psi[k - k0, j - j0, i - i0] = v
                f[k, j, i] += sign * coef[k, j, i] * v


@njit(cache=True)
def drive(f, cells, coef, amplitude, turn):
    """``f += coef * Re(amplitude * turn)`` en las celdas ``cells`` (índices planos)."""
    flat = f.ravel()
    for m in range(cells.size):
        flat[cells[m]] += coef[m] * (amplitude[m].real * turn.real - amplitude[m].imag * turn.imag)
