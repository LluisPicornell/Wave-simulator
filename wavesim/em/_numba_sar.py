"""Kernel Numba de la SAR promediada en cubos (``em.sar``)."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, inline="always")
def _until(total, z, y, x):
    """Suma de todo lo que hay antes del punto ``(z, y, x)``, en celdas; dentro de una celda es proporcional."""
    nz, ny, nx = total.shape
    k, j, i = min(int(z), nz - 2), min(int(y), ny - 2), min(int(x), nx - 2)
    a, b, c = z - k, y - j, x - i
    return ((1 - a) * ((1 - b) * ((1 - c) * total[k, j, i] + c * total[k, j, i + 1])
                       + b * ((1 - c) * total[k, j + 1, i] + c * total[k, j + 1, i + 1]))
            + a * ((1 - b) * ((1 - c) * total[k + 1, j, i] + c * total[k + 1, j, i + 1])
                   + b * ((1 - c) * total[k + 1, j + 1, i] + c * total[k + 1, j + 1, i + 1])))


@njit(cache=True, inline="always")
def _inside(total, z0, z1, y0, y1, x0, x1):
    return (_until(total, z1, y1, x1) - _until(total, z0, y1, x1) - _until(total, z1, y0, x1)
            - _until(total, z1, y1, x0) + _until(total, z0, y0, x1) + _until(total, z0, y1, x0)
            + _until(total, z1, y0, x0) - _until(total, z0, y0, x0))


@njit(cache=True, parallel=True)
def cubes(out, side, solid, power, mass, volume, goal, most_air):
    """SAR media (W/kg) del cubo con ``goal`` kg centrado en cada celda de tejido, y su lado en celdas.

    ``power``, ``mass`` y ``volume`` son sumas acumuladas en los tres ejes. Se queda en -1 si el cubo se sale de la
    malla o lleva más de ``most_air`` de aire.
    """
    nz, ny, nx = out.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                out[k, j, i] = -1.0
                if not solid[k, j, i]:
                    continue
                z, y, x = k + 0.5, j + 0.5, i + 0.5
                room = min(z, y, x, nz - z, ny - y, nx - x)
                h, m = 0.5, 0.0
                for _ in range(40):
                    h = min(h, room)
                    m = _inside(mass, z - h, z + h, y - h, y + h, x - h, x + h)
                    if abs(m - goal) < 1e-3 * goal or (h == room and m < goal):
                        break
                    h *= min(max((goal / max(m, 1e-30)) ** (1.0 / 3.0), 0.5), 2.0)
                if abs(m - goal) >= 1e-3 * goal:
                    continue
                tissue = _inside(volume, z - h, z + h, y - h, y + h, x - h, x + h)
                if tissue < (1.0 - most_air) * 8.0 * h**3:
                    continue
                out[k, j, i] = _inside(power, z - h, z + h, y - h, y + h, x - h, x + h) / m
                side[k, j, i] = 2.0 * h


@njit(cache=True)
def spread(out, value, side):
    """Lleva a cada celda el mayor valor de los cubos en los que cae su centro."""
    nz, ny, nx = value.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                v = value[k, j, i]
                if v < 0.0:
                    continue
                h = np.int64(0.5 * side[k, j, i])
                for c in range(max(k - h, 0), min(k + h + 1, nz)):
                    for b in range(max(j - h, 0), min(j + h + 1, ny)):
                        for a in range(max(i - h, 0), min(i + h + 1, nx)):
                            if out[c, b, a] < v:
                                out[c, b, a] = v
