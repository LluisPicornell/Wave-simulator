"""Núcleos Numba de ``voxelize`` (mismos algoritmos que las versiones NumPy de referencia)."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def crossings(tri, na, nb, nr, ja, jb):
    """Recuento de cruces por (columna, primera celda tras el cruce), como ``_crossings_numpy``."""
    counts = np.zeros((na, nb, nr + 1), np.uint8)  # módulo 256: basta para la paridad y el módulo 4
    for t in range(tri.shape[0]):
        Ax, Ay, Ar = tri[t, 0, 0], tri[t, 0, 1], tri[t, 0, 2]
        e1x, e1y, e1r = tri[t, 1, 0] - Ax, tri[t, 1, 1] - Ay, tri[t, 1, 2] - Ar
        e2x, e2y, e2r = tri[t, 2, 0] - Ax, tri[t, 2, 1] - Ay, tri[t, 2, 2] - Ar
        det = e1x * e2y - e1y * e2x
        if det == 0.0:
            continue
        lo_a = min(Ax, Ax + e1x, Ax + e2x)
        hi_a = max(Ax, Ax + e1x, Ax + e2x)
        lo_b = min(Ay, Ay + e1y, Ay + e2y)
        hi_b = max(Ay, Ay + e1y, Ay + e2y)
        a0 = max(int(np.ceil(lo_a - ja)), 0)
        a1 = min(int(np.floor(hi_a - ja)) + 1, na)
        b0 = max(int(np.ceil(lo_b - jb)), 0)
        b1 = min(int(np.floor(hi_b - jb)) + 1, nb)
        for ia in range(a0, a1):
            qx = ia + ja - Ax
            for ib in range(b0, b1):
                qy = ib + jb - Ay
                u = (qx * e2y - qy * e2x) / det
                v = (e1x * qy - e1y * qx) / det
                if u >= 0.0 and v >= 0.0 and u + v <= 1.0:
                    r = Ar + u * e1r + v * e2r
                    idx = int(np.ceil(r))
                    if idx < 0:
                        idx = 0
                    elif idx > nr:
                        idx = nr
                    counts[ia, ib, idx] += 1
    return counts


@njit(cache=True)
def _edt_1d(f, d, v, z):
    n = f.shape[0]
    k = 0
    v[0] = 0
    z[0] = -np.inf
    z[1] = np.inf
    for q in range(1, n):
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * (q - v[k]))
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * (q - v[k]))
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = np.inf
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) ** 2 + f[v[k]]


@njit(cache=True, parallel=True)
def edt3d(f):
    """Transformada de distancia al cuadrado 3D en el sitio (``f``: 0 en el fondo, enorme dentro), float64."""
    nz, ny, nx = f.shape
    for k in prange(nz):
        buf, out = np.empty(nx), np.empty(nx)
        v, z = np.empty(nx, np.int64), np.empty(nx + 1)
        for j in range(ny):
            for i in range(nx):
                buf[i] = f[k, j, i]
            _edt_1d(buf, out, v, z)
            for i in range(nx):
                f[k, j, i] = out[i]
    for k in prange(nz):
        buf, out = np.empty(ny), np.empty(ny)
        v, z = np.empty(ny, np.int64), np.empty(ny + 1)
        for i in range(nx):
            for j in range(ny):
                buf[j] = f[k, j, i]
            _edt_1d(buf, out, v, z)
            for j in range(ny):
                f[k, j, i] = out[j]
    for j in prange(ny):
        buf, out = np.empty(nz), np.empty(nz)
        v, z = np.empty(nz, np.int64), np.empty(nz + 1)
        for i in range(nx):
            for k in range(nz):
                buf[k] = f[k, j, i]
            _edt_1d(buf, out, v, z)
            for k in range(nz):
                f[k, j, i] = out[k]


@njit(cache=True, parallel=True)
def mask_to_distance(mask, dx, offset):
    """Distancia (float32) de cada celda ``True`` a la celda ``False`` más cercana, menos ``offset·dx``."""
    nz, ny, nx = mask.shape
    f = np.empty((nz, ny, nx))
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                f[k, j, i] = 1e20 if mask[k, j, i] else 0.0
    edt3d(f)
    out = np.empty((nz, ny, nx), np.float32)
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                out[k, j, i] = np.sqrt(f[k, j, i]) * dx - offset * dx
    return out
