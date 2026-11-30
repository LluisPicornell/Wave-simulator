"""Núcleos Numba de ``voxelize`` (mismos algoritmos que las versiones NumPy de referencia)."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def crossings(tri, na, nb, nr, ja, jb):
    """Recuento de cruces por (columna, primera celda tras el cruce), como ``_crossings_numpy``."""
    counts = np.zeros((na, nb, nr + 1), np.int32)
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


@njit(cache=True, parallel=True)
def edt_lines(f):
    """Transformada de distancia al cuadrado 1D (Felzenszwalb) de cada fila de ``f``."""
    L, n = f.shape
    out = np.empty_like(f)
    for r in prange(L):
        v = np.zeros(n, np.int64)
        z = np.empty(n + 1)
        k = 0
        z[0] = -np.inf
        z[1] = np.inf
        for q in range(1, n):
            s = ((f[r, q] + q * q) - (f[r, v[k]] + v[k] * v[k])) / (2.0 * (q - v[k]))
            while s <= z[k]:
                k -= 1
                s = ((f[r, q] + q * q) - (f[r, v[k]] + v[k] * v[k])) / (2.0 * (q - v[k]))
            k += 1
            v[k] = q
            z[k] = s
            z[k + 1] = np.inf
        k = 0
        for q in range(n):
            while z[k + 1] < q:
                k += 1
            out[r, q] = (q - v[k]) ** 2 + f[r, v[k]]
    return out
