"""Kernels Numba del potencial cuasi-estático 3D (``em.eit3d``).

El operador es ``A = D - F`` de 7 puntos con conductancias de cara ``fx, fy, fz`` de la forma completa
``(nz, ny, nx)``: ``fx[k, j, i]`` une ``(k, j, i)`` con ``(k, j, i + 1)`` (nula en el último índice), igual en
``fy`` (eje j) y ``fz`` (eje k). Los valores son complejos (admitividad) y el sistema simétrico no hermítico.
"""

from __future__ import annotations

from numba import njit


@njit(cache=True)
def apply(phi, fx, fy, fz, shunt, out):
    """``out = A phi``: corriente neta que sale de cada celda (más la derivación ``shunt * phi``)."""
    nz, ny, nx = phi.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                p = phi[k, j, i]
                s = shunt[k, j, i] * p
                if i < nx - 1:
                    s += fx[k, j, i] * (p - phi[k, j, i + 1])
                if i > 0:
                    s += fx[k, j, i - 1] * (p - phi[k, j, i - 1])
                if j < ny - 1:
                    s += fy[k, j, i] * (p - phi[k, j + 1, i])
                if j > 0:
                    s += fy[k, j - 1, i] * (p - phi[k, j - 1, i])
                if k < nz - 1:
                    s += fz[k, j, i] * (p - phi[k + 1, j, i])
                if k > 0:
                    s += fz[k - 1, j, i] * (p - phi[k - 1, j, i])
                out[k, j, i] = s


@njit(cache=True)
def ssor(r, fx, fy, fz, diag, out):
    """``out = M^-1 r`` con ``M = (D - L) D^-1 (D - U)``: SSOR simétrico (omega = 1), válido para COCG.

    Barrido hacia delante ``(D - L) w = r`` y hacia atrás ``(D - U) z = D w``. Las caras con celdas no libres
    deben llegar ya anuladas en ``fx, fy, fz`` y esas celdas con ``diag = 1``.
    """
    nz, ny, nx = r.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                s = r[k, j, i]
                if i > 0:
                    s += fx[k, j, i - 1] * out[k, j, i - 1]
                if j > 0:
                    s += fy[k, j - 1, i] * out[k, j - 1, i]
                if k > 0:
                    s += fz[k - 1, j, i] * out[k - 1, j, i]
                out[k, j, i] = s / diag[k, j, i]
    for k in range(nz - 1, -1, -1):
        for j in range(ny - 1, -1, -1):
            for i in range(nx - 1, -1, -1):
                s = 0.0 * r[k, j, i]
                if i < nx - 1:
                    s += fx[k, j, i] * out[k, j, i + 1]
                if j < ny - 1:
                    s += fy[k, j, i] * out[k, j + 1, i]
                if k < nz - 1:
                    s += fz[k, j, i] * out[k + 1, j, i]
                out[k, j, i] += s / diag[k, j, i]


# --------------------------------------------------------------------------
# Multigrid de agregación 2x2x2 (``em.multigrid3d``): mismos operadores de 7 puntos que arriba
# --------------------------------------------------------------------------
@njit(cache=True)
def gs_color(x, b, fx, fy, fz, invd, color):
    """Una pasada de Gauss-Seidel sobre las celdas de un color del tablero ``(k + j + i) % 2 == color``."""
    nz, ny, nx = x.shape
    for k in range(nz):
        for j in range(ny):
            for i in range((k + j + color) % 2, nx, 2):
                s = b[k, j, i]
                if i > 0:
                    s += fx[k, j, i - 1] * x[k, j, i - 1]
                if i < nx - 1:
                    s += fx[k, j, i] * x[k, j, i + 1]
                if j > 0:
                    s += fy[k, j - 1, i] * x[k, j - 1, i]
                if j < ny - 1:
                    s += fy[k, j, i] * x[k, j + 1, i]
                if k > 0:
                    s += fz[k - 1, j, i] * x[k - 1, j, i]
                if k < nz - 1:
                    s += fz[k, j, i] * x[k + 1, j, i]
                x[k, j, i] = s * invd[k, j, i]


@njit(cache=True)
def residual(r, b, x, fx, fy, fz, d):
    """``r = b - A x`` con ``A = D - F`` (sin derivación aparte: ya va en ``d``)."""
    nz, ny, nx = x.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                s = d[k, j, i] * x[k, j, i]
                if i > 0:
                    s -= fx[k, j, i - 1] * x[k, j, i - 1]
                if i < nx - 1:
                    s -= fx[k, j, i] * x[k, j, i + 1]
                if j > 0:
                    s -= fy[k, j - 1, i] * x[k, j - 1, i]
                if j < ny - 1:
                    s -= fy[k, j, i] * x[k, j + 1, i]
                if k > 0:
                    s -= fz[k - 1, j, i] * x[k - 1, j, i]
                if k < nz - 1:
                    s -= fz[k, j, i] * x[k + 1, j, i]
                r[k, j, i] = b[k, j, i] - s


@njit(cache=True)
def restrict_sum(rc, r):
    """Restricción por suma sobre agregados 2x2x2 (la traspuesta de la prolongación constante)."""
    nz, ny, nx = r.shape
    rc[:, :, :] = 0
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                rc[k // 2, j // 2, i // 2] += r[k, j, i]


@njit(cache=True)
def prolong_add(x, xc, w):
    """``x += w * P xc`` con ``P`` constante a trozos sobre los agregados 2x2x2."""
    nz, ny, nx = x.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                x[k, j, i] += w * xc[k // 2, j // 2, i // 2]


@njit(cache=True)
def dense_apply(out, m, v):
    """``out = m @ v`` sin BLAS: en el nivel más grueso las llamadas multihilo cuestan más que el producto."""
    n = v.size
    for a in range(n):
        s = m[a, 0] * v[0]
        for c in range(1, n):
            s += m[a, c] * v[c]
        out[a] = s
