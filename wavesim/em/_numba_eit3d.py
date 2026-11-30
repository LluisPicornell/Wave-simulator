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
