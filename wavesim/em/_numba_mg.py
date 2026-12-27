"""Kernels Numba del multigrid de agregación (``em.multigrid``): suavizado Gauss-Seidel rojo-negro y transferencias.

Cada nivel es un operador de 5 puntos simétrico ``A = D - F`` con conductancias de cara ``fx[j, i]`` (entre las
celdas ``(j, i)`` y ``(j, i + 1)``) y ``fz[j, i]`` (entre ``(j, i)`` y ``(j + 1, i)``), nulas en el último
índice. Sirven igual para coeficientes reales (difusión óptica) y complejos (admitividad).
"""

from __future__ import annotations

from numba import njit, prange


@njit(cache=True)
def gs_color(x, b, fx, fz, invd, color):
    """Una pasada de Gauss-Seidel sobre las celdas de un color del tablero ((j + i) % 2 == color)."""
    nz, nx = x.shape
    for j in range(nz):
        for i in range((j + color) % 2, nx, 2):
            s = b[j, i]
            if i > 0:
                s += fx[j, i - 1] * x[j, i - 1]
            if i < nx - 1:
                s += fx[j, i] * x[j, i + 1]
            if j > 0:
                s += fz[j - 1, i] * x[j - 1, i]
            if j < nz - 1:
                s += fz[j, i] * x[j + 1, i]
            x[j, i] = s * invd[j, i]


@njit(cache=True)
def residual(r, b, x, fx, fz, d):
    """``r = b - A x``."""
    nz, nx = x.shape
    for j in range(nz):
        for i in range(nx):
            s = d[j, i] * x[j, i]
            if i > 0:
                s -= fx[j, i - 1] * x[j, i - 1]
            if i < nx - 1:
                s -= fx[j, i] * x[j, i + 1]
            if j > 0:
                s -= fz[j - 1, i] * x[j - 1, i]
            if j < nz - 1:
                s -= fz[j, i] * x[j + 1, i]
            r[j, i] = b[j, i] - s


@njit(cache=True)
def restrict_sum(rc, r):
    """Restricción por suma sobre agregados 2x2 (la traspuesta de la prolongación constante)."""
    nz, nx = r.shape
    rc[:, :] = 0
    for j in range(nz):
        for i in range(nx):
            rc[j // 2, i // 2] += r[j, i]


@njit(cache=True)
def prolong_add(x, xc, w):
    """``x += w * P xc`` con ``P`` constante a trozos sobre los agregados 2x2."""
    nz, nx = x.shape
    for j in range(nz):
        for i in range(nx):
            x[j, i] += w * xc[j // 2, i // 2]


@njit(cache=True)
def dense_apply(out, m, v):
    """``out = m @ v`` sin BLAS: en el nivel más grueso las llamadas multihilo cuestan más que el producto."""
    n = v.size
    for a in range(n):
        s = m[a, 0] * v[0]
        for c in range(1, n):
            s += m[a, c] * v[c]
        out[a] = s


# --------------------------------------------------------------------------
# Lo mismo en 3D, con operadores de 7 puntos. Repartido entre hilos por planos: los de un color sólo leen del otro.
# --------------------------------------------------------------------------
@njit(cache=True, parallel=True)
def gs_color3(x, b, fx, fy, fz, invd, color):
    """Como ``gs_color``, con ``fy[k, j, i]`` entre ``(k, j, i)`` y ``(k, j + 1, i)``."""
    nz, ny, nx = x.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range((k + j + color) % 2, nx, 2):
                if invd[k, j, i] == 0:
                    continue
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


@njit(cache=True, parallel=True)
def residual3(r, b, x, fx, fy, fz, d):
    """``r = b - A x``."""
    nz, ny, nx = x.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                if d[k, j, i] == 0:
                    r[k, j, i] = 0
                    continue
                s = b[k, j, i] - d[k, j, i] * x[k, j, i]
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
                r[k, j, i] = s


@njit(cache=True, parallel=True)
def restrict_sum3(rc, r):
    """Suma sobre agregados 2x2x2."""
    nz, ny, nx = r.shape
    for kc in prange(rc.shape[0]):
        rc[kc] = 0
        for k in range(2 * kc, min(2 * kc + 2, nz)):
            for j in range(ny):
                for i in range(nx):
                    rc[kc, j // 2, i // 2] += r[k, j, i]


@njit(cache=True, parallel=True)
def prolong_add3(x, xc, w):
    """``x += w * P xc`` sobre agregados 2x2x2."""
    nz, ny, nx = x.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x[k, j, i] += w * xc[k // 2, j // 2, i // 2]


@njit(cache=True, parallel=True)
def pair_products3(out, fields, ax, bx, ay, by, az, bz, factor, active):
    """Sensibilidad de cada par de campos en cada bloque de ``factor``³ celdas.

    ``fields[k, j, i, n]``: potencial del campo ``n``. ``ax[k, j, i]`` y ``bx`` son las derivadas de la conductancia de
    la cara entre ``i`` e ``i + 1`` respecto al cambio relativo de cada una de las dos celdas. ``active[K, J, I]``: la
    fila de ``out`` de cada bloque, o -1. Los pares van en el orden ``(0, 0), (0, 1)... (1, 1)...``
    """
    nz, ny, nx, n = fields.shape
    for kc in prange(active.shape[0]):
        # las caras hacia +z del plano anterior al bloque también tocan sus celdas
        for k in range(max(kc * factor - 1, 0), min((kc + 1) * factor, nz)):
            mine = k // factor == kc
            for j in range(ny):
                for i in range(nx):
                    here = active[kc, j // factor, i // factor]
                    for axis in range(3):
                        if axis == 0:
                            if not mine or i == nx - 1:
                                continue
                            wa, wb = ax[k, j, i], bx[k, j, i]
                            k2, j2, i2 = k, j, i + 1
                        elif axis == 1:
                            if not mine or j == ny - 1:
                                continue
                            wa, wb = ay[k, j, i], by[k, j, i]
                            k2, j2, i2 = k, j + 1, i
                        else:
                            if k == nz - 1:
                                continue
                            wa, wb = az[k, j, i], bz[k, j, i]
                            k2, j2, i2 = k + 1, j, i
                        if wa == 0 and wb == 0:
                            continue
                        there = active[kc, j2 // factor, i2 // factor] if k2 // factor == kc else -1
                        first, m = here if mine else -1, 0
                        for p in range(n):
                            dp = fields[k, j, i, p] - fields[k2, j2, i2, p]
                            for q in range(p, n):
                                e = dp * (fields[k, j, i, q] - fields[k2, j2, i2, q])
                                if first >= 0:
                                    out[first, m] += wa * e
                                if there >= 0:
                                    out[there, m] += wb * e
                                m += 1


@njit(cache=True, parallel=True)
def block_faces(out, labels, y, m, dx, axis, mode):
    """Conductancia de la cara de cada bloque de ``m``³ celdas (``m`` = 1 o par) con el siguiente en ``axis`` (0 = z).

    Cada una de las ``m``² columnas de celdas que va del centro de un bloque al del otro es una resistencia en serie, y
    todas van en paralelo. ``y[etiqueta]``: admitividad, 0 donde no circula corriente. ``mode`` 1 y 2: la derivada
    respecto al cambio relativo de la admitividad del primer bloque o del segundo.
    """
    nz, ny, nx = out.shape
    half = max(m // 2, 1)
    part = 0.5 if m == 1 else 1.0  # con bloques de una celda, cada una pone la mitad de sí misma
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                out[k, j, i] = 0
                if (k if axis == 0 else j if axis == 1 else i) == out.shape[axis] - 1:
                    continue
                total = 0.0 * y[0]
                for a in range(m):
                    for b in range(m):
                        mine, other, blocked = 0.0 * y[0], 0.0 * y[0], False
                        for s in range(-half, half):
                            along = m + s if m > 1 else s + 1  # la mitad final de uno y la inicial del otro
                            if axis == 0:
                                value = y[labels[k * m + along, j * m + a, i * m + b]]
                            elif axis == 1:
                                value = y[labels[k * m + a, j * m + along, i * m + b]]
                            else:
                                value = y[labels[k * m + a, j * m + b, i * m + along]]
                            if value == 0:
                                blocked = True
                                break
                            if s < 0:
                                mine += part / value
                            else:
                                other += part / value
                        if blocked:
                            continue
                        whole = mine + other
                        if mode == 0:
                            total += dx / whole
                        else:
                            total += dx * (mine if mode == 1 else other) / (whole * whole)
                out[k, j, i] = total


@njit(cache=True, parallel=True)
def block_mean(out, labels, y, m):
    """Admitividad media de las celdas con corriente de cada bloque."""
    nz, ny, nx = out.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                total, count = 0.0 * y[0], 0
                for c in range(k * m, k * m + m):
                    for b in range(j * m, j * m + m):
                        for a in range(i * m, i * m + m):
                            value = y[labels[c, b, a]]
                            if value != 0:
                                total += value
                                count += 1
                out[k, j, i] = total / max(count, 1)
