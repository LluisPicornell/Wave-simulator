"""Kernels Numba de los proyectores de rayos X (backend opcional de ``projection`` y ``fanbeam``).

Los dos proyectores muestrean cada rayo a paso constante con interpolación bilineal. NumPy crea para cada vista
una docena de arrays de ``n_det × n_muestras`` (incluidas las muestras que caen fuera de la malla); aquí cada rayo
es un bucle que sólo recorre las muestras de dentro, sin temporales y en paralelo por rayos.

Geometría común a haz paralelo y abanico: un rayo es un punto inicial ``(j0, i0)`` y un avance por muestra
``(dj, di)``, en coordenadas fraccionarias de píxel (fila, columna). Las imágenes llegan con un borde de ceros de
una celda (``np.pad``): así la muestra que tiene algún vecino fuera de la malla no necesita ramas.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _inside(j0, i0, dj, di, n, nz, nx):
    """Intervalo ``[k0, k1)`` de muestras del rayo con algún vecino dentro de la malla ``(nz, nx)``."""
    lo, hi = 0.0, float(n - 1)
    for p0, d, size in ((j0, dj, nz), (i0, di, nx)):
        # se exige -1 < p0 + k d < size
        if abs(d) < 1e-12:
            if not -1.0 < p0 < size:
                return 0, 0
        else:
            a, b = (-1.0 - p0) / d, (size - p0) / d
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    k0, k1 = max(int(np.floor(lo)), 0), min(int(np.ceil(hi)) + 1, n)
    # Los límites salen con error de redondeo: se ajustan con la misma expresión que usará el bucle como índice
    # (con el +1 incluido), para que ninguna muestra pueda leer fuera del borde de ceros
    while k0 < k1 and not (0.0 <= j0 + k0 * dj + 1.0 < nz + 1 and 0.0 <= i0 + k0 * di + 1.0 < nx + 1):
        k0 += 1
    while k1 > k0 and not (0.0 <= j0 + (k1 - 1) * dj + 1.0 < nz + 1 and 0.0 <= i0 + (k1 - 1) * di + 1.0 < nx + 1):
        k1 -= 1
    return k0, k1


@njit(parallel=True, cache=True)
def project_rays(padded, j0, i0, dj, di, n, step, out):
    """``out[m, r] = step · Σ_k img_m(j0 + k dj, i0 + k di)``; ``padded``: ``(n_mapas, nz + 2, nx + 2)``."""
    nz, nx = padded.shape[1] - 2, padded.shape[2] - 2
    for r in prange(j0.size):
        k0, k1 = _inside(j0[r], i0[r], dj[r], di[r], n, nz, nx)
        for m in range(padded.shape[0]):
            img = padded[m]
            acc = 0.0
            for k in range(k0, k1):
                # +1 por el borde añadido; tras sumarlo es >= 0 y truncar equivale a redondear hacia abajo
                jf, if_ = j0[r] + k * dj[r] + 1.0, i0[r] + k * di[r] + 1.0
                j, i = int(jf), int(if_)
                fj, fi = jf - j, if_ - i
                acc += ((1.0 - fj) * ((1.0 - fi) * img[j, i] + fi * img[j, i + 1])
                        + fj * ((1.0 - fi) * img[j + 1, i] + fi * img[j + 1, i + 1]))
            out[m, r] = acc * step


@njit(parallel=True, cache=True)
def back_rays(values, j0, i0, dj, di, n, nz, nx, n_chunks):
    """Adjunto exacto de ``project_rays`` (sin el factor ``step``): reparte ``values[r]`` en los cuatro vecinos.

    Dos rayos pueden escribir en el mismo píxel, así que los rayos se reparten en ``n_chunks`` grupos (uno por
    hilo), cada uno acumula en su propia imagen y se suman al final. El resultado sólo depende de ``n_chunks`` en el
    redondeo.
    """
    parts = np.zeros((n_chunks, nz + 2, nx + 2))
    for c in prange(n_chunks):
        img = parts[c]
        for r in range(c * j0.size // n_chunks, (c + 1) * j0.size // n_chunks):
            v = values[r]
            k0, k1 = _inside(j0[r], i0[r], dj[r], di[r], n, nz, nx)
            for k in range(k0, k1):
                jf, if_ = j0[r] + k * dj[r] + 1.0, i0[r] + k * di[r] + 1.0
                j, i = int(jf), int(if_)
                fj, fi = jf - j, if_ - i
                img[j, i] += v * (1.0 - fj) * (1.0 - fi)
                img[j, i + 1] += v * (1.0 - fj) * fi
                img[j + 1, i] += v * fj * (1.0 - fi)
                img[j + 1, i + 1] += v * fj * fi
    out = np.empty((nz, nx))
    for j in prange(nz):
        for i in range(nx):
            acc = 0.0
            for c in range(n_chunks):
                acc += parts[c, j + 1, i + 1]
            out[j, i] = acc
    return out


@njit(cache=True, inline="always")
def _lerp(row, f):
    """Interpolación lineal de ``row`` en el índice fraccionario ``f``; 0 fuera del detector, como en NumPy."""
    last = row.size - 1
    if not 0.0 <= f <= last:
        return 0.0
    k = min(int(f), last - 1)
    return row[k] + (f - k) * (row[k + 1] - row[k])


@njit(parallel=True, cache=True)
def backproject_parallel(filtered, cos, sin, rx, rz, det0, spacing):
    """Suma sobre las vistas de la proyección filtrada en ``s = x cos θ - z sin θ`` (haz paralelo)."""
    img = np.zeros((rz.size, rx.size))
    for j in prange(rz.size):
        for a in range(cos.size):
            row = filtered[a]
            for i in range(rx.size):
                img[j, i] += _lerp(row, (rx[i] * cos[a] - rz[j] * sin[a] - det0) / spacing)
    return img


@njit(parallel=True, cache=True)
def backproject_fan(filtered, cos, sin, rx, rz, pos0, spacing, sid, curved):
    """Retroproyección de abanico con peso ``1/L²`` (detector curvo) o ``sid²/U²`` (plano); ver ``fanbeam.fan_fbp``."""
    img = np.zeros((rz.size, rx.size))
    for j in prange(rz.size):
        for a in range(cos.size):
            row = filtered[a]
            for i in range(rx.size):
                lat = rx[i] * cos[a] - rz[j] * sin[a]
                along = sid + rx[i] * sin[a] + rz[j] * cos[a]
                if curved:
                    pos, w = np.arctan2(lat, along), 1.0 / (lat * lat + along * along)
                else:
                    pos, w = sid * lat / along, (sid / along) ** 2
                img[j, i] += _lerp(row, (pos - pos0) / spacing) * w
    return img


@njit(parallel=True, cache=True)
def project_cone(padded, z0, t0, dz, dt, rise0, rise, n):
    """Suma de las muestras de cada rayo cónico, ``(n_mapas, n_u, n_v)``; ver ``conebeam.cone_project``.

    ``padded``: ``(n_mapas, nz + 2, nt + 2, na + 2)``. Los índices ya cuentan con el borde. Interpolar primero la
    columna entera del volumen y luego cada fila del detector deja los dos bucles interiores contiguos en memoria.
    """
    n_maps, nz, nt, na = padded.shape[0], padded.shape[1] - 2, padded.shape[2] - 2, padded.shape[3] - 2
    n_u, n_v = rise.shape
    out = np.zeros((n_maps, n_u, n_v), padded.dtype)
    kind = padded.dtype.type
    for u in prange(n_u):
        k0, k1 = _inside(z0[u] - 1.0, t0[u] - 1.0, dz[u], dt[u], n, nz, nt)
        column = np.empty(na + 2, padded.dtype)
        for k in range(k0, k1):
            jf, if_ = z0[u] + k * dz[u], t0[u] + k * dt[u]
            j, i = min(int(jf), nz), min(int(if_), nt)
            fj, fi = kind(jf - j), kind(if_ - i)
            one = kind(1.0)
            w00, w01, w10, w11 = (one - fj) * (one - fi), (one - fj) * fi, fj * (one - fi), fj * fi
            for m in range(n_maps):
                a, b = padded[m, j, i], padded[m, j, i + 1]
                c, d = padded[m, j + 1, i], padded[m, j + 1, i + 1]
                for h in range(na + 2):
                    column[h] = w00 * a[h] + w01 * b[h] + w10 * c[h] + w11 * d[h]
                total = out[m, u]
                for v in range(n_v):
                    pos = min(max(rise0[u, v] + k * rise[u, v], 0.0), na + 1.0)
                    h = min(int(pos), na)
                    f = kind(pos - h)
                    total[v] += (one - f) * column[h] + f * column[h + 1]
    return out


@njit(parallel=True, cache=True)
def backproject_cone(image, view, cos, sin, t, z, height, sid, spacing):
    """Suma a ``image (nz, nt, na)`` una vista filtrada ``(n_u, n_v)`` con peso ``sid²/U²``; ver ``conebeam.fdk``."""
    n_u, n_v = view.shape
    kind = view.dtype.type
    one = kind(1.0)
    for j in prange(z.size):
        column = np.empty(n_v, view.dtype)
        for i in range(t.size):
            magnify = sid / (sid + t[i] * sin + z[j] * cos)
            col = (t[i] * cos - z[j] * sin) * magnify / spacing + (n_u - 1) / 2
            if not 0.0 <= col <= n_u - 1:
                continue
            k = min(int(col), n_u - 2)
            f = kind(col - k)
            left, right = view[k], view[k + 1]
            for v in range(n_v):
                column[v] = (one - f) * left[v] + f * right[v]
            w = kind(magnify * magnify)
            target = image[j, i]
            for h in range(height.size):
                row = magnify * height[h] / spacing + (n_v - 1) / 2
                if 0.0 <= row <= n_v - 1:
                    r = min(int(row), n_v - 2)
                    g = kind(row - r)
                    target[h] += w * ((one - g) * column[r] + g * column[r + 1])
