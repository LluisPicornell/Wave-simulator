"""Formación de imagen en volumen con Numba (``matrix.beamform``)."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def delay_and_sum(iq, dt, ex, ey, out_way, x, y, z, wx, wy, c0, method):
    """Imagen compleja ``[z, y, x]``.

    ``iq[emisión, fila, columna, muestra]``: canales; ``out_way[emisión, z, y, x]``: cuándo llega la onda a cada vóxel;
    ``wx[z, x, columna]`` y ``wy[z, y, fila]``: peso de cada elemento. ``method``: posición en ``matrix.METHODS``.
    """
    emissions, last = iq.shape[0], iq.shape[3] - 2
    out = np.zeros((z.size, y.size, x.size), np.complex64)
    for k in prange(z.size):
        for j in range(y.size):
            for i in range(x.size):
                total = plain = extra = 0j
                weight = squares = energy = 0.0
                count = 0
                for row in range(ey.size):
                    if wy[k, j, row] <= 0:
                        continue
                    r2 = z[k] ** 2 + (y[j] - ey[row]) ** 2
                    for column in range(ex.size):
                        w = float(wy[k, j, row]) * float(wx[k, i, column])
                        if w <= 0:
                            continue
                        back = np.sqrt(r2 + (x[i] - ex[column]) ** 2) / c0
                        s = 0j
                        for n in range(emissions):
                            at = (out_way[n, k, j, i] + back) / dt
                            m = int(np.floor(at))
                            if 0 <= m <= last:
                                f = at - m
                                s += iq[n, row, column, m] * (1 - f) + iq[n, row, column, m + 1] * f
                        power = s.real**2 + s.imag**2
                        weight += w
                        squares += w * w
                        count += 1
                        energy += power
                        plain += s
                        if method == 2:
                            s = s / np.sqrt(max(np.sqrt(power), 1e-30))
                            extra += (w * s) ** 2
                        total += w * s
                if method == 2:
                    out[k, j, i] = (total**2 - extra) / max(weight * weight - squares, 1e-12)
                    continue
                value = total / max(weight, 1e-12)
                if method == 1:
                    value = value * (plain.real**2 + plain.imag**2) / max(count * energy, 1e-300)
                out[k, j, i] = value
    return out
