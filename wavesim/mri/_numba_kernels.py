"""Kernel de lectura del simulador de Bloch espacial compilado con Numba (opcional).

Se importa sólo si se pide (o hay) Numba: ``spatial._resolve_backend``.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

#: Grupos de isocromatos con acumulador propio. Es fijo (y no el número de hilos) para que el redondeo de la suma,
#: y por tanto la imagen, sea el mismo en cualquier máquina.
N_CHUNKS = 16


@njit(parallel=True, cache=True)
def readout_rows(w, taus, r2p, zfac, rows, n_rows, n_samples, dwell):
    """Igual que ``spatial._readout_numpy``: suma por filas de la señal de cada isocromato.

    ``out[rows[j], k] += sum_s w[s, j] exp(-r2p[j] |taus[s] + k dwell|) zfac[j]**k``.
    La envolvente ``exp(-r |t|)`` es geométrica a cada lado de ``t = 0``: se calcula desde ahí hacia fuera con un
    producto por muestra (siempre decreciente, sin riesgo de *underflow*) en vez de con una exponencial.
    """
    n_states, n = w.shape
    parts = np.zeros((N_CHUNKS, n_rows, n_samples), dtype=np.complex128)
    for c in prange(N_CHUNKS):
        env = np.empty(n_samples)
        for j in range(c * n // N_CHUNKS, (c + 1) * n // N_CHUNKS):
            zj = zfac[j]
            rj = r2p[j]
            line = parts[c, rows[j]]
            decay = np.exp(-rj * dwell)
            for s in range(n_states):
                v = w[s, j]
                if v == 0:
                    continue
                k0 = min(max(int(np.ceil(-taus[s] / dwell)), 0), n_samples)  # primera muestra con t >= 0
                e = np.exp(-rj * abs(taus[s] + k0 * dwell))
                for k in range(k0, n_samples):
                    env[k] = e
                    e *= decay
                e = np.exp(-rj * abs(taus[s] + (k0 - 1) * dwell))
                for k in range(k0 - 1, -1, -1):
                    env[k] = e
                    e *= decay
                for k in range(n_samples):
                    line[k] += v * env[k]
                    v *= zj
    out = np.zeros((n_rows, n_samples), dtype=np.complex128)
    for c in range(N_CHUNKS):
        out += parts[c]
    return out
