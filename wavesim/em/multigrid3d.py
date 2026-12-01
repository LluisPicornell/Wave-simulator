"""Multigrid geométrico 3D de agregación como precondicionador de COCG para ``em.eit3d``.

Misma construcción que ``em.multigrid`` (2D) llevada a 7 puntos: agregados de 2x2x2 celdas, interpolación constante a
trozos, operador grueso de Galerkin ``A_c = P^T A P``, que sigue siendo de 7 puntos: la conductancia entre dos
agregados vecinos es la **suma** de las caras finas que los separan (4 en paralelo) y la diagonal es la suma de las
finas menos el doble de las caras interiores (12 por agregado). Así los saltos de admitividad (piel 100 veces menos
conductora que el músculo), las celdas sin tejido (``diag == 0``, fuera del operador) y los contornos irregulares
se propagan solos a los niveles gruesos. Los coeficientes son complejos (admitividad): el ciclo usa productos
bilineales, sin conjugar, y es simétrico (Gauss-Seidel rojo-negro: rojo y negro al bajar, negro y rojo al subir),
condición para que valga en COCG.

Con interpolación constante a trozos la corrección gruesa se queda corta; se multiplica por ``over``. El valor
(medido en ``docs/validacion/eit3d.md``) sale de barrer ``over`` sobre el fantoma de pierna. Necesita Numba.
"""

from __future__ import annotations

import numpy as np

from . import _numba_eit3d as nk


def _pad_even(a: np.ndarray) -> np.ndarray:
    return np.pad(a, [(0, s % 2) for s in a.shape])


def coarsen(fx: np.ndarray, fy: np.ndarray, fz: np.ndarray, d: np.ndarray):
    """Operador de Galerkin sobre agregados 2x2x2: ``(fxc, fyc, fzc, dc)`` con el último índice de cada cara nulo."""
    fx, fy, fz, d = (_pad_even(a) for a in (fx, fy, fz, d))
    mz, my, mx = (s // 2 for s in d.shape)

    def blocks(a):
        return a.reshape(mz, 2, my, 2, mx, 2)

    bx, by, bz = blocks(fx), blocks(fy), blocks(fz)
    # Caras interiores de cada agregado (entre las dos mitades por eje) y caras hacia el vecino (la mitad impar)
    inner = (bx[..., 0].sum(axis=(1, 3))
             + by[:, :, :, 0, :, :].sum(axis=(1, 4))
             + bz[:, 0, :, :, :, :].sum(axis=(2, 4)))
    dc = blocks(d).sum(axis=(1, 3, 5)) - 2.0 * inner
    fxc = bx[..., 1].sum(axis=(1, 3))
    fyc = by[:, :, :, 1, :, :].sum(axis=(1, 4))
    fzc = bz[:, 1, :, :, :, :].sum(axis=(2, 4))
    fxc[:, :, -1] = 0.0
    fyc[:, -1, :] = 0.0
    fzc[-1, :, :] = 0.0
    return fxc, fyc, fzc, dc


class Multigrid3D:
    """Ciclo en V como precondicionador: ``apply(r)`` devuelve una aproximación de ``A^-1 r``.

    ``fx, fy, fz`` en forma completa ``(nz, ny, nx)`` (último índice nulo) y ``diag`` la diagonal de ``A`` (con la
    derivación del contacto); las celdas con ``diag == 0`` quedan fuera. ``shift`` regulariza el precondicionador
    (no el sistema) en el caso de Neumann puro, cuyo núcleo es el vector constante.
    """

    def __init__(self, fx: np.ndarray, fy: np.ndarray, fz: np.ndarray, diag: np.ndarray, coarse_cells: int = 512,
                 over: float = 1.8, n_pre: int = 1, n_post: int = 1, shift: float = 1e-8):
        dtype = np.result_type(fx, fy, fz, diag, float)
        d = np.asarray(diag, dtype) * (1.0 + shift)
        fx, fy, fz = (np.asarray(a, dtype) for a in (fx, fy, fz))
        self.levels = []
        while True:
            invd = np.zeros_like(d)
            np.divide(1.0, d, out=invd, where=d != 0)
            self.levels.append((fx, fy, fz, d, invd))
            if d.size <= coarse_cells or min(d.shape) < 2:
                break
            fx, fy, fz, d = coarsen(fx, fy, fz, d)
        self.over, self.n_pre, self.n_post = over, n_pre, n_post
        fxc, fyc, fzc, dc, _ = self.levels[-1]
        n = dc.size
        idx = np.arange(n).reshape(dc.shape)
        mat = np.diag(dc.ravel()).astype(dtype)
        for ax, f in ((2, fxc), (1, fyc), (0, fzc)):
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            a, b = idx[lo].ravel(), idx[hi].ravel()
            mat[a, b] -= f[lo].ravel()
            mat[b, a] -= f[lo].ravel()
        self._coarse_inv = np.linalg.pinv(mat)

    def _cycle(self, k: int, b: np.ndarray, x: np.ndarray) -> None:
        fx, fy, fz, d, invd = self.levels[k]
        if k == len(self.levels) - 1:
            nk.dense_apply(x.reshape(-1), self._coarse_inv, b.reshape(-1))
            return
        x[:] = 0.0
        for _ in range(self.n_pre):
            nk.gs_color(x, b, fx, fy, fz, invd, 0)
            nk.gs_color(x, b, fx, fy, fz, invd, 1)
        r = np.empty_like(x)
        nk.residual(r, b, x, fx, fy, fz, d)
        bc = np.empty_like(self.levels[k + 1][3])
        nk.restrict_sum(bc, r)
        xc = np.empty_like(bc)
        self._cycle(k + 1, bc, xc)
        nk.prolong_add(x, xc, self.over)
        for _ in range(self.n_post):
            nk.gs_color(x, b, fx, fy, fz, invd, 1)
            nk.gs_color(x, b, fx, fy, fz, invd, 0)

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Aproximación de ``A^-1 r`` con un ciclo en V."""
        r = np.ascontiguousarray(r, dtype=self.levels[0][3].dtype)
        out = np.empty_like(r)
        self._cycle(0, r, out)
        return out
