"""Morfología de máscaras 3D sólo con NumPy: distancias cortas, inundación, ensanchado y cierre."""

from __future__ import annotations

import numpy as np


def distance_inside(mask: np.ndarray, reach: int) -> np.ndarray:
    """Distancia, en celdas, de cada celda de ``mask`` a la celda de fuera más cercana.

    Es exacta hasta ``reach`` celdas y vale ``reach + 1`` más adentro. Fuera de la máscara vale 0. El borde del array
    cuenta como exterior.
    """
    far = float((reach + 1) ** 2)
    d2 = np.where(np.pad(mask, 1), far, 0.0).astype(np.float32)
    for axis in range(3):  # la distancia euclídea al cuadrado se separa por ejes
        best = d2.copy()
        for step in range(1, reach + 1):
            for sign in (1, -1):
                src, dst = [slice(None)] * 3, [slice(None)] * 3
                src[axis] = slice(step, None) if sign > 0 else slice(None, -step)
                dst[axis] = slice(None, -step) if sign > 0 else slice(step, None)
                if step < d2.shape[axis]:
                    np.minimum(best[tuple(dst)], d2[tuple(src)] + step * step, out=best[tuple(dst)])
        d2 = best
    return np.sqrt(np.minimum(d2, far))[1:-1, 1:-1, 1:-1]


def flood(free: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Celdas de ``free`` conectadas por una cara con alguna de ``seed``."""
    reached = seed & free
    while True:
        before = np.count_nonzero(reached)
        for axis in range(3):
            r, f = np.moveaxis(reached, axis, 0), np.moveaxis(free, axis, 0)
            for i in range(1, len(r)):
                r[i] |= r[i - 1] & f[i]
            for i in range(len(r) - 2, -1, -1):
                r[i] |= r[i + 1] & f[i]
        if np.count_nonzero(reached) == before:
            return reached


def grow(mask: np.ndarray, reach: int) -> np.ndarray:
    """``mask`` ensanchada ``reach`` celdas en todas las direcciones (bola euclídea)."""
    return distance_inside(np.pad(~mask, reach, constant_values=True), reach)[
        (slice(reach, -reach),) * 3] <= reach


def close_gaps(mask: np.ndarray, reach: int) -> np.ndarray:
    """Cierre morfológico: rellena los huecos de ``mask`` en los que no cabe una bola de radio ``reach`` celdas."""
    fat = np.pad(mask, reach)
    fat = grow(fat, reach)
    return (distance_inside(np.pad(fat, 1, mode="edge"), reach)[1:-1, 1:-1, 1:-1] > reach)[(slice(reach, -reach),) * 3]
