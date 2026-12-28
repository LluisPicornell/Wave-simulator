"""Morfología de máscaras 3D sólo con NumPy: distancias cortas, inundación, ensanchado y cierre."""

from __future__ import annotations

import numpy as np


def distance_inside(mask: np.ndarray, reach: int, axes: tuple[int, ...] = (0, 1, 2)) -> np.ndarray:
    """Distancia, en celdas, de cada celda de ``mask`` a la celda de fuera más cercana.

    Es exacta hasta ``reach`` celdas y vale ``reach + 1`` más adentro. Fuera de la máscara vale 0. El borde del array
    cuenta como exterior. ``axes``: a lo largo de qué ejes se mide; con dos, la distancia dentro de cada plano.
    """
    far = float((reach + 1) ** 2)
    d2 = np.where(np.pad(mask, 1), far, 0.0).astype(np.float32)
    for axis in axes:  # la distancia euclídea al cuadrado se separa por ejes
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


def parabolic_profile(mask: np.ndarray) -> np.ndarray:
    """Parte de la velocidad del eje, ``1 - (r/R)²``, que lleva cada celda de un vaso ``mask`` (0 fuera).

    Es el perfil de Poiseuille. La distancia a la pared, que está a media celda de la última de dentro, se mide en los
    dos primeros ejes, los de la sección del vaso (o, en un corte a lo largo, el de su ancho). Un vaso que sale del
    fantoma no acaba ahí: el borde no es pared. ``R`` es la mayor de esas distancias, la misma para todos los vasos:
    los finos van algo más despacio.
    """
    full = mask[..., None] if mask.ndim == 2 else mask
    if not full.any():
        return np.zeros(mask.shape, np.float32)
    # cota del radio del mayor círculo que cabe, también si el borde corta un vaso por la mitad
    reach = int(np.sqrt(2 * full.sum(axis=(0, 1)).max())) + 2
    wide = np.pad(full, ((reach, reach), (reach, reach), (0, 0)), mode="edge")
    deep = distance_inside(wide, reach, axes=(0, 1))[reach:-reach, reach:-reach]
    part = (deep - 0.5) / (float(deep.max()) - 0.5)
    return np.where(full, part * (2.0 - part), 0.0).astype(np.float32).reshape(mask.shape)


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
