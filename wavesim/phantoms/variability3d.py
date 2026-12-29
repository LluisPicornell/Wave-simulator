"""Variación del hueso de un punto a otro en los fantomas 3D: porosidad y rugosidad.

El modo realista 2D dibuja canales, trabéculas y fractales a celdas de decenas de micras. En 3D las celdas miden
décimas de milímetro, así que ni un canal de Havers ni la rugosidad del periostio se resuelven: lo que se puede
poner es lo que ven las celdas, que es su media.

- **Porosidad** (:func:`with_bone_porosity`): cada celda de cortical o de trabecular lleva una fracción de poros
  que varía con suavidad de una celda a otra, un campo gaussiano de longitud de correlación ``length``, en torno
  a la porosidad de la tabla de ``materials.porous``. El solver la convierte en densidad y velocidades con el mismo
  medio efectivo que en 2D (``elastic3d.elastic_medium_3d``). Representa la variación regional que se mide en un
  cráneo de una persona, no un cráneo en concreto: el campo es estadístico.
- **Rugosidad** (:func:`roughen`): una superficie rugosa de desviación ``rms`` menor que media celda cambia, en
  cada celda que corta, la parte que es de hueso: ``rms · g / dx``, con ``g`` un campo gaussiano de varianza 1. Es el
  mismo desplazamiento que haría la rugosidad real, repartido en las celdas cortadas. No cabe una rugosidad mayor
  que media celda, porque el borde ya está en celdas: se rechaza.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.grid3d import Grid3D
from ..materials import porous
from ..materials.tissues import tissue_keys
from .limb3d import CutCells, Phantom3D
from .phantom import TISSUE_INDEX

#: Porosidad de la que parte cada hueso: la de la tabla (la cortical, ``CORTICAL_REFERENCE_POROSITY``) y la
#: de la red trabecular (uno menos su BV/TV). Con esos valores y sin variación, el medio es el de la tabla.
REFERENCE_POROSITY = {
    "cortical_bone": porous.CORTICAL_REFERENCE_POROSITY["acoustic"],
    "trabecular_bone": 1.0 - porous.TRABECULAR_REFERENCE_BVTV,
}
#: Límites de la porosidad de cada hueso: más allá, el medio efectivo ya no es el de una matriz con poros.
POROSITY_RANGE = {"cortical_bone": (0.0, 0.6), "trabecular_bone": (0.3, 0.98)}


def correlated_field(shape: tuple[int, int, int], dx: float, length: float, rng: np.random.Generator) -> np.ndarray:
    """Campo gaussiano de media 0 y varianza 1 con autocorrelación ``exp(-r² / (2 length²))``."""
    if length <= 0:
        raise ValueError("la longitud de correlación tiene que ser positiva")
    white = np.fft.rfftn(rng.standard_normal(shape))
    k2 = sum(k**2 for k in np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n, dx) for n in shape[:-1]],
                                        2 * np.pi * np.fft.rfftfreq(shape[-1], dx), indexing="ij", sparse=True))
    # raíz del espectro de la autocorrelación
    field = np.fft.irfftn(white * np.exp(-0.25 * k2 * length**2), shape, axes=tuple(range(len(shape))))
    return (field - field.mean()) / field.std()


def with_bone_porosity(phantom: Phantom3D, cortical: float = 0.0, trabecular: float = 0.0, length: float = 5e-3,
                       seed: int = 0) -> Phantom3D:
    """El fantoma con la porosidad de cada celda de hueso variando en torno a la de la tabla.

    ``cortical``, ``trabecular``: desviación típica de la porosidad (fracción, 0.05 son cinco puntos). ``length``: la
    longitud de correlación (m). Con las dos a 0 la porosidad es la de la tabla y el medio no cambia. La misma
    ``seed`` da el mismo campo con cualquier malla del mismo tamaño y paso.
    """
    if phantom.porosity is not None:
        raise ValueError("el fantoma ya tiene mapa de porosidad")
    field = correlated_field(phantom.grid.shape, phantom.grid.dx, length, np.random.default_rng(seed))
    porosity = np.full(phantom.grid.shape, np.nan, np.float32)
    for key, std in (("cortical_bone", cortical), ("trabecular_bone", trabecular)):
        if std < 0:
            raise ValueError("la desviación de la porosidad no puede ser negativa")
        cells = phantom.labels == TISSUE_INDEX[key]
        porosity[cells] = np.clip(REFERENCE_POROSITY[key] + std * field[cells], *POROSITY_RANGE[key])
    return replace(phantom, porosity=porosity)


def roughen(cut: CutCells, grid: Grid3D, rms: float, length: float = 1e-3, seed: int = 0) -> CutCells:
    """Las celdas cortadas con la parte de hueso cambiada como si la superficie fuera rugosa (``rms`` metros).

    Sólo cuentan las celdas con dos tejidos, uno de ellos hueso. La parte que cambia es ``rms · g / dx``, con ``g`` un
    campo gaussiano de varianza 1 y longitud de correlación ``length``, y se queda entre 0 y 1: un borde de una celda
    no puede moverse más de eso. ``ahead`` (lo que cada parte tiene de más en la mitad que mira hacia +x, +y y +z) no
    se toca. Es exacto cuando la normal de la superficie va a lo largo de un eje; en una oblicua la parte cambia algo
    más de lo que se dice.
    """
    if rms < 0:
        raise ValueError("la rugosidad no puede ser negativa")
    if rms > 0.5 * grid.dx:
        raise ValueError(f"una rugosidad de {1e3 * rms:.3g} mm no cabe en celdas de {1e3 * grid.dx:.3g} mm: "
                         f"el máximo es media celda ({0.5e3 * grid.dx:.3g} mm)")
    parts = cut.parts.copy()
    if rms == 0 or not parts.size:
        return replace(cut, parts=parts)
    shift = rms / grid.dx * correlated_field(grid.shape, grid.dx, length, np.random.default_rng(seed)).reshape(-1)
    is_bone = np.array([tissue_keys()[tissue] in porous.POROUS_TISSUES for tissue in cut.labels])
    present = parts > 0
    # dos tejidos y sólo uno de hueso: el borde cortical-trabecular (dentro del hueso) no se toca
    rows = np.flatnonzero((present.sum(axis=1) == 2) & ((present & is_bone).sum(axis=1) == 1))
    bone = np.argmax(present[rows] & is_bone, axis=1)
    other = np.argmax(present[rows] & ~is_bone, axis=1)
    moved = np.clip(parts[rows, bone] + shift[cut.where[rows]], 0.0, 1.0)
    parts[rows, bone], parts[rows, other] = moved, 1.0 - moved  # las partes de una celda suman 1
    return replace(cut, parts=parts)
