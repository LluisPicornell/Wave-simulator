"""SAR promediada en 1 o 10 gramos de tejido, que es como se escriben los límites de exposición.

En cada celda se hace crecer un cubo hasta que contiene esa masa, como mandan IEEE C95.3 e IEC/IEEE 62704-1. Sólo valen
los que llevan como mucho un 10 % de aire; las celdas de la piel, en las que no cabe ninguno, se quedan con el mayor de
los cubos que las contienen.
"""

from __future__ import annotations

import numpy as np

from ..particles._transport import HAS_NUMBA

#: Límites de la ICNIRP (Health Phys. 118 (2020) 483) para el público hasta 6 GHz, en W/kg: la media del cuerpo
#: entero durante 30 minutos, y la de 10 g en la cabeza y el tronco o en brazos y piernas durante 6.
WHOLE_BODY_LIMIT, TRUNK_LIMIT, LIMB_LIMIT = 0.08, 2.0, 4.0


def averaged_sar(heat: np.ndarray, density: np.ndarray, solid: np.ndarray, dx: float,
                 mass: float = 0.01) -> np.ndarray:
    """SAR (W/kg) media en cubos de ``mass`` kg, en cada celda de ``solid``; 0 en las demás.

    ``heat``: potencia absorbida (W/m³). ``density``: kg/m³. ``solid``: lo que es tejido, y no aire.
    """
    if not HAS_NUMBA:
        raise RuntimeError("la SAR en 10 g necesita Numba: pip install \"wavesim[fast]\"")
    from ._numba_sar import cubes, spread

    def running(v: np.ndarray) -> np.ndarray:
        out = np.zeros([n + 1 for n in v.shape])
        out[1:, 1:, 1:] = v
        for axis in range(3):
            np.cumsum(out, axis=axis, out=out)
        return out

    cell = dx**3
    value, side = np.empty(heat.shape), np.zeros(heat.shape, np.float32)
    cubes(value, side, solid, running(np.where(solid, heat, 0.0) * cell), running(np.where(solid, density, 0.0) * cell),
          running(solid), mass, 0.1)
    out = np.maximum(value, 0.0)
    near = np.zeros_like(out)
    spread(near, value, side)
    return np.where(solid, np.where(value >= 0.0, out, near), 0.0)


__all__ = ["LIMB_LIMIT", "TRUNK_LIMIT", "WHOLE_BODY_LIMIT", "averaged_sar"]
