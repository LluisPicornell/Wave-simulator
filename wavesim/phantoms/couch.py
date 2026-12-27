"""La mesa en la que está tumbado el paciente, debajo del cuerpo.

Las mesas de radioterapia y de los escáneres son un emparedado: dos láminas finas de fibra de carbono con
espuma casi tan ligera como el aire entre ellas. Pesan poco pero están en el camino de todos los haces que
entran por detrás, y por eso quitan dosis al tumor: a 6 MV se mide entre un 2 y un 4 % según el ángulo y el
tamaño del campo (Munjal 2006, Sheykhoo 2017; revisión del grupo TG-176 de la AAPM, Olch 2014).

Aquí la mesa se añade al fantoma como dos materiales propios (``materials.custom``), así que la ven todas las
físicas, no sólo los rayos X. El cuerpo se apoya en ella: la cara de arriba del tablero queda pegada a la
celda más posterior del cuerpo, y la malla crece por detrás lo que haga falta.

Las láminas miden milímetros y las celdas de un cuerpo entero, varios: cada capa ocupa un número entero de
celdas y se le baja la densidad en esa proporción, de modo que la masa por unidad de superficie, que es lo
que decide cuánta radiación se queda por el camino, es siempre la de la mesa de verdad.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core.grid3d import Grid3D
from ..materials.custom import register_material
from .limb3d import Phantom3D
from .phantom import TISSUE_INDEX

#: Grosor de cada lámina de fibra de carbono y de la espuma de en medio (m), y sus densidades (kg/m³).
PLATE = 0.002
FOAM = 0.04
PLATE_DENSITY = 1600.0
FOAM_DENSITY = 32.0


@dataclass(frozen=True)
class Couch:
    """Mesa de ``plate`` de fibra de carbono, ``foam`` de espuma y otra lámina igual, a ``gap`` del cuerpo (m)."""

    plate: float = PLATE
    foam: float = FOAM
    gap: float = 0.0
    plate_density: float = PLATE_DENSITY
    foam_density: float = FOAM_DENSITY

    def __post_init__(self):
        if self.plate <= 0 or self.foam < 0 or self.gap < 0:
            raise ValueError("la mesa necesita láminas de grosor positivo y espuma y hueco no negativos")
        if self.plate_density <= 0 or self.foam_density <= 0:
            raise ValueError("las densidades de la mesa tienen que ser positivas")

    @property
    def thickness(self) -> float:
        """Lo que mide la mesa de arriba abajo (m)."""
        return 2 * self.plate + self.foam

    @property
    def mass_per_area(self) -> float:
        """Masa por unidad de superficie (kg/m²), que es lo que decide cuánto atenúa."""
        return 2 * self.plate * self.plate_density + self.foam * self.foam_density


def materials(couch: Couch, plate_density: float | None = None, foam_density: float | None = None) -> tuple[str, str]:
    """Claves de los materiales del tablero y de la espuma, con las densidades que se les dé (kg/m³)."""
    plate = register_material("fibra_de_carbono", "cortical_bone",
                              density=round(plate_density or couch.plate_density, 3),
                              composition={"C": 100.0}, color="#3a3a3a")
    foam = register_material("espuma_de_mesa", "fat", density=round(foam_density or couch.foam_density, 3),
                             composition={"C": 62.5, "H": 8.3, "O": 20.8, "N": 8.4}, color="#d8d4cc")
    return plate, foam


def add_couch(phantom: Phantom3D, couch: Couch | None = None, axis: str = "z") -> Phantom3D:
    """Devuelve el fantoma con la mesa debajo, ampliando la malla por detrás lo que ocupe.

    ``axis`` es el eje que va de delante a atrás del paciente (``"z"`` en los cuerpos de ``body3d``): la mesa
    se pone en el extremo grande de ese eje, pegada a la celda más posterior del cuerpo.
    """
    couch = couch or Couch()
    grid = phantom.grid
    if axis != "z":
        raise ValueError("de momento la mesa sólo se pone a lo largo de z")
    body = phantom.labels != TISSUE_INDEX["air"]
    if not body.any():
        raise ValueError("el fantoma no tiene cuerpo sobre el que poner la mesa")
    back = int(np.nonzero(body.any(axis=(1, 2)))[0][-1])  # última capa con cuerpo
    first = back + 1 + int(round(couch.gap / grid.dx))  # primera capa de la mesa
    layers = [(couch.plate, "plate"), (couch.foam, "foam"), (couch.plate, "plate")]
    cells = [max(int(round(t / grid.dx)), 1 if t > 0 else 0) for t, _ in layers]
    # Con celdas gruesas las capas salen más anchas de lo que son: se les baja la densidad para que la masa
    # por unidad de superficie no cambie, que es de lo que depende la radiación que se queda en la mesa.
    thin = {"plate": 2 * couch.plate / max(cells[0] + cells[2], 1), "foam": couch.foam / max(cells[1], 1)}
    need = first + sum(cells) - grid.nz
    labels = phantom.labels
    if need > 0:
        labels = np.concatenate([labels, np.full((need, grid.ny, grid.nx), TISSUE_INDEX["air"], labels.dtype)])
        grid = Grid3D(grid.nx, grid.ny, grid.nz + need, grid.dx, grid.x0, grid.y0, grid.z0)
    else:
        labels = labels.copy()
    plate, foam = materials(couch, couch.plate_density * thin["plate"] / grid.dx,
                            couch.foam_density * thin["foam"] / grid.dx if cells[1] else None)
    index = {"plate": TISSUE_INDEX[plate], "foam": TISSUE_INDEX[foam]}
    k = first
    for n, (_, kind) in zip(cells, layers):
        labels[k:k + n] = index[kind]
        k += n
    masks = {name: _grown(m, grid.shape) for name, m in phantom.masks.items()}
    organs = getattr(phantom, "organs", None)
    extra = {} if organs is None else {"organs": _grown(organs, grid.shape)}
    return replace(phantom, grid=grid, labels=labels, masks=masks, **extra)


def _grown(array: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """El mismo array con ceros (o falso) en las capas nuevas de detrás."""
    if array.shape == shape:
        return array
    out = np.zeros(shape, array.dtype)
    out[:array.shape[0]] = array
    return out
