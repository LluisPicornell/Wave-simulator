"""Complexión del cuerpo entero: talla y grasa bajo la piel.

El atlas es una sola persona (§ ``docs/validacion/cuerpo_entero.md``): un hombre de 1.72 m y 70.6 kg. Aquí se le
cambia la talla y el grosor de la grasa para llegar a otras complexiones sin otro atlas.

- ``height`` estira el eje largo (la estatura) y ``width``, los dos de través (la anchura y el espesor). La masa va
  entonces como ``height * width²``: son las mismas proporciones a otro tamaño, no otra persona.
- ``fat`` añade o quita grasa debajo de la piel, sólo donde el atlas ya tiene grasa subcutánea, así que no engorda la
  cara ni los dedos. Es lo que de verdad distingue dos complexiones de la misma talla.

Lo que esto no hace: la anatomía propia de una mujer (pelvis, mamas, útero), las proporciones de un niño (la cabeza
es mucho mayor en proporción) ni el reparto de la grasa por sexo (más en el abdomen o en las caderas). Para eso hace
falta otro atlas.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.grid3d import Grid3D
from ..core.morphology import grow

ATLAS_HEIGHT = 1.72  # lo que mide el cuerpo del atlas a lo largo de x, en metros
ATLAS_MASS = 70.6  # y lo que pesa, en kg


@dataclass(frozen=True)
class Build:
    """Complexión: ``height`` y ``width`` son factores sobre el atlas y ``fat``, metros de grasa bajo la piel."""

    height: float = 1.0
    width: float = 1.0
    fat: float = 0.0

    def __post_init__(self):
        for name, value in (("height", self.height), ("width", self.width)):
            if not 0.5 <= value <= 2.0:
                raise ValueError(f"{name} es un factor sobre el atlas, de 0.5 a 2: {value}")
        if abs(self.fat) > 0.1:
            raise ValueError("fat son los metros de grasa que se añaden bajo la piel, de -0.1 a 0.1")

    @property
    def plain(self) -> bool:
        """Si no cambia nada, para saltarse el trabajo."""
        return self.height == 1.0 and self.width == 1.0 and self.fat == 0.0

    def stature(self) -> float:
        """Lo que mediría de pies a cabeza, en metros."""
        return self.height * ATLAS_HEIGHT


def stretch(organs: np.ndarray, grid: Grid3D, build: Build, index_of: dict[str, int]) -> tuple[np.ndarray, Grid3D]:
    """El mismo cuerpo a otra talla: ``height`` a lo largo de x y ``width`` en y y z, con la misma celda.

    Los pies se quedan donde estaban (el extremo x0 de la malla) y el ancho crece a los dos lados del centro.
    """
    factors = (build.width, build.width, build.height)  # (z, y, x)
    shape = [max(int(round(n * f)), 2) for n, f in zip(organs.shape, factors)]
    taken = [np.minimum((np.arange(m) / f).astype(int), n - 1) for m, n, f in zip(shape, organs.shape, factors)]
    out = organs[np.ix_(*taken)]
    # al encoger, el muestreo se salta alguna celda de piel, que es de una sola: se repone donde deja tejido al aire
    air, skin, fat = (index_of[k] for k in ("outside", "skin", "fat"))
    bare = (out != air) & (out != skin) & (out != fat) & grow(out == air, 1)
    out[bare] = skin
    nz, ny, nx = shape
    center = [0.5 * (a[0] + a[-1]) for a in (grid.z, grid.y)]
    new = Grid3D(nx, ny, nz, grid.dx, grid.x0,
                 center[1] - 0.5 * (ny - 1) * grid.dx, center[0] - 0.5 * (nz - 1) * grid.dx)
    return out, new


def reshape_fat(organs: np.ndarray, grid: Grid3D, meters: float,
                index: dict[str, int]) -> tuple[np.ndarray, Grid3D]:
    """Añade (``meters`` > 0) o quita grasa debajo de la piel, donde el atlas ya la tiene.

    La piel va con ella: queda siempre en la superficie, de una celda, como la dibuja el atlas.
    """
    cells = int(round(abs(meters) / grid.dx))
    if cells == 0:
        return organs, grid
    outside, skin, fat = (index[k] for k in ("outside", "skin", "fat"))
    if meters > 0:
        # sitio para crecer, pero no por las caras donde la región está cortada (el cuerpo llega al borde): si se
        # rodearan de aire, la grasa de alrededor levantaría un reborde y el corte quedaría hundido, con las
        # vísceras al aire
        pad = [(cells + 1 if lo else 0, cells + 1 if hi else 0) for lo, hi in _margins(organs != outside)]
        out = np.pad(organs, pad, constant_values=outside)
        size = [n + a + b for n, (a, b) in zip(organs.shape, pad)]
        new = Grid3D(size[2], size[1], size[0], grid.dx, grid.x0 - pad[2][0] * grid.dx,
                     grid.y0 - pad[1][0] * grid.dx, grid.z0 - pad[0][0] * grid.dx)
        seed = (out == skin) & grow(out == fat, 1)  # la piel que tiene grasa justo debajo
        added = grow(seed, cells) & (out == outside)
        out[seed] = fat  # la piel de antes queda enterrada
        out[added] = fat
        touched = added
    else:
        out, new = organs.copy(), grid
        touched = np.zeros(out.shape, dtype=bool)
        for _ in range(cells):
            # cada pasada se lleva una capa: la piel se come la grasa que tiene debajo y vuelve a salir a la superficie
            eaten = (out == skin) & grow(out == fat, 1)
            out[eaten] = outside
            touched |= eaten
            out[(out == fat) & grow(eaten, 1)] = skin
    # la piel vuelve a la superficie, y sólo alrededor de lo tocado: en el resto queda la que dibujó el atlas
    bare = grow(touched, 1) & (out != outside) & (out != skin) & grow(out == outside, 1)
    out[bare] = skin
    if meters > 0:
        out, new = _trim(out, new, _margins(organs != outside), outside)
    return out, new


def _margins(mask: np.ndarray) -> list[tuple[int, int]]:
    """Celdas vacías que quedan antes y después del cuerpo en cada eje."""
    out = []
    for axis in range(3):
        there = np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))[0]
        out.append((int(there[0]), int(mask.shape[axis] - 1 - there[-1])))
    return out


def _trim(organs: np.ndarray, grid: Grid3D, want: list[tuple[int, int]], outside: int) -> tuple[np.ndarray, Grid3D]:
    """Deja alrededor del cuerpo el mismo aire que tenía antes de engordarlo, y no más.

    Sin esto, una región recortada acabaría rodeada de aire por los planos de corte, con las vísceras al aire y la
    malla desplazada respecto a la del atlas.
    """
    cuts, start = [], []
    for (lo, hi), (a, b) in zip(_margins(organs != outside), want):
        take = max(lo - a, 0), max(hi - b, 0)
        cuts.append(slice(take[0], organs.shape[len(cuts)] - take[1]))
        start.append(take[0])
    cut = organs[tuple(cuts)]
    nz, ny, nx = cut.shape
    new = Grid3D(nx, ny, nz, grid.dx, grid.x0 + start[2] * grid.dx,
                 grid.y0 + start[1] * grid.dx, grid.z0 + start[0] * grid.dx)
    return cut, new
