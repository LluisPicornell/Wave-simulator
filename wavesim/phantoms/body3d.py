"""Cuerpo humano entero en 3D, con anatomía real.

El atlas son 870 x 339 x 152 celdas de 2 mm con un órgano de ``organs.ORGANS`` en cada una. Sale de las mallas de
BodyParts3D (© The Database Center for Life Science, CC BY 4.0): un hombre adulto de 1.72 m. Cómo se construye y qué
partes son deducidas y no medidas está en ``datasets.bodyparts3d``.

**Ejes**, los mismos que en ``limb3d``: x va de los pies (0) a la cabeza (1.72 m), y hacia la izquierda del paciente
con el plano de simetría en 0, y z de delante (0) hacia detrás. Así ``slice_x`` es un corte transversal (como los de un
TAC), ``slice_y`` uno sagital y ``slice_z`` uno coronal, y cualquiera de ellos es un ``Phantom`` que entienden todos los
simuladores 2D.

``body_phantom("pierna")`` recorta una región y la lleva a la resolución que se pida. Con celdas de menos de 2 mm los
contornos se suavizan, pero no aparece detalle nuevo: para eso hay que voxelizar las mallas originales con
``python -m wavesim.datasets.bodyparts3d`` y pasar el archivo en ``atlas``.
"""

from __future__ import annotations

import lzma
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core.grid import Grid2D
from ..core.grid3d import Grid3D
from ..core.morphology import distance_inside, flood, grow
from .build import Build, moved, shape
from .limb3d import Phantom3D
from .organs import ORGAN_INDEX, ORGANS, density
from .phantom import TISSUE_INDEX, Phantom

ATLAS_FILE = Path(__file__).parent / "datos" / "cuerpo_2mm.npz"


@dataclass(frozen=True)
class Region:
    """Caja de una región (metros). ``paired``: está a los dos lados y la caja es la del izquierdo (``y > 0``)."""

    x: tuple[float, float]
    y: tuple[float, float]
    paired: bool = False
    #: Punto de dentro. Si se da, sólo queda lo que está unido a él dentro de la caja (el brazo sin el tronco).
    seed: tuple[float, float, float] | None = None


#: Regiones en las que se pueden cambiar las proporciones (hacen falta la entrepierna y el cuello).
WHOLE_BODY = ("cuerpo",)
#: Regiones en las que caben las mamas (hace falta el tórax).
WITH_CHEST = ("cuerpo", "torax", "tronco")

REGIONS: dict[str, Region] = {
    "cuerpo": Region((-0.004, 1.736), (-0.338, 0.338)),
    "cabeza": Region((1.480, 1.736), (-0.100, 0.100)),
    "cuello": Region((1.420, 1.560), (-0.100, 0.100)),
    "tronco": Region((0.800, 1.460), (-0.250, 0.250)),
    "torax": Region((1.120, 1.460), (-0.250, 0.250)),
    "abdomen": Region((0.960, 1.196), (-0.186, 0.186), seed=(1.05, 0.0, 0.19)),
    "pelvis": Region((0.800, 1.050), (-0.206, 0.206), seed=(0.95, 0.0, 0.20)),
    "hombro": Region((1.300, 1.460), (0.080, 0.262), True),
    "brazo": Region((1.110, 1.360), (0.140, 0.275), True, (1.265, 0.199, 0.175)),
    "codo": Region((1.050, 1.180), (0.170, 0.300), True, (1.140, 0.212, 0.180)),
    "antebrazo": Region((0.880, 1.130), (0.185, 0.310), True, (0.995, 0.248, 0.158)),
    "mano": Region((0.720, 0.920), (0.190, 0.338), True, (0.830, 0.262, 0.119)),
    "muslo": Region((0.480, 0.840), (0.002, 0.205), True),
    "rodilla": Region((0.380, 0.540), (0.002, 0.160), True),
    "pierna": Region((0.080, 0.420), (0.002, 0.160), True),
    "tobillo": Region((0.004, 0.140), (0.002, 0.160), True),
    "pie": Region((-0.004, 0.110), (0.002, 0.180), True),
}

#: Eje de los huesos largos del lado izquierdo a un 10, un 50 y un 90 % de su longitud (x, y, z en metros).
LONG_BONES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "femur": ((0.474, 0.077, 0.170), (0.677, 0.095, 0.153), (0.875, 0.106, 0.173)),
    "tibia": ((0.093, 0.075, 0.173), (0.258, 0.077, 0.158), (0.428, 0.071, 0.169)),
    "perone": ((0.078, 0.094, 0.186), (0.251, 0.101, 0.186), (0.411, 0.106, 0.182)),
    "humero": ((1.131, 0.210, 0.179), (1.265, 0.199, 0.175), (1.389, 0.163, 0.168)),
    "radio": ((0.896, 0.258, 0.133), (0.995, 0.248, 0.158), (1.095, 0.232, 0.170)),
    "cubito": ((0.897, 0.239, 0.132), (1.008, 0.227, 0.163), (1.107, 0.211, 0.179)),
    "clavicula": ((1.400, 0.022, 0.112), (1.413, 0.082, 0.141), (1.426, 0.128, 0.179)),
}
_BONE = ("cortical_bone", "spongiosa", "marrow")
CROTCH = 0.80  # altura (m) a la que las piernas se unen al tronco, en el adulto del atlas

#: Lo que llevan dentro los órganos que forman capas: al suavizar cuentan como una sola pieza.
_CORES = {"cortical_bone": ("spongiosa", "marrow"), "heart": ("heart_blood",), "stomach": ("stomach_content",),
          "small_intestine": ("small_intestine_content",), "colon": ("colon_content",), "bladder": ("urine",)}
#: Anchura del suavizado de los contornos al afinar, en celdas del atlas: el de la piel y el de los órganos.
_SIGMA_BODY, _SIGMA_ORGANS = 2.0, 1.0
_LAYER, _VESSEL = 64, 128  # marcas de lo que es demasiado fino para suavizarlo; los números de órgano son menores


@dataclass(frozen=True)
class BodyFracture:
    """Fractura completa de un hueso largo: un hueco plano lleno de hematoma.

    ``position`` va de 0 (el extremo de abajo; en la clavícula, el del esternón) a 1. ``tilt_deg`` es el ángulo entre
    el plano de la fractura y la sección del hueso: 0 es transversal y 45, oblicua.
    """

    bone: str = "tibia"
    position: float = 0.4
    gap: float = 2e-3
    tilt_deg: float = 0.0
    side: str = "izquierda"
    #: Centro del plano cuando no es el del adulto del atlas (ver ``moved_fracture``).
    center: tuple[float, float, float] | None = None

    def __post_init__(self):
        if self.bone not in LONG_BONES:
            raise ValueError(f"hueso desconocido '{self.bone}' (hay: {', '.join(LONG_BONES)})")
        if not 0.05 <= self.position <= 0.95:
            raise ValueError("position tiene que estar entre 0.05 y 0.95")
        if self.gap <= 0 or not 0 <= self.tilt_deg <= 75:
            raise ValueError("gap tiene que ser positivo y tilt_deg estar entre 0 y 75")

    def plane(self) -> tuple[np.ndarray, np.ndarray]:
        """``(centro, normal)`` del plano de la fractura."""
        pts = np.array(LONG_BONES[self.bone]) * (1.0, _side(self.side), 1.0)
        at = (0.1, 0.5, 0.9)
        center = (np.array([np.interp(self.position, at, pts[:, k]) for k in range(3)])
                  if self.center is None else np.array(self.center))
        axis = (pts[1] - pts[0]) if self.position < 0.5 else (pts[2] - pts[1])
        axis /= np.linalg.norm(axis)
        across = np.cross(axis, (0.0, 1.0, 0.0) if abs(axis[1]) < 0.7 else (1.0, 0.0, 0.0))
        across /= np.linalg.norm(across)
        tilt = np.radians(self.tilt_deg)
        return center, np.cos(tilt) * axis + np.sin(tilt) * across


def moved_point(point: tuple[float, float, float], build: Build | None, region: str = "cuerpo",
                side: str = "izquierda", box: tuple[tuple[float, float], ...] | None = None,
                atlas: str | Path | None = None) -> tuple[float, float, float]:
    """Dónde queda, en la región ya deformada, un punto ``(x, y, z)`` del atlas."""
    if build is None:
        return point
    # sin persona de referencia la región se deforma ya recortada, y sus medidas salen de su propia malla
    grid, organs = load_atlas(atlas) if build.female or build.organs else region_organs(region, side, box, atlas)
    return moved(point, organs, grid, build)


@dataclass
class BodyPhantom(Phantom3D):
    """``Phantom3D`` que además sabe a qué órgano pertenece cada celda (``organs``, números de ``ORGAN_INDEX``)."""

    organs: np.ndarray = field(default=None, repr=False)

    def organ_mask(self, *keys: str) -> np.ndarray:
        unknown = [k for k in keys if k not in ORGAN_INDEX]
        if unknown:
            raise KeyError(f"órgano desconocido: {', '.join(unknown)}. Hay: {', '.join(ORGAN_INDEX)}")
        return np.isin(self.organs, [ORGAN_INDEX[k] for k in keys])

    def present_organs(self) -> list[str]:
        return [ORGANS[i].key for i in np.unique(self.organs) if i != ORGAN_INDEX["outside"]]

    def organ_volumes(self) -> dict[str, float]:
        """Volumen de cada órgano presente, en m³."""
        count = np.bincount(self.organs.ravel(), minlength=len(ORGANS)) * self.grid.dx ** 3
        return {k: float(count[ORGAN_INDEX[k]]) for k in self.present_organs()}

    def organ_masses(self) -> dict[str, float]:
        """Masa de cada órgano presente, en kg, con las densidades de ``materials.xray``."""
        tissue = {o.key: o.tissue for o in ORGANS}
        return {k: v * density(tissue[k]) for k, v in self.organ_volumes().items()}


def _side(side: str) -> float:
    if side not in ("izquierda", "derecha"):
        raise ValueError(f"lado desconocido '{side}' (use 'izquierda' o 'derecha')")
    return 1.0 if side == "izquierda" else -1.0


@lru_cache(maxsize=2)
def load_atlas(path: str | Path | None = None) -> tuple[Grid3D, np.ndarray]:
    """``(malla, órganos)`` del atlas del paquete o del que se haya construido con ``datasets.bodyparts3d``."""
    with np.load(ATLAS_FILE if path is None else path) as data:
        dx, *origin = (float(v) for v in data["grid"])
        nz, ny, nx = (int(n) for n in data["shape"])
        organs = np.frombuffer(lzma.decompress(data["labels"].tobytes()), np.uint8).reshape(nz, ny, nx)
    return Grid3D(nx, ny, nz, dx, *origin), organs


def _axis_weights(old: np.ndarray, new: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Índice de la celda anterior y peso de la siguiente para interpolar en ``new``."""
    t = np.clip((new - old[0]) / dx, 0.0, old.size - 1.0)
    i = np.minimum(t.astype(int), max(old.size - 2, 0))
    return i, t - i


def _smooth(field: np.ndarray, sigma: float) -> np.ndarray:
    """Filtro gaussiano ``G`` aplicado como ``2 G - G G``: borra los escalones sin encoger lo que es curvo.

    Una gaussiana sola mete hacia dentro el contorno de un dedo; restar la segunda pasada anula ese corrimiento.
    Vale para un campo de cualquier número de ejes (la luz en 2D lo usa para la normal de las superficies).
    """
    half = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2).astype(np.float32)
    kernel /= kernel.sum()

    def blur(f: np.ndarray) -> np.ndarray:
        for axis in range(f.ndim):
            f = np.moveaxis(f, axis, 0)
            wide = np.pad(f, [(half, half)] + [(0, 0)] * (f.ndim - 1))
            out = kernel[half] * f
            for m in range(1, half + 1):
                out += kernel[half + m] * (wide[half - m:len(wide) - half - m] + wide[half + m:len(wide) - half + m])
            f = np.moveaxis(out, 0, axis)
        return f

    once = blur(field)
    return 2 * once - blur(once)


def _contour(mask: np.ndarray, sigma: float) -> tuple[tuple[tuple[slice, ...], np.ndarray], np.ndarray]:
    """Campo suave que vale 0.5 en el contorno de ``mask``, con la caja fuera de la cual es cero, y lo que no abarca.

    Lo que no abarca son las partes de menos de tres celdas de grueso, que el filtro borraría.
    """
    reach = 2 * int(3 * sigma)
    box = tuple(slice(max(int(used[0]) - reach, 0), int(used[-1]) + reach + 1) for used in (
        np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))[0] for axis in range(3)))
    m = mask[box]
    thick = grow(distance_inside(m, 1) > 1, 2) & m
    thin = np.zeros(mask.shape, dtype=bool)
    thin[box] = m & ~thick
    return (box, _smooth(thick.astype(np.float32), sigma)), thin


def _vote(rows: np.ndarray, weights: tuple[float, float], y, x, among: tuple[int, int] = (0, 256)) -> np.ndarray:
    """La etiqueta con más peso trilineal de las ocho celdas que rodean a cada punto; 0 si ninguna es de ``among``."""
    (ky, wy), (kx, wx) = y, x
    lab, weight = [], []
    for row, wz in zip(rows, weights):
        for b in (0, 1):
            for c in (0, 1):
                corner = row[np.ix_(ky + b, kx + c)]
                counts = (corner >= among[0]) & (corner < among[1])
                lab.append(corner)
                weight.append(counts * wz * np.multiply.outer(wy if b else 1 - wy, wx if c else 1 - wx))
    out, best = np.zeros_like(lab[0]), np.zeros(lab[0].shape)
    for candidate in lab:
        vote = sum(np.where(other == candidate, w, 0.0) for other, w in zip(lab, weight))
        better = vote > best + 1e-9
        out[better] = candidate[better]
        best = np.maximum(best, vote)
    return out


def _refine(labels: np.ndarray, axes: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Etiquetas con los contornos suavizados en los puntos de ``axes`` (índice y peso de ``_axis_weights``)."""
    outside, skin = ORGAN_INDEX["outside"], ORGAN_INDEX["skin"]
    shell_of = np.arange(_LAYER, dtype=labels.dtype)
    for shell, cores in _CORES.items():
        shell_of[[ORGAN_INDEX[c] for c in cores]] = ORGAN_INDEX[shell]
    shells = shell_of[labels]
    solids, fine, around = {}, np.zeros(labels.shape, dtype=bool), np.zeros(labels.shape, np.float32)
    for s in np.unique(shells):
        if s not in (outside, skin):
            solids[s], thin = _contour(shells == s, _SIGMA_ORGANS)
            fine |= thin
            box, field = solids[s]
            np.maximum(around[box], field, out=around[box])
    # Lo fino va marcado en la etiqueta: o se dibuja encima (un vaso, rodeado por una sola pieza, o un hueso) o es lo
    # que queda entre los contornos de sus vecinos (la grasa que hay entre la piel y el cráneo). En el centro de un vaso
    # de dos celdas el campo del músculo vale 0.34; en el de una lámina de una celda, el de cada vecino, 0.26.
    over = fine & ((around >= 0.3) | (shells == ORGAN_INDEX["cortical_bone"]))
    marked = labels + np.uint8(_VESSEL) * over + np.uint8(_LAYER) * (fine & ~over)
    body, under = (_contour(~np.isin(labels, out), _SIGMA_BODY)[0] for out in ((outside,), (outside, skin)))

    (kz, wz), (ky, wy), (kx, wx) = axes
    fy, fx = wy[:, None].astype(np.float32), wx.astype(np.float32)

    def at(field: tuple[tuple[slice, ...], np.ndarray], k: int) -> tuple[tuple[slice, slice], np.ndarray] | None:
        """Valor del campo en la rebanada ``k`` de la malla nueva, y las filas y columnas a las que llega."""
        (bz, by, bx), f = field
        n, rows = kz[k] - bz.start, np.nonzero((ky >= by.start) & (ky < by.start + f.shape[1] - 1))[0]
        cols = np.nonzero((kx >= bx.start) & (kx < bx.start + f.shape[2] - 1))[0]
        if not 0 <= n < len(f) - 1 or not rows.size or not cols.size:
            return None
        w = np.float32(wz[k])
        plane = (1 - w) * f[n] + w * f[n + 1]
        r, c = ky[rows] - by.start, kx[cols] - bx.start
        plane = (1 - fy[rows]) * plane[r] + fy[rows] * plane[r + 1]
        plane = (1 - fx[cols]) * plane[:, c] + fx[cols] * plane[:, c + 1]
        return (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)), plane

    def paint(k: int) -> np.ndarray:
        cells = marked[kz[k]:kz[k] + 2], (1 - wz[k], wz[k]), (ky, wy), (kx, wx)
        voted, layer = _vote(*cells), _vote(*cells, (_LAYER, _VESSEL)) % _LAYER
        vessel, voted = voted >= _VESSEL, voted % _LAYER
        best, solid = np.zeros(voted.shape, np.float32), shell_of[voted]
        for s, field in solids.items():
            found = at(field, k)
            if found is not None:
                score, view = best[found[0]], solid[found[0]]
                better = found[1] > score
                score[better], view[better] = found[1][better], s
        # el reparto por dentro (cortical y esponjoso, pared y contenido) es el de las celdas
        out = np.where(vessel | (solid == shell_of[voted]), voted, solid)
        between = (best < 0.5) & (layer > 0) & ~vessel
        out[between] = layer[between]
        # la piel va la última: es lo que queda entre el contorno del cuerpo y el de lo que hay debajo
        for field, value in ((under, skin), (body, outside)):
            found = at(field, k)
            covered = np.zeros(voted.shape, dtype=bool)
            if found is not None:
                covered[found[0]] = found[1] >= 0.5
            out[~covered] = value
        return out

    return np.stack([paint(k) for k in range(kz.size)])


def resample_labels(labels: np.ndarray, grid: Grid3D, new: Grid3D) -> np.ndarray:
    """Órganos de ``grid`` en los centros de ``new``.

    Al engrosar, cada celda toma el de la más cercana. Al afinar se suavizan los contornos: con celdas de 2 mm una
    superficie inclinada es una escalera, y la ecografía vería un espejo en cada peldaño. Lo que forma capas (la piel,
    la cortical, la pared de una víscera) se dibuja con el contorno de fuera y el de dentro, cada uno por su lado, y así
    conserva su grosor.
    """
    axes = [_axis_weights(a, b, grid.dx) for a, b in ((grid.z, new.z), (grid.y, new.y), (grid.x, new.x))]
    if new.dx > 0.75 * grid.dx:
        return labels[np.ix_(*(np.rint(i + w).astype(int) for i, w in axes))]
    # sólo hace falta lo que rodea a la malla nueva; más allá del borde, la última celda repetida
    margin = 2 * int(3 * _SIGMA_BODY) + 1
    near = [slice(max(int(i[0]) - margin, 0), int(i[-1]) + margin + 2) for i, _ in axes]
    part = np.pad(labels[tuple(near)], margin, mode="edge")
    return _refine(part, [(i - s.start + margin, w) for (i, w), s in zip(axes, near)])


def organ_tissues(background: str = "air") -> np.ndarray:
    """Tabla ``número de órgano -> TISSUE_INDEX``; ``background`` es lo que rodea al cuerpo."""
    table = np.array([TISSUE_INDEX[o.tissue] for o in ORGANS], np.int16)
    table[ORGAN_INDEX["outside"]] = TISSUE_INDEX[background]
    return table


def _joined(filled: np.ndarray, seed: tuple[int, int, int], limb: bool) -> np.ndarray:
    """Lo que está unido a la celda ``seed``.

    En el tronco se avanza de corte transversal en corte: así los brazos, que lo tocan arriba, sólo cuentan a partir de
    ahí y no dejan trozos sueltos a los lados. En una extremidad no: perdería la punta de un dedo doblado.
    """
    start = np.zeros(filled.shape, dtype=bool)
    start[seed] = True
    if limb:
        return flood(filled, start)
    for step in (1, -1):
        end = filled.shape[2] if step > 0 else -1
        near = start[:, :, seed[2]:seed[2] + 1].copy()
        for i in range(seed[2], end, step):
            near = flood(filled[:, :, i:i + 1], near)
            start[:, :, i:i + 1] = near
    return start


def limb_cells(grid: Grid3D, solid: np.ndarray, crotch: float = CROTCH, wide: float = 1.0) -> np.ndarray:
    """Celdas de brazos y piernas: lo que en cada corte transversal no está unido al centro del tronco.

    Junto a la axila el brazo toca el tronco: ahí se separan por donde el corte se estrecha antes de llegar al brazo.
    ``crotch`` es la altura de la entrepierna y ``wide`` la anchura del cuerpo respecto a la del atlas.
    """
    out = solid.copy()
    middle = np.abs(grid.y) < 0.02 * wide
    for i in np.flatnonzero(grid.x > crotch):
        trunk = flood(solid[:, :, i:i + 1], solid[:, :, i:i + 1] & middle[:, None])[..., 0]
        thickness = trunk.sum(axis=0)
        for side in (1, -1):
            gap = np.flatnonzero((side * grid.y > 0.12 * wide) & (side * grid.y < 0.20 * wide))[::side]
            if gap.size:
                neck = int(np.argmin(thickness[gap]))
                if thickness[gap[neck]] < 0.95 * thickness[gap[neck:]].max():
                    trunk[:, side * grid.y > side * grid.y[gap[neck]]] = False
        out[:, :, i] &= ~trunk
    return out


def region_organs(region: str = "cuerpo", side: str = "izquierda", box: tuple[tuple[float, float], ...] | None = None,
                  atlas: str | Path | None = None) -> tuple[Grid3D, np.ndarray]:
    """``(malla, órganos)`` de una región con las celdas del atlas, sin las capas de alrededor que son sólo aire."""
    grid, organs = load_atlas(atlas)
    seed = None
    if box is None:
        box, seed = _region_box(region, side)
        box = (*box, (grid.z[0], grid.z[-1]))
    return _crop(grid, organs, region, box, seed)


def shaped_cells(region: str = "cuerpo", side: str = "izquierda", build: Build | None = None,
                 box: tuple[tuple[float, float], ...] | None = None,
                 atlas: str | Path | None = None) -> tuple[Grid3D, np.ndarray]:
    """``(malla, órganos)`` de una región con la complexión ``build``.

    Con una persona de referencia (órganos a su masa o de mujer) se da forma al cuerpo entero y después se recorta la
    región, trasladada a sus proporciones: la cabeza de un niño es la suya, no el trozo que ocupa la de un adulto. Las
    demás complexiones se aplican a la región ya recortada.
    """
    if build is None or not (build.female or build.organs):
        grid, organs = region_organs(region, side, box, atlas)
        if build is None:
            return grid, organs
        organs, grid = shape(organs, grid, build, ORGAN_INDEX)
        return grid, organs
    whole, atlas_organs = load_atlas(atlas)
    organs, grid = shape(atlas_organs, whole, build, ORGAN_INDEX)
    if box is None and region == "cuerpo":
        return grid, organs
    seed = None
    if box is None:
        box, seed = _region_box(region, side)
        box = (*box, (whole.z[0], whole.z[-1]))
    ends = [moved(tuple(c[k] for c in box), atlas_organs, whole, build) for k in (0, 1)]
    seed = seed and moved(seed, atlas_organs, whole, build)
    return _crop(grid, organs, region, tuple(zip(*ends)), seed)


def _region_box(region: str, side: str) -> tuple[tuple, tuple[float, float, float] | None]:
    """``((x0, x1), (y0, y1))`` y el punto de dentro de una región, en el lado pedido."""
    if region not in REGIONS:
        raise ValueError(f"región desconocida '{region}' (hay: {', '.join(REGIONS)})")
    r = REGIONS[region]
    y, seed = r.y, r.seed
    if r.paired and _side(side) < 0:
        y = (-y[1], -y[0])
        seed = seed and (seed[0], -seed[1], seed[2])
    return (r.x, y), seed


def _crop(grid: Grid3D, organs: np.ndarray, region: str, box: tuple[tuple[float, float], ...],
          seed: tuple[float, float, float] | None) -> tuple[Grid3D, np.ndarray]:
    """Lo que cae en ``box``, unido a ``seed`` si se da, y sin el aire que sobra en las regiones."""
    cut, sub = [], []
    for (lo, hi), coord in zip(box, (grid.x, grid.y, grid.z)):
        inside = np.nonzero((coord >= lo - 1e-9) & (coord <= hi + 1e-9))[0]
        if inside.size < 2:
            raise ValueError(f"la caja {box} no contiene celdas del atlas")
        cut.append(slice(inside[0], inside[-1] + 1))
        sub.append(coord[inside[0]])
    part = organs[cut[2], cut[1], cut[0]]
    g = Grid3D(part.shape[2], part.shape[1], part.shape[0], grid.dx, *(float(v) for v in sub))
    if seed is not None:
        kept = _joined(part != ORGAN_INDEX["outside"], g.index_of(*seed), REGIONS[region].paired)
        part = np.where(kept, part, ORGAN_INDEX["outside"]).astype(np.uint8)
    # fuera las capas de sólo aire: en una región estrecha son casi todo el volumen
    filled = part != ORGAN_INDEX["outside"]
    if region != "cuerpo" and filled.any():
        keep = []
        for axis in (2, 1, 0):
            used = np.nonzero(filled.any(axis=tuple(a for a in range(3) if a != axis)))[0]
            keep.append(slice(max(used[0] - 2, 0), used[-1] + 3))
        part = part[keep[2], keep[1], keep[0]]
        g = Grid3D(part.shape[2], part.shape[1], part.shape[0], g.dx, *(
            float(c[s.start]) for c, s in zip((g.x, g.y, g.z), keep)))
    return g, part


def body_phantom(region: str = "cuerpo", dx: float | None = None, side: str = "izquierda",
                 background: str = "air", fracture: BodyFracture | None = None,
                 box: tuple[tuple[float, float], ...] | None = None,
                 atlas: str | Path | None = None, build: Build | None = None) -> BodyPhantom:
    """Cuerpo entero o una de sus ``REGIONS``.

    - ``dx``: lado de la celda en metros; ``None`` deja el del atlas (2 mm). El cuerpo entero a 4 mm son 5.6 millones de
      celdas y a 2 mm, 45 millones.
    - ``side``: ``"izquierda"`` o ``"derecha"`` en las regiones que están a los dos lados.
    - ``background``: lo que hay fuera de la piel. Para la ecografía conviene ``"water"``, que hace de gel.
    - ``box``: ``((x0, x1), (y0, y1), (z0, z1))`` en metros, para recortar a mano en lugar de ``region``.
    - ``build``: la complexión (``Build``), que cambia la talla, la grasa bajo la piel, las proporciones de las
      piernas y la cabeza, las mamas, el sexo y la masa de los órganos. ``build.person_build`` la saca de una persona
      de referencia de cierta edad y sexo.

    La malla del resultado conserva las coordenadas del cuerpo. Máscaras: ``fracture`` y ``hematoma`` con fractura.
    """
    g, part = shaped_cells(region, side, build, box, atlas)
    if dx is not None and abs(dx - g.dx) > 1e-9:
        size = [max(int(round(n * g.dx / dx)), 4) for n in (g.nx, g.ny, g.nz)]
        edge = [a0 - 0.5 * g.dx + 0.5 * dx for a0 in (g.x0, g.y0, g.z0)]
        new = Grid3D(*size, dx, *edge)
        part, g = resample_labels(part, g, new), new
    labels = organ_tissues(background)[part]
    masks: dict[str, np.ndarray] = {}
    if fracture is not None:
        center = moved_point(tuple(fracture.plane()[0]), build, region, side, box, atlas)
        fracture = replace(fracture, center=center)
        masks["fracture"] = fracture_cells(g, part, fracture)
        if not masks["fracture"].any():
            raise ValueError(f"la fractura de {fracture.bone} queda fuera de la región '{region}' o es más estrecha "
                             "que una celda: usa una dx menor o un hueco mayor")
        masks["hematoma"] = masks["fracture"].copy()
        labels[masks["fracture"]] = TISSUE_INDEX["hematoma"]
    meta = {"generator": "body_phantom", "region": region, "side": side, "bone_axis": "x",
            "fracture": dict(fracture.__dict__) if fracture else None, "label": int(fracture is not None)}
    if build is not None and not build.plain:
        meta["build"] = dict(build.__dict__)
    return BodyPhantom(g, labels, masks, meta, np.array(part))


def fracture_cells(grid: Grid3D, organs: np.ndarray, fracture: BodyFracture) -> np.ndarray:
    """Celdas de hueso que ocupa la fractura."""
    center, normal = fracture.plane()
    x, y, z = grid.x - center[0], grid.y[:, None] - center[1], grid.z[:, None, None] - center[2]
    height = normal[0] * x + normal[1] * y + normal[2] * z
    radius2 = x ** 2 + y ** 2 + z ** 2 - height ** 2
    bone = np.isin(organs, [ORGAN_INDEX[k] for k in _BONE])
    # la fractura oblicua corta el hueso en una elipse más larga; el límite evita alcanzar el hueso vecino
    reach = (0.012 if fracture.bone in ("perone", "radio", "cubito", "clavicula") else 0.035)
    reach /= np.cos(np.radians(fracture.tilt_deg))
    return bone & (np.abs(height) <= 0.5 * max(fracture.gap, grid.dx)) & (radius2 < reach ** 2)


def coronal_slice(phantom: Phantom3D, z: float) -> Phantom:
    """Corte ``z = cte`` como ``Phantom`` 2D: x (pies-cabeza) en horizontal e y (derecha-izquierda) en vertical."""
    g = phantom.grid
    k = g.index_of(g.x0, g.y0, z)[0]
    return Phantom(Grid2D(g.nx, g.ny, g.dx, g.x0, g.y0), phantom.labels[k].copy(),
                   {m: v[k].copy() for m, v in phantom.masks.items()}, np.zeros((g.ny, g.nx), np.float32),
                   dict(phantom.meta, z_slice=float(g.z[k]), view="longitudinal"))
