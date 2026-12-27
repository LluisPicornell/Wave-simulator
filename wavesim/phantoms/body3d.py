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
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core.grid import Grid2D
from ..core.grid3d import Grid3D
from ..core.morphology import flood
from ..materials import xray
from .limb3d import Phantom3D
from .organs import ORGAN_INDEX, ORGANS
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
        center = np.array([np.interp(self.position, at, pts[:, k]) for k in range(3)])
        axis = (pts[1] - pts[0]) if self.position < 0.5 else (pts[2] - pts[1])
        axis /= np.linalg.norm(axis)
        across = np.cross(axis, (0.0, 1.0, 0.0) if abs(axis[1]) < 0.7 else (1.0, 0.0, 0.0))
        across /= np.linalg.norm(across)
        tilt = np.radians(self.tilt_deg)
        return center, np.cos(tilt) * axis + np.sin(tilt) * across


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


def density(tissue: str) -> float:
    """Densidad de un tejido en kg/m³, la de los rayos X; las mezclas, por volumen."""
    if tissue in xray.VOLUME_MIXTURES:
        return sum(f * density(k) for k, f in xray.VOLUME_MIXTURES[tissue])
    return 1000.0 * xray.DENSITY_G_CM3[tissue]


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


def resample_labels(labels: np.ndarray, grid: Grid3D, new: Grid3D) -> np.ndarray:
    """Etiquetas de ``grid`` en los centros de ``new``.

    Al afinar, cada celda toma la etiqueta con más peso trilineal entre las ocho que la rodean. Redondea las esquinas de
    los vóxeles sin inventar etiquetas intermedias. Al engrosar, la de la celda más cercana.
    """
    axes = [_axis_weights(a, b, grid.dx) for a, b in ((grid.z, new.z), (grid.y, new.y), (grid.x, new.x))]
    if new.dx > 0.75 * grid.dx:
        return labels[np.ix_(*(np.rint(i + w).astype(int) for i, w in axes))]
    out = np.empty(new.shape, labels.dtype)
    (kz, wz), (ky, wy), (kx, wx) = axes
    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    for k in range(new.nz):  # por rebanadas, para no multiplicar por ocho la memoria
        lab, weight = [], []
        for a, b, c in corners:
            row = labels[min(kz[k] + a, grid.nz - 1)]
            lab.append(row[np.ix_(np.minimum(ky + b, grid.ny - 1), np.minimum(kx + c, grid.nx - 1))])
            weight.append((wz[k] if a else 1 - wz[k]) * np.multiply.outer(wy if b else 1 - wy, wx if c else 1 - wx))
        best = np.zeros(lab[0].shape)
        for candidate in lab:
            vote = sum(np.where(other == candidate, w, 0.0) for other, w in zip(lab, weight))
            better = vote > best + 1e-9
            out[k][better] = candidate[better]
            best = np.maximum(best, vote)
    return out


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


def region_organs(region: str = "cuerpo", side: str = "izquierda", box: tuple[tuple[float, float], ...] | None = None,
                  atlas: str | Path | None = None) -> tuple[Grid3D, np.ndarray]:
    """``(malla, órganos)`` de una región con las celdas del atlas, sin las capas de alrededor que son sólo aire."""
    grid, organs = load_atlas(atlas)
    seed = None
    if box is None:
        if region not in REGIONS:
            raise ValueError(f"región desconocida '{region}' (hay: {', '.join(REGIONS)})")
        r = REGIONS[region]
        y, seed = r.y, r.seed
        if r.paired and _side(side) < 0:
            y = (-y[1], -y[0])
            seed = seed and (seed[0], -seed[1], seed[2])
        box = (r.x, y, (grid.z[0], grid.z[-1]))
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
                 atlas: str | Path | None = None) -> BodyPhantom:
    """Cuerpo entero o una de sus ``REGIONS``.

    - ``dx``: lado de la celda en metros; ``None`` deja el del atlas (2 mm). El cuerpo entero a 4 mm son 5.6 millones de
      celdas y a 2 mm, 45 millones.
    - ``side``: ``"izquierda"`` o ``"derecha"`` en las regiones que están a los dos lados.
    - ``background``: lo que hay fuera de la piel. Para la ecografía conviene ``"water"``, que hace de gel.
    - ``box``: ``((x0, x1), (y0, y1), (z0, z1))`` en metros, para recortar a mano en lugar de ``region``.

    La malla del resultado conserva las coordenadas del cuerpo. Máscaras: ``fracture`` y ``hematoma`` con fractura.
    """
    g, part = region_organs(region, side, box, atlas)
    if dx is not None and abs(dx - g.dx) > 1e-9:
        size = [max(int(round(n * g.dx / dx)), 4) for n in (g.nx, g.ny, g.nz)]
        edge = [a0 - 0.5 * g.dx + 0.5 * dx for a0 in (g.x0, g.y0, g.z0)]
        new = Grid3D(*size, dx, *edge)
        part, g = resample_labels(part, g, new), new
    labels = organ_tissues(background)[part]
    masks: dict[str, np.ndarray] = {}
    if fracture is not None:
        masks["fracture"] = fracture_cells(g, part, fracture)
        if not masks["fracture"].any():
            raise ValueError(f"la fractura de {fracture.bone} queda fuera de la región '{region}' o es más estrecha "
                             "que una celda: usa una dx menor o un hueco mayor")
        masks["hematoma"] = masks["fracture"].copy()
        labels[masks["fracture"]] = TISSUE_INDEX["hematoma"]
    meta = {"generator": "body_phantom", "region": region, "side": side, "bone_axis": "x",
            "fracture": dict(fracture.__dict__) if fracture else None, "label": int(fracture is not None)}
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
