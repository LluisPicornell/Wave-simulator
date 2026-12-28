"""Construye el cuerpo entero (``phantoms.body3d``) a partir de las mallas de BodyParts3D.

BodyParts3D, © The Database Center for Life Science, licencia CC BY 4.0
(https://dbarchive.biosciencedbc.jp/en/bodyparts3d/desc.html). Son 2234 piezas de un hombre adulto dibujadas sobre su
resonancia: huesos, casi todos los músculos, vasos y órganos. El paquete ya trae el atlas de 2 mm que sale de aquí.
Este módulo sirve para repetirlo o para voxelizar una región con más detalle::

    python -m wavesim.datasets.bodyparts3d carpeta --dx 1 --salida cuerpo_1mm.npz

**Lo que las mallas no traen y aquí se deduce**

- *Pulmón*: sólo vienen los bronquios y los vasos. El parénquima es el hueco de la caja torácica alrededor de ellos.
- *Interior del hueso*: las mallas son la superficie de fuera. La cortical mide lo que diga ``cortical_thickness``. En
  la diáfisis de los huesos largos queda dentro la cavidad medular y en el resto, hueso esponjoso.
- *Senos paranasales, nariz y garganta*: el interior de los huesos neumatizados y el hueco que encierran los de la cara
  se rellenan de aire, y la faringe es un conducto por delante de las vértebras cervicales.
- *Médula espinal*: un cilindro de 5 mm de radio por el centro de los agujeros vertebrales, desde el tronco del
  encéfalo hasta la primera lumbar, dentro de un saco de líquido de 8 mm que llega al sacro.
- *Líquido cefalorraquídeo*: el espacio libre pegado al encéfalo, y los ventrículos. El encéfalo de la base queda muy
  holgado en su cráneo (cabe un centímetro de líquido alrededor), así que crece hasta dejar 4 mm.
- *Músculos que faltan* (dorsal ancho, recto del abdomen, oblicuo interno, transverso, masticadores): lo que queda sin
  asignar es músculo si está a más de ``SUBCUTANEOUS`` de la superficie y pegado a otro músculo o a un hueso, y si no,
  grasa. En brazos y piernas las mallas de los músculos están todas, pero acaban a 10-12 mm de la superficie, más de lo
  que se mide, así que crecen hasta ``SUBCUTANEOUS_LIMB``.
- *Tiroides*: no está en la base; se ponen dos lóbulos y el istmo de tamaño normal delante de la tráquea.
- *Paredes del tubo digestivo y de la vejiga*: grosor fijo hacia dentro de la malla y el resto, contenido.

Las masas que resultan se comparan con las del hombre de referencia de la ICRP en ``docs/validacion/cuerpo_entero.md``.
"""

from __future__ import annotations

import argparse
import lzma
import re
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..core.grid3d import Grid3D
from ..core.morphology import close_gaps, distance_inside, flood, grow
from ..phantoms.body3d import limb_cells
from ..phantoms.organs import ORGAN_INDEX, ORGANS
from .voxelize import ray_crossings, read_obj, surface_cells, voxelize

URL = "https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/"
MESHES, PARTS = "isa_BP3D_4.0_obj_99", "isa_element_parts.txt"

#: Profundidad desde la superficie (m) a partir de la cual un hueco sin asignar del tronco puede ser músculo, y hasta
#: dónde llega desde el músculo o el hueso más cercano. Con 4 mm el cuerpo tiene los 29 kg de músculo de la ICRP 89.
SUBCUTANEOUS, MUSCLE_REACH = 12e-3, 4e-3
#: Lo mismo en brazos y piernas, sólo junto a otro músculo. Son 2 mm de piel y 6 de grasa: la media de los siete sitios
#: de brazo, antebrazo, muslo y pierna que Abe et al. (J Frailty Aging 8, 2019) midieron con ecógrafo en 59 hombres.
SUBCUTANEOUS_LIMB, LIMB_REACH = 8e-3, 8e-3

#: ``(órgano, conceptos de BodyParts3D)`` de menor a mayor prioridad: donde dos piezas se solapan, gana la última. Un
#: concepto se compara entero; con ``~`` delante es una expresión regular.
RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("skin", ("skin",)),
    ("muscle", ("muscle organ", "zone of muscle organ", "head of muscle organ", r"~\btrapezius$", "~interossei",
                "~lumbricals", "~levatores costarum", "~intertransversarii", "~interspinales")),
    ("ligament", ("ligament organ", "tendon", "skeletal ligament", "nonskeletal ligament", "~tendon", "~ligament$",
                  "~retinaculum", "~interosseous membrane", "~iliotibial tract", "~raphe$", "~tendinous arch",
                  "~conus elasticus", "~thyrohyoid membrane", "~tarsal plate")),
    ("nerve", ("nerve", "nerve trunk", "~nerve$", "~ganglion$")),
    ("vein", ("vein", "~\\bveins$", "~\\bvein$", "~venous (arch|network)", "segment of venous tree organ")),
    ("artery", ("artery", "~\\barter(y|ies)$", "~arterial arch", "segment of arterial tree organ", "~deep palmar arch",
                "~branches of thoracic aorta")),
    ("airway", ("segment of tracheobronchial tree", "bronchus", "trachea")),
    ("thymus", ("~lobe of thymus",)),
    ("esophagus", ("esophagus",)),
    ("stomach", ("stomach",)),
    ("small_intestine", ("duodenum", "~part of (ileum|jejunum)", "ileocecal junction")),
    ("colon", ("ascending colon", "transverse colon", "descending colon", "rectum", "appendix")),
    ("liver", ("~hepatovenous segment", "caudate lobe of liver")),
    ("gallbladder", ("gallbladder", "~hepatic biliary tree", "~hepatic duct", "cystic duct", "~duct of caudate")),
    ("spleen", ("spleen",)),
    ("pancreas", ("pancreas", "parenchyma", "~pancreatic duct")),
    ("kidney", ("kidney",)),
    ("adrenal", ("adrenal gland",)),
    ("ureter", ("ureter", "urethra")),
    ("bladder", ("urinary bladder",)),
    ("prostate", ("prostate", "~seminal vesicle")),
    ("testis", ("testis", "~epididymis")),
    ("penis", ("~of penis$", "glans penis")),
    ("heart", ("~wall of (left|right) atrium", "wall of ventricle", "~papillary muscle", "~leaflet of", "~cusp of")),
    ("heart_blood", ("cavity of cardiac chamber",)),
    ("tongue", ("tongue", "~gingiva", "~genioglossus$", "~hyoglossus$")),
    ("salivary_gland", ("~(submandibular|sublingual|lacrimal) gland",)),
    ("gray_matter", ("segment of telencephalon", "~gyrus$", "~(insula|lobule|occipital lobe)$", "~orbital gyrus")),
    ("white_matter", ("~white matter of (left|right) cerebral hemisphere", "corpus callosum", "~internal capsule",
                      "~fornix", "~commissure$", "~optic tract")),
    ("gray_matter", ("~(caudate nucleus|putamen|globus pallidus|thalamus|hippocampus|amygdala|geniculate body)$",
                     "~^hypothalamus", "~mammillary body", "habenula")),
    ("cerebellum", ("cerebellum", "~segment of metencephalon")),
    ("brainstem", ("cardinal segment of brain", "~segment of hindbrain", "~peduncle of midbrain", "~colliculus$")),
    ("csf", ("~ventricle$", "cerebral aqueduct", "interventricular foramen")),
    ("pituitary", ("pituitary gland", "pineal body")),
    ("eye", ("~vitreous body", "~sclera$", "~anterior chamber", "~cornea$", "~choroid$", "~retina$", "~iris$",
             "~corona ciliaris")),
    ("lens", ("~lens$",)),
    ("cartilage", ("cartilage organ", "~costal cartilage", "~cartilage$", "~intervertebral disk", "~symphysis",
                   "external ear")),
    ("cortical_bone", ("bone organ", "body of sternum", "manubrium", "xiphoid process", "~nasal concha", "vomer")),
    ("tooth", ("tooth",)),
)
#: Conceptos que las expresiones de arriba arrastran y no son de ese órgano.
_EXCLUDE = {"csf": r"cavity|wall|papillary|artery|vein|heart", "lens": r"suspensory", "artery": r"septum",
            "gray_matter": r"stria|^branch", "cartilage": r"^skeletal"}

#: Paredes de los órganos huecos: ``órgano -> (contenido, grosor en mm)``.
HOLLOW = {"stomach": ("stomach_content", 4.0), "small_intestine": ("small_intestine_content", 2.0),
          "colon": ("colon_content", 2.5), "bladder": ("urine", 3.5)}

#: Huesos con aire dentro. El aire empieza a esta profundidad (mm).
_PNEUMATIC = r"^(left |right )?(maxilla|ethmoid|sphenoid bone)$"
_SINUS_DEPTH = 3.0
_LONG = r"(femur|tibia|fibula|humerus|radius|ulna|clavicle|metacarpal|metatarsal|phalanx)"
#: Cortical (mm) de los huesos que no son largos, por el nombre de la pieza; el último sirve para el resto.
_THIN_CORTEX = ((r"(frontal|parietal|occipital|temporal) bone", 2.0), (r"mandible", 2.5), (r"hip bone", 1.6),
                (r"(vertebra|atlas|axis|sacrum)", 1.0), (r"", 1.0))


def _groups(folder: Path) -> dict[str, set[str]]:
    groups = defaultdict(set)
    for line in (folder / PARTS).read_text(encoding="utf-8").splitlines()[1:]:
        _, name, element = line.split("\t")
        groups[name].add(element)
    return groups


def classify(groups: dict[str, set[str]]) -> tuple[dict[str, int], dict[str, str]]:
    """``(pieza -> regla que la pinta, pieza -> nombre más concreto)``. Las piezas sin regla no salen."""
    size = {n: len(v) for n, v in groups.items()}
    names: dict[str, str] = {}
    for name, elements in groups.items():
        for e in elements:
            if e not in names or size[name] < size[names[e]]:
                names[e] = name
    rule_of: dict[str, int] = {}
    for i, (organ, concepts) in enumerate(RULES):
        for concept in concepts:
            if concept.startswith("~"):
                found = {n for n in groups if re.search(concept[1:], n)
                         and not (organ in _EXCLUDE and re.search(_EXCLUDE[organ], n))}
            else:
                found = {concept} & set(groups)
                if not found:
                    raise ValueError(f"BodyParts3D no tiene el concepto '{concept}'")
            for n in found:
                rule_of.update({e: i for e in groups[n]})
    return rule_of, names


def _to_body(vertices_mm: np.ndarray, origin_mm: np.ndarray) -> np.ndarray:
    """De los ejes de BodyParts3D (izquierda, detrás, arriba; mm) a los del fantoma: x pies-cabeza, y, z delante-detrás.

    ``origin_mm`` lleva las plantas de los pies a ``x = 0`` y el punto más adelantado de la piel a ``z = 0``. El plano
    de simetría queda en ``y = 0`` y la izquierda del paciente, en ``y > 0``.
    """
    v = np.asarray(vertices_mm, dtype=float)[:, [2, 0, 1]]
    return (v - origin_mm) * 1e-3


def _long_bone(vertices: np.ndarray, grid: Grid3D, box: tuple, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(grosor de la cortical en m, cuánto de diáfisis hay entre 0 y 1)`` en las celdas de la caja de un hueso largo.

    En la diáfisis la cortical llega a la mitad del radio y hacia los extremos se adelgaza hasta 1 mm. El radio de cada
    corte es el máximo de ``depth``, la distancia a la superficie en metros.
    """
    center = vertices.mean(axis=0)
    axis = np.linalg.svd(vertices - center, full_matrices=False)[2][0]
    along = (vertices - center) @ axis
    x, y, z = grid.x[box[2]], grid.y[box[1]], grid.z[box[0]]
    s = (axis[2] * (z - center[2]))[:, None, None] + (axis[1] * (y - center[1]))[:, None] + axis[0] * (x - center[0])
    s = np.clip((s - along.min()) / np.ptp(along), 0.0, 1.0)
    bins = np.minimum((s * 60).astype(int), 59)
    radius = np.zeros(60)
    np.maximum.at(radius, bins.ravel(), depth.ravel())
    shaft = np.clip((0.4 - np.abs(s - 0.5)) / 0.14, 0.0, 1.0)
    shaft = shaft * shaft * (3.0 - 2.0 * shaft)
    return 1e-3 + shaft * np.maximum(0.5 * radius[bins] - 1e-3, 0.0), shaft


def _layers(organ: str, name: str, vertices: np.ndarray, grid: Grid3D, box: tuple, mask: np.ndarray) -> np.ndarray:
    """Número de órgano de cada celda de una pieza con capas: hueso, tubo digestivo, vejiga y tráquea."""
    reach = int(np.ceil(18e-3 / grid.dx)) if re.search(_LONG, name) else int(np.ceil(5e-3 / grid.dx))
    depth = (distance_inside(mask, reach) - 0.5) * grid.dx
    out = np.full(mask.shape, ORGAN_INDEX[organ], np.uint8)
    if organ == "cortical_bone":
        if re.search(_LONG, name):
            thick, shaft = _long_bone(vertices, grid, box, depth)
            out[depth >= thick] = ORGAN_INDEX["spongiosa"]
            out[(depth >= thick) & (shaft > 0.5)] = ORGAN_INDEX["marrow"]
        else:
            thick = 1e-3 * next(t for pattern, t in _THIN_CORTEX if re.search(pattern, name))
            out[depth >= thick] = ORGAN_INDEX["spongiosa"]
            if re.search(_PNEUMATIC, name):
                out[depth >= _SINUS_DEPTH * 1e-3] = ORGAN_INDEX["airway"]
    elif organ == "airway":
        if name == "trachea":
            out[depth < 1.5e-3] = ORGAN_INDEX["cartilage"]
    else:
        content, wall = HOLLOW[organ]
        out[depth >= wall * 1e-3] = ORGAN_INDEX[content]
    return out


def load_meshes(folder: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Las mallas de la carpeta de BodyParts3D, ya en los ejes del fantoma (``_to_body``) y en metros.

    La primera vez lee los ``.obj`` (unos 15 s) y deja una copia binaria en ``mallas.npz``.
    """
    folder = Path(folder)
    cache = folder / "mallas.npz"
    if not cache.exists():
        raw = {}
        for path in sorted((folder / MESHES).glob("*.obj")):
            v, f = read_obj(path)
            raw[path.stem + "_v"], raw[path.stem + "_f"] = v.astype(np.float32), f.astype(np.int32)
        np.savez(cache, **raw)
    data = np.load(cache)
    names = sorted(k[:-2] for k in data.files if k.endswith("_v"))
    skin = data[next(iter(_groups(folder)["skin"])) + "_v"]
    origin = np.array([skin[:, 2].min(), 0.0, skin[:, 1].min()])
    return {n: (_to_body(data[n + "_v"], origin), data[n + "_f"]) for n in names}


#: Marca de las celdas que ninguna malla cubre.
UNASSIGNED = 255


def paint(folder: str | Path, grid: Grid3D) -> np.ndarray:
    """Órgano de cada celda de ``grid`` según las mallas; ``UNASSIGNED`` donde no hay ninguna."""
    meshes = load_meshes(folder)
    rule_of, names = classify(_groups(Path(folder)))
    # las capas finas se miden en una malla de menos de 0.7 mm; con un número impar los centros coinciden
    refine = 2 * int(np.ceil((grid.dx / 0.7e-3 - 1.0) / 2.0 - 1e-9)) + 1 if grid.dx > 0.7e-3 else 1
    labels = np.full(grid.shape, UNASSIGNED, np.uint8)
    lo = np.array([grid.x0, grid.y0, grid.z0]) - 0.5 * grid.dx
    hi = lo + np.array([grid.nx, grid.ny, grid.nz]) * grid.dx
    for element in sorted(rule_of, key=lambda e: (rule_of[e], e)):
        v, f = meshes[element]
        if np.any(v.max(axis=0) < lo) or np.any(v.min(axis=0) > hi):
            continue
        organ, name = RULES[rule_of[element]][0], names[element]
        if organ not in HOLLOW and organ not in ("cortical_bone", "airway"):
            mask, box = voxelize(v, f, grid)
            labels[box][mask] = ORGAN_INDEX[organ]
            continue
        # caja de la pieza entera, aunque se salga de la malla: la profundidad y la diáfisis dependen de toda ella
        first = np.floor((v.min(axis=0) - (grid.x0, grid.y0, grid.z0)) / grid.dx).astype(int)
        count = np.ceil((v.max(axis=0) - (grid.x0, grid.y0, grid.z0)) / grid.dx).astype(int) - first + 1
        fine_dx, shift = grid.dx / refine, (refine // 2) * grid.dx / refine
        start = np.array([grid.x0, grid.y0, grid.z0]) + first * grid.dx - shift
        fine = Grid3D(*(int(n) * refine for n in count), fine_dx, *start)
        mask, box = voxelize(v, f, fine)
        piece = np.full(fine.shape, UNASSIGNED, np.uint8)
        piece[box] = np.where(mask, _layers(organ, name, v, fine, box, mask), UNASSIGNED)
        piece = piece[refine // 2::refine, refine // 2::refine, refine // 2::refine]
        a = np.clip(first, 0, [grid.nx, grid.ny, grid.nz])
        b = np.clip(first + count, 0, [grid.nx, grid.ny, grid.nz])
        cut = piece[tuple(slice(p, q) for p, q in zip((a - first)[::-1], (b - first)[::-1]))]
        target = labels[a[2]:b[2], a[1]:b[1], a[0]:b[0]]
        target[cut != UNASSIGNED] = cut[cut != UNASSIGNED]
    return labels


class _Filler:
    """Reparte las celdas que ninguna malla cubre. Trabaja con el cuerpo entero."""

    def __init__(self, folder: str | Path, grid: Grid3D, labels: np.ndarray):
        self.grid, self.labels = grid, labels
        self.meshes = load_meshes(folder)
        self.names = classify(_groups(Path(folder)))[1]
        self.x = grid.x[None, None, :]
        self.y = grid.y[None, :, None]

    def cells(self, meters: float) -> int:
        return max(int(round(meters / self.grid.dx)), 1)

    def free(self) -> np.ndarray:
        return self.labels == UNASSIGNED

    def of(self, *organs: str) -> np.ndarray:
        return np.isin(self.labels, [ORGAN_INDEX[o] for o in organs])

    def put(self, where: np.ndarray, organ: str) -> None:
        self.labels[where & self.free()] = ORGAN_INDEX[organ]

    def pieces(self, pattern: str) -> np.ndarray:
        """Celdas de las piezas cuyo nombre casa con ``pattern``."""
        out = np.zeros(self.grid.shape, dtype=bool)
        for e, name in self.names.items():
            if re.search(pattern, name):
                mask, box = voxelize(*self.meshes[e], self.grid)
                out[box] |= mask
        return out

    def near(self, mask: np.ndarray, meters: float) -> np.ndarray:
        """Celdas a menos de ``meters`` de ``mask``; sólo calcula la caja que la rodea."""
        r = self.cells(meters)
        box = tuple(slice(max(i.min() - r, 0), i.max() + r + 1) for i in np.nonzero(mask))
        out = np.zeros_like(mask)
        out[box] = grow(mask[box], r)
        return out

    def closed(self, mask: np.ndarray, meters: float) -> np.ndarray:
        r = self.cells(meters)
        box = tuple(slice(i.min(), i.max() + 1) for i in np.nonzero(mask))
        out = np.zeros_like(mask)
        out[box] = close_gaps(mask[box], r)
        return out

    def outside(self) -> None:
        """Exterior del cuerpo y una celda de piel, como poco, en toda la superficie.

        La malla de la piel es una lámina de unos 2 mm: con sólo el centro de las celdas quedaría llena de agujeros. Lo
        que hay fuera se inunda desde el borde con todas las celdas que toca la lámina como pared. En esas celdas, que
        tienen un trozo a cada lado, decide el tramo del rayo al que pertenece su centro.
        """
        v, f = self.meshes[next(e for e, n in self.names.items() if n == "skin")]
        shell = surface_cells(v, f, self.grid)
        border = np.zeros_like(shell)
        for axis in range(3):
            np.moveaxis(border, axis, 0)[[0, -1]] = True
        seal = self.cells(0.004)  # la boca, los párpados y otros orificios dejan huecos de unos 8 mm
        flooded = grow(flood(~grow(shell, seal), border), seal) & ~shell
        enter, leave, box = ray_crossings(v, f, self.grid)
        stretch = np.cumsum(enter + leave, axis=2)[:, :, :-1]
        skin = np.cumsum(enter - leave, axis=2)[:, :, :-1] != 0
        n = int(stretch.max()) + 1
        ray = np.arange(stretch[:, :, 0].size).reshape(stretch.shape[:2])[:, :, None] * n + stretch
        out = np.ones_like(shell)
        known = {}
        for side, cells in (("out", flooded[box]), ("in", ~shell[box] & ~flooded[box])):
            hit = np.zeros(ray[:, :, 0].size * n, dtype=bool)
            hit[ray[cells]] = True
            known[side] = hit[ray] & ~skin
        # tramos de los que ninguna celda entera se sabe de qué lado cae: los decide su vecina más próxima
        while True:
            unknown = ~(known["out"] | known["in"] | skin)
            step = unknown & grow(known["out"], 1)
            if not unknown.any():
                break
            step_in = unknown & ~step & grow(known["in"], 1)
            if not (step.any() or step_in.any()):
                known["in"] |= unknown
                break
            known["out"] |= step
            known["in"] |= step_in
        out[box] = known["out"]
        self.labels[out] = ORGAN_INDEX["outside"]
        self.put(grow(out, 1), "skin")

    def axial_hull(self, mask: np.ndarray) -> np.ndarray:
        """Envolvente convexa de ``mask`` en cada corte transversal (con 64 direcciones)."""
        inside = np.ones(mask.shape, dtype=bool)
        k, j, i = np.nonzero(mask)
        z = np.arange(mask.shape[0])[:, None]
        y = np.arange(mask.shape[1])
        for angle in np.arange(64) * 2.0 * np.pi / 64:
            c, d = np.cos(angle), np.sin(angle)
            reach = np.full(mask.shape[2], -np.inf)
            np.maximum.at(reach, i, c * k + d * j)
            inside &= (c * z + d * y)[:, :, None] <= reach
        return inside

    def lungs(self) -> None:
        tree = self.pieces(r"segmental bronchial tree|lingular bronchial tree")
        cells = np.nonzero(tree.any(axis=(0, 1)))[0]
        part = np.s_[:, :, max(cells[0] - self.cells(0.06), 0):cells[-1] + self.cells(0.012)]
        wall = self.pieces(r"\brib$|costal cartilage|intercostal|thoracic vertebra|diaphragm|transversus thoracis|"
                           r"manubrium|body of sternum|xiphoid|scalenus|levatores costarum|clavicle")[part]
        inner = self.free() | tree | self.of("airway", "artery", "vein")
        cage = self.pieces(r"\brib$|costal cartilage|thoracic vertebra|manubrium|body of sternum")[part]
        # ensanchando las paredes, la inundación no se escapa entre las costillas; por arriba la para la envolvente
        seal = self.cells(0.006)
        room = flood(~grow(wall, seal) & inner[part] & self.axial_hull(cage), tree[part] & (np.abs(self.y) > 0.035))
        room = grow(room, seal) & ~wall & self.axial_hull(cage)
        core = self.of("heart", "heart_blood", "esophagus") | self.pieces(
            r"^(trachea|descending aorta|ascending aorta|arch of aorta|superior vena cava|.*main bronchus.*)$")
        mediastinum = (self.near(core, 0.004) & (np.abs(self.y) < 0.03)) | (np.abs(self.y) < 0.010)
        lung = np.zeros_like(inner)
        lung[part] = room & ~mediastinum[part]
        lung[part] = flood(lung[part] | (inner & ~self.free())[part], tree[part])  # sin restos sueltos entre vértebras
        self.put(lung, "lung")

    def airways(self) -> None:
        face = self.pieces(r"(maxilla|ethmoid|vomer|nasal concha|palatine bone|sphenoid|nasal bone|nasal cartilage|"
                           r"alar cartilage)$")
        nose = self.closed(face, 0.016) & (np.abs(self.y) < 0.017) & ~self.near(self.of("eye"), 0.008)
        self.put(nose, "airway")
        larynx = self.pieces(r"^(thyroid|cricoid) cartilage$|arytenoid cartilage")
        self.put(self.closed(larynx, 0.012) & (np.abs(self.y) < 0.008), "airway")
        # faringe: elipse de 18 x 11 mm a 5 mm de las vértebras, del cartílago cricoides al paladar
        i0 = np.nonzero(self.pieces(r"^cricoid cartilage$").any(axis=(0, 1)))[0].min()
        i1 = np.nonzero(self.pieces(r"palatine bone$").any(axis=(0, 1)))[0].max()
        spine = self.pieces(r"cervical vertebra|^atlas$|^axis$")[:, np.abs(self.grid.y) < 0.006, i0:i1].any(axis=1)
        front = np.where(spine.any(axis=0), self.grid.z[spine.argmax(axis=0)], np.nan)
        x = np.arange(front.size)
        front = np.interp(x, x[np.isfinite(front)], front[np.isfinite(front)])
        z = self.grid.z[:, None, None]
        throat = np.zeros(self.grid.shape, dtype=bool)
        throat[:, :, i0:i1] = (self.y / 0.009) ** 2 + ((z - front + 0.0105) / 0.0055) ** 2 < 1.0
        self.over(throat, "airway", "muscle", "ligament")

    def vertebral_canal(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(x, y, z)`` del centro del agujero de cada vértebra: el mayor hueco que encierra vista desde arriba."""
        points = []
        for name in sorted(set(self.names.values())):
            if not re.search(r"^\w+ (cervical|thoracic|lumbar) vertebra$|^atlas$|^axis$", name):
                continue
            bone = self.pieces(rf"^{name}$")
            shadow = np.pad(bone.any(axis=2), 1)[None]
            rim = np.ones_like(shadow)
            rim[:, 1:-1, 1:-1] = False
            hole = ~shadow & ~flood(~shadow, rim)
            best = np.zeros_like(hole)
            while hole.any():
                seed = np.zeros_like(hole)
                seed[tuple(i[0] for i in np.nonzero(hole))] = True
                piece = flood(hole, seed)
                hole &= ~piece
                if piece.sum() > best.sum():
                    best = piece
            if best.any():
                _, k, j = np.nonzero(best)
                points.append((self.grid.x[np.nonzero(bone)[2]].mean(), self.grid.y[j - 1].mean(),
                               self.grid.z[k - 1].mean()))
        x, y, z = np.array(sorted(points)).T
        return x, y, z

    def nervous_system(self) -> None:
        x, y, z = self.vertebral_canal()
        stem = self.of("brainstem")
        low = np.nonzero(stem.any(axis=(0, 1)))[0].min() + self.cells(0.004)
        k, j = np.nonzero(stem[:, :, low])
        x, y, z = (np.append(a, b) for a, b in ((x, self.grid.x[low]), (y, self.grid.y[j].mean()),
                                                (z, self.grid.z[k].mean())))
        order = np.argsort(x)
        cy, cz = (np.interp(self.grid.x, x[order], a[order]) for a in (y, z))
        r2 = (self.y - cy) ** 2 + (self.grid.z[:, None, None] - cz) ** 2
        lumbar = np.sort(x)[4]  # la quinta por abajo es la primera lumbar
        self.over((r2 < 0.005 ** 2) & (self.x > lumbar) & (self.x <= self.grid.x[low]), "spinal_cord", "vein", "artery")
        self.put((r2 < 0.008 ** 2) & (self.x > x.min() - 0.02) & (self.x < self.grid.x[low] + 0.01), "csf")
        self.brain()

    def brain(self) -> None:
        brain = self.of("gray_matter", "white_matter", "cerebellum", "brainstem")
        head = np.s_[:, :, np.nonzero(brain.any(axis=(0, 1)))[0].min():]
        labels, brain = self.labels[head], brain[head]
        free = labels == UNASSIGNED
        room = flood((free | brain | (labels == ORGAN_INDEX["csf"])) & grow(brain, self.cells(0.012)), brain) & free
        labels[room] = ORGAN_INDEX["csf"]
        bone = np.isin(labels, [ORGAN_INDEX["cortical_bone"], ORGAN_INDEX["spongiosa"]])
        hull = close_gaps(brain, self.cells(0.006))
        side = np.abs(self.y) > 0.003
        # los huecos entre los núcleos y la cápsula interna son sustancia blanca que las mallas no cubren
        deep = self.cells(0.014)
        labels[room & side & (distance_inside(hull, deep) > deep)] = ORGAN_INDEX["white_matter"]
        # crece hacia el hueso y no hacia dentro de los surcos ni de la cisura de la línea media
        spare = room & side & ~hull & ~grow(bone, self.cells(0.004))
        for _ in range(self.cells(0.008)):
            for organ in ("cerebellum", "gray_matter"):
                step = spare & (labels == ORGAN_INDEX["csf"]) & grow(labels == ORGAN_INDEX[organ], 1)
                labels[step] = ORGAN_INDEX[organ]

    def thyroid(self) -> None:
        """Dos lóbulos de 4.5 x 1.8 x 1.6 cm junto a la tráquea y el istmo por delante: unos 18 ml."""
        cricoid, trachea = self.pieces(r"^cricoid cartilage$"), self.pieces(r"^trachea$")
        x0 = self.grid.x[np.nonzero(cricoid.any(axis=(0, 1)))[0]].min()
        near = trachea & (np.abs(self.x - x0 + 0.01) < 0.01)
        k, j, _ = np.nonzero(near)
        z0, half = self.grid.z[k].mean(), 0.5 * np.ptp(self.grid.y[j])
        yc, z = self.grid.y[j].mean(), self.grid.z[:, None, None]
        for side in (-1.0, 1.0):
            r2 = ((self.x - x0) / 0.0225) ** 2 + ((self.y - yc - side * (half + 0.009)) / 0.009) ** 2 \
                + ((z - z0) / 0.010) ** 2
            self.over(r2 < 1.0, "thyroid", "muscle", "fat", "ligament")
        front = self.grid.z[np.nonzero(near.any(axis=(1, 2)))[0]].min()
        isthmus = (np.abs(self.x - x0 + 0.01) < 0.007) & (np.abs(self.y - yc) < half)
        isthmus = isthmus & (z < front) & (z > front - 0.004)
        self.over(isthmus, "thyroid", "muscle", "fat", "ligament")

    def over(self, where: np.ndarray, organ: str, *replaces: str) -> None:
        self.labels[where & (self.free() | self.of(*replaces))] = ORGAN_INDEX[organ]

    def soft_tissue(self) -> None:
        """Músculos que faltan y, en lo demás, grasa."""
        outside, muscle = self.of("outside"), self.of("muscle")
        frame = muscle | self.of("cortical_bone")
        viscera = ~(self.free() | frame | outside
                    | self.of("skin", "spongiosa", "marrow", "ligament", "vein", "artery"))
        limbs = limb_cells(self.grid, ~outside)
        for part, near, skin, reach in ((limbs, muscle, SUBCUTANEOUS_LIMB, LIMB_REACH),
                                        (~limbs, frame, SUBCUTANEOUS, MUSCLE_REACH)):
            n = self.cells(reach)
            to_near, to_viscera = (distance_inside(~m, n) for m in (near, viscera))
            self.put(part & ~self.near(outside, skin) & (to_near <= n) & (to_near < to_viscera), "muscle")
        self.put(self.free(), "fat")

    def cover(self) -> None:
        """Piel donde un músculo, una vena o un cartílago llega al aire, y córnea delante del cristalino."""
        surface = grow(self.of("outside"), 1)
        self.labels[surface & self.of("lens")] = ORGAN_INDEX["eye"]
        self.labels[surface & ~self.of("outside", "skin", "eye")] = ORGAN_INDEX["skin"]

    def run(self) -> np.ndarray:
        self.outside()
        self.lungs()
        self.airways()
        self.nervous_system()
        self.thyroid()
        self.soft_tissue()
        self.cover()
        return self.labels


def body_grid(folder: str | Path, dx: float) -> Grid3D:
    """Malla que envuelve el cuerpo entero, con dos celdas de aire alrededor."""
    meshes = load_meshes(folder)
    lo = np.min([v.min(axis=0) for v, _ in meshes.values()], axis=0)
    hi = np.max([v.max(axis=0) for v, _ in meshes.values()], axis=0)
    first = np.floor(lo / dx).astype(int) - 2
    count = np.ceil(hi / dx).astype(int) + 3 - first
    return Grid3D(*(int(n) for n in count), dx, *(float(n) for n in first * dx))


def build(folder: str | Path, dx: float = 2e-3) -> tuple[Grid3D, np.ndarray]:
    """``(malla, órganos)`` del cuerpo entero con celdas de ``dx`` metros. A 2 mm tarda unos dos minutos."""
    grid = body_grid(folder, dx)
    return grid, _Filler(folder, grid, paint(folder, grid)).run()


def download(folder: str | Path) -> None:
    """Descarga las mallas (136 MB) y la lista de piezas en ``folder``, si no están ya."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in (PARTS, MESHES + ".zip"):
        if not (folder / name).exists():
            partial = folder / (name + ".parte")
            urllib.request.urlretrieve(URL + name, partial)
            partial.rename(folder / name)
    if not (folder / MESHES).exists():
        with zipfile.ZipFile(folder / (MESHES + ".zip")) as z:
            z.extractall(folder)


def save_atlas(path: str | Path, grid: Grid3D, labels: np.ndarray) -> None:
    """Guarda el atlas para ``body3d.load_atlas``: LZMA sobre un byte por celda."""
    header = np.array([grid.dx, grid.x0, grid.y0, grid.z0])
    packed = lzma.compress(np.ascontiguousarray(labels).tobytes(), preset=6)
    np.savez(path, grid=header, shape=np.array(labels.shape), labels=np.frombuffer(packed, np.uint8))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Construye el atlas del cuerpo entero a partir de BodyParts3D")
    ap.add_argument("carpeta", help="dónde están, o dónde descargar, las mallas")
    ap.add_argument("--dx", type=float, default=2.0, help="lado de la celda en mm (2 por defecto)")
    ap.add_argument("--salida", default="cuerpo.npz", help="archivo de salida")
    args = ap.parse_args(argv)
    download(args.carpeta)
    grid, labels = build(args.carpeta, args.dx * 1e-3)
    save_atlas(args.salida, grid, labels)
    for i, organ in enumerate(ORGANS[1:], 1):
        print(f"{organ.name:34s} {np.count_nonzero(labels == i) * grid.dx ** 3 * 1e6:9.1f} cm³")


if __name__ == "__main__":
    main()
