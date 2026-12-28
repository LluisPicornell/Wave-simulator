"""El cuerpo entero en tres dimensiones, lo que se le añade y sus cortes."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from ..core.grid import Grid2D
from ..core.grid3d import Grid3D
from ..phantoms import Phantom
from ..phantoms.body3d import (CROTCH, LONG_BONES, REGIONS, WHOLE_BODY, WITH_CHEST, BodyFracture, BodyPhantom,
                               fracture_cells, load_atlas, moved_point, organ_tissues, region_organs, resample_labels,
                               shaped_cells)
from ..phantoms.build import ATLAS_HEIGHT, Build, person_build
from ..phantoms.icrp89 import SEXES, person
from ..phantoms.organs import ORGAN_INDEX, ORGANS
from ..phantoms.phantom import TISSUE_INDEX
from .bodies import MAX_CELLS, MM, SHAPES, Body, outlines
from .errors import SceneError, listing, suggest
from .registry import Child, Param, component
from .units import LENGTH, MASS, Quantity
from .values import Args, SceneObject, Volume, length
from .views import BodyView

#: Nombre en el lenguaje de cada órgano del atlas.
ORGAN_NAMES = {
    "piel": "skin", "grasa": "fat", "musculo": "muscle", "hueso_cortical": "cortical_bone",
    "hueso_trabecular": "spongiosa", "medula": "marrow", "cartilago": "cartilage", "dientes": "tooth",
    "tendones": "ligament", "arterias": "artery", "venas": "vein", "sangre_cardiaca": "heart_blood",
    "corazon": "heart", "pulmon": "lung", "vias_respiratorias": "airway", "higado": "liver",
    "vesicula_biliar": "gallbladder", "bazo": "spleen", "pancreas": "pancreas", "rinon": "kidney",
    "suprarrenales": "adrenal", "ureter": "ureter", "esofago": "esophagus", "estomago": "stomach",
    "contenido_estomago": "stomach_content", "intestino_delgado": "small_intestine",
    "contenido_intestino_delgado": "small_intestine_content", "colon": "colon", "contenido_colon": "colon_content",
    "vejiga": "bladder", "orina": "urine", "prostata": "prostate", "testiculo": "testis", "pene": "penis",
    "sustancia_gris": "gray_matter", "sustancia_blanca": "white_matter", "cerebelo": "cerebellum",
    "tronco_encefalico": "brainstem", "medula_espinal": "spinal_cord", "liquido_cefalorraquideo": "csf", "ojo": "eye",
    "cristalino": "lens", "nervios": "nerve", "tiroides": "thyroid", "timo": "thymus",
    "glandulas_salivales": "salivary_gland", "lengua": "tongue", "hipofisis": "pituitary", "mama": "breast",
    "utero": "uterus", "ovarios": "ovary",
}
ORGAN_LABELS = {key: name for name, key in ORGAN_NAMES.items()}
#: Lo que no es un órgano que interese en una lista: está en todas partes o es lo que hay dentro de otro.
_FILLING = ("air", "skin", "fat", "muscle", "ligament", "airway", "vein", "artery", "nerve", "stomach_content",
            "small_intestine_content", "colon_content", "urine", "heart_blood", "csf")

#: Celdas de un cuerpo con la resolución automática, como mucho.
_AUTO_CELLS = 4e6
_BODIES: OrderedDict[tuple, BodyPhantom] = OrderedDict()
_MAX_BODIES = 3
#: Regiones ya pasadas por una complexión, que cuesta unos segundos en el cuerpo entero.
_SHAPED: OrderedDict[tuple, tuple[Grid3D, np.ndarray]] = OrderedDict()

region_cells = lru_cache(maxsize=4)(region_organs)


def filled_box(organs: np.ndarray) -> list[tuple[int, int]]:
    """Primera y última celda con cuerpo en x, y, z."""
    filled = organs != ORGAN_INDEX["outside"]
    out = []
    for axis in (2, 1, 0):
        used = np.nonzero(filled.any(axis=tuple(a for a in range(3) if a != axis)))[0]
        out.append((int(used[0]), int(used[-1])))
    return out


def cells_of(region: str, side: str, build: Build | None) -> tuple[Grid3D, np.ndarray]:
    """La región en la malla del atlas, ya con la complexión puesta."""
    if build is None:
        return region_cells(region, side)
    key = (region, side, build)
    if key not in _SHAPED:
        _SHAPED[key] = shaped_cells(region, side, build)
    _SHAPED.move_to_end(key)
    while len(_SHAPED) > 2:
        _SHAPED.popitem(last=False)
    return _SHAPED[key]


@lru_cache(maxsize=64)
def thickest_point(region: str, side: str, organ: str,
                   build: Build | None = None) -> tuple[float, float, float]:
    """Punto (m) en la parte más gruesa de un órgano: lo último que queda al irle quitando capas.

    El centro de masas no sirve para apuntar: el de los dos riñones cae entre ellos, y el de la corteza cerebral, fuera.
    """
    grid, organs = cells_of(region, side, build)
    left = organs == ORGAN_INDEX[organ]
    box = tuple(slice(a, b + 1) for a, b in filled_box(left)[::-1])
    step = int(np.ceil(np.cbrt(left[box].size / 2e6)))  # para el músculo del cuerpo entero basta una celda de varias
    box = tuple(slice(b.start, b.stop, step) for b in box)
    left = np.pad(left[box], 1)
    while left.any():
        last = left
        inner = last[1:-1, 1:-1, 1:-1]
        left = np.zeros_like(last)
        left[1:-1, 1:-1, 1:-1] = (inner & last[2:, 1:-1, 1:-1] & last[:-2, 1:-1, 1:-1] & last[1:-1, 2:, 1:-1]
                                  & last[1:-1, :-2, 1:-1] & last[1:-1, 1:-1, 2:] & last[1:-1, 1:-1, :-2])
    where = np.argwhere(last)
    middle = where[np.argmin(((where - where.mean(axis=0)) ** 2).sum(axis=1))] - 1
    k, j, i = (b.start + step * int(n) for b, n in zip(box, middle))
    return tuple(round(float(v), 6) for v in (grid.x[i], grid.y[j], grid.z[k]))


def skin_point(grid: Grid3D, solid: np.ndarray, point: np.ndarray, direction: np.ndarray) -> np.ndarray | None:
    """Punto en el que entra en ``solid`` la recta que pasa por ``point`` con esa dirección, si es que entra."""
    reach = float(np.linalg.norm([grid.nx, grid.ny, grid.nz])) * grid.dx
    s = np.arange(-reach, reach, 0.25 * grid.dx)
    at = point + s[:, None] * direction
    index = np.rint((at - [grid.x0, grid.y0, grid.z0]) / grid.dx).astype(int)
    inside = np.all((index >= 0) & (index < [grid.nx, grid.ny, grid.nz]), axis=1)
    index, at = index[inside], at[inside]
    there = solid[index[:, 2], index[:, 1], index[:, 0]]
    return at[np.argmax(there)] if there.any() else None


def circle(center: np.ndarray, way: np.ndarray, radius: float) -> np.ndarray:
    """Contorno (33 puntos) de un disco perpendicular a ``way``."""
    side = np.cross(way, np.eye(3)[np.argmin(np.abs(way))])
    side /= np.linalg.norm(side)
    turn = np.linspace(0, 2 * np.pi, 33)[:, None]
    return center + radius * (np.cos(turn) * side + np.sin(turn) * np.cross(way, side))


def lines_in_mm(lines: list[np.ndarray]) -> list[list[tuple[float, ...]]]:
    return [[tuple(round(float(1e3 * v), 2) for v in p) for p in line] for line in lines]


# --------------------------------------------------------------------------
# Lo que se añade al cuerpo
# --------------------------------------------------------------------------
class Solid(SceneObject):
    """Figura en el espacio. ``inside(x, y, z)`` trabaja en metros, en las coordenadas del cuerpo."""

    def __init__(self, type_: str, args: Args, inside: Callable, center: np.ndarray, reach: float):
        super().__init__(type_, args)
        self.inside, self.center, self.reach = inside, center, reach

    def paint(self, phantom: BodyPhantom) -> bool:
        """La pinta en el fantoma y dice si ha tocado alguna celda."""
        g = phantom.grid
        box = []
        for c, axis in zip(self.center, (g.x, g.y, g.z)):
            near = np.nonzero(np.abs(axis - c) <= self.reach + g.dx)[0]
            if not near.size:
                return False
            box.append(slice(near[0], near[-1] + 1))
        window = (box[2], box[1], box[0])
        mask = self.inside(g.x[box[0]], g.y[box[1]][:, None], g.z[box[2]][:, None, None])
        mask = np.broadcast_to(mask, phantom.labels[window].shape).copy()
        if self.args["solo_dentro"]:  # fuera de la piel no hay lesiones
            mask &= phantom.organs[window] != ORGAN_INDEX["outside"]
        if not mask.any():
            return False
        phantom.labels[window][mask] = TISSUE_INDEX[self.args["material"].key]
        for m in phantom.masks.values():
            m[window] &= ~mask
        if self.name:
            whole = np.zeros(g.shape, dtype=bool)
            whole[window] = mask
            phantom.masks[self.name] = whole
        return True


_SOLID = [
    Param("material", "material", "de qué está hecha", required=True),
    Param("solo_dentro", "logico", "pinta sólo dentro de la piel", default=True, advanced=True),
]


@component("esfera", "Formas", "Bola dentro de un «cuerpo_3d»: un tumor, un quiste, una prótesis de cabeza.", [
    Param("centro", "punto_3d", "centro [x, y, z]", "mm", required=True),
    Param("radio", "cantidad", "radio, o los tres semiejes [x, y, z]", "mm", required=True, many=True, low=0.1,
          high=500.0),
    *_SOLID,
], example="esfera tumor { centro: [1080, -60, 120] mm, radio: 15 mm, material: glandula }")
def _build_ball(args: Args, ctx, name):
    radii = args["radio"] * 3 if len(args["radio"]) == 1 else args["radio"]
    if len(radii) != 3:
        raise SceneError("«radio» es un número o los tres semiejes", param="radio")
    c, r = MM * np.array(args["centro"]), MM * np.array(radii)

    def inside(x, y, z):
        return ((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2 <= 1.0

    return Solid("esfera", args, inside, c, float(r.max()))


@component("cilindro", "Formas", "Cilindro dentro de un «cuerpo_3d»: un clavo, un tornillo, una aguja, un catéter.", [
    Param("desde", "punto_3d", "centro de una cara [x, y, z]", "mm", required=True),
    Param("hasta", "punto_3d", "centro de la otra", "mm", required=True),
    Param("radio", "cantidad", "radio", "mm", required=True, low=0.1, high=500.0),
    Param("hueco", "cantidad", "radio del agujero, para un tubo o un blanco en anillo", "mm", low=0.1, high=500.0,
          auto="macizo"),
    *_SOLID,
], example="cilindro clavo { desde: [560, 85, 160] mm, hasta: [800, 100, 158] mm, radio: 6 mm, "
            "material: hueso_cortical }")
def _build_rod(args: Args, ctx, name):
    a, b = (MM * np.array(args[k]) for k in ("desde", "hasta"))
    axis, r = b - a, args["radio"] * MM
    hole = 0.0 if args["hueco"] is None else args["hueco"] * MM
    span = float(np.linalg.norm(axis))
    if not span:
        raise SceneError("las dos caras del cilindro están en el mismo sitio", param="hasta")
    if hole >= r:
        raise SceneError("el agujero tiene que ser más estrecho que el cilindro", param="hueco")
    axis = axis / span

    def inside(x, y, z):
        d = (x - a[0], y - a[1], z - a[2])
        along = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]
        out = d[0] ** 2 + d[1] ** 2 + d[2] ** 2 - along ** 2
        return (along >= 0) & (along <= span) & (out <= r * r) & ((out >= hole * hole) if hole else True)

    return Solid("cilindro", args, inside, 0.5 * (a + b), 0.5 * span + r)


SOLIDS = ("esfera", "cilindro")


@component("fractura_3d", "Anatomía", "Fractura completa de un hueso largo del «cuerpo_3d», llena de hematoma.", [
    Param("hueso", "opcion", "el hueso", default="tibia", options=tuple(LONG_BONES)),
    Param("posicion", "cantidad", "a qué altura: 0 % es el extremo de abajo (en la clavícula, el del esternón)", "%",
          default=40.0, low=5.0, high=95.0),
    Param("hueco", "cantidad", "separación entre los fragmentos", "mm", low=0.1, high=50.0,
          auto="2 mm, o una celda si son más grandes"),
    Param("inclinacion", "cantidad", "ángulo con la sección del hueso: 0 es transversal; 45, oblicua", "grados",
          default=0.0, low=0.0, high=75.0),
], example="fractura_3d { hueso: tibia, hueco: 3 mm, inclinacion: 30 grados }")
def _build_fracture(args: Args, ctx, name):
    return SceneObject("fractura_3d", args)


# --------------------------------------------------------------------------
# El cuerpo
# --------------------------------------------------------------------------
class Body3D(SceneObject):
    """Una región del cuerpo. x va de los pies a la cabeza, y hacia la izquierda del paciente y z hacia atrás."""

    def __init__(self, args: Args):
        super().__init__("cuerpo_3d", args)
        self.region, self.side = args["region"], args["lado"]
        if args.given("lado") and not REGIONS[self.region].paired:
            raise SceneError(f"«{self.region}» no tiene lados", param="lado")
        self.build = self._build(args)
        grid, organs = cells_of(self.region, self.side, self.build)
        self.native = grid
        fixed = args["resolucion"]
        # múltiplos de medio milímetro, sin pasar del número de celdas de la resolución automática
        fitting = 5e-4 * np.ceil(grid.dx / 5e-4 * np.cbrt(grid.size / _AUTO_CELLS))
        self.dx = fixed * MM if fixed else max(grid.dx, fitting)
        self.solids: list[Solid] = args.of_type(*SOLIDS)
        for s in self.solids:
            for v, name, axis in zip(s.center, "xyz", (grid.x, grid.y, grid.z)):
                if not axis[0] <= v <= axis[-1]:
                    raise SceneError(f"«{s.label}» queda fuera de la región «{self.region}»", s.span,
                                     f"{name} va de {1e3 * axis[0]:.0f} a {1e3 * axis[-1]:.0f} mm.")
        broken = args.of_type("fractura_3d")
        self.fracture = self._fracture(broken[0]) if broken else None
        if self.fracture is not None:
            self.center = tuple(float(v) for v in self.fracture.plane()[0])
        else:
            low_high = zip(filled_box(organs), (grid.x, grid.y, grid.z))
            self.center = tuple(float(0.5 * (axis[a] + axis[b])) for (a, b), axis in low_high)

    def _build(self, args: Args) -> Build | None:
        """La complexión que piden los argumentos, o ``None`` si es la del atlas.

        Con «edad» o «sexo» se parte de la persona de referencia; lo que además se escriba manda sobre ella.
        """
        reference = args["edad"] is not None or args.given("sexo")
        out = _reference_build(args["edad"], args["sexo"]) if reference else Build()
        changes = {"fat": args["grasa"] * MM}
        if args["estatura"] is not None:
            changes["height"] = args["estatura"] * MM / ATLAS_HEIGHT
        for name, key, unit in (("anchura", "width", 0.01), ("piernas", "legs", 0.01), ("cabeza", "head", 0.01),
                                ("mamas", "breasts", 1e-3)):
            if args.given(name):
                changes[key] = args[name] * unit
        # con una persona de referencia se da forma al cuerpo entero antes de recortar, así que valen en toda región
        for name, ok in (("piernas", WHOLE_BODY), ("cabeza", WHOLE_BODY), ("mamas", WITH_CHEST)):
            if not reference and args[name] != (0.0 if name == "mamas" else 100.0) and self.region not in ok:
                raise SceneError(f"«{name}» no se puede en la región «{self.region}»", param=name,
                                 hint=f"Hace falta una de estas: {listing(sorted(ok))}.")
        out = replace(out, **changes)
        return None if out.plain else out

    def _fracture(self, broken: SceneObject) -> BodyFracture:
        a, g = broken.args, self.native
        gap = max(2 * MM, self.dx) if a["hueco"] is None else a["hueco"] * MM
        out = BodyFracture(a["hueso"], a["posicion"] / 100.0, gap, a["inclinacion"], self.side)
        out = replace(out, center=moved_point(tuple(out.plane()[0]), self.build, self.region, self.side))
        if out.gap < self.dx:
            raise SceneError("la fractura es más estrecha que una celda y no se dibujaría",
                             broken.span, f"Baja «resolucion» a {0.5e3 * out.gap:.2g} mm o abre más el hueco.")
        where = out.plane()[0]
        for v, axis in zip(where, (g.x, g.y, g.z)):
            if not axis[0] < v < axis[-1]:
                raise SceneError(f"la fractura de {out.bone} queda fuera de la región «{self.region}»", broken.span,
                                 "Usa la región en la que está ese hueso, o «cuerpo» para tenerlo entero.")
        return out

    # --- geometría ----------------------------------------------------------
    @property
    def cells(self) -> int:
        return int(self.native.size * (self.native.dx / self.dx) ** 3)

    def limb_marks(self) -> dict[str, float]:
        """Lo que ``limb_cells`` necesita saber de este cuerpo: la altura de la entrepierna y la anchura."""
        if self.build is None:
            return {}
        crotch = moved_point((CROTCH, 0.0, 0.0), self.build, self.region, self.side)[0]
        return {"crotch": crotch, "wide": self.build.width}

    @property
    def organs(self) -> np.ndarray:
        """Números de ``ORGANS`` de la región en la malla del atlas, ``native``."""
        return cells_of(self.region, self.side, self.build)[1]

    def tissue_keys(self) -> list[str]:
        broken = ["hematoma"] if self.fracture is not None else []
        added = [s.args["material"].key for s in self.solids]
        there = [ORGANS[i].tissue for i in np.unique(self.organs) if i]
        return list(dict.fromkeys(["water", *there, *broken, *added]))

    @property
    def x_range(self) -> tuple[float, float]:
        g = self.native
        return g.x[0] - 0.5 * g.dx, g.x[-1] + 0.5 * g.dx

    @property
    def thick(self) -> bool:
        """Si es el tronco o la cabeza, que piden un tubo de más tensión que una extremidad."""
        return not REGIONS[self.region].paired

    def on_grid(self, grid: Grid3D, outside: str = "air") -> tuple[BodyPhantom, list[str]]:
        """El cuerpo en una malla cualquiera, con la fractura y lo añadido, y lo que no ha tocado ninguna celda."""
        native, organs = cells_of(self.region, self.side, self.build)
        part = resample_labels(organs, native, grid)
        labels = organ_tissues(outside)[part]
        masks = {}
        if self.fracture is not None:
            crack = fracture_cells(grid, part, self.fracture)
            if crack.any():
                labels[crack] = TISSUE_INDEX["hematoma"]
                masks = {"fracture": crack, "hematoma": crack.copy()}
        meta = {"region": self.region, "side": self.side, "bone_axis": "x"}
        if self.build is not None:
            meta["build"] = dict(self.build.__dict__)
        out = BodyPhantom(grid, labels, masks, meta, part)
        return out, [s.label for s in self.solids if not s.paint(out)]

    @property
    def volume(self) -> BodyPhantom:
        key = (self.digest(), round(self.dx * 1e9))
        if key not in _BODIES:
            g = self.native
            size = [max(int(round(n * g.dx / self.dx)), 4) for n in (g.nx, g.ny, g.nz)]
            edge = [a - 0.5 * g.dx + 0.5 * self.dx for a in (g.x0, g.y0, g.z0)]
            _BODIES[key], missed = self.on_grid(Grid3D(*size, self.dx, *edge))
            if missed:
                del _BODIES[key]
                raise SceneError(f"«{missed[0]}» no ocupa ninguna celda del cuerpo: está fuera o es más pequeña que "
                                 f"la resolución ({1e3 * self.dx:.3g} mm)")
        _BODIES.move_to_end(key)
        while len(_BODIES) > _MAX_BODIES:
            _BODIES.popitem(last=False)
        return _BODIES[key]

    def cut(self, plane: str, at: float) -> tuple[Phantom, tuple[str, str]]:
        """Corte ``transversal`` en x = ``at`` o ``longitudinal`` en y = ``at`` (m), y los nombres de sus ejes."""
        if plane == "transversal":
            return self.volume.slice_x(at), ("lateral y", "profundidad z")
        return self.volume.slice_y(at), ("x", "profundidad z")

    # --- propiedades --------------------------------------------------------
    def region_names(self) -> list[str]:
        """Lesiones y órganos que hay, con su nombre en el lenguaje."""
        organs = np.unique(self.organs)
        return [s.name for s in self.solids if s.name] + [ORGAN_LABELS[ORGANS[i].key] for i in organs if i]

    def region_key(self, name: str, param: str | None = None) -> str:
        """Clave con la que el simulador conoce un órgano o una lesión."""
        if any(s.name == name for s in self.solids):
            return name
        known = self.region_names()
        if name not in known:
            hint = suggest(name, known) or f"Hay: {listing(known)}."
            what = "no está en esta región" if name in ORGAN_NAMES else "no es ningún órgano ni lesión del cuerpo"
            raise SceneError(f"«{name}» {what}", param=param, hint=hint)
        return ORGAN_NAMES[name]

    def get(self, name: str):
        """``vientre.higado`` es un punto de ese órgano, o el centro de esa lesión, para apuntarle."""
        lesion = next((s for s in self.solids if s.name == name), None)
        if lesion is None and name not in ORGAN_NAMES:
            return super().get(name)
        point = lesion.center if lesion else thickest_point(self.region, self.side, self.region_key(name), self.build)
        return [length(float(v)) for v in point]

    def views(self) -> list:
        ph = self.volume
        return Volume(None, ph.grid, name=self.label, tissues=ph.labels, masks=shown_masks(ph), at=self.center,
                      patient=True).views()

    def prop_centro(self) -> list:
        return [length(v) for v in self.center]

    def prop_tamano(self) -> list:
        g = self.native
        return [length(n * g.dx) for n in (g.nx, g.ny, g.nz)]

    def prop_organos(self) -> SceneObject:
        from .analysis import Table

        ph = self.volume
        volumes, masses = ph.organ_volumes(), ph.organ_masses()
        rows = tuple((ORGAN_LABELS[k], Quantity(volumes[k], tuple(3 * v for v in LENGTH)), Quantity(masses[k], MASS))
                     for k in sorted(volumes, key=volumes.get, reverse=True))
        return Table("tabla", Args({"columnas": ("órgano", "volumen", "masa"), "fila": rows,
                                    "titulo": f"{self.label}: órganos"}, {}, []))

    def prop_intacto(self) -> "Body3D":
        if self.fracture is None:
            return self
        kept = [c for c in self.args.children if c.type != "fractura_3d"]
        other = Body3D(Args(self.args.explicit, self.args._defaults, kept))
        other.name = f"{self.label} sin fractura"
        return other


def shown_masks(ph: BodyPhantom) -> dict[str, np.ndarray]:
    """Lo que se dibuja con contorno: la fractura (el hematoma la rellena, sería la misma línea) y las lesiones."""
    return {k: m for k, m in ph.masks.items() if k != "hematoma"}


@lru_cache(maxsize=8)
def _reference_build(age: float | None, sex: str) -> Build:
    """La complexión de la persona de referencia de esa edad y sexo; sin edad, la adulta."""
    grid, organs = load_atlas()
    return person_build(person(sex=sex) if age is None else person(age, sex), organs, grid)


@component("cuerpo_3d", "Anatomía", "El cuerpo entero de un hombre adulto en tres dimensiones, o una parte; con "
           "«edad» y «sexo», el de la persona de referencia de la ICRP 89, y se le pueden cambiar la talla, la grasa y "
           "las proporciones.", [
    Param("region", "opcion", "qué parte del cuerpo", default="cuerpo", options=tuple(REGIONS)),
    Param("lado", "opcion", "el lado, en las regiones que están repetidas", default="izquierda",
          options=("izquierda", "derecha")),
    Param("edad", "cantidad", "años de la persona de referencia de la ICRP 89: su talla, su masa, las proporciones de "
          "piernas y cabeza y la masa de sus órganos; entre 0, 1, 5, 10, 15 y adulto se interpola", low=0.0,
          high=120.0, auto="adulto"),
    Param("sexo", "opcion", "hombre o mujer de la persona de referencia; la mujer, con útero, ovarios y mamas en vez "
          "de próstata y genitales externos", default="hombre", options=SEXES),
    Param("resolucion", "cantidad", "tamaño de celda; por debajo de 2 mm los contornos se suavizan, pero no hay más "
          "detalle", "mm", low=0.2, high=10.0, auto="2 mm, o la que deje unos 4 millones de celdas"),
    Param("estatura", "cantidad", "lo que mide de pies a cabeza; estira el cuerpo entero, huesos incluidos, sin "
          "tocar el reparto que dejen «piernas» y «cabeza»", "mm", low=430.0, high=3440.0,
          auto="1720 mm, la del atlas, o la de la edad y el sexo", advanced=True),
    Param("anchura", "cantidad", "ancho y espesor, en parte de los del atlas; la masa va con el cuadrado",
          "%", default=100.0, low=25.0, high=200.0, advanced=True),
    Param("grasa", "cantidad", "grasa que se añade debajo de la piel, o se quita si es negativa; sólo donde el atlas "
          "ya tiene grasa, así que no engorda la cara ni los dedos", "mm", default=0.0, low=-100.0, high=100.0,
          advanced=True),
    Param("piernas", "cantidad", "largo de las piernas, de la entrepierna al suelo, en parte del que tiene el atlas; "
          "un niño las tiene más cortas en proporción, y el tronco no cambia", "%", default=100.0, low=50.0,
          high=200.0, advanced=True),
    Param("cabeza", "cantidad", "tamaño de la cabeza en parte del que tiene el atlas; un niño la tiene mayor en "
          "proporción, y el cuello hace de transición", "%", default=100.0, low=50.0, high=200.0, advanced=True),
    Param("mamas", "cantidad", "lo que pesan las dos juntas; el atlas no las tiene, y se ponen delante del tórax "
          "como grasa con un núcleo de glándula", "g", default=0.0, low=0.0, high=5000.0, advanced=True),
], example="""cuerpo_3d vientre {
  region: abdomen
  esfera tumor { centro: [1080, -60, 120] mm, radio: 15 mm, material: glandula }
}""", properties={
    "centro": "centro de la región, o de la fractura", "tamano": "[x, y, z]",
    "organos": "volumen y masa de cada órgano", "intacto": "el mismo cuerpo sin la fractura",
    "higado": "un punto [x, y, z] de la parte más gruesa de un órgano, o el centro de una lesión, con su nombre: sirve "
              "para apuntarle, como en «haz { centro: vientre.higado }»"},
    children=(Child("fractura_3d", "fractura de un hueso largo", many=False),
              *(Child(s, "lesión o implante, en el orden en que se pintan") for s in SOLIDS)),
    notes="Las coordenadas son [x, y, z]: x va de los pies (0) a la cabeza (1720 mm), y hacia la izquierda del "
          "paciente con el cero en el centro, y z de delante hacia atrás. Anatomía de BodyParts3D (© The Database "
          "Center for Life Science, CC BY 4.0). Para una simulación en dos dimensiones hace falta un corte: «seccion».")
def _build_body(args: Args, ctx, name):
    out = Body3D(args)
    if out.cells > MAX_CELLS:
        raise SceneError(f"el cuerpo tendría {out.cells / 1e6:.0f} millones de celdas", param="resolucion",
                         hint="Elige una región más pequeña o sube «resolucion».")
    return out


# --------------------------------------------------------------------------
# Cortes del cuerpo para las simulaciones 2D
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class _View:
    """Ejes de un corte: ``across`` y ``down`` son (eje, sentido) de la horizontal y de la profundidad."""

    across: tuple[int, int]
    down: tuple[int, int]


_X, _Y, _Z = 0, 1, 2
#: Eje perpendicular a cada plano y, según el lado por el que se mira, los ejes del dibujo.
_CUTS = {
    "transversal": (_X, {"delante": _View((_Y, 1), (_Z, 1)), "detras": _View((_Y, -1), (_Z, -1)),
                         "izquierda": _View((_Z, 1), (_Y, -1)), "derecha": _View((_Z, -1), (_Y, 1))}),
    "sagital": (_Y, {"delante": _View((_X, 1), (_Z, 1)), "detras": _View((_X, -1), (_Z, -1))}),
    "coronal": (_Z, {"derecha": _View((_X, 1), (_Y, 1)), "izquierda": _View((_X, -1), (_Y, -1))}),
}
_AXIS_NAMES = ("x", "y", "z")


class Section(Body):
    """Corte plano de un ``cuerpo_3d``. Para las simulaciones 2D es un cuerpo más, en corte transversal."""

    empty, cross, fracture = False, True, None

    def __init__(self, args: Args):
        SceneObject.__init__(self, "seccion", args)
        self.source: Body3D = args["cuerpo"]
        self.normal, looks = _CUTS[args["plano"]]
        side = args["desde"] or next(iter(looks))
        if side not in looks:
            raise SceneError(f"un corte {args['plano']} no se puede mirar desde «{side}»", param="desde",
                             hint=f"Vale: {listing(looks)}.")
        self.look = looks[side]
        self.shapes = args.of_type(*SHAPES)
        g = self.source.native
        axes = (g.x, g.y, g.z)
        at = self.source.center[self.normal] if args["en"] is None else args["en"] * MM
        if not axes[self.normal][0] <= at <= axes[self.normal][-1]:
            lo, hi = 1e3 * axes[self.normal][0], 1e3 * axes[self.normal][-1]
            raise SceneError("ese corte queda fuera del cuerpo", param="en",
                             hint=f"{_AXIS_NAMES[self.normal]} va de {lo:.0f} a {hi:.0f} mm.")
        self.at = at
        self._place(axes)

    def _place(self, axes) -> None:
        """Ventana que se simula: el cero de la profundidad es la piel más alta que haya en ella."""
        organs = self.source.organs
        plane = np.take(organs, int(np.argmin(np.abs(axes[self.normal] - self.at))), axis=2 - self.normal)
        (h, sh), (v, sv) = self.look.across, self.look.down
        if h > v:  # los órganos están en orden z, y, x: por filas queda el eje de número más alto
            plane = plane.T
        dx = self.source.native.dx
        filled = plane != ORGAN_INDEX["outside"]
        columns = np.nonzero(filled.any(axis=0))[0]
        if not columns.size:
            raise SceneError("en ese corte no hay cuerpo", param="en")
        a, b = axes[h], axes[v]
        given = self.args
        middle = given["centro"] * MM if given["centro"] is not None else 0.5 * (a[columns[0]] + a[columns[-1]])
        whole = a[columns[-1]] - a[columns[0]] + 5 * dx
        self.width = given["ancho"] * MM if given["ancho"] else whole
        inside = np.abs(a - middle) <= 0.5 * self.width
        window = filled[:, inside]
        rows = np.nonzero(window.any(axis=1))[0]
        if not rows.size:
            raise SceneError("en esa ventana no hay cuerpo", param="centro",
                             hint=f"{_AXIS_NAMES[h]} va de {1e3 * a[columns[0]]:.0f} a {1e3 * a[columns[-1]]:.0f} mm.")
        top, bottom = (rows[0], rows[-1]) if sv > 0 else (rows[-1], rows[0])
        self.top = sv * b[top] - 0.5 * dx  # profundidad de la piel a lo largo de ``down``
        self.middle = sh * middle
        self.depth = given["profundidad"] * MM if given["profundidad"] else abs(b[bottom] - b[top]) + 3 * dx
        self.gel = given["gel"] * MM
        self._tissues = [ORGANS[i].tissue for i in np.unique(plane[:, inside]) if i]

    @property
    def size(self) -> tuple[float, float]:
        return self.width, self.gel + self.depth

    @property
    def origin(self) -> tuple[float, float]:
        return -0.5 * self.width, -self.gel

    def tissue_keys(self) -> list[str]:
        broken = ["hematoma"] if self.source.fracture is not None else []
        added = [s.args["material"].key for s in (*self.source.solids, *self.shapes)]
        return list(dict.fromkeys(["water", *self._tissues, *broken, *added]))

    def deepest_echo(self) -> float:
        return self.depth

    def _generate(self, dx: float, outside: str) -> Phantom:
        w, d = self.size
        grid = Grid2D.from_size(w, d, dx, *self.origin)
        (h, sh), (v, sv) = self.look.across, self.look.down
        across, down = sh * (self.middle + grid.x), sv * (self.top + grid.z)
        start, count = [self.at] * 3, [1] * 3
        for axis, values in ((h, across), (v, down)):
            start[axis], count[axis] = float(values.min()), values.size
        slab, _ = self.source.on_grid(Grid3D(*count, dx, *start), outside)

        def flat(a: np.ndarray) -> np.ndarray:
            a = np.take(a, 0, axis=2 - self.normal)
            return (a.T if h > v else a)[::sv, ::sh].copy()

        noise = np.random.default_rng(self.args["semilla"] + 7919).standard_normal(grid.shape).astype(np.float32)
        masks = {k: flat(m) for k, m in slab.masks.items()}
        return Phantom(grid, flat(slab.labels), masks, noise, {"view": "cross_section"})

    def _bone(self, name: str):
        raise SceneError(f"una sección no tiene «{name}»: el hueso no es una capa plana")

    def prop_intacto(self) -> "Section":
        whole = self.source.prop_intacto()
        if whole is self.source:
            return self
        other = Section(Args({**self.args.explicit, "cuerpo": whole}, self.args._defaults, self.args.children))
        other.name = f"{self.label} sin fractura"
        return other

    def views(self) -> list:
        ph = self.phantom(self.view_dx, outside="air")
        return [BodyView(self.label, ph, outlines(ph))]


@component("seccion", "Anatomía", "Corte plano de un «cuerpo_3d», para usarlo en cualquier simulación 2D.", [
    Param("cuerpo", "objeto", "de dónde se corta", types=("cuerpo_3d",), required=True),
    Param("plano", "opcion", "transversal (de través), sagital (visto de lado) o coronal (visto de frente)",
          default="transversal", options=tuple(_CUTS)),
    Param("en", "cantidad", "por dónde se corta: x en un corte transversal, y en uno sagital, z en uno coronal", "mm",
          auto="por el centro de la región o de la fractura"),
    Param("desde", "opcion", "qué lado del cuerpo queda arriba, que es donde se apoya la sonda",
          options=("delante", "detras", "izquierda", "derecha"), auto="delante; en el coronal, la derecha"),
    Param("centro", "cantidad", "coordenada del cuerpo que queda en el centro de la ventana", "mm",
          auto="la mitad del corte"),
    Param("ancho", "cantidad", "anchura de la ventana", "mm", low=5.0, high=2000.0, auto="todo el corte"),
    Param("profundidad", "cantidad", "profundidad desde la piel", "mm", low=3.0, high=1000.0, auto="todo el corte"),
    Param("gel", "cantidad", "gel o aire que queda por encima de la piel", "mm", default=3.0, low=0.5, high=50.0,
          advanced=True),
    Param("resolucion", "cantidad", "tamaño de celda; mejor dejar que cada simulación elija el suyo", "mm", low=0.005,
          high=10.0, auto="la que necesite cada simulación", advanced=True),
    Param("semilla", "entero", "otra semilla cambia el grano de la ecografía", default=0, low=0, high=2**31,
          advanced=True),
], example="seccion corte_higado { cuerpo: vientre, en: 1100 mm, centro: -60 mm, ancho: 90 mm, profundidad: 90 mm }",
    properties={"tamano": "[ancho, profundidad]", "intacto": "el mismo corte sin la fractura"},
    children=tuple(Child(s, "forma que se pinta encima, en el orden en que aparece") for s in SHAPES),
    notes="Las coordenadas del corte son [x, z]: x = 0 es el centro de la ventana y z la profundidad desde la piel más "
          "saliente. Sirve donde se pide un «cuerpo»: ecografía, onda, TAC, resonancia, microondas, impedancia, luz.")
def _build_section(args: Args, ctx, name):
    return Section(args)
