"""Materiales, formas, fracturas y cuerpos."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import fields, replace
from functools import cached_property

import numpy as np

from ..core.grid import Grid2D
from ..materials import register_material
from ..materials.acoustic import ACOUSTIC
from ..materials.thermal import THERMAL
from ..materials.tissues import TISSUES
from ..phantoms import (BODY_TYPES, CROSS_PRESETS, FRACTURE_KINDS, PRESETS, Fracture, Phantom, RingFracture,
                        cross_section_limb, longitudinal_limb, with_body_type, with_healing)
from ..phantoms.limb3d import TUBE_BONES, LegSegmentSpec, Phantom3D, TransverseFracture3D, leg_segment
from ..phantoms.phantom import TISSUE_INDEX
from .errors import SceneError
from .interpreter import MATERIALS
from .registry import Child, Param, component
from .units import make, parse_unit
from .values import Args, SceneObject, length
from .views import MASK_COLORS, BodyView, Outline, TableView

#: Nombre en el lenguaje de cada tejido de la tabla.
TISSUE_NAMES = {
    "agua": "water", "aire": "air", "piel": "skin", "grasa": "fat", "musculo": "muscle", "sangre": "blood",
    "hueso_cortical": "cortical_bone", "hueso_trabecular": "trabecular_bone", "medula": "marrow",
    "hematoma": "hematoma", "edema": "edema", "fascia": "fascia", "periostio": "periosteum",
    "callo_blando": "soft_callus", "pulmon": "lung", "higado": "liver", "rinon": "kidney", "bazo": "spleen",
    "pancreas": "pancreas", "corazon": "heart", "pared_digestiva": "gut_wall", "contenido_digestivo": "gut_content",
    "sustancia_gris": "gray_matter", "sustancia_blanca": "white_matter", "liquido_cefalorraquideo": "csf",
    "cartilago": "cartilage", "diente": "tooth", "humor_vitreo": "vitreous", "cristalino": "lens", "orina": "urine",
    "bilis": "bile", "glandula": "gland", "nervio": "nerve",
}


def _quantity(value: float, unit: str):
    factor, dim = parse_unit(unit)
    return make(float(value) * factor, dim)


# --------------------------------------------------------------------------
# Materiales
# --------------------------------------------------------------------------
class Material(SceneObject):
    """Material: ``key`` es su clave en las tablas del simulador."""

    def __init__(self, key: str, args: Args | None = None):
        super().__init__("material", args or Args({}, {}, []))
        self.key = key

    def digest(self) -> str:
        return self.key

    def get(self, name: str):
        if name in _MATERIAL_PROPERTIES:
            return _MATERIAL_PROPERTIES[name](self.key)
        return super().get(name)

    def views(self) -> list:
        rows = [[name, _MATERIAL_PROPERTIES[name](self.key)] for name in _MATERIAL_PROPERTIES]
        return [TableView(f"Material: {TISSUES[self.key].name}", ["propiedad", "valor"], rows)]


_MATERIAL_PROPERTIES: dict[str, Callable] = {
    "densidad": lambda k: _quantity(ACOUSTIC[k].density, "kg/m3"),
    "velocidad": lambda k: _quantity(ACOUSTIC[k].c_p, "m/s"),
    "velocidad_cizalla": lambda k: _quantity(ACOUSTIC[k].c_s, "m/s"),
    "atenuacion": lambda k: _quantity(ACOUSTIC[k].alpha_p, "dB/cm/MHz"),
    "impedancia": lambda k: _quantity(ACOUSTIC[k].impedance, "kg/m2/s"),
    "no_linealidad": lambda k: ACOUSTIC[k].b_over_a or 0.0,
    "conductividad_termica": lambda k: _quantity(THERMAL[k].conductivity, "W/m/K"),
    "calor_especifico": lambda k: _quantity(THERMAL[k].heat_capacity, "J/kg/K"),
    "riego": lambda k: _quantity(THERMAL[k].perfusion, "cm3/min/kg"),
}

for _word, _key in TISSUE_NAMES.items():
    MATERIALS[_word] = Material(_key)
    MATERIALS[_word].name = _word


def _composition(text: str) -> dict[str, float]:
    """``"Ti 90, Al 6, V 4"`` → porcentajes de masa."""
    out = {}
    for part in text.replace(";", ",").split(","):
        words = part.split()
        try:
            element, percent = words[0], float(words[1].rstrip("%"))
        except (IndexError, ValueError):
            raise SceneError(f"no entiendo la composición «{text}»", param="composicion",
                             hint="Se escribe como «Ti 90, Al 6, V 4»: elemento y tanto por ciento de masa.") from None
        out[element] = percent
    return out


@component("material", "Anatomía", "Material propio: un implante, un gel, un maniquí o un tejido modificado.", [
    Param("base", "material", "tejido o material del que se copia todo lo que no se diga", default=MATERIALS["agua"]),
    Param("color", "texto", "color en las figuras, como «#a0a0a0»", auto="el de la base"),
    Param("densidad", "cantidad", "densidad de masa", "kg/m3", low=1.0, high=25000.0, auto="la de la base"),
    Param("velocidad", "cantidad", "velocidad de las ondas longitudinales", "m/s", low=100.0, high=15000.0,
          auto="la de la base"),
    Param("velocidad_cizalla", "cantidad", "velocidad de las ondas transversales; 0 en un fluido", "m/s", low=0.0,
          high=10000.0, auto="la de la base"),
    Param("atenuacion", "cantidad", "atenuación de las ondas longitudinales a 1 MHz", "dB/cm/MHz", low=0.0,
          auto="la de la base"),
    Param("atenuacion_cizalla", "cantidad", "atenuación de las ondas transversales a 1 MHz", "dB/cm/MHz", low=0.0,
          auto="la de la base", advanced=True),
    Param("exponente_atenuacion", "cantidad", "exponente de la ley de potencia de la atenuación con la frecuencia",
          low=0.0, high=2.0, auto="el de la base", advanced=True),
    Param("no_linealidad", "cantidad", "parámetro B/A, para las simulaciones no lineales; sólo cuenta en los "
          "materiales sin ondas transversales", low=0.0, high=20.0, auto="la de la base", advanced=True),
    Param("conductividad_termica", "cantidad", "facilidad con la que conduce el calor", "W/m/K", low=0.001,
          high=500.0, auto="la de la base", advanced=True),
    Param("calor_especifico", "cantidad", "energía para calentar un kilo un grado", "J/kg/K", low=50.0,
          high=10000.0, auto="el de la base", advanced=True),
    Param("riego", "cantidad", "sangre que pasa por minuto y kilo", "cm3/min/kg", low=0.0, high=20000.0,
          auto="el de la base", advanced=True),
    Param("ecogenicidad", "cantidad", "variación relativa de la impedancia dentro del material (0 = sin moteado)",
          low=0.0, high=0.3, auto="la de la base", advanced=True),
    Param("permitividad", "cantidad", "permitividad relativa, constante con la frecuencia", low=1.0,
          auto="la de la base"),
    Param("conductividad", "cantidad", "conductividad eléctrica, constante con la frecuencia", "S/m", low=0.0,
          auto="la de la base"),
    Param("composicion", "texto", "elementos y tanto por ciento de masa, para los rayos X (del H al U)",
          auto="la de la base"),
    Param("absorcion_luz", "cantidad", "coeficiente de absorción óptica", "cm^-1", low=0.0, auto="el de la base",
          advanced=True),
    Param("dispersion_luz", "cantidad", "coeficiente de dispersión óptica reducido", "cm^-1", low=0.0,
          auto="el de la base", advanced=True),
    Param("indice_refraccion", "cantidad", "índice de refracción para la luz", low=1.0, high=4.0,
          auto="el de la base", advanced=True),
    Param("densidad_protones", "cantidad", "densidad de protones relativa al agua, para la resonancia", low=0.0,
          high=2.0, auto="la de la base", advanced=True),
    Param("t1", "cantidad", "tiempo de relajación longitudinal", "ms", low=0.001, auto="el de la base", advanced=True),
    Param("t2", "cantidad", "tiempo de relajación transversal", "ms", low=0.0001, auto="el de la base",
          advanced=True),
    Param("susceptibilidad", "cantidad", "susceptibilidad magnética en volumen", "ppm", auto="la de la base",
          advanced=True),
], example="""material titanio {
  base: hueso_cortical
  densidad: 4430 kg/m3
  velocidad: 6100 m/s
  velocidad_cizalla: 3120 m/s
  atenuacion: 0.01 dB/cm/MHz
  composicion: "Ti 90, Al 6, V 4"
}""", properties={
    "densidad": "densidad de masa", "velocidad": "velocidad longitudinal del sonido",
    "velocidad_cizalla": "velocidad transversal del sonido", "atenuacion": "atenuación longitudinal a 1 MHz",
    "impedancia": "impedancia acústica (densidad por velocidad)",
    "no_linealidad": "parámetro de no linealidad B/A (0 si se trata como lineal)",
    "conductividad_termica": "conductividad térmica", "calor_especifico": "calor específico",
    "riego": "sangre que pasa por minuto y kilo"},
    notes="Los tejidos de la tabla se escriben con su nombre: " + ", ".join(TISSUE_NAMES) + ".")
def _build_material(args: Args, ctx, name: str | None) -> Material:
    given = args.explicit
    base = given.pop("base", args["base"])
    composition = given.pop("composicion", None)
    translate = {
        "color": "color", "densidad": "density", "velocidad": "c_p", "velocidad_cizalla": "c_s",
        "atenuacion": "alpha_p", "atenuacion_cizalla": "alpha_s", "exponente_atenuacion": "alpha_exponent",
        "no_linealidad": "b_over_a", "ecogenicidad": "echogenicity",
        "conductividad_termica": "thermal_conductivity", "calor_especifico": "heat_capacity", "riego": "perfusion",
        "permitividad": "permittivity", "conductividad": "conductivity",
        "indice_refraccion": "refraction", "densidad_protones": "proton_density", "t1": "t1", "t2": "t2",
        "susceptibilidad": "susceptibility_ppm",
    }
    options = {translate[k]: v for k, v in given.items() if k in translate}
    for ours, theirs in (("absorcion_luz", "mu_a"), ("dispersion_luz", "mu_s_reduced")):
        if ours in given:
            options[theirs] = given[ours] * 100.0  # la tabla óptica va en 1/m
    if composition is not None:
        options["composition"] = _composition(composition)
    try:
        return Material(register_material(name or "material", base.key, **options), args)
    except ValueError as e:
        raise SceneError(str(e), param="composicion" if "compo" in str(e) or "elemento" in str(e) else None) from None


# --------------------------------------------------------------------------
# Formas
# --------------------------------------------------------------------------
class Shape(SceneObject):
    """Figura geométrica que se pinta sobre el cuerpo. ``inside(X, Z, dx)`` trabaja en metros."""

    def __init__(self, type_: str, args: Args, inside: Callable):
        super().__init__(type_, args)
        self.inside = inside

    def paint(self, phantom: Phantom, warn: Callable[[str], None]) -> None:
        X, Z = phantom.grid.meshgrid()
        mask = self.inside(X, Z, phantom.grid.dx)
        if self.args["solo_en"]:
            mask &= np.isin(phantom.labels, [TISSUE_INDEX[m.key] for m in self.args["solo_en"]])
        if not mask.any():
            warn(f"«{self.label}» no ocupa ninguna celda del cuerpo: está fuera o es más pequeña que la resolución "
                 f"({phantom.grid.dx * 1e3:.3g} mm)")
            return
        phantom.labels[mask] = TISSUE_INDEX[self.args["material"].key]
        for m in phantom.masks.values():
            m &= ~mask
        if phantom.porosity is not None:
            phantom.porosity[mask] = np.nan
        if self.name:
            phantom.masks[self.name] = mask


_SHAPE_COMMON = [
    Param("material", "material", "de qué está hecha", required=True),
    Param("solo_en", "material", "pinta sólo donde haya estos materiales", many=True, auto="en todas partes"),
]
_CENTER = Param("centro", "punto", "centro [x, z]: x es lateral y z la profundidad", "mm", required=True)
_TURN = Param("giro", "cantidad", "giro en el sentido de las agujas del reloj", "grados", default=0.0)
MM = 1e-3


def _local(X, Z, center, turn: float):
    """Coordenadas respecto al centro y girando con la figura."""
    a = np.radians(turn)
    dx, dz = X - center[0] * MM, Z - center[1] * MM
    return dx * np.cos(a) + dz * np.sin(a), -dx * np.sin(a) + dz * np.cos(a)


@component("circulo", "Formas", "Círculo relleno.", [
    _CENTER, Param("radio", "cantidad", "radio", "mm", required=True, low=0.0), *_SHAPE_COMMON,
], example="circulo quiste { centro: [0, 12] mm, radio: 3 mm, material: agua }")
def _build_circle(args: Args, ctx, name):
    def inside(X, Z, dx):
        return np.hypot(X - args["centro"][0] * MM, Z - args["centro"][1] * MM) <= args["radio"] * MM

    return Shape("circulo", args, inside)


@component("elipse", "Formas", "Elipse rellena.", [
    _CENTER, Param("semiejes", "punto", "semiejes [horizontal, vertical] antes de girar", "mm", required=True), _TURN,
    *_SHAPE_COMMON,
], example="elipse { centro: [2, 15] mm, semiejes: [6, 3] mm, giro: 20 grados, material: hematoma }")
def _build_ellipse(args: Args, ctx, name):
    a, b = args["semiejes"]
    if min(a, b) <= 0:
        raise SceneError("los semiejes tienen que ser positivos", param="semiejes")

    def inside(X, Z, dx):
        u, v = _local(X, Z, args["centro"], args["giro"])
        return (u / (a * MM)) ** 2 + (v / (b * MM)) ** 2 <= 1.0

    return Shape("elipse", args, inside)


@component("rectangulo", "Formas", "Rectángulo relleno, por ejemplo una placa o un clavo.", [
    _CENTER, Param("ancho", "cantidad", "lado horizontal antes de girar", "mm", required=True, low=0.0),
    Param("alto", "cantidad", "lado vertical antes de girar", "mm", required=True, low=0.0), _TURN, *_SHAPE_COMMON,
], example="""usar "implantes"
rectangulo placa { centro: [0, 6.7] mm, ancho: 25 mm, alto: 1.5 mm, material: titanio }""")
def _build_rectangle(args: Args, ctx, name):
    def inside(X, Z, dx):
        u, v = _local(X, Z, args["centro"], args["giro"])
        return (np.abs(u) <= args["ancho"] * MM / 2) & (np.abs(v) <= args["alto"] * MM / 2)

    return Shape("rectangulo", args, inside)


@component("poligono", "Formas", "Polígono relleno definido por sus vértices.", [
    Param("puntos", "punto", "vértices [x, z], en orden", "mm", required=True, many=True), *_SHAPE_COMMON,
], example="poligono { puntos: [[-4, 6], [4, 6], [0, 12]] mm, material: grasa }")
def _build_polygon(args: Args, ctx, name):
    points = args["puntos"]
    if len(points) < 3:
        raise SceneError("un polígono tiene al menos tres vértices", param="puntos")

    def inside(X, Z, dx):
        out = np.zeros(X.shape, bool)
        for (x0, z0), (x1, z1) in zip(points, points[1:] + points[:1]):
            crosses = (z0 * MM > Z) != (z1 * MM > Z)
            if z0 != z1:  # regla par-impar: cuántos lados cruza un rayo horizontal
                out ^= crosses & (X < (x1 - x0) * (Z - z0 * MM) / (z1 - z0) + x0 * MM)
        return out

    return Shape("poligono", args, inside)


@component("linea", "Formas", "Segmento con grosor: una grieta, un hilo, un tornillo.", [
    Param("desde", "punto", "un extremo [x, z]", "mm", required=True),
    Param("hasta", "punto", "el otro extremo [x, z]", "mm", required=True),
    Param("grosor", "cantidad", "grosor; como poco se dibuja una celda", "mm", required=True, low=0.0),
    *_SHAPE_COMMON,
], example="linea aguja { desde: [-15, 0] mm, hasta: [0, 14] mm, grosor: 0.8 mm, material: hueso_cortical }")
def _build_line(args: Args, ctx, name):
    (x0, z0), (x1, z1) = args["desde"], args["hasta"]

    def inside(X, Z, dx):
        ux, uz = (x1 - x0) * MM, (z1 - z0) * MM
        norm2 = ux**2 + uz**2
        t = np.clip(((X - x0 * MM) * ux + (Z - z0 * MM) * uz) / norm2, 0, 1) if norm2 else 0.0
        distance = np.hypot(X - x0 * MM - t * ux, Z - z0 * MM - t * uz)
        return distance <= max(args["grosor"] * MM, dx) / 2

    return Shape("linea", args, inside)


@component("capa", "Formas", "Capa horizontal que cruza todo el cuerpo.", [
    Param("desde", "cantidad", "profundidad a la que empieza", "mm", required=True),
    Param("grosor", "cantidad", "grosor", "mm", required=True, low=0.0), *_SHAPE_COMMON,
], example="capa { desde: 5 mm, grosor: 4 mm, material: hueso_cortical }")
def _build_layer(args: Args, ctx, name):
    def inside(X, Z, dx):
        return (Z >= args["desde"] * MM) & (Z < (args["desde"] + args["grosor"]) * MM)

    return Shape("capa", args, inside)


@component("anillo", "Formas", "Corona circular: un tubo, una férula o un hueso visto de frente.", [
    _CENTER, Param("radio", "cantidad", "radio exterior", "mm", required=True, low=0.0),
    Param("grosor", "cantidad", "grosor de la pared", "mm", required=True, low=0.0), *_SHAPE_COMMON,
], example="anillo { centro: [0, 20] mm, radio: 11 mm, grosor: 4 mm, material: hueso_cortical }")
def _build_ring(args: Args, ctx, name):
    def inside(X, Z, dx):
        r = np.hypot(X - args["centro"][0] * MM, Z - args["centro"][1] * MM)
        return (r <= args["radio"] * MM) & (r > (args["radio"] - args["grosor"]) * MM)

    return Shape("anillo", args, inside)


SHAPES = ("circulo", "elipse", "rectangulo", "poligono", "linea", "capa", "anillo")

# --------------------------------------------------------------------------
# Fracturas
# --------------------------------------------------------------------------
#: Lo que distingue a cada tipo de fractura; lo demás sale de los valores por defecto de ``Fracture``. Son valores
#: centrales de los rangos de ``phantoms.random_fracture``.
_KIND_DEFAULTS: dict[str, dict] = {
    "transversal": {},
    "oblicua": {"angle_deg": 35.0},
    "fisura": {"gap": 0.15e-3, "depth_fraction": 0.3, "hematoma_thickness": 0.3e-3, "hematoma_length": 4e-3,
               "edema_length": 6e-3},
    "conminuta": {"extra_cracks": 2},
    "incompleta": {"depth_fraction": 0.4},
    "desplazada": {"displacement": 1.5e-3},
    "intracortical": {"span": (0.25, 0.85), "gap": 0.2e-3, "hematoma_thickness": 0.0, "edema_length": 0.0},
    "cortical_lejana": {"span": (2.0, 3.0), "gap": 0.3e-3, "hematoma_thickness": 1e-3, "hematoma_length": 8e-3,
                        "edema_length": 10e-3, "edema_depth": 4e-3},
    "contusion_osea": {"gap": 0.0, "hematoma_thickness": 0.0, "microcracks": 12, "microcrack_gap": 0.1e-3,
                       "edema_length": 16e-3, "edema_depth": 7e-3, "edema_fraction": 0.25},
    "estres": {"span": (0.6, 1.0), "gap": 0.1e-3, "hematoma_thickness": 0.0, "endosteal_reaction": 1e-3,
               "reaction_length": 15e-3, "edema_length": 15e-3, "edema_depth": 5e-3},
}
#: Lo que cambia en un corte transversal, donde el tramo va de 0 (periostio) a 1 (endostio).
_RING_DEFAULTS: dict[str, dict] = {
    "cortical_lejana": {"span": None, "angle_deg": 180.0},
    "contusion_osea": {"edema_length": 10e-3},
    "estres": {"edema_length": 10e-3, "reaction_length": 12e-3},
}
#: Parámetro del lenguaje → (campo de ``Fracture``, factor a SI)
_FRACTURE_FIELDS = {
    "posicion": ("position", MM), "angulo": ("angle_deg", 1.0), "hueco": ("gap", MM),
    "escalon": ("displacement", MM), "profundidad": ("depth_fraction", 0.01), "rugosidad": ("roughness", MM),
    "hematoma": ("hematoma_thickness", MM), "longitud_hematoma": ("hematoma_length", MM), "edema": ("edema_length", MM),
    "profundidad_edema": ("edema_depth", MM), "fraccion_edema": ("edema_fraction", 0.01),
    "microfracturas": ("microcracks", 1), "longitud_microfractura": ("microcrack_length", MM),
    "reaccion_periostica": ("periosteal_reaction", MM), "reaccion_endostica": ("endosteal_reaction", MM),
    "longitud_reaccion": ("reaction_length", MM), "grietas_extra": ("extra_cracks", 1), "hueso": ("bone_index", 1),
}
_ONLY_LONGITUDINAL = ("posicion", "escalon", "profundidad", "profundidad_edema", "grietas_extra")


class FractureObject(SceneObject):
    """Descripción de una fractura; se concreta según el corte del cuerpo."""

    def for_view(self, cross: bool, n_bones: int = 1) -> Fracture | RingFracture:
        kind = self.args["tipo"]
        cls = RingFracture if cross else Fracture
        known = {f.name for f in fields(cls)}
        values = {**_KIND_DEFAULTS[kind], **(_RING_DEFAULTS.get(kind, {}) if cross else {})}
        given = self.args.explicit
        for name, value in given.items():
            if cross and name in _ONLY_LONGITUDINAL:
                raise SceneError(f"«{name}» sólo tiene sentido en un corte longitudinal", param="fractura",
                                 hint="En un corte transversal la grieta se coloca con «angulo» y «tramo».")
            if not cross and name == "hueso":
                raise SceneError("«hueso» sólo tiene sentido en un corte transversal", param="fractura")
            if name in _FRACTURE_FIELDS:
                field_name, factor = _FRACTURE_FIELDS[name]
                values[field_name] = value * factor
        if "tramo" in given:
            values["span"] = tuple(given["tramo"])
        elif "profundidad" in given:
            values.pop("span", None)
        if "bone_index" in values:
            if not 1 <= values["bone_index"] <= n_bones:
                raise SceneError(f"este corte tiene {n_bones} hueso(s)", param="fractura")
            values["bone_index"] -= 1
        if isinstance(values.get("extra_cracks"), (int, float)):
            values["extra_cracks"] = _extra_cracks(int(values["extra_cracks"]))
        if cross and kind not in ("intracortical", "cortical_lejana", "contusion_osea", "estres"):
            values["kind"] = "longitudinal/espiroidea"
        fr = cls(**{"kind": kind, "min_gap_cells": 1.0, **{k: v for k, v in values.items() if k in known}})
        if self.args["semanas"] is not None:
            fr = with_healing(fr, self.args["semanas"], self.args["callo_maximo"] * MM,
                              self.args["remodelacion"])
        return fr


def _extra_cracks(n: int) -> tuple[tuple[float, float], ...]:
    """``n`` grietas adicionales, alternando a los lados de la principal y convergiendo hacia ella."""
    return tuple(((-1) ** k * (2.5e-3 + 1.5e-3 * (k // 2)), -((-1) ** k) * (28.0 + 6.0 * (k // 2))) for k in range(n))


@component("fractura", "Anatomía", "Fractura del hueso: tipo, geometría, hematoma, edema y semanas de consolidación.", [
    Param("tipo", "opcion", "clase de fractura; fija los valores que no se den", default="transversal",
          options=FRACTURE_KINDS),
    Param("posicion", "cantidad", "coordenada x del centro de la grieta (corte longitudinal)", "mm", default=0.0),
    Param("angulo", "cantidad", "longitudinal: inclinación respecto a la perpendicular al hueso; transversal: "
          "dirección de la grieta (0 = hacia la sonda, 180 = cortical lejana)", "grados", auto="según el tipo"),
    Param("hueco", "cantidad", "anchura de la grieta, llena de hematoma; como poco se dibuja una celda", "mm",
          low=0.0, high=20.0, auto="según el tipo"),
    Param("escalon", "cantidad", "desplazamiento en profundidad del fragmento de la derecha", "mm", low=-20.0,
          high=20.0, auto="según el tipo"),
    Param("profundidad", "cantidad", "parte del grosor del hueso que atraviesa la grieta", "%", low=0.0, high=100.0,
          auto="según el tipo"),
    Param("tramo", "cantidad", "capas del hueso que cruza, [inicio, fin]: 0 periostio cercano, 1 endostio cercano, "
          "2 endostio lejano, 3 periostio lejano", many=True, auto="según el tipo", advanced=True),
    Param("rugosidad", "cantidad", "irregularidad de la superficie de fractura (valor eficaz)", "mm", default=0.08,
          low=0.0, high=2.0, advanced=True),
    Param("hematoma", "cantidad", "grosor del hematoma sobre el periostio", "mm", low=0.0, high=20.0,
          auto="según el tipo"),
    Param("longitud_hematoma", "cantidad", "longitud del hematoma sobre el hueso", "mm", low=0.0, high=100.0,
          auto="según el tipo", advanced=True),
    Param("edema", "cantidad", "longitud del edema de la médula", "mm", low=0.0, high=100.0, auto="según el tipo"),
    Param("profundidad_edema", "cantidad", "cuánto entra el edema en la médula desde el endostio", "mm", low=0.0,
          high=50.0, auto="según el tipo", advanced=True),
    Param("fraccion_edema", "cantidad", "parte de la médula de esa zona que tiene edema", "%", low=0.0, high=100.0,
          auto="según el tipo", advanced=True),
    Param("microfracturas", "entero", "número de microfracturas del hueso trabecular", low=0, high=200,
          auto="según el tipo", advanced=True),
    Param("longitud_microfractura", "cantidad", "longitud de cada microfractura", "mm", default=1.5, low=0.0,
          high=20.0, advanced=True),
    Param("grietas_extra", "entero", "grietas adicionales alrededor de la principal", low=0, high=8,
          auto="según el tipo", advanced=True),
    Param("reaccion_periostica", "cantidad", "grosor del hueso nuevo sobre el periostio", "mm", low=0.0, high=10.0,
          auto="según el tipo", advanced=True),
    Param("reaccion_endostica", "cantidad", "engrosamiento del hueso hacia la médula", "mm", low=0.0, high=10.0,
          auto="según el tipo", advanced=True),
    Param("longitud_reaccion", "cantidad", "longitud de la reacción ósea", "mm", low=0.0, high=100.0,
          auto="según el tipo", advanced=True),
    Param("semanas", "cantidad", "tiempo desde la fractura: el hematoma da paso al callo, éste al hueso y, a partir "
          "de la semana 16, el callo se va reabsorbiendo", "semanas", low=0.0, high=520.0, auto="fractura reciente"),
    Param("callo_maximo", "cantidad", "grosor que alcanza el callo; dentro del canal crece otro de la mitad", "mm",
          default=4.0, low=0.0, high=20.0, advanced=True),
    Param("remodelacion", "cantidad", "lo que tarda el callo en reabsorberse una vez unida la fractura: en ese tiempo "
          "se queda en el 37 % y en el doble, en el 14 %", "semanas", default=52.0, low=1.0, high=520.0,
          advanced=True),
    Param("hueso", "entero", "en un corte transversal con varios huesos, cuál se rompe (1 = el principal)", low=1,
          high=4, auto="el principal", advanced=True),
], example="fractura { tipo: oblicua, angulo: 30 grados, hueco: 0.6 mm, semanas: 4 semanas }")
def _build_fracture(args: Args, ctx, name):
    span = args["tramo"]
    if span is not None and (len(span) != 2 or not 0 <= span[0] < span[1] <= 3):
        raise SceneError("«tramo» son dos números crecientes entre 0 y 3", param="tramo")
    return FractureObject("fractura", args)


# --------------------------------------------------------------------------
# Cuerpos
# --------------------------------------------------------------------------
#: Capas que se pueden cambiar: parámetro → campo de ``LimbSpec`` (y si también vale en el corte transversal).
_LAYERS = {"piel": ("skin", True), "grasa": ("fat", True), "musculo": ("muscle", False), "cortical": ("cortex", True),
           "medula": ("medulla", False), "gel": ("standoff", False)}
#: Fantomas recientes: varias simulaciones del mismo cuerpo comparten el mapa si piden la misma resolución.
_PHANTOMS: OrderedDict[tuple, Phantom] = OrderedDict()
_MAX_PHANTOMS = 8
#: Celdas a partir de las cuales no se intenta generar el cuerpo.
MAX_CELLS = 60_000_000


def _nice(values_mm) -> str:
    return " × ".join(f"{v:.3g}" for v in values_mm) + " mm"


class Body(SceneObject):
    """Descripción de un cuerpo. Cada simulación genera el mapa de tejidos a la resolución que necesita."""

    def __init__(self, args: Args):
        super().__init__("cuerpo", args)
        self.anatomy = args["anatomia"]
        self.empty = self.anatomy == "vacio"
        self.cross = args["corte"] == "transversal" if args["corte"] else self.anatomy == "pierna"
        presets = CROSS_PRESETS if self.cross else PRESETS
        if not self.empty and self.anatomy not in presets:
            available = "longitudinal" if self.cross else "transversal"
            raise SceneError(f"«{self.anatomy}» sólo está en corte {available}", param="anatomia",
                             hint=f"En corte {'transversal' if self.cross else 'longitudinal'} hay: "
                                  f"{', '.join(presets)}.")
        self.spec = None if self.empty else self._spec(presets[self.anatomy])
        self.fracture = args["fractura"]
        if self.fracture is not None:
            if self.empty:
                raise SceneError("un cuerpo vacío no tiene hueso que romper", param="fractura",
                                 hint="Dibuja la grieta con una «linea».")
            if self.anatomy in ("tibia", "antebrazo", "muslo") and self.fracture.args["tipo"] == "contusion_osea" \
                    and not self.cross:
                self.bruise_without_trabeculae = True
            self.fracture.for_view(self.cross, len(self.spec.bones) if self.cross else 1)  # valida los parámetros
        self.shapes: list[Shape] = args.of_type(*SHAPES)

    bruise_without_trabeculae = False

    def _spec(self, preset):
        spec = with_body_type(preset, self.args["complexion"])
        given = self.args.explicit
        changes = {}
        for name, (field_name, in_cross) in _LAYERS.items():
            if name not in given or given[name] is None:
                continue
            if self.cross and not in_cross:
                raise SceneError(f"«{name}» sólo se puede fijar en un corte longitudinal", param=name)
            if self.cross and name == "cortical":
                if any(given[name] * MM >= b.outer_radius for b in spec.bones):
                    raise SceneError("la cortical no puede ser más gruesa que el radio del hueso", param=name)
                changes["bones"] = tuple(replace(b, cortex=given[name] * MM) for b in spec.bones)
            else:
                changes[field_name] = given[name] * MM
        if self.args["inclinacion"]:
            if self.cross:
                raise SceneError("«inclinacion» sólo se puede fijar en un corte longitudinal", param="inclinacion")
            changes["bone_tilt_deg"] = self.args["inclinacion"]
        return replace(spec, **changes) if changes else spec

    # --- geometría ----------------------------------------------------------
    @property
    def size(self) -> tuple[float, float]:
        """Ancho y profundidad (m)."""
        w, d = self.args["ancho"], self.args["profundidad"]
        if self.empty:
            return (w or 40.0) * MM, (d or 40.0) * MM
        if self.cross:
            side = 2 * (self.spec.radius + 5e-3)
            return side, side
        return (w or 40.0) * MM, d * MM if d else self.spec.standoff + self.spec.thickness + 3e-3

    @property
    def origin(self) -> tuple[float, float]:
        w, d = self.size
        return -w / 2, -d / 2 if self.cross else 0.0

    def cells(self, dx: float, border: int = 0) -> int:
        """Número de celdas del mapa, con ``border`` celdas más por cada lado."""
        w, d = self.size
        return (int(round(w / dx)) + 2 * border) * (int(round(d / dx)) + 2 * border)

    def tissue_keys(self) -> list[str]:
        """Tejidos que puede haber, sin generar el mapa (para estimar tiempos)."""
        if self.empty:
            keys = [self.args["relleno"].key]
        else:
            keys = ["water", "skin", "fat", "muscle", "blood", "cortical_bone", "marrow", "hematoma", "edema"]
            healing = self.fracture is not None and (self.fracture.args["semanas"] is not None
                                                     or self.fracture.args["tipo"] == "estres")
            lined = not self.cross and self.spec.trabecular > 0
            if lined or healing or self.args["realismo"] == "realista":
                keys.append("trabecular_bone")
        return keys + [s.args["material"].key for s in self.shapes]

    def phantom(self, dx: float, warn: Callable[[str], None] = lambda text: None, outside: str = "water") -> Phantom:
        """Mapa de tejidos con celdas de ``dx`` metros. ``outside``: lo que rodea al cuerpo."""
        if self.cells(dx) > MAX_CELLS:
            raise SceneError(f"el cuerpo tendría {self.cells(dx) / 1e6:.0f} millones de celdas de {dx * 1e3:.2g} mm",
                             hint="Baja la frecuencia, haz el cuerpo más pequeño o fija una «resolucion» menos fina.")
        key = (self.digest(), round(dx * 1e9), outside)
        if key in _PHANTOMS:
            _PHANTOMS.move_to_end(key)
            return _PHANTOMS[key]
        ph = self._generate(dx, outside)
        for shape in self.shapes:  # con el exterior ya puesto: una forma de agua sigue siendo de agua
            shape.paint(ph, warn)
        if self.bruise_without_trabeculae:
            warn("la contusión ósea es una lesión del hueso trabecular y la diáfisis no lo tiene: quedan focos de "
                 "sangre en la médula. Usa «anatomia: tibia_metafisis».")
        _PHANTOMS[key] = ph
        while len(_PHANTOMS) > _MAX_PHANTOMS:
            _PHANTOMS.popitem(last=False)
        return ph

    def deepest_echo(self) -> float:
        """Profundidad (m) hasta la que interesa una ecografía: bajo la pared del hueso sólo hay reverberaciones."""
        return self.origin[1] + self.size[1] if self.empty else self.prop_endostio().value + 8 * MM

    def _generate(self, dx: float, outside: str) -> Phantom:
        seed, body, realism = self.args["semilla"], None, self.args["realismo"]
        fr = None
        if self.fracture is not None:
            fr = self.fracture.for_view(self.cross, len(self.spec.bones) if self.cross else 1)
        if self.empty:
            w, d = self.size
            grid = Grid2D.from_size(w, d, dx, *self.origin)
            labels = np.full(grid.shape, TISSUE_INDEX[self.args["relleno"].key], np.int16)
            het = np.random.default_rng(seed + 7919).standard_normal(grid.shape).astype(np.float32)
            return Phantom(grid, labels, {}, het, {"view": "libre"})
        if self.cross:
            ph = cross_section_limb(self.spec, fr, dx=dx, seed=seed, body=body, realism=realism)
        else:
            w, d = self.size
            ph = longitudinal_limb(self.spec, fr, width=w, dx=dx, depth=d, seed=seed, body=body, realism=realism)
        return ph if outside == "water" else ph.replace_tissue("water", outside)

    @property
    def view_dx(self) -> float:
        """Resolución para enseñarlo: fina, pero sin pasar de unos 500 píxeles por lado."""
        fixed = self.args["resolucion"]
        return max(fixed * MM if fixed else 0.05e-3, max(self.size) / 800.0)

    # --- propiedades --------------------------------------------------------
    def _bone(self, name: str):
        if self.empty:
            raise SceneError(f"un cuerpo vacío no tiene «{name}»")
        if self.cross:
            b = self.spec.bones[0]
            top = b.center[1] - b.outer_radius
            return length({"hueso": top, "endostio": top + b.cortex, "hueso_lejano": top + 2 * b.outer_radius}[name])
        s = self.spec
        top = s.standoff + s.skin + s.fat + s.muscle
        far = top + s.cortex + s.medulla + (s.cortex if s.far_cortex is None else s.far_cortex)
        return length({"hueso": top, "endostio": top + s.cortex, "hueso_lejano": far}[name])

    def prop_hueso(self):
        return self._bone("hueso")

    def prop_endostio(self):
        return self._bone("endostio")

    def prop_hueso_lejano(self):
        return self._bone("hueso_lejano")

    def prop_tamano(self):
        return [length(v) for v in self.size]

    def prop_intacto(self):
        if self.fracture is None:
            return self
        args = Args({**self.args.explicit, "fractura": None}, self.args._defaults, self.args.children)
        other = Body(args)
        other.name = f"{self.label} sin fractura"
        return other

    def views(self) -> list:
        ph = self.phantom(self.view_dx)
        return [BodyView(self.label, ph, outlines(ph))]


def outlines(ph: Phantom, only: tuple[str, ...] = ("fracture", "hematoma", "edema", "callus")) -> tuple[Outline, ...]:
    """Contornos de las lesiones y de las formas con nombre, para dibujarlos sobre cualquier imagen."""
    x0, x1, z1, z0 = ph.grid.extent_mm()
    out = []
    for key, mask in ph.masks.items():
        label, color = MASK_COLORS.get(key, (key, "#257de0"))
        if mask.any() and (key in only or key not in MASK_COLORS):
            out.append(Outline(label, mask, (x0, x1, z0, z1), color))
    return tuple(out)


@component("cuerpo", "Anatomía", "Parte del cuerpo que se examina, con o sin fractura, o un medio vacío que dibujar.", [
    Param("anatomia", "opcion", "zona del cuerpo; «vacio» es un rectángulo de un solo material", default="tibia",
          options=("tibia", "tibia_metafisis", "antebrazo", "muslo", "pierna", "vacio")),
    Param("corte", "opcion", "longitudinal (a lo largo del hueso, como en una ecografía) o transversal (de través, "
          "como en un TAC)", options=("longitudinal", "transversal"), auto="longitudinal, salvo en «pierna»"),
    Param("complexion", "opcion", "tipo de cuerpo: cambia piel, grasa, músculo y hueso", default="normal",
          options=tuple(BODY_TYPES)),
    Param("realismo", "opcion", "«realista» añade poros, trabéculas, fascias y periostio", default="basico",
          options=("basico", "realista")),
    Param("fractura", "objeto", "la fractura; «ninguna» para quitarla", types=("fractura",), auto="ninguna"),
    Param("ancho", "cantidad", "longitud de hueso que se simula (corte longitudinal o vacío)", "mm", low=2.0,
          high=500.0, auto="40 mm; en un corte transversal, el de la anatomía"),
    Param("profundidad", "cantidad", "profundidad que se simula", "mm", low=2.0, high=500.0,
          auto="toda la extremidad; 40 mm si está vacío"),
    Param("piel", "cantidad", "grosor de la piel", "mm", low=0.1, high=10.0, auto="el de la anatomía"),
    Param("grasa", "cantidad", "grosor de la grasa bajo la piel", "mm", low=0.0, high=120.0,
          auto="el de la anatomía"),
    Param("musculo", "cantidad", "grosor del músculo sobre el hueso (longitudinal)", "mm", low=0.0, high=150.0,
          auto="el de la anatomía"),
    Param("cortical", "cantidad", "grosor de la pared del hueso", "mm", low=0.2, high=20.0,
          auto="el de la anatomía"),
    Param("medula", "cantidad", "diámetro de la cavidad medular (longitudinal)", "mm", low=0.5, high=80.0,
          auto="el de la anatomía", advanced=True),
    Param("gel", "cantidad", "gel entre la sonda y la piel (longitudinal)", "mm", low=0.5, high=50.0,
          auto="3 mm", advanced=True),
    Param("inclinacion", "cantidad", "inclinación del hueso respecto a la sonda (longitudinal)", "grados",
          default=0.0, low=-30.0, high=30.0, advanced=True),
    Param("relleno", "material", "de qué está hecho un cuerpo «vacio»", default=MATERIALS["agua"]),
    Param("resolucion", "cantidad", "tamaño de celda; mejor dejar que cada simulación elija el suyo", "mm", low=0.005,
          high=5.0, auto="la que necesite cada simulación", advanced=True),
    Param("semilla", "entero", "variante anatómica: la misma semilla da siempre el mismo cuerpo", default=0, low=0,
          high=2**31),
], example="""cuerpo pierna_rota {
  anatomia: tibia
  complexion: sobrepeso
  fractura { tipo: desplazada, escalon: 1 mm }
}""", properties={
    "hueso": "profundidad de la superficie del hueso", "endostio": "profundidad a la que empieza la médula",
    "hueso_lejano": "profundidad a la que acaba el hueso", "tamano": "[ancho, profundidad]",
    "intacto": "el mismo cuerpo sin la fractura"},
    children=tuple(Child(s, "forma que se pinta encima, en el orden en que aparece") for s in SHAPES),
    notes="Las coordenadas son [x, z]: x = 0 es el centro y z es la profundidad desde la sonda. En un corte "
          "transversal el centro de la extremidad es [0, 0] y la sonda queda arriba, en z negativa.")
def _build_body(args: Args, ctx, name):
    cross_or_empty = args["anatomia"] in ("pierna",) or args["corte"] == "transversal"
    if cross_or_empty and args["anatomia"] != "vacio":
        for p in ("ancho", "profundidad"):
            if args.given(p):
                raise SceneError(f"«{p}» no se puede fijar en un corte transversal: lo marca la anatomía", param=p)
    if args["anatomia"] != "vacio" and args.given("relleno"):
        raise SceneError("«relleno» es para un cuerpo «vacio»", param="relleno")
    return Body(args)


# --------------------------------------------------------------------------
# Segmento 3D
# --------------------------------------------------------------------------
class Segment(SceneObject):
    """Tramo de extremidad en tres dimensiones: x a lo largo del hueso, y lateral y z en profundidad."""

    def __init__(self, args: Args):
        super().__init__("segmento_3d", args)
        self.dx = args["resolucion"] * MM
        layers = {field_name: args[name] * MM for name, field_name in
                  (("musculo", "muscle"), ("piel", "skin"), ("grasa", "fat"), ("cortical", "cortex"))
                  if args[name] is not None}
        self.spec = LegSegmentSpec(args["hueso"], background="air", **layers).resolved()
        self.broken = bool(args["hueco"])

    @property
    def cells(self) -> int:
        side = 2 * (self.spec.leg_radius + 2e-3)
        return int(self.args["longitud"] * MM * side * side / self.dx**3)

    @cached_property
    def volume(self) -> Phantom3D:
        return self.drawn(self.dx)

    def drawn(self, dx: float, outside: str = "air") -> Phantom3D:
        """El segmento en celdas de ``dx``, rodeado de aire o de agua."""
        a = self.args
        fracture = None
        if self.broken:
            fracture = TransverseFracture3D(a["hueco"] * MM, a["posicion"] * MM, a["arco"], a["giro"])
        ph = leg_segment(replace(self.spec, background=outside), fracture, a["longitud"] * MM, dx)
        # El origen de profundidades es el eje del hueso, como en los cuerpos de corte transversal
        grid = replace(ph.grid, z0=ph.grid.z0 - ph.meta["axis_depth"])
        return Phantom3D(grid, ph.labels, {"fracture": ph.fracture_mask}, ph.meta)

    def cut(self, plane: str, at: float) -> tuple[Phantom, tuple[str, str]]:
        """Corte ``transversal`` en x = ``at`` o ``longitudinal`` en y = ``at`` (m), y los nombres de sus ejes."""
        if plane == "transversal":
            return self.volume.slice_x(at), ("lateral y", "profundidad z")
        return self.volume.slice_y(at), ("x", "profundidad z")

    def views(self) -> list:
        out = []
        for plane, at in (("longitudinal", 0.0), ("transversal", self.args["posicion"] * MM)):
            ph, axes = self.cut(plane, at)
            out.append(BodyView(f"{self.label}: corte {plane}", ph, outlines(ph), axes=axes))
        return out

    @property
    def x_range(self) -> tuple[float, float]:
        half = 0.5 * self.args["longitud"] * MM
        return -half, half

    @property
    def center(self) -> tuple[float, float, float]:
        return self.args["posicion"] * MM, 0.0, 0.0

    def prop_intacto(self) -> "Segment":
        if not self.broken:
            return self
        other = Segment(Args({**self.args.explicit, "hueco": 0.0}, self.args._defaults, self.args.children))
        other.name = f"{self.label} sin fractura"
        return other


@component("segmento_3d", "Anatomía", "Tramo de una extremidad en tres dimensiones, con un hueso tubular.", [
    Param("hueso", "opcion", "de dónde salen el radio, la cortical, la grasa y la piel", default="tibia",
          options=tuple(TUBE_BONES)),
    Param("longitud", "cantidad", "longitud de hueso", "mm", default=30.0, low=4.0, high=300.0),
    Param("hueco", "cantidad", "anchura de una fractura transversal", "mm", low=0.0, high=20.0, auto="sin fractura"),
    Param("posicion", "cantidad", "coordenada x de la fractura", "mm", default=0.0),
    Param("arco", "cantidad", "parte del contorno que rompe: 360 es completa y menos, incompleta", "grados",
          default=360.0, low=5.0, high=360.0),
    Param("giro", "cantidad", "hacia dónde mira una fractura incompleta (0 = arriba, 90 = hacia y positiva)", "grados",
          default=0.0),
    Param("musculo", "cantidad", "grosor del músculo alrededor del hueso", "mm", default=2.0, low=0.5, high=80.0),
    Param("grasa", "cantidad", "grosor de la grasa", "mm", low=0.1, high=80.0, auto="el de la anatomía"),
    Param("piel", "cantidad", "grosor de la piel", "mm", low=0.1, high=10.0, auto="el de la anatomía"),
    Param("cortical", "cantidad", "grosor de la pared del hueso", "mm", low=0.2, high=15.0, auto="el del hueso"),
    Param("resolucion", "cantidad", "lado de las celdas", "mm", default=0.3, low=0.05, high=2.0, advanced=True),
], example="segmento_3d tramo { hueso: tibia, hueco: 1 mm, arco: 150 grados, giro: 90 grados }", properties={
    "intacto": "el mismo segmento sin la fractura"},
    notes="Es un tubo con capas concéntricas: sirve para ver una fractura que rompe sólo un lado del hueso, algo que "
          "un corte no puede representar. Más allá de los extremos se supone que la extremidad sigue igual.")
def _build_segment(args: Args, ctx, name):
    if args["hueco"]:
        if args["hueco"] < args["resolucion"]:
            raise SceneError("la fractura es más estrecha que una celda y no se dibujaría", param="hueco",
                             hint=f"Baja «resolucion» a {args['hueco'] / 2:.2g} mm.")
        if abs(args["posicion"]) > args["longitud"] / 2:
            raise SceneError("la fractura queda fuera del segmento", param="posicion",
                             hint=f"x va de {-args['longitud'] / 2:g} a {args['longitud'] / 2:g} mm.")
    try:
        out = Segment(args)
    except ValueError as e:  # cortical más gruesa que el hueso
        raise SceneError(str(e), param="cortical") from None
    if out.cells > MAX_CELLS:
        raise SceneError(f"el segmento tendría {out.cells / 1e6:.0f} millones de celdas", param="longitud",
                         hint="Acórtalo o sube «resolucion».")
    return out
