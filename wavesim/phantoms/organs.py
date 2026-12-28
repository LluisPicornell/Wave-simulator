"""Órganos del cuerpo entero (``phantoms.body3d``) y el tejido con el que se simula cada uno.

El atlas guarda un número por órgano: la posición en ``ORGANS``. Un órgano nuevo se añade al final, para no cambiar el
significado de los atlas ya guardados.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..materials import xray


@dataclass(frozen=True)
class Organ:
    key: str
    name: str
    tissue: str  # clave de ``materials.TISSUES``
    in_atlas: bool = True  # falso si no viene en el atlas y hay que añadirlo (la mama)


ORGANS: tuple[Organ, ...] = (
    Organ("outside", "exterior", "air"),
    Organ("skin", "piel", "skin"),
    Organ("fat", "grasa", "fat"),
    Organ("muscle", "músculo", "muscle"),
    Organ("cortical_bone", "hueso cortical", "cortical_bone"),
    Organ("spongiosa", "hueso esponjoso", "trabecular_bone"),
    Organ("marrow", "cavidad medular", "marrow"),
    Organ("cartilage", "cartílago y discos", "cartilage"),
    Organ("tooth", "dientes", "tooth"),
    Organ("ligament", "tendones y ligamentos", "fascia"),
    Organ("artery", "arterias", "blood"),
    Organ("vein", "venas", "blood"),
    Organ("heart_blood", "sangre del corazón", "blood"),
    Organ("heart", "corazón (pared)", "heart"),
    Organ("lung", "pulmón", "lung"),
    Organ("airway", "vías respiratorias", "air"),
    Organ("liver", "hígado", "liver"),
    Organ("gallbladder", "vesícula y vías biliares", "bile"),
    Organ("spleen", "bazo", "spleen"),
    Organ("pancreas", "páncreas", "pancreas"),
    Organ("kidney", "riñón", "kidney"),
    Organ("adrenal", "glándula suprarrenal", "gland"),
    Organ("ureter", "uréter y uretra", "gut_wall"),
    Organ("esophagus", "esófago", "gut_wall"),
    Organ("stomach", "estómago (pared)", "gut_wall"),
    Organ("stomach_content", "contenido del estómago", "gut_content"),
    Organ("small_intestine", "intestino delgado (pared)", "gut_wall"),
    Organ("small_intestine_content", "contenido del intestino delgado", "gut_content"),
    Organ("colon", "colon y recto (pared)", "gut_wall"),
    Organ("colon_content", "contenido del colon", "gut_content"),
    Organ("bladder", "vejiga (pared)", "gut_wall"),
    Organ("urine", "orina", "urine"),
    Organ("prostate", "próstata y vesículas seminales", "gland"),
    Organ("testis", "testículo", "gland"),
    Organ("penis", "pene", "muscle"),
    Organ("gray_matter", "sustancia gris", "gray_matter"),
    Organ("white_matter", "sustancia blanca", "white_matter"),
    Organ("cerebellum", "cerebelo", "gray_matter"),
    Organ("brainstem", "tronco del encéfalo", "white_matter"),
    Organ("spinal_cord", "médula espinal", "nerve"),
    Organ("csf", "líquido cefalorraquídeo", "csf"),
    Organ("eye", "ojo", "vitreous"),
    Organ("lens", "cristalino", "lens"),
    Organ("nerve", "nervios", "nerve"),
    Organ("thyroid", "tiroides", "gland"),
    Organ("thymus", "timo", "fat"),
    Organ("salivary_gland", "glándulas salivales y lagrimales", "gland"),
    Organ("tongue", "lengua y paladar", "muscle"),
    Organ("pituitary", "hipófisis y epífisis", "gland"),
    Organ("breast", "mama (glándula)", "gland", False),  # la pone ``build.add_breasts``
    Organ("uterus", "útero", "muscle", False),  # éste y el ovario los pone ``build.make_female``
    Organ("ovary", "ovario", "gland", False),
)

#: Clave del órgano -> número en el atlas.
ORGAN_INDEX: dict[str, int] = {o.key: i for i, o in enumerate(ORGANS)}


def density(tissue: str) -> float:
    """Densidad de un tejido en kg/m³, la de los rayos X; las mezclas, por volumen."""
    if tissue in xray.VOLUME_MIXTURES:
        return sum(f * density(k) for k, f in xray.VOLUME_MIXTURES[tissue])
    return 1000.0 * xray.DENSITY_G_CM3[tissue]


def organ_density(key: str) -> float:
    """Densidad en kg/m³ del tejido con el que se simula un órgano."""
    return density(ORGANS[ORGAN_INDEX[key]].tissue)
