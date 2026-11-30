"""Mapeo de las partes de BodyParts3D (conceptos FMA y nombres) a tejidos de ``wavesim.materials``.

Cada malla elemental se clasifica con la primera regla que la reconoce: primero
por los conceptos compuestos FMA que la incluyen (``isa_element_parts.txt``: "bone
organ" FMA5018, "muscle organ" FMA5022, "region of vascular tree organ"
FMA50722...), y después por palabras clave de su nombre inglés (FMA). Cada regla
da el tejido, el grupo de dibujo, la **prioridad** (en un solapamiento gana la
mayor: un vaso dentro del hígado es sangre, un hueso tapa al músculo que lo
toca) y, para huesos y vías aéreas, una **cáscara**: tejido exterior de grosor
dado alrededor de un interior distinto (cortical y médula o trabecular;
cartílago y aire).

Tejidos nuevos (``lung``, ``brain_grey``...): los añade otro módulo en paralelo.
Mientras no existan en ``TISSUE_INDEX`` se sustituyen por el tejido existente
más parecido de ``TISSUE_FALLBACK`` (tabla única); ``resolve`` lo hace en
tiempo de ejecución, así que en cuanto existan se usan sin tocar nada aquí.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..phantoms.phantom import TISSUE_INDEX

#: Sustituto provisional de cada tejido nuevo mientras no esté en ``wavesim.materials``.
TISSUE_FALLBACK: dict[str, str] = {
    "lung": "air",
    "brain_grey": "muscle",
    "brain_white": "muscle",
    "csf": "water",
    "liver": "muscle",
    "kidney": "muscle",
    "spleen": "muscle",
    "heart": "muscle",
    "stomach": "muscle",
    "intestine": "muscle",
    "bladder": "water",
    "cartilage": "fascia",
    "tendon": "fascia",
    "disc": "fascia",
    "vitreous": "water",
    "lens": "muscle",
    "tooth": "cortical_bone",
    "nerve": "fascia",
    "red_marrow": "marrow",
    "fat_visceral": "fat",
}


def resolve(tissue: str) -> str:
    """Clave de tejido existente: ``tissue`` si ya está en ``TISSUE_INDEX``, si no su sustituto."""
    if tissue in TISSUE_INDEX:
        return tissue
    sub = TISSUE_FALLBACK.get(tissue)
    if sub is None or sub not in TISSUE_INDEX:
        raise KeyError(f"Tejido '{tissue}' desconocido y sin sustituto")
    return sub


@dataclass(frozen=True)
class Shell:
    """Cáscara: ``outer`` de grosor ``thickness`` (m) medido desde la superficie hacia dentro; dentro, ``inner``."""

    outer: str
    thickness: float
    inner: str


@dataclass(frozen=True)
class Rule:
    tissue: str
    group: str
    priority: int
    fma: frozenset[str] = frozenset()
    pattern: str | None = None
    shell: Shell | None = None
    exclude: str | None = None

    def matches(self, name: str, concepts: set[str]) -> bool:
        if self.exclude is not None and re.search(self.exclude, name):
            return False
        if self.fma and self.fma & concepts:
            return True
        return self.pattern is not None and re.search(self.pattern, name) is not None


def _r(tissue, group, priority, pattern=None, fma=(), shell=None, exclude=None) -> Rule:
    return Rule(tissue, group, priority, frozenset(fma), pattern, shell, exclude)


#: Partes que no son tejido (pelo) o que se tratan aparte (la piel define la superficie del cuerpo).
EXCLUDE = re.compile(r"\bhair\b|eyebrow|eyelash")
SKIN = re.compile(r"^skin$")

_BRAIN_CSF = (r"(lateral|third|fourth) ventricle|cerebral aqueduct|interventricular foramen|central canal"
              r"|choroid plexus|interpeduncular fossa")
_VESSEL = (r"arter|\bvein\b|veins\b|\bvenous|aorta|vena cava|\barch\b|sinus|trunk\b|\btrunk of|plexus|vascular"
           r"|anastomosis")
_BONE = (r"\bbone\b|sesamoid|sternum|manubrium|xiphoid|vertebra\b|^atlas$|^axis$|sacrum|coccyx|\brib\b|femur"
         r"|tibia\b|fibula\b|patella\b|humerus|radius\b|\bulna\b|clavicle\b|\bscapula\b|mandible\b|\bmaxilla\b"
         r"|\bvomer\b|\bethmoid\b|phalanx|metacarpal bone|metatarsal bone|calcaneus|\btalus\b|scaphoid\b|lunate\b"
         r"|triquetral\b|pisiform\b|trapezium\b|trapezoid\b|capitate\b|hamate\b|nasal concha")
_ORGAN_EXCL = _VESSEL + r"|nerve|branch|tributary"

#: Reglas en orden: gana la primera que reconoce la parte.
RULES: tuple[Rule, ...] = (
    _r("tooth", "diente", 90, r"tooth", fma=("FMA12516",)),
    _r("disc", "cartilago", 72, r"intervertebral dis", fma=("FMA10446",)),
    _r("cartilage", "cartilago", 70, r"cartilage|epiglottis|external ear|meniscus", fma=("FMA55107", "FMA7538")),
    _r("cortical_bone", "hueso", 80, _BONE, fma=("FMA5018",),
       shell=Shell("cortical_bone", 1.0e-3, "trabecular_bone")),
    _r("liver", "organo", 30, r"hepatovenous segment|lobe of liver|^liver$", exclude=_ORGAN_EXCL),
    _r("bladder", "organo", 31, r"gallbladder|urinary bladder|biliary tree|hepatic duct|cystic duct|bile duct"
       r"|pancreatic duct|duct of caudate lobe"),
    _r("kidney", "organo", 30, r"kidney|adrenal gland|suprarenal gland", exclude=_ORGAN_EXCL),
    _r("spleen", "organo", 30, r"spleen", exclude=_ORGAN_EXCL),
    _r("stomach", "organo", 30, r"stomach", exclude=_ORGAN_EXCL),
    _r("intestine", "organo", 30, r"duodenum|jejunum|ileum|ileocecal|cecum|colon|rectum|appendix|anal canal"
       r"|esophagus|taenia", fma=("FMA14092",), exclude=_ORGAN_EXCL),
    # Sin clave propia: el páncreas se aproxima por el hígado (parénquima glandular blando)
    _r("liver", "organo", 29, r"pancreas", exclude=_ORGAN_EXCL),
    _r("fat_visceral", "organo", 20, r"mesentery|mesocolon|mesoappendix|omentum|lobe of thymus"),
    _r("tendon", "tendon", 65, r"ligament|tendon|retinaculum|aponeuros|iliotibial tract|linea alba|raphe"
       r"|membrane|tentorium|conus elasticus|tarsal plate|tendinous", fma=("FMA21496",)),
    _r("csf", "cerebro", 55, _BRAIN_CSF),
    _r("blood", "corazon", 50, r"cavity of (left|right) (atrium|ventricle)"),
    _r("heart", "corazon", 48, r"wall of (left |right )?(atrium|ventricle)|papillary muscle|cusp of|leaflet of"
       r"|valve"),
    _r("nerve", "nervio", 52, r"nerve|ganglion|chiasm|optic tract", fma=("FMA65132",)),
    _r("blood", "vaso", 50, _VESSEL, fma=("FMA50722",)),
    _r("cartilage", "via_aerea", 45, r"^trachea$|main bronchus", shell=Shell("cartilage", 2.0e-3, "air")),
    _r("lung", "pulmon", 44, r"bronchial tree", fma=("FMA68208",)),
    _r("vitreous", "ojo", 45, r"vitreous|anterior chamber"),
    _r("lens", "ojo", 46, r"\blens\b"),
    _r("tendon", "ojo", 44, r"cornea|sclera"),
    _r("nerve", "ojo", 44, r"retina"),
    _r("blood", "ojo", 43, r"\bchoroid\b"),
    _r("brain_white", "cerebro", 40, r"white matter|corpus callosum|internal capsule|fornix|commissure|stria"
       r"|peduncle|brachium of|lamina terminalis|\bpons\b|medulla oblongata|midbrain|optic radiation",
       fma=("FMA83929",)),
    _r("brain_grey", "cerebro", 42, r"gyrus|\blobe\b|lobule|insula|cerebellum|thalamus|putamen|caudate nucleus"
       r"|globus pallidus|amygdala|hippocampus|nucleus|colliculus|geniculate|mammillary|habenula|tuber cinereum"
       r"|septum of telencephalon|hypothalamus|pineal|pituitary|cuneus", fma=("FMA67242",)),
    _r("muscle", "organo", 15, r"prostate|testis|epididymis|seminal vesicle|deferent duct|penis|glans"
       r"|corpus cavernosum|corpus spongiosum|urethra|ureter|tongue|\blip\b|gingiva|gland|lacrimal|tonsil"
       r"|iris|corona ciliaris|ciliary body"),
    _r("muscle", "musculo", 10, r".", fma=("FMA5022",)),
)


@dataclass(frozen=True)
class BoneSpec:
    """Cortical aproximada de un hueso (m): en la diáfisis y en las epífisis/metáfisis, y el interior de cada zona.

    Valores de orden de magnitud de la anatomía descriptiva, no medidos en este
    sujeto: tibia, peroné, radio, cúbito y fémur son los de ``limb.CROSS_PRESETS``
    (coherentes con ``limb_3d``); el resto, estimaciones redondeadas (±50 %).
    ``long``: hueso largo, con diáfisis en el tramo central del eje
    (``DIAPHYSIS``) con médula amarilla y extremos de hueso trabecular.
    """

    diaphysis: float
    epiphysis: float
    long: bool = False


#: Palabra clave del nombre -> cortical. La primera que aparece en el nombre gana.
BONE_CORTEX: tuple[tuple[str, BoneSpec], ...] = (
    ("femur", BoneSpec(6.0e-3, 1.5e-3, True)),
    ("tibia", BoneSpec(4.0e-3, 1.5e-3, True)),
    ("fibula", BoneSpec(2.0e-3, 1.0e-3, True)),
    ("humerus", BoneSpec(4.0e-3, 1.2e-3, True)),
    ("radius", BoneSpec(2.5e-3, 1.0e-3, True)),
    ("ulna", BoneSpec(2.5e-3, 1.0e-3, True)),
    ("clavicle", BoneSpec(2.0e-3, 1.0e-3, True)),
    ("metacarpal|metatarsal|phalanx", BoneSpec(1.5e-3, 0.6e-3, True)),
    ("frontal bone|parietal bone|occipital bone|temporal bone", BoneSpec(1.8e-3, 1.8e-3)),
    ("mandible", BoneSpec(2.5e-3, 2.5e-3)),
    ("rib", BoneSpec(1.0e-3, 1.0e-3)),
    ("vertebra|atlas|axis|sacrum|coccyx", BoneSpec(0.8e-3, 0.8e-3)),
    ("hip bone|scapula|sternum|manubrium|xiphoid", BoneSpec(1.0e-3, 1.0e-3)),
    ("", BoneSpec(0.8e-3, 0.8e-3)),
)

#: Tramo diafisario de un hueso largo en la coordenada axial normalizada s ∈ [0, 1] y anchura de la transición.
DIAPHYSIS = (0.22, 0.78, 0.10)


def bone_spec(name: str) -> BoneSpec:
    n = name.lower()
    for key, spec in BONE_CORTEX:
        if not key or re.search(key, n):
            return spec
    raise AssertionError("BONE_CORTEX debe terminar en una entrada por defecto")


def classify(name: str, concepts: set[str]) -> Rule | None:
    """Regla de la parte de nombre ``name`` (FMA en inglés) y conceptos compuestos ``concepts``; ``None`` = excluida."""
    n = name.lower().strip()
    if EXCLUDE.search(n) or SKIN.match(n):
        return None
    for rule in RULES:
        if rule.matches(n, concepts):
            return rule
    return RULES[-1]


#: Grasa subcutánea del adulto de peso normal por región (m). Muslo, pierna y antebrazo: los de
#: ``limb.CROSS_PRESETS`` (coherentes con ``limb_3d``); el resto, estimaciones redondeadas de orden de
#: magnitud (no verificadas, ±50 %). Se escala con ``BodyType.fat``.
FAT_BY_REGION: dict[str, float] = {
    "cabeza": 4e-3, "cuello": 5e-3, "torax": 10e-3, "abdomen": 18e-3, "pelvis": 15e-3,
    "brazo": 6e-3, "antebrazo": 4e-3, "mano": 2e-3, "muslo": 12e-3, "pierna": 5e-3, "pie": 3e-3,
}

#: Piel generada (m), escalada con ``BodyType.skin``.
SKIN_THICKNESS = 1.5e-3

__all__ = ["TISSUE_FALLBACK", "resolve", "Shell", "Rule", "RULES", "classify", "BoneSpec", "BONE_CORTEX",
           "bone_spec", "DIAPHYSIS", "FAT_BY_REGION", "SKIN_THICKNESS"]
