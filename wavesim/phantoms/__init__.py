"""Fantomas digitales de extremidades (con y sin fractura) y del cuerpo entero en 3D."""

from .phantom import Phantom, TISSUE_INDEX
from .limb import (
    Fracture, LimbSpec, PRESETS, longitudinal_limb,
    RingFracture, BoneSpec, CrossSectionSpec, CROSS_PRESETS, cross_section_limb,
    FRACTURE_KINDS, CORTICAL_FRACTURE_KINDS, INTERNAL_FRACTURE_KINDS, RING_FRACTURE_KINDS,
    random_fracture, random_ring_fracture, random_limb_spec, with_healing,
    BodyType, BODY_TYPES, with_body_type, random_body_type,
)
from .body3d import REGIONS, BodyFracture, BodyPhantom, body_phantom
from .realism import (
    RealismSpec, REALISM_PRESETS, CorticalPorosity, TrabecularNetwork, FractalRoughness, SoftTissueStructure,
)

__all__ = [
    "Phantom", "TISSUE_INDEX", "Fracture", "LimbSpec", "PRESETS", "longitudinal_limb",
    "RingFracture", "BoneSpec", "CrossSectionSpec", "CROSS_PRESETS", "cross_section_limb",
    "FRACTURE_KINDS", "CORTICAL_FRACTURE_KINDS", "INTERNAL_FRACTURE_KINDS", "RING_FRACTURE_KINDS",
    "random_fracture", "random_ring_fracture", "random_limb_spec", "with_healing",
    "BodyType", "BODY_TYPES", "with_body_type", "random_body_type",
    "RealismSpec", "REALISM_PRESETS", "CorticalPorosity", "TrabecularNetwork", "FractalRoughness",
    "SoftTissueStructure", "REGIONS", "BodyFracture", "BodyPhantom", "body_phantom",
]
