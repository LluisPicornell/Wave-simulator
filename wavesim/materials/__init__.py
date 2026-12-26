"""Biblioteca de tejidos humanos y sus propiedades físicas por modalidad."""

from .tissues import TISSUES, TissueInfo, tissue_keys
from .acoustic import ACOUSTIC, AcousticProps, reflection_coefficient, intensity_transmission
from . import dielectric, dispersive, xray, optical, mri
from .custom import register_material

__all__ = [
    "TISSUES", "TissueInfo", "tissue_keys", "ACOUSTIC", "AcousticProps",
    "reflection_coefficient", "intensity_transmission", "dielectric", "dispersive", "xray", "optical", "mri",
    "register_material",
]
