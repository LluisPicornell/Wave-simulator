"""Transporte de partículas en 3D: fotones, electrones, positrones y protones, y la dosis que dejan."""

from .dose import DoseResult, decays, precision_for, simulate_dose
from .nuclides import NUCLIDES, Radionuclide, beta_spectrum, radionuclide
from .sources import Beam, EnergySpectrum, OrganSource, PointSource, from_tube, linac_spectrum
from .tables import Precision

__all__ = ["NUCLIDES", "Beam", "DoseResult", "EnergySpectrum", "OrganSource", "PointSource", "Precision",
           "Radionuclide", "beta_spectrum", "decays", "from_tube", "linac_spectrum", "precision_for", "radionuclide",
           "simulate_dose"]
