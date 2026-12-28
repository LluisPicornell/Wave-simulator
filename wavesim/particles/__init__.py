"""Transporte de partículas en 3D: fotones, electrones, positrones y protones, y la dosis que dejan."""

from .dose import DoseResult, decays, precision_for, simulate_dose
from .nuclides import NUCLIDES, Radionuclide, beta_spectrum, radionuclide
from .sources import (FILTERS, Beam, EnergySpectrum, MultiBeam, OrganSource, PointSource, conform, from_tube,
                      gantry, linac_spectrum, region_mask, spread_out_peak)
from .tables import Precision

__all__ = ["FILTERS", "NUCLIDES", "Beam", "DoseResult", "EnergySpectrum", "MultiBeam", "OrganSource", "PointSource",
           "Precision", "Radionuclide", "beta_spectrum", "conform", "decays", "from_tube", "gantry",
           "linac_spectrum", "precision_for", "radionuclide", "region_mask", "simulate_dose", "spread_out_peak"]
