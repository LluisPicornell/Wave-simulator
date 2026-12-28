"""Transporte de partículas en 3D: fotones, electrones, positrones y protones, y la dosis que dejan."""

from .dose import DoseResult, decays, precision_for, simulate_dose
from .nuclides import NUCLIDES, Radionuclide, beta_spectrum, radionuclide
from .planning import Goal, eqd2, optimize_beams
from .sources import (FILTERS, Beam, EnergySpectrum, MultiBeam, OrganSource, PointSource, Segment, conform,
                      from_tube, gantry, linac_spectrum, region_mask, shield, spread_out_peak)
from .tables import Precision

__all__ = ["FILTERS", "NUCLIDES", "Beam", "DoseResult", "EnergySpectrum", "Goal", "MultiBeam", "OrganSource",
           "PointSource", "Precision", "Radionuclide", "Segment", "beta_spectrum", "conform", "decays", "eqd2",
           "from_tube", "gantry", "linac_spectrum", "optimize_beams", "precision_for", "radionuclide", "region_mask",
           "shield", "simulate_dose", "spread_out_peak"]
