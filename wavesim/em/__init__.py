"""Ondas electromagnéticas en todo el espectro: Maxwell FDTD, óptica, rayos X/gamma."""

from . import (
    spectrum, xray, optics, montecarlo, projection, quasistatic, analytic, bessel, subpixel, eit, fanbeam,
    xray_phantoms, xray_scatter, xray_detector, conebeam,
)
from .fdtd_tm import EMResult, MaxwellTMSolver, recommended_dx, simulate_em_plane_wave
from .fdtd_te import MaxwellTESolver, TEResult, simulate_em_plane_wave_te
from .fdtd_dispersive import BroadbandEMResult, BroadbandMaxwellTMSolver, wideband_pulse
from .fdtd_te_dispersive import BroadbandMaxwellTESolver, BroadbandTEResult
from .quasistatic import (
    ContactModel, EITResult, Electrodes, QuasiStaticSolver, Sensitivity, adjacent_protocol, reconstruct_difference,
    build_contact, ring_electrodes, sensitivity_matrix, simulate_eit, surface_electrodes,
)

__all__ = [
    "spectrum", "xray", "optics", "montecarlo", "projection", "quasistatic", "analytic", "bessel", "subpixel", "eit",
    "fanbeam", "conebeam", "xray_phantoms", "xray_scatter", "xray_detector",
    "EMResult", "MaxwellTMSolver", "recommended_dx", "BroadbandEMResult", "BroadbandMaxwellTMSolver",
    "MaxwellTESolver", "TEResult", "simulate_em_plane_wave_te",
    "wideband_pulse",
    "simulate_em_plane_wave", "ContactModel", "build_contact", "EITResult", "Electrodes", "QuasiStaticSolver",
    "Sensitivity", "adjacent_protocol",
    "reconstruct_difference", "ring_electrodes", "sensitivity_matrix", "simulate_eit", "surface_electrodes",
]
