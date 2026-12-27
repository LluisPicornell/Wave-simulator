"""Radionúclidos de uso médico: lo que emite cada desintegración.

Energías (MeV) e intensidades (por desintegración) redondeadas de los esquemas de ENSDF e ICRP 107. Están las emisiones
que llevan casi toda la energía. Quedan fuera las rayas de menos del 1 % y los electrones Auger y rayos X de menos de
unos 10 keV, que no salen de la célula.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .atoms import ALPHA, MEC2


@dataclass(frozen=True)
class Beta:
    """Rama beta: energía máxima (MeV), intensidad y si es una transición única prohibida, de espectro más duro."""

    end_point: float
    intensity: float
    positron: bool = False
    unique: bool = False


@dataclass(frozen=True)
class Radionuclide:
    name: str
    z: int  # del núcleo hijo
    half_life: float  # s
    photons: tuple[tuple[float, float], ...] = ()
    electrons: tuple[tuple[float, float], ...] = ()
    betas: tuple[Beta, ...] = ()
    #: en cápsula (braquiterapia, aceleradores de cobalto): los electrones no salen de ella
    sealed: bool = False

    @property
    def decay_constant(self) -> float:
        return np.log(2.0) / self.half_life

    def mean_energy(self) -> float:
        """Energía (MeV) que sale por desintegración, sin contar los neutrinos."""
        total = sum(e * i for e, i in self.photons)
        if not self.sealed:
            total += sum(e * i for e, i in self.electrons)
            for b in self.betas:
                e, p = beta_spectrum(b, self.z)
                total += b.intensity * float((e * p).sum())
                total += 2.0 * MEC2 * b.intensity * b.positron
        return total


def beta_spectrum(beta: Beta, z: int, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """``(energía, probabilidad)`` de una rama: forma de Fermi con el campo de Coulomb del núcleo hijo ``z``."""
    e = (np.arange(n) + 0.5) * beta.end_point / n
    p = np.sqrt(e * (e + 2.0 * MEC2))
    charge = -z if beta.positron else z
    eta = 2.0 * np.pi * ALPHA * charge * (e + MEC2) / p
    fermi = eta / -np.expm1(-eta)
    left = beta.end_point - e
    density = p * (e + MEC2) * left ** 2 * fermi
    # corrección relativista del campo (Bethe y Bacher, 1936)
    relativistic = (e / MEC2 + 1.0) ** 2 * (1.0 + 4.0 * (ALPHA * z) ** 2) - 1.0
    density = density * relativistic ** (np.sqrt(1.0 - (ALPHA * z) ** 2) - 1.0)
    if beta.unique:
        density = density * (p ** 2 + left ** 2)
    return e, density / density.sum()


_MIN, _H, _D, _Y = 60.0, 3600.0, 86400.0, 365.25 * 86400.0

NUCLIDES: dict[str, Radionuclide] = {n.name: n for n in (
    # emisores de positrones (los dos fotones de 511 keV salen al frenarse el positrón)
    Radionuclide("C-11", 5, 20.36 * _MIN, betas=(Beta(0.9604, 0.9977, True),)),
    Radionuclide("N-13", 6, 9.967 * _MIN, betas=(Beta(1.1985, 0.9982, True),)),
    Radionuclide("O-15", 7, 122.2, betas=(Beta(1.7320, 0.9989, True),)),
    Radionuclide("F-18", 8, 109.77 * _MIN, betas=(Beta(0.6335, 0.9673, True),)),
    Radionuclide("Cu-64", 28, 12.701 * _H, ((1.3458, 0.0047),), (),
                 (Beta(0.6531, 0.175, True), Beta(0.5787, 0.385))),
    Radionuclide("Ga-68", 30, 67.71 * _MIN, ((1.0774, 0.0322),), (),
                 (Beta(1.8991, 0.8768, True), Beta(0.8217, 0.0119, True))),
    Radionuclide("Rb-82", 36, 76.4, ((0.7765, 0.151),), (), (Beta(3.378, 0.818, True), Beta(2.601, 0.131, True))),
    Radionuclide("Zr-89", 39, 78.41 * _H, ((0.9090, 0.990), (0.0149, 0.39)), (), (Beta(0.902, 0.227, True),)),
    # gammagrafía
    Radionuclide("Tc-99m", 43, 6.0072 * _H, ((0.1405, 0.890), (0.0183, 0.062), (0.0206, 0.012)),
                 ((0.1195, 0.088), (0.1375, 0.0107), (0.0155, 0.021))),
    Radionuclide("I-123", 52, 13.22 * _H, ((0.1590, 0.833), (0.5290, 0.014), (0.0274, 0.706), (0.0311, 0.160)),
                 ((0.1272, 0.136), (0.1541, 0.018), (0.0227, 0.124))),
    Radionuclide("In-111", 48, 2.8047 * _D, ((0.1713, 0.907), (0.2454, 0.941), (0.0231, 0.682), (0.0262, 0.145)),
                 ((0.1446, 0.081), (0.2187, 0.049), (0.1673, 0.011), (0.0193, 0.155))),
    Radionuclide("Tl-201", 80, 72.91 * _H,
                 ((0.1674, 0.100), (0.1353, 0.026), (0.0689, 0.274), (0.0708, 0.467), (0.0803, 0.205)),
                 ((0.0843, 0.154), (0.0522, 0.072), (0.1526, 0.026))),
    # terapia
    Radionuclide("I-131", 54, 8.0252 * _D,
                 ((0.3645, 0.815), (0.6370, 0.0716), (0.2843, 0.0612), (0.0802, 0.0262), (0.7229, 0.0177),
                  (0.0298, 0.039)), ((0.0456, 0.0354), (0.3299, 0.0155)),
                 (Beta(0.6063, 0.896), Beta(0.3338, 0.0723), Beta(0.2479, 0.0208))),
    Radionuclide("Lu-177", 72, 6.647 * _D,
                 ((0.2084, 0.104), (0.1129, 0.062), (0.0554, 0.045), (0.0632, 0.012)),
                 ((0.0476, 0.052), (0.1016, 0.068), (0.1104, 0.0175)),
                 (Beta(0.4983, 0.794), Beta(0.3853, 0.090), Beta(0.1770, 0.116))),
    Radionuclide("Y-90", 40, 64.05 * _H, betas=(Beta(2.2785, 0.9999, unique=True),)),
    Radionuclide("P-32", 16, 14.268 * _D, betas=(Beta(1.7107, 1.0),)),
    Radionuclide("Sr-89", 39, 50.56 * _D, betas=(Beta(1.5009, 0.9999, unique=True),)),
    Radionuclide("Sm-153", 63, 46.28 * _H, ((0.1032, 0.292), (0.0697, 0.047), (0.0413, 0.477), (0.0471, 0.121)),
                 ((0.0547, 0.41), (0.0212, 0.22), (0.0951, 0.066)),
                 (Beta(0.7044, 0.313), Beta(0.6347, 0.494), Beta(0.8075, 0.184))),
    # fuentes encapsuladas
    Radionuclide("Co-60", 28, 5.2711 * _Y, ((1.1732, 0.9985), (1.3325, 0.9998)), sealed=True),
    Radionuclide("Cs-137", 56, 30.08 * _Y, ((0.6617, 0.851), (0.0321, 0.056), (0.0365, 0.013)), sealed=True),
    Radionuclide("Ir-192", 78, 73.829 * _D,
                 ((0.3165, 0.829), (0.4681, 0.478), (0.3085, 0.297), (0.2960, 0.287), (0.6044, 0.082),
                  (0.6125, 0.053), (0.5886, 0.045), (0.2058, 0.033), (0.4846, 0.032), (0.0661, 0.071)), sealed=True),
    Radionuclide("I-125", 52, 59.39 * _D, ((0.0274, 1.141), (0.0311, 0.259), (0.0355, 0.0668)), sealed=True),
)}


def radionuclide(name: str) -> Radionuclide:
    if name not in NUCLIDES:
        raise ValueError(f"radionúclido desconocido '{name}' (hay: {', '.join(NUCLIDES)})")
    return NUCLIDES[name]
