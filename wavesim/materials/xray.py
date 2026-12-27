"""Atenuación de rayos X y gamma en los tejidos (10 keV - 10 MeV).

A estas energías la longitud de onda es de 1e-4 a 0.1 nm: no tiene sentido
resolver la onda en una malla. La física relevante es la atenuación a lo largo
de rayos (Beer-Lambert) por efecto fotoeléctrico, Compton, Rayleigh y
producción de pares, resumida en el coeficiente másico ``mu/rho(E)``.

El coeficiente de cada material es la suma de los de sus elementos, con los
datos atómicos de ``particles.atoms`` (xraylib) y las composiciones de abajo: el
haz primario, la radiación dispersa y el transporte de partículas usan los
mismos números. Frente a las tablas del NIST (SRD 126) sale a menos de un
0.4 % entre 10 keV y 1 MeV (``tests/test_materials.py``).
"""

from __future__ import annotations

import numpy as np

#: Intervalo de energías que se admite (keV).
ENERGY_RANGE_KEV = (10.0, 10000.0)

_SYMBOLS = """H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y
Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au
Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U"""
ATOMIC_NUMBER = {symbol: z for z, symbol in enumerate(_SYMBOLS.split(), start=1)}

# Composición elemental en % de masa (ICRU-44; médula: Woodard & White 1986;
# fascia y periostio: "tejido conectivo" de ICRU-44; callo blando: "cartílago"). Los órganos del cuerpo entero son los
# de la base de materiales de GATE (github.com/OpenGATE/Gate, ``GateMaterials.db``), que recoge los de ICRU-44; diente,
# cristalino, orina, bilis y tiroides (sin su 0.1 % de yodo), de memoria.
COMPOSITION: dict[str, dict[str, float]] = {
    "water": {"H": 11.19, "O": 88.81},
    "air": {"C": 0.0124, "N": 75.5267, "O": 23.1781, "Ar": 1.2827},
    "aluminum": {"Al": 100.0}, "copper": {"Cu": 100.0}, "tungsten": {"W": 100.0},
    "muscle": {"H": 10.2, "C": 14.3, "N": 3.4, "O": 71.0, "Na": 0.1, "P": 0.2, "S": 0.3, "Cl": 0.1, "K": 0.4},
    "cortical_bone": {"H": 3.4, "C": 15.5, "N": 4.2, "O": 43.5, "Na": 0.1, "Mg": 0.2, "P": 10.3, "S": 0.3, "Ca": 22.5},
    "fat": {"H": 11.4, "C": 59.8, "N": 0.7, "O": 27.8, "Na": 0.1, "S": 0.1, "Cl": 0.1},
    "skin": {"H": 10.0, "C": 20.4, "N": 4.2, "O": 64.5, "Na": 0.2, "P": 0.1, "S": 0.2, "Cl": 0.3, "K": 0.1},
    "blood": {"H": 10.2, "C": 11.0, "N": 3.3, "O": 74.5, "Na": 0.1, "P": 0.1, "S": 0.2, "Cl": 0.3, "K": 0.2, "Fe": 0.1},
    "marrow": {"H": 11.5, "C": 64.4, "N": 0.7, "O": 23.1, "Na": 0.1, "S": 0.1, "Cl": 0.1},
    "fascia": {"H": 9.4, "C": 20.7, "N": 6.2, "O": 62.2, "Na": 0.6, "S": 0.6, "Cl": 0.3},
    "soft_callus": {"H": 9.6, "C": 9.9, "N": 2.2, "O": 74.4, "Na": 0.5, "P": 2.2, "S": 0.9, "Cl": 0.3},
    "lung": {"H": 10.3, "C": 10.5, "N": 3.1, "O": 74.9, "Na": 0.2, "P": 0.2, "S": 0.3, "Cl": 0.3, "K": 0.2},
    "liver": {"H": 10.2, "C": 13.9, "N": 3.0, "O": 71.6, "Na": 0.2, "P": 0.3, "S": 0.3, "Cl": 0.2, "K": 0.3},
    "kidney": {"H": 10.3, "C": 13.2, "N": 3.0, "O": 72.4, "Na": 0.2, "P": 0.2, "S": 0.2, "Cl": 0.2, "K": 0.2,
               "Ca": 0.1},
    "spleen": {"H": 10.3, "C": 11.3, "N": 3.2, "O": 74.1, "Na": 0.1, "P": 0.3, "S": 0.2, "Cl": 0.2, "K": 0.3},
    "pancreas": {"H": 10.6, "C": 16.9, "N": 2.2, "O": 69.4, "Na": 0.2, "P": 0.2, "S": 0.1, "Cl": 0.2, "K": 0.2},
    "heart": {"H": 10.4, "C": 13.9, "N": 2.9, "O": 71.8, "Na": 0.1, "P": 0.2, "S": 0.2, "Cl": 0.2, "K": 0.3},
    "gut_wall": {"H": 10.6, "C": 11.5, "N": 2.2, "O": 75.1, "Na": 0.1, "P": 0.1, "S": 0.1, "Cl": 0.2, "K": 0.1},
    "gray_matter": {"H": 10.7, "C": 9.5, "N": 1.8, "O": 76.7, "Na": 0.2, "P": 0.3, "S": 0.2, "Cl": 0.3, "K": 0.3},
    "white_matter": {"H": 10.6, "C": 19.4, "N": 2.5, "O": 66.1, "Na": 0.2, "P": 0.4, "S": 0.2, "Cl": 0.3, "K": 0.3},
    "csf": {"H": 11.1, "O": 88.0, "Na": 0.5, "Cl": 0.4},
    "tooth": {"H": 2.2, "C": 9.5, "N": 2.9, "O": 42.1, "Mg": 0.7, "P": 13.7, "Ca": 28.9},
    "lens": {"H": 9.6, "C": 19.5, "N": 5.7, "O": 64.6, "Na": 0.1, "P": 0.1, "S": 0.3, "Cl": 0.1},
    "urine": {"H": 11.0, "C": 0.5, "N": 1.0, "O": 86.2, "Na": 0.4, "P": 0.1, "Cl": 0.6, "K": 0.2},
    "bile": {"H": 10.8, "C": 6.1, "N": 0.1, "O": 82.2, "Na": 0.4, "Cl": 0.4},
    "gland": {"H": 10.4, "C": 11.9, "N": 2.4, "O": 74.6, "Na": 0.2, "P": 0.1, "S": 0.1, "Cl": 0.2, "K": 0.1},
}

# Densidad másica en g/cm³ (ICRU-44 / IT'IS)
DENSITY_G_CM3: dict[str, float] = {
    "water": 1.0, "air": 0.0012, "skin": 1.09, "fat": 0.95, "muscle": 1.05, "blood": 1.06,
    "cortical_bone": 1.92, "marrow": 0.98, "aluminum": 2.699, "fascia": 1.12,
    "soft_callus": 1.10, "lung": 0.39, "liver": 1.06, "kidney": 1.05, "spleen": 1.06, "pancreas": 1.04, "heart": 1.05,
    "gut_wall": 1.03, "gray_matter": 1.04, "white_matter": 1.04, "csf": 1.007, "tooth": 2.18, "lens": 1.07,
    "urine": 1.02, "bile": 1.03, "gland": 1.05,
    "copper": 8.96, "tungsten": 19.3,
}

# Tejidos definidos como mezcla por volumen de otros (fracciones de volumen).
VOLUME_MIXTURES: dict[str, tuple[tuple[str, float], ...]] = {
    "trabecular_bone": (("cortical_bone", 0.2), ("marrow", 0.8)),  # BV/TV ≈ 20 %
    "hematoma": (("blood", 1.0),),
    "edema": (("marrow", 0.6), ("blood", 0.4)),
    "periosteum": (("fascia", 1.0),),
    "cartilage": (("soft_callus", 1.0),),
    "nerve": (("white_matter", 1.0),),
    "vitreous": (("csf", 1.0),),
    "gut_content": (("water", 0.85), ("fat", 0.15)),
}

# Kerma en aire: coeficiente másico de absorción de energía mu_en/rho (NIST SRD 126, aire seco)
_AIR_EN_KEV = np.array([10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300], dtype=float)
_AIR_EN = np.array([4.742, 1.334, 0.5389, 0.1537, 0.06833, 0.04098, 0.03041, 0.02407, 0.02325, 0.02496, 0.02672,
                    0.02872])


def air_mass_energy_absorption(energy_kev) -> np.ndarray:
    """``mu_en/rho`` del aire (cm²/g), para ponderar el espectro en kerma en aire (10-300 keV)."""
    e = np.asarray(energy_kev, dtype=float)
    return np.exp(np.interp(np.log(np.clip(e, _AIR_EN_KEV[0], _AIR_EN_KEV[-1])), np.log(_AIR_EN_KEV),
                            np.log(_AIR_EN)))


def mass_attenuation(composition: dict[str, float], energy_kev) -> dict[str, np.ndarray]:
    """``mu/rho`` (cm²/g) por proceso y ``total`` de una composición en % de masa."""
    from ..particles.atoms import element_attenuation  # aquí: ese módulo toma de éste las composiciones

    e = np.asarray(energy_kev, dtype=float)
    if np.any((e < ENERGY_RANGE_KEV[0]) | (e > ENERGY_RANGE_KEV[1])):
        raise ValueError("Energía fuera del rango tabulado (10 keV - 10 MeV)")
    whole = sum(composition.values())
    parts = [(w / whole, element_attenuation(ATOMIC_NUMBER[s], e * 1e-3)) for s, w in composition.items()]
    return {name: sum(w * p[name] for w, p in parts) for name in parts[0][1]}


def linear_attenuation(key: str, energy_kev) -> np.ndarray:
    """Coeficiente de atenuación lineal ``mu`` en 1/m de un tejido o de un material de filtración."""
    if key in VOLUME_MIXTURES:
        return sum(frac * linear_attenuation(k, energy_kev) for k, frac in VOLUME_MIXTURES[key])
    total = mass_attenuation(COMPOSITION[key], energy_kev)["total"]
    return total * DENSITY_G_CM3[key] * 100.0  # cm²/g · g/cm³ = 1/cm → 1/m


def hounsfield(mu: np.ndarray, mu_water: float, mu_air: float = 0.0) -> np.ndarray:
    """Convierte coeficientes de atenuación a unidades Hounsfield (HU)."""
    return 1000.0 * (mu - mu_water) / (mu_water - mu_air)
