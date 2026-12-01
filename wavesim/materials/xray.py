"""Atenuación de rayos X y gamma en los tejidos (10 keV - 10 MeV).

A estas energías la longitud de onda es de 1e-4 a 0.1 nm: no tiene sentido
resolver la onda en una malla. La física relevante es la atenuación a lo largo
de rayos (Beer-Lambert) por efecto fotoeléctrico, Compton, Rayleigh y
producción de pares, resumida en el coeficiente másico ``mu/rho(E)``.

Tablas (cm²/g, con dispersión coherente) de J. H. Hubbell & S. M. Seltzer,
NIST Standard Reference Database 126, para agua, aire, aluminio, músculo
esquelético y hueso cortical (composiciones ICRU-44). Transcritas de la tabla
publicada; conviene contrastarlas con la base de datos oficial antes de un uso
cuantitativo.

El resto de tejidos se obtiene con descomposición en base agua+hueso
(Alvarez & Macovski 1976): se igualan la densidad electrónica (Compton) y el
término fotoeléctrico ``sum w_i Z_i^4 / A_i`` del tejido. Con músculo, cuya
tabla se conoce, el método reproduce los valores con un error < 1 %
(ver ``tests/test_materials.py``).
"""

from __future__ import annotations

import numpy as np

ENERGIES_KEV = np.array(
    [10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 600, 800,
     1000, 1250, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000], dtype=float
)

TABLES: dict[str, np.ndarray] = {
    "water": np.array([5.329, 1.673, 0.8096, 0.3756, 0.2683, 0.2269, 0.2059, 0.1837, 0.1707, 0.1505, 0.1370,
                       0.1186, 0.1061, 0.09687, 0.08956, 0.07865, 0.07072, 0.06323, 0.05754, 0.04942, 0.03969,
                       0.03403, 0.03031, 0.02770, 0.02429, 0.02219]),
    "air": np.array([5.120, 1.614, 0.7779, 0.3538, 0.2485, 0.2080, 0.1875, 0.1662, 0.1541, 0.1356, 0.1233,
                     0.1067, 0.09549, 0.08712, 0.08055, 0.07074, 0.06358, 0.05687, 0.05175, 0.04447, 0.03581,
                     0.03079, 0.02751, 0.02522, 0.02225, 0.02045]),
    "aluminum": np.array([26.23, 7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378, 0.1223,
                          0.1042, 0.09276, 0.08445, 0.07802, 0.06841, 0.06146, 0.05496, 0.05006, 0.04324, 0.03541,
                          0.03106, 0.02836, 0.02655, 0.02437, 0.02318]),
    "muscle": np.array([5.356, 1.693, 0.8205, 0.3783, 0.2685, 0.2262, 0.2048, 0.1823, 0.1693, 0.1492, 0.1358,
                        0.1176, 0.1052, 0.09602, 0.08877, 0.07796, 0.07010, 0.06268, 0.05704, 0.04900, 0.03938,
                        0.03379, 0.03012, 0.02754, 0.02418, 0.02211]),
    "cortical_bone": np.array([28.51, 9.032, 4.001, 1.331, 0.6655, 0.4242, 0.3148, 0.2229, 0.1855, 0.1480,
                               0.1309, 0.1113, 0.09908, 0.09022, 0.08332, 0.07308, 0.06566, 0.05871, 0.05346,
                               0.04607, 0.03745, 0.03257, 0.02946, 0.02734, 0.02467, 0.02314]),
}

ATOMIC = {  # Z, masa atómica
    "H": (1, 1.008), "C": (6, 12.011), "N": (7, 14.007), "O": (8, 15.999), "Na": (11, 22.990),
    "Mg": (12, 24.305), "P": (15, 30.974), "S": (16, 32.06), "Cl": (17, 35.45), "K": (19, 39.098),
    "Ca": (20, 40.078), "Fe": (26, 55.845),
}

# Composición elemental en % de masa (ICRU-44; médula: Woodard & White 1986;
# fascia y periostio: "tejido conectivo" de ICRU-44)
COMPOSITION: dict[str, dict[str, float]] = {
    "water": {"H": 11.19, "O": 88.81},
    "muscle": {"H": 10.2, "C": 14.3, "N": 3.4, "O": 71.0, "Na": 0.1, "P": 0.2, "S": 0.3, "Cl": 0.1, "K": 0.4},
    "cortical_bone": {"H": 3.4, "C": 15.5, "N": 4.2, "O": 43.5, "Na": 0.1, "Mg": 0.2, "P": 10.3, "S": 0.3, "Ca": 22.5},
    "fat": {"H": 11.4, "C": 59.8, "N": 0.7, "O": 27.8, "Na": 0.1, "S": 0.1, "Cl": 0.1},
    "skin": {"H": 10.0, "C": 20.4, "N": 4.2, "O": 64.5, "Na": 0.2, "P": 0.1, "S": 0.2, "Cl": 0.3, "K": 0.1},
    "blood": {"H": 10.2, "C": 11.0, "N": 3.3, "O": 74.5, "Na": 0.1, "P": 0.1, "S": 0.2, "Cl": 0.3, "K": 0.2, "Fe": 0.1},
    "marrow": {"H": 11.5, "C": 64.4, "N": 0.7, "O": 23.1, "Na": 0.1, "S": 0.1, "Cl": 0.1},
    "fascia": {"H": 9.4, "C": 20.7, "N": 6.2, "O": 62.2, "Na": 0.6, "S": 0.6, "Cl": 0.3},
}

# Densidad másica en g/cm³ (ICRU-44 / IT'IS)
DENSITY_G_CM3: dict[str, float] = {
    "water": 1.0, "air": 0.0012, "skin": 1.09, "fat": 0.95, "muscle": 1.05, "blood": 1.06,
    "cortical_bone": 1.92, "marrow": 0.98, "aluminum": 2.699, "fascia": 1.12,
}

# Tejidos del cuerpo entero. Composición (% de masa) y densidad. Verificadas contra ICRP 89 (2002) / ICRP 110
# (2009) con la copia de los datos que distribuye PenRed (src/kernel/dataBases/compositions/ICRP_AM): hígado,
# bazo, riñón, corazón, estómago, intestino, vejiga, cartílago, cristalino, diente y nervio (médula espinal) se
# toman de ahí. Cerebro gris/blanco (ICRU 44) y médula roja, LCR, vítreo y pulmón siguen de memoria o estimados
# (ver docs/validacion/tejidos_cuerpo.md). Marcados "est.": composiciones derivadas, no tabuladas.
COMPOSITION.update({
    # pulmón inflado de ICRU 44 (0.26 g/cm³, recordado; ICRP 89 da 0.415 para el pulmón medio con sangre)
    "lung": {"H": 10.3, "C": 10.5, "N": 3.1, "O": 74.9, "Na": 0.2, "P": 0.2, "S": 0.3, "Cl": 0.3, "K": 0.2},
    "brain_grey": {"H": 10.7, "C": 9.5, "N": 1.8, "O": 77.1, "Na": 0.2, "P": 0.3, "S": 0.2, "Cl": 0.3, "K": 0.3},
    "brain_white": {"H": 10.6, "C": 19.4, "N": 2.5, "O": 66.1, "Na": 0.2, "P": 0.4, "S": 0.2, "Cl": 0.3, "K": 0.3},
    # est.: agua con ~0.9 % de sal; ICRU 44 no lista el LCR
    "csf": {"H": 11.1, "O": 88.4, "Na": 0.2, "Cl": 0.3},
    "liver": {"H": 10.2, "C": 13.2, "N": 3.1, "O": 72.3, "Na": 0.2, "P": 0.2, "S": 0.3, "Cl": 0.2, "K": 0.3},
    "kidney": {"H": 10.3, "C": 12.6, "N": 3.1, "O": 72.9, "Na": 0.2, "P": 0.2, "S": 0.2, "Cl": 0.2, "K": 0.2,
               "Ca": 0.1},
    "spleen": {"H": 10.3, "C": 11.2, "N": 3.2, "O": 74.3, "Na": 0.1, "P": 0.2, "S": 0.2, "Cl": 0.2, "K": 0.3},
    "heart": {"H": 10.4, "C": 13.5, "N": 2.9, "O": 72.2, "Na": 0.1, "P": 0.2, "S": 0.2, "Cl": 0.2, "K": 0.3},
    # pared de estómago e intestino delgado de ICRP 110 (idénticas)
    "stomach": {"H": 10.5, "C": 11.4, "N": 2.5, "O": 75.0, "Na": 0.1, "P": 0.1, "S": 0.1, "Cl": 0.2, "K": 0.1},
    "intestine": {"H": 10.5, "C": 11.4, "N": 2.5, "O": 75.0, "Na": 0.1, "P": 0.1, "S": 0.1, "Cl": 0.2, "K": 0.1},
    "bladder": {"H": 10.5, "C": 9.6, "N": 2.6, "O": 76.1, "Na": 0.2, "P": 0.2, "S": 0.2, "Cl": 0.3, "K": 0.3},
    "cartilage": {"H": 9.6, "C": 9.9, "N": 2.2, "O": 74.4, "Na": 0.5, "P": 2.2, "S": 0.9, "Cl": 0.3},
    # "cristalino" de ICRU 44; est.: agua salina para el vítreo
    "vitreous": {"H": 11.1, "O": 88.4, "Na": 0.2, "Cl": 0.3},
    "lens": {"H": 9.6, "C": 19.5, "N": 5.7, "O": 64.6, "Na": 0.1, "P": 0.1, "S": 0.3, "Cl": 0.1},
    # dientes de ICRP 110 (esmalte + dentina; densidad 2.688 g/cm³)
    "tooth": {"H": 2.3, "C": 9.5, "N": 2.9, "O": 42.6, "Mg": 0.7, "P": 13.5, "Ca": 28.5},
    # médula espinal de ICRP 110 (1.031 g/cm³; se mantiene 1.07 para el nervio periférico, rico en mielina)
    "nerve": {"H": 10.5, "C": 25.1, "N": 2.7, "O": 60.7, "Na": 0.1, "P": 0.2, "S": 0.3, "Cl": 0.2, "K": 0.2},
    # médula roja de ICRP 89 / Woodard & White 1986 (la composición de la sangre y la grasa en proporción ~1:1)
    "red_marrow": {"H": 10.5, "C": 41.4, "N": 3.4, "O": 43.9, "Na": 0.1, "P": 0.1, "S": 0.2, "Cl": 0.2, "K": 0.2},
})
DENSITY_G_CM3.update({
    "lung": 0.26, "brain_grey": 1.04, "brain_white": 1.04, "csf": 1.007, "liver": 1.06, "kidney": 1.053,
    "spleen": 1.06, "heart": 1.05, "stomach": 1.04, "intestine": 1.03, "bladder": 1.04, "cartilage": 1.10,
    "vitreous": 1.005, "lens": 1.07, "tooth": 2.688, "nerve": 1.07, "red_marrow": 1.03,
})

# Tejidos definidos como mezcla por volumen de otros (fracciones de volumen).
VOLUME_MIXTURES: dict[str, tuple[tuple[str, float], ...]] = {
    "trabecular_bone": (("cortical_bone", 0.2), ("marrow", 0.8)),  # BV/TV ≈ 20 %
    "hematoma": (("blood", 1.0),),
    "edema": (("marrow", 0.6), ("blood", 0.4)),
    "periosteum": (("fascia", 1.0),),
    # mismos materiales con otro nombre (misma composición y densidad en ICRU 44)
    "tendon": (("fascia", 1.0),),
    "disc": (("cartilage", 1.0),),
    "fat_visceral": (("fat", 1.0),),
    # cartílago del hueso en crecimiento: sin mineral, como el cartílago (ICRU 44)
    "physis": (("cartilage", 1.0),),
    "epiphyseal_cartilage": (("cartilage", 1.0),),
}

_PE_EXPONENT = 4.0

# ---------------------------------------------------------------------------
# Materiales del tubo y de la filtración (cobre, wolframio) y kerma en aire
# ---------------------------------------------------------------------------
# Rejilla propia: el wolframio tiene el borde K en 69.525 keV, que la rejilla de
# los tejidos (10, 15, 20, 30, ...) no puede representar; se repite la energía del
# borde para el salto. VALORES NO VERIFICADOS en esta sesión (la base NIST no era
# accesible): son los de NIST 126 recordados para el cobre y el aire (error esperado
# ~2 %) y una estimación aproximada para el wolframio (error esperado ~10 %, sobre todo
# bajo 20 keV). Sólo afectan a la filtración con Cu y a la autoabsorción en el
# ánodo; los tejidos y el aluminio usan las tablas de arriba.
_EDGE_W_KEV = 69.525
FILTER_ENERGIES_KEV = {
    "copper": np.array([10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300], dtype=float),
    "tungsten": np.array([10, 15, 20, 30, 40, 50, 60, _EDGE_W_KEV - 1e-3, _EDGE_W_KEV + 1e-3, 80, 100, 150, 200,
                          300], dtype=float),
    # kerma en aire: coeficiente másico de absorción de energía mu_en/rho (NIST 126, aire seco)
    "air_en": np.array([10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300], dtype=float),
}
FILTER_TABLES = {
    "copper": np.array([215.9, 73.0, 33.79, 10.92, 4.862, 2.613, 1.651, 0.7618, 0.4586, 0.2233, 0.1555, 0.1089]),
    "tungsten": np.array([110.0, 143.0, 66.0, 22.0, 10.2, 5.6, 3.6, 2.7, 11.4, 7.9, 4.44, 1.6, 0.92, 0.41]),
    "air_en": np.array([4.742, 1.334, 0.5389, 0.1537, 0.06833, 0.04098, 0.03041, 0.02407, 0.02325, 0.02496,
                        0.02672, 0.02872]),
}
DENSITY_G_CM3.update({"copper": 8.96, "tungsten": 19.3})


def filter_attenuation(key: str, energy_kev) -> np.ndarray:
    """``mu`` lineal (1/m) de un material de filtración: aluminio, cobre o wolframio (log-log)."""
    if key == "aluminum":
        return linear_attenuation(key, energy_kev)
    e = np.asarray(energy_kev, dtype=float)
    grid, table = FILTER_ENERGIES_KEV[key], FILTER_TABLES[key]
    if np.any((e < grid[0]) | (e > grid[-1])):
        raise ValueError(f"Energía fuera del rango tabulado de {key} ({grid[0]:.0f}-{grid[-1]:.0f} keV)")
    mu_rho = np.exp(np.interp(np.log(e), np.log(grid), np.log(table)))
    return mu_rho * DENSITY_G_CM3[key] * 100.0


def air_mass_energy_absorption(energy_kev) -> np.ndarray:
    """``mu_en/rho`` del aire (cm²/g), para ponderar el espectro en kerma en aire (10-300 keV)."""
    e = np.asarray(energy_kev, dtype=float)
    grid = FILTER_ENERGIES_KEV["air_en"]
    return np.exp(np.interp(np.log(np.clip(e, grid[0], grid[-1])), np.log(grid), np.log(FILTER_TABLES["air_en"])))


def _descriptors(comp: dict[str, float]) -> np.ndarray:
    total = sum(comp.values())
    ne = sum(w / total * ATOMIC[e][0] / ATOMIC[e][1] for e, w in comp.items())
    pe = sum(w / total * ATOMIC[e][0] ** _PE_EXPONENT / ATOMIC[e][1] for e, w in comp.items())
    return np.array([ne, pe])


def decomposed_mass_attenuation(comp: dict[str, float]) -> np.ndarray:
    """``mu/rho`` (cm²/g) de una composición elemental vía base agua + hueso."""
    basis = np.column_stack([_descriptors(COMPOSITION["water"]), _descriptors(COMPOSITION["cortical_bone"])])
    a, b = np.linalg.solve(basis, _descriptors(comp))
    return a * TABLES["water"] + b * TABLES["cortical_bone"]


def _mass_table(key: str) -> np.ndarray:
    if key in TABLES:
        return TABLES[key]
    return decomposed_mass_attenuation(COMPOSITION[key])


def linear_attenuation(key: str, energy_kev) -> np.ndarray:
    """Coeficiente de atenuación lineal ``mu`` en 1/m (interpolación log-log)."""
    e = np.asarray(energy_kev, dtype=float)
    if np.any((e < ENERGIES_KEV[0]) | (e > ENERGIES_KEV[-1])):
        raise ValueError("Energía fuera del rango tabulado (10 keV - 10 MeV)")
    if key in VOLUME_MIXTURES:
        return sum(frac * linear_attenuation(k, e) for k, frac in VOLUME_MIXTURES[key])
    table = _mass_table(key)
    mu_rho = np.exp(np.interp(np.log(e), np.log(ENERGIES_KEV), np.log(table)))
    return mu_rho * DENSITY_G_CM3[key] * 100.0  # cm²/g · g/cm³ = 1/cm → 1/m


def hounsfield(mu: np.ndarray, mu_water: float, mu_air: float = 0.0) -> np.ndarray:
    """Convierte coeficientes de atenuación a unidades Hounsfield (HU)."""
    return 1000.0 * (mu - mu_water) / (mu_water - mu_air)
