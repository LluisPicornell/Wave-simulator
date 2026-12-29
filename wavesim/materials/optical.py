"""Propiedades ópticas de los tejidos (UV, visible, infrarrojo; 200 nm - 300 µm).

Modelo por composición (S. L. Jacques, "Optical properties of biological
tissues: a review", Phys. Med. Biol. 58, R37, 2013):

    mu_a  = B·[S·mu_a(HbO2) + (1-S)·mu_a(Hb)] + W·mu_a(agua) + F·mu_a(lípido)
            + M·mu_a(melanina) + mu_a(base)
    mu_s' = a·(lambda / 500 nm)^(-b)

B, S, W, F, M = fracciones de sangre, saturación de O2, agua, grasa y melanina.

El índice de refracción es la media por volumen de agua (1.33), lípido (1.46) y el resto, proteína (1.53)::

    n = 1.33·W + 1.46·F + 1.53·(1 - W - F)

y con las composiciones de la tabla da lo medido con 0.02 de diferencia o menos: músculo 1.377 (1.37), grasa 1.445
(1.44), hígado 1.388 (1.374 a 800 nm), sustancia gris 1.363 y piel 1.400 (entre 1.43 de la epidermis y 1.376 de la
dermis). Los que tienen mineral, aire o hemoglobina llevan el suyo en ``refraction``. Fuentes, valor a valor, en
``docs/validacion/propiedades.md``.

AVISO SOBRE LA PRECISIÓN. Estas tablas son las menos precisas del paquete:
  - Hemoglobina (250-1000 nm), agua (200 nm-300 µm) y lípido (429-1098 nm): los espectros de OMLC (S. Prahl; Hale y
    Querry, Pope y Fry y Segelstein; van Veen et al.), sin transcribir a mano; ``docs/validacion/propiedades.md`` dice
    cuánto se apartaban las tablas anteriores. Por encima de 1000 nm la hemoglobina se extrapola (frente al agua casi
    no cuenta) y el lípido de 1100 a 2000 nm son puntos aproximados de orden de magnitud; por encima, 0.5 × agua. Por
    debajo de 380 nm el agua es la de Hale y Querry, nueve veces más absorbente en 380 nm que la de Pope y Fry: no
    cambia el resultado, porque en el UV absorben otras moléculas.
  - Melanina: la ley de Jacques para el melanosoma de la piel; su concentración varía diez veces de una persona a otra.
  - Parámetros de scattering (a, b) y composiciones: representativos.
  - Fascia y periostio: estimación como dermis sin melanina (colágeno denso,
    poca sangre), con el scattering de la piel.
  - Órganos del cuerpo entero: hígado (a = 9.2, b = 1.05) y encéfalo (a = 24.2, b = 1.61) de la tabla 1 de Jacques
    (2013), de memoria; lo demás, estimaciones por su contenido de sangre y de agua.
Sirven para estimar cuánto penetra la luz (orden de magnitud), no para
dosimetría óptica. Sustitúyelos por datos medidos si necesitas precisión.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 150 g/L de hemoglobina, 64500 g/mol: mu_a = ln(10)·eps·C
_HB_FACTOR = np.log(10.0) * 150.0 / 64500.0  # cm⁻¹ por (cm⁻¹/M)

# Espectros de OMLC (https://omlc.org/spectra), de ``benchmarks/espectros_omlc.py``: coeficiente de extinción molar de
# HbO2 y Hb [cm⁻¹/M] (S. Prahl; 250-1000 nm cada 2 nm), absorción del agua [cm⁻¹] (Hale y Querry por debajo de 380 nm,
# Pope y Fry hasta 700, Segelstein por encima) y de la grasa [cm⁻¹] (van Veen et al.), con la interpolación a menos
# de un 3 % de cada punto original.
with np.load(Path(__file__).parent / "datos" / "espectros.npz") as _spectra:
    _HB, _WATER, _FAT = _spectra["hemoglobina"], _spectra["agua"], _spectra["lipido"]

# Lípido por encima de 1100 nm, donde OMLC no tiene medida: puntos aproximados, de orden de magnitud. Por debajo de
# 429 nm, el primer valor medido.
_LIPID = np.vstack([[[400.0, _FAT[0, 1]]], _FAT, [[1210, 1.1], [1400, 1.0], [1730, 10.0], [2000, 10.0]]])


def _loginterp(table: np.ndarray, lam_nm, col: int = 1):
    lam = np.asarray(lam_nm, dtype=float)
    return np.exp(np.interp(np.log(lam), np.log(table[:, 0]), np.log(table[:, col])))


def mu_a_water(lam_nm):
    return _loginterp(_WATER, lam_nm)


def mu_a_lipid(lam_nm):
    lam = np.asarray(lam_nm, dtype=float)
    return np.where(lam <= 2000, _loginterp(_LIPID, lam), 0.5 * mu_a_water(lam))


def mu_a_blood(lam_nm, so2: float):
    """Sangre completa (150 g/L Hb). Por encima de 1000 nm la Hb es despreciable frente al agua."""
    lam = np.clip(np.asarray(lam_nm, dtype=float), _HB[0, 0], _HB[-1, 0])
    oxy = _loginterp(_HB, lam, 1) * _HB_FACTOR
    deoxy = _loginterp(_HB, lam, 2) * _HB_FACTOR
    mu = so2 * oxy + (1 - so2) * deoxy
    return np.where(np.asarray(lam_nm) > 1000, mu * (1000.0 / np.asarray(lam_nm, float)) ** 4, mu)


def mu_a_melanin(lam_nm):
    """Interior del melanosoma de la piel: ``1.70e12·λ^-3.48`` cm⁻¹ con λ en nm (Jacques, OMLC)."""
    return 1.70e12 * np.asarray(lam_nm, dtype=float) ** -3.48


def mu_a_baseline(lam_nm):
    """Absorción de fondo de tejido sin sangre (proteínas), Jacques 1998."""
    return 0.244 + 85.3 * np.exp(-(np.asarray(lam_nm, dtype=float) - 154.0) / 66.2)


@dataclass(frozen=True)
class OpticalComposition:
    blood: float = 0.0  # B
    so2: float = 0.7  # S
    water: float = 0.0  # W
    fat: float = 0.0  # F
    melanin: float = 0.0  # M
    scat_a: float = 0.0  # mu_s' a 500 nm [cm⁻¹]
    scat_b: float = 1.0
    baseline: bool = True
    anisotropy: float = 0.9  # g
    refraction: float | None = None  # índice medido, en lugar del que sale de la composición
    absorption: float | None = None  # mu_a fijo [cm⁻¹], en lugar de la composición (``materials.custom``)


OPTICAL: dict[str, OpticalComposition] = {
    "water": OpticalComposition(water=1.0, baseline=False),
    "air": OpticalComposition(baseline=False, refraction=1.0),
    # piel clara: melanina promediada sobre 1.5 mm de piel (epidermis ~0.1 mm)
    "skin": OpticalComposition(blood=0.02, so2=0.7, water=0.65, melanin=0.003, scat_a=46.0, scat_b=1.421),
    "fat": OpticalComposition(blood=0.01, so2=0.8, water=0.15, fat=0.8, scat_a=18.4, scat_b=0.672),
    "muscle": OpticalComposition(blood=0.05, so2=0.7, water=0.75, fat=0.05, scat_a=13.0, scat_b=0.9, anisotropy=0.93),
    "blood": OpticalComposition(blood=1.0, so2=0.75, water=0.55, scat_a=22.0, scat_b=0.66, baseline=False,
                                anisotropy=0.98, refraction=1.36),
    "cortical_bone": OpticalComposition(blood=0.01, so2=0.7, water=0.12, scat_a=22.9, scat_b=0.716, anisotropy=0.92,
                                        refraction=1.56),
    # el índice, un cuarto de hueso y lo demás médula
    "trabecular_bone": OpticalComposition(blood=0.05, so2=0.7, water=0.25, fat=0.5, scat_a=25.0, scat_b=0.7,
                                          anisotropy=0.92, refraction=1.47),
    "marrow": OpticalComposition(blood=0.03, so2=0.7, water=0.15, fat=0.8, scat_a=18.4, scat_b=0.672),
    "hematoma": OpticalComposition(blood=1.0, so2=0.3, water=0.55, scat_a=22.0, scat_b=0.66, baseline=False,
                                   anisotropy=0.98, refraction=1.36),
    "edema": OpticalComposition(blood=0.05, so2=0.7, water=0.45, fat=0.5, scat_a=16.0, scat_b=0.7),
    "fascia": OpticalComposition(blood=0.01, so2=0.7, water=0.65, fat=0.02, scat_a=46.0, scat_b=1.421),
    "periosteum": OpticalComposition(blood=0.03, so2=0.7, water=0.65, fat=0.02, scat_a=46.0, scat_b=1.421),
    # callo blando: colágeno e hidratación de cartílago con los capilares que lo invaden (estimación)
    "soft_callus": OpticalComposition(blood=0.03, so2=0.7, water=0.72, fat=0.02, scat_a=30.0, scat_b=1.0),
    "lung": OpticalComposition(blood=0.15, so2=0.85, water=0.35, scat_a=25.0, scat_b=0.5, refraction=1.36),
    "liver": OpticalComposition(blood=0.15, so2=0.6, water=0.7, fat=0.03, scat_a=9.2, scat_b=1.05),
    "kidney": OpticalComposition(blood=0.12, so2=0.75, water=0.77, scat_a=12.0, scat_b=1.0),
    "spleen": OpticalComposition(blood=0.25, so2=0.7, water=0.77, scat_a=12.0, scat_b=1.0),
    "pancreas": OpticalComposition(blood=0.06, so2=0.7, water=0.7, fat=0.06, scat_a=15.0, scat_b=1.0),
    "heart": OpticalComposition(blood=0.06, so2=0.7, water=0.77, fat=0.03, scat_a=13.0, scat_b=0.9, anisotropy=0.93),
    "gut_wall": OpticalComposition(blood=0.03, so2=0.7, water=0.75, fat=0.03, scat_a=16.0, scat_b=0.9),
    "gut_content": OpticalComposition(water=0.8, fat=0.03, scat_a=15.0, scat_b=0.9),
    "gray_matter": OpticalComposition(blood=0.04, so2=0.65, water=0.82, fat=0.05, scat_a=24.2, scat_b=1.611),
    "white_matter": OpticalComposition(blood=0.02, so2=0.65, water=0.70, fat=0.15, scat_a=60.0, scat_b=1.0,
                                       anisotropy=0.85),
    "csf": OpticalComposition(water=0.99, scat_a=0.1, baseline=False),
    "cartilage": OpticalComposition(water=0.75, scat_a=30.0, scat_b=1.0),
    "tooth": OpticalComposition(water=0.10, scat_a=60.0, scat_b=0.7, refraction=1.54),
    "vitreous": OpticalComposition(water=0.99, scat_a=0.05, baseline=False),
    "lens": OpticalComposition(water=0.65, scat_a=0.5, scat_b=2.0, baseline=False),
    "urine": OpticalComposition(water=0.96, scat_a=0.1),
    "bile": OpticalComposition(water=0.85, scat_a=2.0, absorption=5.0),
    "gland": OpticalComposition(blood=0.05, so2=0.7, water=0.77, fat=0.02, scat_a=15.0, scat_b=1.0),
    "nerve": OpticalComposition(blood=0.02, so2=0.7, water=0.70, fat=0.12, scat_a=50.0, scat_b=1.0),
}


def mu_a(key: str, lam_nm):
    """Coeficiente de absorción en 1/m."""
    c = OPTICAL[key]
    if c.absorption is not None:
        return np.full(np.shape(lam_nm), c.absorption * 100.0)
    val = (
        c.blood * mu_a_blood(lam_nm, c.so2)
        + c.water * mu_a_water(lam_nm)
        + c.fat * mu_a_lipid(lam_nm)
        + c.melanin * mu_a_melanin(lam_nm)
    )
    if c.baseline:
        val = val + mu_a_baseline(lam_nm)
    return np.asarray(val) * 100.0


def mu_s_reduced(key: str, lam_nm):
    """Coeficiente de scattering reducido ``mu_s' = mu_s (1-g)`` en 1/m."""
    c = OPTICAL[key]
    return c.scat_a * (np.asarray(lam_nm, dtype=float) / 500.0) ** (-c.scat_b) * 100.0


def refractive_index(key: str) -> float:
    """Índice de refracción entre el rojo y el infrarrojo cercano. No depende de la longitud de onda: entre 600 y
    1100 nm el del tejido cambia menos de 0.01."""
    c = OPTICAL[key]
    if c.refraction is not None:
        return c.refraction
    return 1.33 * c.water + 1.46 * c.fat + 1.53 * (1.0 - c.water - c.fat)


def mu_effective(key: str, lam_nm):
    """Atenuación efectiva de la luz difusa ``sqrt(3 mu_a (mu_a + mu_s'))`` en 1/m."""
    a, s = mu_a(key, lam_nm), mu_s_reduced(key, lam_nm)
    return np.sqrt(3.0 * a * (a + s))


def mu_total(key: str, lam_nm):
    """Atenuación de fotones balísticos (sin desviar) ``mu_a + mu_s`` en 1/m."""
    c = OPTICAL[key]
    return mu_a(key, lam_nm) + mu_s_reduced(key, lam_nm) / (1.0 - c.anisotropy)
