"""Propiedades de los tejidos: el valor de ``wavesim.materials`` frente al publicado en artículos abiertos.

    PYTHONPATH=$PWD python benchmarks/propiedades.py

Escribe las tablas de ``docs/validacion/propiedades.md``. ``tests/test_materials.py`` comprueba que ninguno se aparte
más de lo que admite su magnitud, que es lo que difieren entre sí las medidas.
"""

from __future__ import annotations

from collections.abc import Callable

from wavesim.materials import optical
from wavesim.materials.acoustic import ACOUSTIC, DB_PER_NEPER
from wavesim.materials.dielectric import permittivity_and_conductivity
from wavesim.materials.mri import CHI_WATER, MRI, SUSCEPTIBILITY_PPM
from wavesim.materials.thermal import THERMAL, water_fraction

FERNANDES, ITIS, EYE = "PMC12467887", "PMC12862921", "PMC10334839"
BODY_1T5, BODY_3T, STANISZ = "PMC7567885", "PMC9097953", "PMC3958261"
#: IT'IS Tissue Properties Database v5.0 (doi 10.13099/VIP21000-05-0): el valor medio de su tabla, de itis.swiss
ITIS5 = "ITIS5"


def _attenuation(key: str) -> float:
    """dB/cm a 1 MHz."""
    return ACOUSTIC[key].alpha_np_per_m(1e6) * DB_PER_NEPER / 100.0


def _itis(values: dict[str, float]) -> list[tuple[str, float, str]]:
    return [(tissue, value, ITIS5) for tissue, value in values.items()]


# Valores medios de IT'IS v5.0. Quedan fuera los que la base no mide (su velocidad de 1500 m/s por defecto en bilis,
# glándula, estómago y encéfalo) y los que se discuten aparte en ``docs/validacion/propiedades.md``: la atenuación del
# pulmón y del cristalino, la conductividad y el calor específico del cristalino, el riego del músculo y los T1 y T2
# del músculo, el hígado, el encéfalo, la médula y la sangre.
ITIS_DENSITY = _itis({"lung": 394, "spleen": 1089, "pancreas": 1086, "tooth": 2180, "urine": 1024, "nerve": 1075,
                      "bile": 928})
ITIS_SPEED = _itis({"lung": 949.3, "spleen": 1568, "pancreas": 1591, "urine": 1538, "nerve": 1630, "tooth": 4566})
ITIS_ATTENUATION = _itis({"spleen": 0.3798, "pancreas": 0.8295, "nerve": 1.15, "urine": 0.006132, "bile": 0.02215,
                          "tooth": 5.598, "gland": 1.346})
ITIS_BA = _itis({"spleen": 7.617, "urine": 6.14, "bile": 6.0, "liver": 7.282, "heart": 6.756, "kidney": 7.436})
ITIS_CONDUCTIVITY = _itis({
    "skin": 0.3722, "fat": 0.2114, "muscle": 0.495, "blood": 0.5169, "cortical_bone": 0.32, "trabecular_bone": 0.3125,
    "marrow": 0.1921, "edema": 0.279, "fascia": 0.469, "soft_callus": 0.487, "lung": 0.1795, "liver": 0.5191,
    "kidney": 0.5346, "spleen": 0.5343, "pancreas": 0.5119, "heart": 0.5576, "gut_wall": 0.5252, "gray_matter": 0.547,
    "white_matter": 0.481, "csf": 0.5733, "cartilage": 0.487, "tooth": 0.59, "vitreous": 0.5946, "urine": 0.56,
    "bile": 0.5833, "gland": 0.5185, "nerve": 0.49})
ITIS_HEAT_CAPACITY = _itis({
    "skin": 3390, "fat": 2348, "muscle": 3421, "blood": 3617, "cortical_bone": 1313, "trabecular_bone": 2274,
    "marrow": 2065, "edema": 2666, "fascia": 3432, "soft_callus": 3568, "lung": 3886, "liver": 3540, "kidney": 3763,
    "spleen": 3596, "pancreas": 3164, "heart": 3686, "gut_wall": 3690, "gray_matter": 3696, "white_matter": 3583,
    "csf": 4096, "cartilage": 3568, "tooth": 1255, "vitreous": 4047, "urine": 4178, "bile": 4037, "gland": 3609,
    "nerve": 3613})
# sin el músculo (36.7 en IT'IS, 39 aquí)
ITIS_PERFUSION = _itis({
    "skin": 106.4, "fat": 32.71, "blood": 10000, "cortical_bone": 10, "trabecular_bone": 30, "marrow": 30,
    "edema": 135, "fascia": 29, "soft_callus": 35, "lung": 5688, "liver": 860.5, "kidney": 3795, "spleen": 1557,
    "pancreas": 767.5, "heart": 1026, "gut_wall": 460.3, "gray_matter": 763.7, "white_matter": 212.3, "csf": 0,
    "cartilage": 35, "tooth": 0, "vitreous": 0, "urine": 0, "bile": 0, "gland": 5624, "nerve": 160.3})
# sin el pulmón, que IT'IS da como 27.2 % del volumen de un pulmón inflado (lo que aquí son 0.69 de la masa)
ITIS_WATER = _itis({
    "skin": 0.6519, "fat": 0.2441, "muscle": 0.7621, "blood": 0.8043, "cortical_bone": 0.1762,
    "trabecular_bone": 0.4075, "marrow": 0.153, "edema": 0.408, "fascia": 0.6012, "soft_callus": 0.7177,
    "liver": 0.7633, "kidney": 0.8173, "spleen": 0.7934, "pancreas": 0.7318, "heart": 0.7947, "gut_wall": 0.7854,
    "gray_matter": 0.8155, "white_matter": 0.6949, "csf": 0.9937, "cartilage": 0.7177, "tooth": 0.09892,
    "vitreous": 0.9889, "urine": 0.963, "bile": 0.8895, "gland": 0.7636, "nerve": 0.78})

#: magnitud: (cómo se lee en wavesim, diferencia admitida, si es relativa, valores publicados por tejido y su fuente)
PUBLISHED: dict[str, tuple[Callable[[str], float], float, bool, list[tuple[str, float, str]]]] = {
    "Densidad (kg/m³)": (lambda k: ACOUSTIC[k].density, 0.1, True, ITIS_DENSITY),
    "Velocidad del sonido (m/s)": (lambda k: ACOUSTIC[k].c_p, 0.1, True, [
        ("skin", 1655, FERNANDES), ("fat", 1462, FERNANDES), ("muscle", 1562, FERNANDES),
        ("cortical_bone", 3194, FERNANDES), ("liver", 1540, FERNANDES), ("liver", 1586, ITIS),
        ("heart", 1586, FERNANDES), ("kidney", 1557, FERNANDES), ("cartilage", 1651, FERNANDES),
        ("gray_matter", 1562, FERNANDES), ("white_matter", 1538, FERNANDES), ("vitreous", 1532, EYE),
        ("lens", 1637, EYE)] + ITIS_SPEED),
    "Atenuación del ultrasonido a 1 MHz (dB/cm)": (_attenuation, 0.7, True, [
        ("skin", 1.096, FERNANDES), ("fat", 0.726, FERNANDES), ("muscle", 1.150, FERNANDES),
        ("cortical_bone", 6.779, FERNANDES), ("liver", 0.592, FERNANDES), ("heart", 0.549, FERNANDES),
        ("kidney", 0.512, FERNANDES), ("cartilage", 4.336, FERNANDES), ("gray_matter", 0.851, FERNANDES),
        ("white_matter", 0.886, FERNANDES), ("lens", 1.38, EYE)] + ITIS_ATTENUATION),
    "No linealidad B/A": (lambda k: ACOUSTIC[k].b_over_a, 0.1, True, [
        ("liver", 7.465, FERNANDES), ("kidney", 7.045, FERNANDES), ("cartilage", 8.118, FERNANDES),
        ("gray_matter", 7.216, FERNANDES), ("white_matter", 7.476, FERNANDES), ("heart", 7.188, FERNANDES)] + ITIS_BA),
    "Índice de refracción": (optical.refractive_index, 0.025, False, [
        ("skin", 1.42, "PMC12322598"), ("fat", 1.44, "PMC9824266"), ("muscle", 1.37, "PMC9824266"),
        ("liver", 1.378, "PMC4906272"), ("blood", 1.36, "PMC7443711"), ("cortical_bone", 1.56, "PMC11563932"),
        ("lung", 1.36, "PMC11563932")]),
    "Anisotropía g": (lambda k: optical.OPTICAL[k].anisotropy, 0.02, False, [
        ("muscle", 0.93, "PMC9847892"), ("blood", 0.98, "PMC12322598"), ("cortical_bone", 0.92, "PMC9824266"),
        ("white_matter", 0.85, "PMC9270691")]),
    "T1 a 1.5 T (ms)": (lambda k: MRI[k].t1[0], 0.13, True, [
        ("liver", 586, BODY_1T5), ("spleen", 1057, BODY_1T5), ("kidney", 1189, BODY_1T5),
        ("muscle", 1008, STANISZ), ("blood", 1415, ITIS5), ("heart", 1026, ITIS5), ("nerve", 709, ITIS5),
        ("cartilage", 1046, ITIS5)]),
    "T2 a 1.5 T (ms)": (lambda k: MRI[k].t2[0], 0.25, True, [
        ("liver", 46, BODY_1T5), ("spleen", 79, BODY_1T5), ("kidney", 86, BODY_1T5), ("muscle", 44, STANISZ),
        ("heart", 42, ITIS5), ("nerve", 77, ITIS5), ("cartilage", 37.34, ITIS5)]),
    "T1 a 3 T (ms)": (lambda k: MRI[k].t1[1], 0.13, True, [
        ("liver", 809, BODY_1T5), ("spleen", 1328, BODY_1T5), ("kidney", 1343, BODY_1T5), ("muscle", 1412, STANISZ),
        ("blood", 1932, BODY_3T), ("cartilage", 1240, BODY_3T), ("cortical_bone", 223, BODY_3T),
        ("pancreas", 725, BODY_3T), ("gland", 1597, BODY_3T), ("blood", 1954, ITIS5), ("heart", 1355, ITIS5),
        ("nerve", 1083, ITIS5), ("cartilage", 1201, ITIS5)]),
    "T2 a 3 T (ms)": (lambda k: MRI[k].t2[1], 0.4, True, [
        ("liver", 34, BODY_1T5), ("spleen", 61, BODY_1T5), ("kidney", 78, BODY_1T5), ("muscle", 50, STANISZ),
        ("blood", 275, BODY_3T), ("cartilage", 36.9, BODY_3T), ("pancreas", 43, BODY_3T), ("gland", 74, BODY_3T),
        ("heart", 47, ITIS5), ("nerve", 78, ITIS5), ("cartilage", 44.02, ITIS5)]),
    "Susceptibilidad respecto al agua (ppm)": (lambda k: SUSCEPTIBILITY_PPM[k] - CHI_WATER, 0.2, False, [
        ("gray_matter", 0.020, "PMC8048665"), ("white_matter", -0.030, "PMC8048665"), ("csf", 0.019, "PMC8048665"),
        ("blood", 0.19, "PMC8048665"), ("cortical_bone", -2.1, "PMC8048665"), ("fat", 0.65, "PMC10952412"),
        ("liver", 0.20, "PMC10952412")]),
    "Permitividad a 297 MHz": (lambda k: permittivity_and_conductivity(k, 297.2e6)[0], 0.002, True, [
        ("bile", 74.97, "PMC10624254"), ("vitreous", 69.02, "PMC10624254"), ("nerve", 45.88 / 1.24, "PMC10624254")]),
    "Riego (ml/min/kg)": (lambda k: THERMAL[k].perfusion, 0.01, True,
                          [("gland", 9659 / 1.72, "PMC10624254")] + ITIS_PERFUSION),
    "Conductividad térmica (W/m/K)": (lambda k: THERMAL[k].conductivity, 0.02, True, [
        ("vitreous", 0.60, EYE), ("lens", 0.40, EYE)] + ITIS_CONDUCTIVITY),
    "Calor específico (J/kg/K)": (lambda k: THERMAL[k].heat_capacity, 0.02, True, ITIS_HEAT_CAPACITY),
    "Agua (fracción de la masa)": (lambda k: water_fraction(THERMAL[k]), 0.005, False, ITIS_WATER),
}


def _link(source: str) -> str:
    if source == ITIS5:
        return "[IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0)"
    return f"[{source}](https://pmc.ncbi.nlm.nih.gov/articles/{source}/)"


def main() -> None:
    for name, (read, _, relative, rows) in PUBLISHED.items():
        print(f"\n### {name}\n\n| Tejido | wavesim | Publicado | Diferencia | Fuente |\n|---|---|---|---|---|")
        for tissue, value, source in rows:
            ours = float(read(tissue))
            gap = f"{100 * (ours / value - 1):+.1f} %" if relative and value else f"{ours - value:+.3f}"
            link = _link(source)
            print(f"| `{tissue}` | {ours:.4g} | {value:.4g} | {gap} | {link} |")


if __name__ == "__main__":
    main()
