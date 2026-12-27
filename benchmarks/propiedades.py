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
from wavesim.materials.thermal import THERMAL

FERNANDES, ITIS, EYE = "PMC12467887", "PMC12862921", "PMC10334839"
BODY_1T5, BODY_3T, STANISZ = "PMC7567885", "PMC9097953", "PMC3958261"


def _attenuation(key: str) -> float:
    """dB/cm a 1 MHz."""
    return ACOUSTIC[key].alpha_np_per_m(1e6) * DB_PER_NEPER / 100.0


#: magnitud: (cómo se lee en wavesim, diferencia admitida, si es relativa, valores publicados por tejido y su fuente)
PUBLISHED: dict[str, tuple[Callable[[str], float], float, bool, list[tuple[str, float, str]]]] = {
    "Velocidad del sonido (m/s)": (lambda k: ACOUSTIC[k].c_p, 0.1, True, [
        ("skin", 1655, FERNANDES), ("fat", 1462, FERNANDES), ("muscle", 1562, FERNANDES),
        ("cortical_bone", 3194, FERNANDES), ("liver", 1540, FERNANDES), ("liver", 1586, ITIS),
        ("heart", 1586, FERNANDES), ("kidney", 1557, FERNANDES), ("cartilage", 1651, FERNANDES),
        ("gray_matter", 1562, FERNANDES), ("white_matter", 1538, FERNANDES), ("vitreous", 1532, EYE),
        ("lens", 1637, EYE)]),
    "Atenuación del ultrasonido a 1 MHz (dB/cm)": (_attenuation, 0.7, True, [
        ("skin", 1.096, FERNANDES), ("fat", 0.726, FERNANDES), ("muscle", 1.150, FERNANDES),
        ("cortical_bone", 6.779, FERNANDES), ("liver", 0.592, FERNANDES), ("heart", 0.549, FERNANDES),
        ("kidney", 0.512, FERNANDES), ("cartilage", 4.336, FERNANDES), ("gray_matter", 0.851, FERNANDES),
        ("white_matter", 0.886, FERNANDES), ("lens", 1.38, EYE)]),
    "No linealidad B/A": (lambda k: ACOUSTIC[k].b_over_a, 0.1, True, [
        ("liver", 7.465, FERNANDES), ("kidney", 7.045, FERNANDES), ("cartilage", 8.118, FERNANDES),
        ("gray_matter", 7.216, FERNANDES), ("white_matter", 7.476, FERNANDES), ("heart", 7.188, FERNANDES)]),
    "Índice de refracción": (optical.refractive_index, 0.025, False, [
        ("skin", 1.42, "PMC12322598"), ("fat", 1.44, "PMC9824266"), ("muscle", 1.37, "PMC9824266"),
        ("liver", 1.378, "PMC4906272"), ("blood", 1.36, "PMC7443711"), ("cortical_bone", 1.56, "PMC11563932"),
        ("lung", 1.36, "PMC11563932")]),
    "Anisotropía g": (lambda k: optical.OPTICAL[k].anisotropy, 0.02, False, [
        ("muscle", 0.93, "PMC9847892"), ("blood", 0.98, "PMC12322598"), ("cortical_bone", 0.92, "PMC9824266"),
        ("white_matter", 0.85, "PMC9270691")]),
    "T1 a 1.5 T (ms)": (lambda k: MRI[k].t1[0], 0.13, True, [
        ("liver", 586, BODY_1T5), ("spleen", 1057, BODY_1T5), ("kidney", 1189, BODY_1T5),
        ("muscle", 1008, STANISZ)]),
    "T2 a 1.5 T (ms)": (lambda k: MRI[k].t2[0], 0.25, True, [
        ("liver", 46, BODY_1T5), ("spleen", 79, BODY_1T5), ("kidney", 86, BODY_1T5), ("muscle", 44, STANISZ)]),
    "T1 a 3 T (ms)": (lambda k: MRI[k].t1[1], 0.13, True, [
        ("liver", 809, BODY_1T5), ("spleen", 1328, BODY_1T5), ("kidney", 1343, BODY_1T5), ("muscle", 1412, STANISZ),
        ("blood", 1932, BODY_3T), ("cartilage", 1240, BODY_3T), ("cortical_bone", 223, BODY_3T),
        ("pancreas", 725, BODY_3T), ("gland", 1597, BODY_3T)]),
    "T2 a 3 T (ms)": (lambda k: MRI[k].t2[1], 0.4, True, [
        ("liver", 34, BODY_1T5), ("spleen", 61, BODY_1T5), ("kidney", 78, BODY_1T5), ("muscle", 50, STANISZ),
        ("blood", 275, BODY_3T), ("cartilage", 36.9, BODY_3T), ("pancreas", 43, BODY_3T), ("gland", 74, BODY_3T)]),
    "Susceptibilidad respecto al agua (ppm)": (lambda k: SUSCEPTIBILITY_PPM[k] - CHI_WATER, 0.2, False, [
        ("gray_matter", 0.020, "PMC8048665"), ("white_matter", -0.030, "PMC8048665"), ("csf", 0.019, "PMC8048665"),
        ("blood", 0.19, "PMC8048665"), ("cortical_bone", -2.1, "PMC8048665"), ("fat", 0.65, "PMC10952412"),
        ("liver", 0.20, "PMC10952412")]),
    "Permitividad a 297 MHz": (lambda k: permittivity_and_conductivity(k, 297.2e6)[0], 0.002, True, [
        ("bile", 74.97, "PMC10624254"), ("vitreous", 69.02, "PMC10624254"), ("nerve", 45.88 / 1.24, "PMC10624254")]),
    "Riego (ml/min/kg)": (lambda k: THERMAL[k].perfusion, 0.002, True, [("gland", 9659 / 1.72, "PMC10624254")]),
    "Conductividad térmica (W/m/K)": (lambda k: THERMAL[k].conductivity, 0.02, True, [
        ("vitreous", 0.60, EYE), ("lens", 0.40, EYE)]),
}


def main() -> None:
    for name, (read, _, relative, rows) in PUBLISHED.items():
        print(f"\n### {name}\n\n| Tejido | wavesim | Publicado | Diferencia | Fuente |\n|---|---|---|---|---|")
        for tissue, value, source in rows:
            ours = float(read(tissue))
            gap = f"{100 * (ours / value - 1):+.1f} %" if relative else f"{ours - value:+.3f}"
            link = f"[{source}](https://pmc.ncbi.nlm.nih.gov/articles/{source}/)"
            print(f"| `{tissue}` | {ours:.4g} | {value:.4g} | {gap} | {link} |")


if __name__ == "__main__":
    main()
