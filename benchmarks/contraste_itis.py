"""Las propiedades de ``wavesim.materials`` frente a la base de datos de IT'IS v5.0 (doi 10.13099/VIP21000-05-0).

    PYTHONPATH=$PWD python benchmarks/contraste_itis.py CARPETA

``CARPETA`` es la del archivo ``Database-V5-0.zip`` que se descarga de
https://itis.swiss/virtual-population/tissue-properties/downloads/database-v5-0, ya extraído. Hacen falta
``Thermal_dielectric_acoustic_MR properties_database_V5.0(ASCII).txt`` (densidad, acústica, térmica, T1 y T2, agua) y
``Elemental_Composition_database V5.0(ASCII).txt`` (composición para los rayos X, en fracciones de átomos).

Imprime, de cada magnitud y tejido, el valor de wavesim, el medio de IT'IS y la diferencia. Los valores de IT'IS que
comprueba ``tests/test_materials.py`` están en ``benchmarks/propiedades.py``; los que no entran allí por apartarse
mucho se discuten en ``docs/validacion/propiedades.md``.
"""

from __future__ import annotations

import csv
import io
import sys
from collections.abc import Callable
from pathlib import Path

from wavesim.materials import xray
from wavesim.materials.acoustic import ACOUSTIC, DB_PER_NEPER
from wavesim.materials.mri import MRI
from wavesim.materials.thermal import THERMAL, water_fraction

PROPERTIES = "Thermal_dielectric_acoustic_MR properties_database_V5.0(ASCII).txt"
COMPOSITION = "Elemental_Composition_database V5.0(ASCII).txt"

#: tejido de wavesim: tejido de IT'IS (el estómago hace de pared digestiva y el cartílago, de callo blando; el
#: edema sólo es la médula roja en lo térmico)
TISSUES = {
    "water": "Water", "skin": "Skin", "fat": "Fat", "muscle": "Muscle", "blood": "Blood",
    "cortical_bone": "Bone (Cortical)", "trabecular_bone": "Bone (Cancellous)", "marrow": "Bone Marrow (Yellow)",
    "edema": "Bone Marrow (Red)", "fascia": "Tendon\\Ligament", "soft_callus": "Cartilage", "lung": "Lung (Inflated)",
    "liver": "Liver", "kidney": "Kidney", "spleen": "Spleen", "pancreas": "Pancreas", "heart": "Heart Muscle",
    "gut_wall": "Stomach", "gray_matter": "Brain (Grey Matter)", "white_matter": "Brain (White Matter)",
    "csf": "Cerebrospinal Fluid", "cartilage": "Cartilage", "tooth": "Tooth", "vitreous": "Eye (Vitreous Humor)",
    "lens": "Eye (Lens)", "urine": "Urine", "bile": "Bile", "gland": "Thyroid Gland", "nerve": "Nerve",
}

#: nombre del elemento en la base: (símbolo, masa atómica)
ELEMENTS = {
    "Hydrogen": ("H", 1.008), "Carbon": ("C", 12.011), "Nitrogen": ("N", 14.007), "Oxygen": ("O", 15.999),
    "Sodium": ("Na", 22.990), "Magnesium": ("Mg", 24.305), "Silicon": ("Si", 28.086), "Phosphor": ("P", 30.974),
    "Sulfur": ("S", 32.06), "Chlorine": ("Cl", 35.45), "Argon": ("Ar", 39.948), "Potassium": ("K", 39.098),
    "Calcium": ("Ca", 40.078), "Scandium": ("Sc", 44.956), "Iron": ("Fe", 55.845), "Zinc": ("Zn", 65.38),
    "Iodine": ("I", 126.904),
}

THERMAL_NAMES = ("Conductividad térmica (W/m/K)", "Calor específico (J/kg/K)", "Riego (ml/min/kg)",
                 "Agua (fracción de la masa)")

#: magnitud: (grupo de columnas de la base, factor a la unidad de wavesim, cómo se lee en wavesim)
MAGNITUDES: dict[str, tuple[str, float, Callable[[str], float]]] = {
    "Densidad (kg/m³)": ("Density (kg/m3)", 1.0, lambda k: ACOUSTIC[k].density),
    "Velocidad del sonido (m/s)": ("Tissue Speed of Sound [m/s]", 1.0, lambda k: ACOUSTIC[k].c_p),
    "Atenuación a 1 MHz (dB/cm)": ("Attenuation Constant", DB_PER_NEPER / 100.0,
                                   lambda k: ACOUSTIC[k].alpha_np_per_m(1e6) * DB_PER_NEPER / 100.0),
    "B/A": ("Tissue Dependent Parameter of the Non Linearity Prameter B/A", 1.0, lambda k: ACOUSTIC[k].b_over_a),
    "Conductividad térmica (W/m/K)": ("Thermal Conductivity (W/m/°C)", 1.0, lambda k: THERMAL[k].conductivity),
    "Calor específico (J/kg/K)": ("Heat Capacity (J/kg/°C)", 1.0, lambda k: THERMAL[k].heat_capacity),
    "Riego (ml/min/kg)": ("Heat Transfer Rate (ml/min/kg)", 1.0, lambda k: THERMAL[k].perfusion),
    "Agua (fracción de la masa)": ("Water Content [%]", 0.01, lambda k: water_fraction(THERMAL[k])),
    "T1 a 1.5 T (ms)": ("1.5T- T1 [ms]", 1.0, lambda k: MRI[k].t1[0]),
    "T2 a 1.5 T (ms)": ("1.5T- T2 [ms]", 1.0, lambda k: MRI[k].t2[0]),
    "T1 a 3 T (ms)": ("3.0T- T1 [ms]", 1.0, lambda k: MRI[k].t1[1]),
    "T2 a 3 T (ms)": ("3.0T- T2 [ms]", 1.0, lambda k: MRI[k].t2[1]),
}


def _rows(path: Path) -> list[list[str]]:
    """Filas de una tabla de la base: separada por tabuladores, con campos entre comillas que pueden llevar saltos."""
    return list(csv.reader(io.StringIO(path.read_text(encoding="latin-1"), newline=""), delimiter="\t"))


def read_properties(path: Path) -> tuple[dict[str, int], dict[str, list[str]]]:
    """``(columna donde empieza cada grupo, filas por tejido)`` de la tabla de propiedades en ASCII."""
    rows = _rows(path)
    groups = {name.strip(): i for i, name in enumerate(rows[1]) if name.strip()}
    return groups, {row[1].strip(): row for row in rows[3:] if len(row) > 2 and row[1].strip()}


def value(table: tuple[dict[str, int], dict[str, list[str]]], tissue: str, group: str, offset: int = 0) -> float | None:
    """El valor de la columna ``offset`` del grupo (0 es el medio, 2 el número de estudios), o ``None`` si no hay."""
    groups, data = table
    row, column = data[tissue], groups[group] + offset
    try:
        return float(row[column])
    except (IndexError, ValueError):
        return None


def read_composition(path: Path) -> dict[str, dict[str, float]]:
    """Masa por ciento de cada elemento en cada tejido: la base da fracciones de átomos y se pasan a masa."""
    lines = _rows(path)
    header = [name.strip() for name in lines[1]]
    out = {}
    for row in lines[2:]:
        if len(row) > 3 and row[0].strip() and row[1].strip() == "Average":
            mass = {ELEMENTS[name][0]: float(x) * ELEMENTS[name][1]
                    for name, x in zip(header[2:], row[2:]) if name in ELEMENTS and x.strip()}
            total = sum(mass.values())
            out[row[0].strip()] = {symbol: 100.0 * m / total for symbol, m in mass.items()}
    return out


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    table = read_properties(folder / PROPERTIES)
    for name, (group, scale, read) in MAGNITUDES.items():
        print(f"\n{name}\n{'tejido':16s} {'wavesim':>10s} {'IT`IS':>10s} {'dif.':>8s} {'estudios':>9s}")
        for key, tissue in TISSUES.items():
            if key == "edema" and name not in THERMAL_NAMES:
                continue
            reference = value(table, tissue, group)
            ours = None
            try:
                ours = read(key)
            except (KeyError, TypeError):
                pass
            if reference is None or ours is None or reference <= 0:
                continue
            reference *= scale
            studies = value(table, tissue, group, 2)
            print(f"{key:16s} {ours:10.4g} {reference:10.4g} {100 * (ours / reference - 1):+7.1f}% "
                  f"{'' if studies is None else int(studies):>9}")
    composition = read_composition(folder / COMPOSITION)
    energies = [20.0, 30.0, 60.0, 100.0, 1000.0]
    print("\nComposición, diferencia de mu/rho de rayos X (%) a " + ", ".join(f"{e:g}" for e in energies) + " keV")
    for key, tissue in TISSUES.items():
        if key in xray.COMPOSITION and tissue in composition:
            ours = xray.mass_attenuation(xray.COMPOSITION[key], energies)["total"]
            theirs = xray.mass_attenuation(composition[tissue], energies)["total"]
            print(f"{key:16s} " + " ".join(f"{100 * (a / b - 1):+7.2f}" for a, b in zip(ours, theirs)))


if __name__ == "__main__":
    main()
