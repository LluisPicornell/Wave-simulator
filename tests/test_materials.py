import importlib.util
from pathlib import Path

import numpy as np
import pytest

from wavesim.materials import ACOUSTIC, TISSUES, dielectric, mri, optical, xray
from wavesim.ultrasound.medium import SCATTER_STRENGTH

_spec = importlib.util.spec_from_file_location(
    "propiedades", Path(__file__).parents[1] / "benchmarks" / "propiedades.py")
propiedades = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(propiedades)
PUBLISHED = propiedades.PUBLISHED

_spec = importlib.util.spec_from_file_location(
    "contraste_itis", Path(__file__).parents[1] / "benchmarks" / "contraste_itis.py")
contraste_itis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contraste_itis)


@pytest.mark.parametrize("table", [ACOUSTIC, mri.MRI, optical.OPTICAL, SCATTER_STRENGTH])
def test_every_tissue_has_properties(table):
    assert set(TISSUES) <= set(table)


def test_water_fraction_is_effective_and_bounded():
    for k in TISSUES:
        wf = dielectric.water_fraction(k)
        assert 0.0 <= wf <= 1.0
    assert dielectric.water_fraction("air") == 0.0
    # los tejidos con más agua tienen mayor fracción efectiva
    assert dielectric.water_fraction("fat") < dielectric.water_fraction("skin") < dielectric.water_fraction("muscle")


@pytest.mark.parametrize("tissue", list(TISSUES))
def test_penetration_is_continuous_across_100ghz(tissue):
    # el cambio de modelo (Gabriel -> agua escalada) no debe crear un salto artificial
    lo = dielectric.penetration_depth(tissue, 99.9e9)
    hi = dielectric.penetration_depth(tissue, 100.1e9)
    if not np.isfinite(lo):  # aire: sin pérdidas
        assert not np.isfinite(hi)
    else:
        assert abs(hi - lo) / lo < 0.05
        eps_lo = complex(dielectric.complex_permittivity(tissue, 99.9e9))
        eps_hi = complex(dielectric.complex_permittivity(tissue, 100.1e9))
        assert eps_hi.real == pytest.approx(eps_lo.real, rel=0.02) or dielectric.water_fraction(tissue) == 1.0


def test_dielectric_and_xray_cover_all_tissues():
    for k in TISSUES:
        eps = dielectric.complex_permittivity(k, 1e9)
        assert np.isfinite(eps)
        assert np.isfinite(xray.linear_attenuation(k, 60.0))


# Valores de referencia a 1 GHz (Gabriel 1996 / base de datos IT'IS)
@pytest.mark.parametrize(
    "tissue, eps_ref, sigma_ref",
    [
        ("muscle", 54.81, 0.978),
        ("fat", 5.45, 0.0535),
        ("cortical_bone", 12.36, 0.156),
        ("trabecular_bone", 20.58, 0.364),
        ("blood", 61.07, 1.58),
        ("skin", 40.94, 0.90),
    ],
)
def test_gabriel_reference_values_at_1ghz(tissue, eps_ref, sigma_ref):
    eps, sigma = dielectric.permittivity_and_conductivity(tissue, 1e9)
    assert eps == pytest.approx(eps_ref, rel=0.01)
    assert sigma == pytest.approx(sigma_ref, rel=0.02)


def test_microwave_penetration_ordering():
    # A 2.45 GHz (horno microondas) la grasa es casi transparente y el músculo no
    d_fat = dielectric.penetration_depth("fat", 2.45e9)
    d_muscle = dielectric.penetration_depth("muscle", 2.45e9)
    assert d_fat > 4 * d_muscle
    assert 5e-3 < d_muscle < 20e-3


def test_water_is_opaque_to_terahertz():
    assert dielectric.penetration_depth("water", 1e12) < 100e-6


#: ``mu/rho`` (cm²/g) del NIST, SRD 126, a 10, 20, 30, 60, 100, 300 y 1000 keV
NIST_KEV = np.array([10.0, 20.0, 30.0, 60.0, 100.0, 300.0, 1000.0])
NIST = {
    "water": [5.329, 0.8096, 0.3756, 0.2059, 0.1707, 0.1186, 0.07072],
    "air": [5.120, 0.7779, 0.3538, 0.1875, 0.1541, 0.1067, 0.06358],
    "muscle": [5.356, 0.8205, 0.3783, 0.2048, 0.1693, 0.1176, 0.07010],
    "cortical_bone": [28.51, 4.001, 1.331, 0.3148, 0.1855, 0.1113, 0.06566],
    "aluminum": [26.23, 3.441, 1.128, 0.2778, 0.1704, 0.1042, 0.06146],
    "copper": [215.9, 33.79, 10.92, 1.593, 0.4584, 0.1119, 0.05901],
}


@pytest.mark.parametrize("key", NIST)
def test_xray_attenuation_is_that_of_nist(key):
    np.testing.assert_allclose(xray.mass_attenuation(xray.COMPOSITION[key], NIST_KEV)["total"], NIST[key], rtol=4e-3)


def test_xray_k_edges_are_sharp():
    """A cada lado del borde K del yodo, el wolframio y el plomo, los valores de las mismas tablas."""
    for element, energies, values in (("I", [30.0, 33.16, 33.18, 60.0], [8.561, 6.553, 35.83, 7.577]),
                                      ("W", [60.0, 69.5, 69.55, 200.0], [3.713, 2.552, 11.23, 0.7845]),
                                      ("Pb", [60.0, 87.9, 88.1, 100.0], [5.02, 1.91, 7.684, 5.549])):
        np.testing.assert_allclose(xray.mass_attenuation({element: 100.0}, energies)["total"], values, rtol=8e-3)
    with pytest.raises(ValueError, match="fuera del rango"):
        xray.linear_attenuation("water", 5.0)


def test_xray_bone_attenuates_more_than_soft_tissue():
    for e in (30.0, 60.0, 100.0):
        mu = {k: xray.linear_attenuation(k, e) for k in ("fat", "muscle", "cortical_bone")}
        assert mu["fat"] < mu["muscle"] < mu["cortical_bone"]


def test_acoustic_impedance_reflection():
    # Hueso-músculo refleja mucho más que grasa-músculo
    from wavesim.materials import reflection_coefficient

    assert abs(reflection_coefficient("muscle", "cortical_bone")) > 0.5
    assert abs(reflection_coefficient("fat", "muscle")) < 0.15


def test_optical_window_in_near_infrared():
    # La "ventana terapéutica" (650-950 nm) penetra más que el verde o el infrarrojo de 1450 nm
    eff = {lam: optical.mu_effective("muscle", lam) for lam in (550, 800, 1450)}
    assert eff[800] < eff[550]
    assert eff[800] < eff[1450]


# Valores de las tablas de OMLC (https://omlc.org/spectra) a longitudes de onda que ellas tabulan: la hemoglobina como
# coeficiente de extinción molar [cm⁻¹/M], y el agua y la grasa como absorción [cm⁻¹]. La del agua y la grasa sale de
# una tabla aclarada con un 3 % de error de interpolación como mucho (``benchmarks/espectros_omlc.py``).
OMLC_HEMOGLOBIN = [(414, 524280.0, 342596.0), (432, 214120.0, 552160.0), (560, 32613.2, 53788.0),
                   (800, 816.0, 761.72), (1000, 1024.0, 206.784)]
OMLC_WATER = [(450, 9.22e-5), (500, 2.04e-4), (650, 3.4e-3), (971, 0.45345), (1449, 31.542), (1941, 123.59),
              (2938, 11993.0), (10590, 841.55)]
OMLC_FAT = [(500, 0.01906), (600, 0.00466), (700, 0.00323), (930, 0.131), (1040, 0.07029)]


@pytest.mark.parametrize("lam, hbo2, hb", OMLC_HEMOGLOBIN)
def test_hemoglobin_absorption_is_that_of_omlc(lam, hbo2, hb):
    factor = np.log(10.0) * 150.0 / 64500.0  # sangre completa, 150 g/L: cm⁻¹ por (cm⁻¹/M)
    assert optical.mu_a_blood(lam, 1.0) == pytest.approx(hbo2 * factor, rel=1e-9)
    assert optical.mu_a_blood(lam, 0.0) == pytest.approx(hb * factor, rel=1e-9)


@pytest.mark.parametrize("lam, mu", OMLC_WATER)
def test_water_absorption_is_that_of_omlc(lam, mu):
    assert optical.mu_a_water(lam) == pytest.approx(mu, rel=0.035)


@pytest.mark.parametrize("lam, mu", OMLC_FAT)
def test_lipid_absorption_is_that_of_omlc(lam, mu):
    assert optical.mu_a_lipid(lam) == pytest.approx(mu, rel=0.035)


def test_melanin_absorption_is_that_of_jacques_in_omlc():
    # 1.70e12·λ^-3.48 cm⁻¹ (λ en nm), la expresión de https://omlc.org/spectra/melanin/mua.html para la piel
    assert optical.mu_a_melanin(500.0) == pytest.approx(688.7, rel=1e-3)
    assert optical.mu_a_melanin(1000.0) / optical.mu_a_melanin(500.0) == pytest.approx(2.0 ** -3.48, rel=1e-9)


# Permitividad y conductividad de un adulto a 64 y 128 MHz: las de la tabla de PMC7806143 (Gabriel 1996 por un factor de
# edad) divididas por ese factor, que da la propia tabla.
@pytest.mark.parametrize("tissue, eps_64, sigma_64, eps_128, sigma_128", [
    ("gray_matter", 97.43, 0.511, 73.52, 0.587),
    ("white_matter", 67.84, 0.292, 52.53, 0.342),
    ("csf", 97.31, 2.066, 84.04, 2.143),
    ("cartilage", 62.92, 0.452, 52.93, 0.488),
    ("soft_callus", 62.92, 0.452, 52.93, 0.488),
    ("heart", 106.52, 0.678, 84.25, 0.766),
    ("kidney", 118.56, 0.741, 89.61, 0.852),
    ("liver", 80.56, 0.448, 64.25, 0.511),
    ("lung", 37.10, 0.289, 29.47, 0.316),
    ("spleen", 110.56, 0.744, 82.89, 0.835),
    ("gut_wall", 85.82, 0.878, 74.89, 0.913),
    ("gland", 73.95, 0.778, 66.78, 0.804),
])
def test_organ_dielectrics_against_published_values(tissue, eps_64, sigma_64, eps_128, sigma_128):
    for f, eps, sigma in ((64e6, eps_64, sigma_64), (128e6, eps_128, sigma_128)):
        got = dielectric.permittivity_and_conductivity(tissue, f)
        assert got == pytest.approx((eps, sigma), rel=2e-3)


@pytest.mark.parametrize("name", PUBLISHED)
def test_properties_against_published_values(name):
    """``docs/validacion/propiedades.md``: cada valor de la tabla, dentro de lo que difieren entre sí las medidas."""
    read, tolerance, relative, rows = PUBLISHED[name]
    for tissue, value, source in rows:
        assert read(tissue) == pytest.approx(value, abs=tolerance * (abs(value) if relative else 1.0)), (tissue, source)


def test_itis_tables_are_read_with_their_multiline_quoted_fields(tmp_path):
    """Las tablas de IT'IS (con un campo de nombres entre comillas que cruza líneas) dan un tejido por fila."""
    properties = tmp_path / "properties.txt"
    properties.write_text(
        "\t\t\t\n"
        "\tTissue\tDensity (kg/m3)\t\t\tHeat Capacity (J/kg/\xb0C)\t\t\n"
        "\tName\tAverage\tStandard Deviation\tSample Size\tAverage\tStandard Deviation\tNumber of Studies\n"
        '\tMuscle\t1090\t5\t14\t3421\t10\t5\t"Muscle_a\nMuscle_b"\n'
        "\tFat\t911\t0\t23\t2348\t0\t6\n", encoding="latin-1")
    table = contraste_itis.read_properties(properties)
    assert sorted(table[1]) == ["Fat", "Muscle"]
    assert contraste_itis.value(table, "Muscle", "Density (kg/m3)") == 1090.0
    assert contraste_itis.value(table, "Muscle", "Density (kg/m3)", 2) == 14.0
    assert contraste_itis.value(table, "Fat", "Heat Capacity (J/kg/\xb0C)") == 2348.0
    assert contraste_itis.value(table, "Fat", "Heat Capacity (J/kg/\xb0C)", 7) is None


def test_itis_composition_goes_from_atoms_to_mass(tmp_path):
    """Agua: 2/3 de los átomos son de hidrógeno y 1/3 de oxígeno, que son un 11.19 % y un 88.81 % de la masa."""
    path = tmp_path / "composition.txt"
    path.write_text("\t\t\t\nTissue\t\tHydrogen\tOxygen\nName\t\t\t\n"
                    "Water\tAverage\t0.6666667\t0.3333333\n \tStandard Deviation\t0\t0\n", encoding="latin-1")
    water = contraste_itis.read_composition(path)["Water"]
    assert water["H"] == pytest.approx(100 * 2 * 1.008 / (2 * 1.008 + 15.999), rel=1e-4)
    assert water["H"] + water["O"] == pytest.approx(100.0)
