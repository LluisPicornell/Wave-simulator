import numpy as np
import pytest

from wavesim.materials import ACOUSTIC, TISSUES, dielectric, mri, optical, xray
from wavesim.ultrasound.medium import SCATTER_STRENGTH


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


def test_xray_basis_decomposition_reproduces_muscle_table():
    est = xray.decomposed_mass_attenuation(xray.COMPOSITION["muscle"])
    np.testing.assert_allclose(est, xray.TABLES["muscle"], rtol=0.015)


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
