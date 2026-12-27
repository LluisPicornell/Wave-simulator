"""Secciones eficaces, poderes de frenado y tablas del transporte de partículas (``wavesim.particles``)."""

import numpy as np
import pytest

from wavesim.materials import TISSUES
from wavesim.particles import atoms
from wavesim.particles import stopping as st
from wavesim.particles.atoms import ENERGY, MEC2, MPC2, compound, photon_coefficients
from wavesim.particles.nuclides import NUCLIDES, beta_spectrum
from wavesim.particles.protons import (nuclear_cross_sections, nuclear_data, proton_angles, restricted_stopping,
                                       small_angle_scattering)
from wavesim.particles.tables import (N_ANGLE, SAMPLING, Precision, build_tables, goudsmit_saunderson, hard_collisions,
                                      single_scattering)

WATER = compound("water")

#: NIST XCOM: atenuación total del agua (cm²/g) con dispersión coherente, por energía en MeV.
XCOM_WATER = {0.01: 5.329, 0.03: 0.3756, 0.06: 0.2059, 0.1: 0.1707, 0.5: 0.09687, 1.0: 0.07072, 1.25: 0.06323,
              6.0: 0.02770, 10.0: 0.02219, 20.0: 0.01813}
#: NIST ESTAR y PSTAR, agua líquida (MeV cm²/g), colisión de electrones y de protones. Las dos tablas usan I = 75 eV; el
#: programa, los 78 de la ICRU 90, y por eso las pruebas ponen 75.
ESTAR_COLLISION = {0.01: 22.56, 0.1: 4.115, 1.0: 1.849, 10.0: 1.968}
PSTAR = {10.0: 45.67, 100.0: 7.289, 150.0: 5.445, 200.0: 4.492, 250.0: 3.911}


@pytest.mark.parametrize("energy", XCOM_WATER)
def test_water_attenuation_against_xcom(energy):
    total = photon_coefficients(WATER)["total"]
    here = np.exp(np.interp(np.log(energy), np.log(ENERGY), np.log(total)))
    assert here == pytest.approx(XCOM_WATER[energy], rel=0.01)


@pytest.fixture
def water75(monkeypatch):
    monkeypatch.setitem(atoms._MEASURED_I, "water", 75.0)
    return compound("water")


@pytest.mark.parametrize("energy", ESTAR_COLLISION)
def test_electron_stopping_against_estar(water75, energy):
    assert st.collision_stopping(water75, np.array([energy]))[0] == pytest.approx(ESTAR_COLLISION[energy], rel=0.003)


@pytest.mark.parametrize("energy", PSTAR)
def test_proton_stopping_against_pstar(water75, energy):
    assert st.proton_stopping(water75, np.array([energy]))[0] == pytest.approx(PSTAR[energy], rel=0.004)


def test_radiative_stopping_grows_with_energy_and_atomic_number():
    e = np.array([1.0, 10.0])
    water, bone = st.radiative_stopping(WATER, e), st.radiative_stopping(compound("cortical_bone"), e)
    assert water[1] == pytest.approx(0.183, rel=0.02)  # ESTAR
    assert np.all(bone > water)


def test_restricted_losses_add_up_to_the_total():
    """Lo continuo más lo que se llevan los electrones simulados es el frenado total, con cualquier corte."""
    e, cut = np.array([2.0, 20.0]), 0.1
    for positron in (False, True):
        soft = st.collision_stopping(WATER, e, positron, cut)
        whole = st.collision_stopping(WATER, e, positron)
        # energía media que cede una colisión dura, integrando el número de las que pasan de cada corte
        cuts = np.geomspace(cut, e / (1 if positron else 2) * (1 - 1e-9), 2000)
        number = np.array([[hard_collisions(WATER, e[i:i + 1], c, positron)[0] for c in cuts[:, i]] for i in range(2)])
        beyond = [np.sum(0.5 * (n[1:] + n[:-1]) * np.diff(cuts[:, i])) for i, n in enumerate(number)]
        taken = cut * number[:, 0] + beyond
        assert soft + taken == pytest.approx(whole, rel=2e-3)


def test_proton_losses_add_up_to_the_total():
    e = np.array([150.0])
    soft, number, _ = restricted_stopping(WATER, e, 0.1)
    assert 0 < number[0] < 10
    assert soft[0] < st.proton_stopping(WATER, e)[0]
    assert restricted_stopping(WATER, e, 10.0)[0] == pytest.approx(st.proton_stopping(WATER, e))


def test_single_scattering_keeps_the_three_moments():
    e = np.geomspace(0.02, 50.0, 12)
    transport, second, tail = st.scattering_power(WATER, e, cut=0.1, step=0.05)
    eta, b = single_scattering(transport, second, tail)
    for i in range(e.size):
        mu = np.concatenate([[0.0], np.geomspace(eta[i] * 1e-4, 1.0, 40000)])
        f = (1.0 - b[i] * mu) / (mu + eta[i]) ** 2
        moments = [np.sum(0.5 * ((f * mu ** k)[1:] + (f * mu ** k)[:-1]) * np.diff(mu)) for k in (1, 2)]
        assert moments[0] * tail[i] == pytest.approx(transport[i], rel=2e-3)
        if -2.0 < b[i] < 1.0:
            assert moments[1] * tail[i] == pytest.approx(second[i], rel=2e-3)


@pytest.mark.parametrize("eta, b, n", [(1e-2, 0.0, 3.0), (1e-4, 0.8, 50.0), (1e-6, 1.0, 2000.0)])
def test_multiple_scattering_is_normalised_and_has_the_exact_mean(eta, b, n):
    """``<cos θ> = exp(-n g₁)`` es exacta: la dan los momentos de una sola colisión."""
    mu = np.concatenate([[0.0], np.geomspace(1e-9, 1.0, 20000)])
    p = goudsmit_saunderson(eta, b, n, mu)
    total = np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(mu)) + np.exp(-n)
    single = (1.0 - b * mu) / (mu + eta) ** 2
    mean = np.sum(0.5 * ((single * mu)[1:] + (single * mu)[:-1]) * np.diff(mu)) / np.sum(
        0.5 * (single[1:] + single[:-1]) * np.diff(mu))
    cosine = np.sum(0.5 * ((p * (1 - 2 * mu))[1:] + (p * (1 - 2 * mu))[:-1]) * np.diff(mu)) + np.exp(-n)
    assert total == pytest.approx(1.0, abs=2e-3)
    assert cosine == pytest.approx(np.exp(-2.0 * n * mean), abs=2e-3)


def test_sampled_angles_have_the_strength_of_the_step():
    t = build_tables(["water"])
    u = 1.0 - np.sqrt(1.0 - (np.arange(200000) + 0.5) / 200000)
    for row in np.searchsorted(SAMPLING, [0.1, 1.0, 10.0]):
        w, a = np.interp(u, np.linspace(0, 1, N_ANGLE), t.angle[0, 0, row]), t.angle_scale[0, 0, row]
        mean = np.mean(2.0 * a * w / (1.0 + a - w))
        assert mean == pytest.approx(1.0 - np.exp(-t.step[row]), rel=0.01)


def test_small_angle_scattering_is_normalised():
    for n in (100.0, 1e4, 1e6):
        t, p = small_angle_scattering(n)
        assert np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(t)) == pytest.approx(1.0, abs=1e-3)


def test_proton_deflection_against_highland():
    """La fórmula de Highland acierta la anchura del núcleo de la distribución a un 5 %."""
    e, length = np.array([100.0, 200.0]), 1.0
    transport = st.proton_scattering(WATER, e)[0]
    scale, table = proton_angles(transport * length, e, WATER, 128)
    median = np.interp(1.0 - np.sqrt(0.5), np.linspace(0, 1, 128), table[0]), np.interp(
        1.0 - np.sqrt(0.5), np.linspace(0, 1, 128), table[1])
    theta = 2.0 * np.sqrt([a * w / (1.0 + a - w) for a, w in zip(scale, median)]) / 1.1774
    pv = e * (e + 2 * MPC2) / (e + MPC2)
    highland = 14.1 / pv * np.sqrt(length / 36.08) * (1.0 + np.log10(length / 36.08) / 9.0)
    assert theta == pytest.approx(highland, rel=0.06)


def test_nuclear_cross_section_of_protons_in_oxygen():
    d = nuclear_data()
    oxygen = d["inelastic"][1] * 1e27
    assert np.interp(100.0, d["energy"], oxygen) == pytest.approx(300.0, rel=0.06)  # mb, ICRU 63
    inelastic, elastic, hydrogen = nuclear_cross_sections(WATER, np.array([1.0, 150.0]))
    assert inelastic[0] == elastic[0] == hydrogen[0] == 0.0
    # un protón de 150 MeV pierde por reacciones algo más de un 1 % de los suyos por cm de agua
    assert 0.008 < inelastic[1] < 0.013


#: Energía media (MeV) de la rama beta principal, de ENSDF.
MEAN_BETA = {"C-11": 0.3856, "N-13": 0.4918, "O-15": 0.7353, "F-18": 0.2498, "Ga-68": 0.8360, "P-32": 0.6949,
             "I-131": 0.1916, "Lu-177": 0.1493, "Y-90": 0.9337}


@pytest.mark.parametrize("name", MEAN_BETA)
def test_mean_beta_energy(name):
    e, p = beta_spectrum(NUCLIDES[name].betas[0], NUCLIDES[name].z)
    assert p.sum() == pytest.approx(1.0)
    assert (e * p).sum() == pytest.approx(MEAN_BETA[name], rel=0.02)


def test_every_tissue_can_be_simulated():
    keys = list(TISSUES)
    t = build_tables(keys)
    for name, values in t._asdict().items():
        assert np.isfinite(values).all(), name
    assert np.all(t.loss > 0) and np.all(t.mu > 0)
    # el coeficiente mayor del cuerpo lo es de verdad
    assert np.all(t.majorant >= t.density[:, None] * t.mu * (1 - 1e-12))


def test_precision_rejects_impossible_cuts():
    with pytest.raises(ValueError):
        Precision(photon_cut=1e-4)
    with pytest.raises(ValueError):
        Precision(max_loss=0.9)


def test_beta_squared_is_relativistic():
    assert st.beta_squared(MEC2) == pytest.approx(0.75)
