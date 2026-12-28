"""Materiales propios (``materials.custom``): todas las modalidades aceptan un material definido por el usuario."""

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.em import QuasiStaticSolver, optics, simulate_em_plane_wave, xray
from wavesim.materials import ACOUSTIC, TISSUES, dielectric, mri, optical, register_material
from wavesim.materials import xray as xray_tables
from wavesim.mri import mri_scan
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.ultrasound import simulate_bmode
from wavesim.viz import plot_phantom

TITANIUM = dict(density=4500.0, c_p=6070.0, c_s=3125.0, alpha_p=0.1, alpha_s=0.2, permittivity=1.0,
                conductivity=2.4e6, composition={"Ti": 100.0}, proton_density=0.0, susceptibility_ppm=182.0,
                color="#8d99ae")


def _plate(key, dx, width=12e-3, depth=12e-3):
    """Placa de 2 mm del material a 5 mm de profundidad, en músculo."""
    grid = Grid2D.from_size(width, depth, dx, x0=-width / 2)
    labels = np.full(grid.shape, TISSUE_INDEX["muscle"], dtype=np.int16)
    labels[(grid.z >= 5e-3) & (grid.z < 7e-3), :] = TISSUE_INDEX[key]
    het = np.random.default_rng(0).standard_normal(grid.shape).astype(np.float32)
    return Phantom(grid, labels, heterogeneity=het)


def test_key_identifies_the_properties():
    a = register_material("titanio", "cortical_bone", **TITANIUM)
    n = len(TISSUES)
    assert register_material("titanio", "cortical_bone", **TITANIUM) == a and len(TISSUES) == n
    b = register_material("titanio", "cortical_bone", **{**TITANIUM, "density": 4400.0})
    assert b != a and ACOUSTIC[a].density == 4500.0 and ACOUSTIC[b].density == 4400.0
    assert TISSUES[a].name == "titanio" and TISSUE_INDEX[a] == list(TISSUES).index(a)


def test_properties_not_given_come_from_the_base():
    k = register_material("musculo_denso", "muscle", density=1200.0)
    assert ACOUSTIC[k].c_p == ACOUSTIC["muscle"].c_p and ACOUSTIC[k].density == 1200.0
    assert dielectric.complex_permittivity(k, 1e9) == dielectric.complex_permittivity("muscle", 1e9)
    assert optical.mu_a(k, 650.0) == optical.mu_a("muscle", 650.0)
    assert mri.MRI[k].t1 == mri.MRI["muscle"].t1 and mri.FAT_FRACTION[k] == mri.FAT_FRACTION["muscle"]
    # misma composición: la atenuación de rayos X crece con la densidad
    ratio = xray_tables.linear_attenuation(k, 60.0) / xray_tables.linear_attenuation("muscle", 60.0)
    assert ratio == pytest.approx(1200.0 / ACOUSTIC["muscle"].density)


def test_mri_properties_of_the_base_are_kept():
    """Lo que no se puede fijar (difusión, perfusión, curtosis) se hereda del tejido base."""
    k = register_material("lcr_denso", "csf", density=1050.0)
    assert mri.MRI[k] == mri.MRI["csf"]
    own = register_material("higado_graso", "liver", t1=400.0)
    assert mri.MRI[own].adc == mri.MRI["liver"].adc and mri.MRI[own].ivim == mri.MRI["liver"].ivim


def test_own_properties_reach_every_table():
    k = register_material("gel", "water", permittivity=50.0, conductivity=0.7, mu_a=12.0, mu_s_reduced=900.0,
                          refraction=1.37, t1=800.0, t2=70.0)
    eps, sigma = dielectric.permittivity_and_conductivity(k, 2.45e9)
    assert eps == pytest.approx(50.0) and sigma == pytest.approx(0.7)
    assert optical.mu_a(k, 800.0) == pytest.approx(12.0) and optical.mu_s_reduced(k, 800.0) == pytest.approx(900.0)
    assert optical.refractive_index(k) == 1.37 and optical.refractive_index("water") == 1.33
    assert mri.MRI[k].at_field(1.5)[1:3] == (800.0, 70.0)


def test_iodine_contrast_shows_most_above_its_k_edge():
    """Agua con un 1 % de yodo (33.17 keV): por encima del borde absorbe bastante más que por debajo."""
    k = register_material("contraste", "water", density=1010.0, composition={"H": 11.1, "O": 87.9, "I": 1.0})
    below, above = (float(xray_tables.linear_attenuation(k, e) / xray_tables.linear_attenuation("water", e))
                    for e in (33.0, 33.3))
    assert below < 1.25 and above > 2.0


@pytest.mark.parametrize("kwargs, message", [
    ({"permittivity": 3.0}, "van juntas"),
    ({"mu_a": 3.0}, "van juntos"),
    ({"composition": {"Xx": 100.0}}, "ningún elemento"),
    ({"composition": {"Ti": 50.0}}, "suma 50.0 %"),
    ({"density": -1.0}, "positivo"),
])
def test_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        register_material("malo", "water", **kwargs)
    assert not any(t.name == "malo" for t in TISSUES.values())


def test_every_modality_accepts_the_material():
    key = register_material("titanio", "cortical_bone", **TITANIUM)
    us = simulate_bmode(_plate(key, 80e-6), 2e6).image
    depth = us.z[np.argmax(us.envelope[:, us.x.size // 2])]
    assert depth == pytest.approx(5e-3, abs=0.5e-3)  # el eco más fuerte es la cara superior de la placa
    air = _plate(key, 0.25e-3)
    ct = xray.ct_scan(air, n_angles=90, photons=None)
    row = np.argmin(np.abs(air.grid.z - 6e-3))
    assert ct.hu[row, air.grid.nx // 2] > 5000
    im = mri_scan(air, "T1", voxel=0.5e-3, snr=1e6)
    inside = np.argmin(np.abs(im.z - 6e-3)), im.x.size // 2
    assert im.magnitude[inside] < 0.1 * im.magnitude.max()
    em = simulate_em_plane_wave(air, 2.45e9)
    assert em.amplitude[air.grid.nz - 3].max() < 1e-2 * em.amplitude[1].max()  # el metal no deja pasar la onda
    assert QuasiStaticSolver(air, 50e3).y.real.max() == pytest.approx(2.4e6)
    assert np.isfinite(optics.solve_diffusion(air, 800.0).fluence).all()
    assert plot_phantom(air) is not None
