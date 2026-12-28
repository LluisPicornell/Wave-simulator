"""Dispersión de primer orden: debe dar lo mismo que los fotones de una sola interacción del Monte Carlo."""

import copy

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.em import xray
from wavesim.em import xray_first_order as xfo
from wavesim.em import xray_scatter as xs
from wavesim.em.fanbeam import FanGeometry
from wavesim.phantoms import TISSUE_INDEX, Phantom

try:
    import numba  # noqa: F401
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

needs_numba = pytest.mark.skipif(not HAS_NUMBA, reason="el estimador de primer orden necesita Numba")


def cylinder(radius=0.05, tissue="water", half=0.1, dx=0.004, bone=False):
    g = Grid2D.from_size(2 * half, 2 * half, dx, x0=-half, z0=-half)
    X, Z = g.meshgrid()
    lab = np.full(g.shape, TISSUE_INDEX["air"], np.int16)
    lab[np.hypot(X, Z) <= radius] = TISSUE_INDEX[tissue]
    if bone:
        lab[np.hypot(X - 0.035, Z) <= 0.012] = TISSUE_INDEX["cortical_bone"]
    return Phantom(g, lab), g


FAN = dict(sid=0.6, sdd=1.1, n_det=80, det_spacing=0.004)


# ----------------------------------------------------------------------------- lo que cuenta el Monte Carlo
@pytest.mark.parametrize("backend", ["numpy"] + (["numba"] if HAS_NUMBA else []))
def test_los_fotones_de_una_sola_interaccion_son_una_parte_de_la_dispersa(backend):
    p, _ = cylinder(0.05)
    sp = xray.XraySpectrum(np.array([60.0]), np.array([1.0]))
    r = xs.simulate_scatter(p, 10.0, sp, n_photons=200_000, seed=3, backend=backend)
    assert np.all(r.scat_single <= r.scat) and r.scat_single.sum() > 0
    # En 10 cm de agua a 60 keV, entre la mitad y las tres cuartas partes de la dispersa son de una sola vez
    assert 0.4 < r.single_scatter_rel.sum() / r.scatter_rel.sum() < 0.9


@needs_numba
def test_los_dos_motores_cuentan_igual_las_de_una_sola_interaccion():
    p, _ = cylinder(0.05)
    sp = xray.XraySpectrum(np.array([60.0]), np.array([1.0]))
    a = xs.simulate_scatter(p, 10.0, sp, n_photons=3_000_000, seed=3, backend="numpy").single_scatter_rel.sum()
    b = xs.simulate_scatter(p, 10.0, sp, n_photons=3_000_000, seed=4, backend="numba").single_scatter_rel.sum()
    assert a == pytest.approx(b, rel=0.04)


# ----------------------------------------------------------------------------- primer orden contra Monte Carlo
@needs_numba
@pytest.mark.parametrize("curved", [None, True, False], ids=["paralelo", "abanico curvo", "abanico plano"])
def test_primer_orden_igual_a_una_sola_interaccion_del_monte_carlo(curved):
    # Monoenergético, para que la comparación sólo mida la geometría; medido (4 semillas de 15 millones): 0.997
    p, _ = cylinder(0.04, bone=True)
    sp = xray.XraySpectrum(np.array([60.0]), np.array([1.0]))
    geom = None if curved is None else FanGeometry(curved=curved, **FAN)
    mc = xs.simulate_scatter(p, 25.0, sp, geom, n_photons=8_000_000, seed=1)
    fo = xfo.first_order_scatter(p, 25.0, sp, geom)
    ref, est = mc.single_scatter_rel, fo.scatter_rel
    assert est.sum() == pytest.approx(ref.sum(), rel=0.035)
    centre = slice(len(ref) // 4, 3 * len(ref) // 4)
    assert est[centre].sum() == pytest.approx(ref[centre].sum(), rel=0.05)
    assert fo.n_det == len(est) and fo.n_points > 100
    np.testing.assert_allclose(fo.compton + fo.rayleigh, est)


@needs_numba
def test_con_un_espectro_de_tubo_queda_unos_pocos_por_ciento_por_debajo():
    # Con 12 energías el espectro se discretiza: medido 0.978 con hueso y 0.995 sin él (48 energías: 0.987 y 0.995)
    p, _ = cylinder(0.04, bone=True)
    sp = xray.tube_spectrum(100.0, 2.5)
    geom = FanGeometry(curved=True, **FAN)
    mc = xs.simulate_scatter(p, 25.0, sp, geom, n_photons=8_000_000, seed=1)
    ratio = xfo.first_order_scatter(p, 25.0, sp, geom).scatter_rel.sum() / mc.single_scatter_rel.sum()
    assert 0.94 < ratio < 1.01


@needs_numba
def test_compton_y_rayleigh_coinciden_cada_uno_por_su_lado():
    # Se apaga un proceso en las tablas de los dos cálculos: así se compara cada densidad angular por separado
    p, _ = cylinder(0.06)
    sp = xray.XraySpectrum(np.array([60.0]), np.array([1.0]))
    prep = xs.prepare(p, sp)
    for zeroed, tol in (("mu_coh", 0.03), ("mu_inc", 0.04)):
        only = copy.copy(prep)
        only.tables = copy.copy(prep.tables)
        setattr(only.tables, zeroed, np.zeros_like(getattr(prep.tables, zeroed)))
        mc = xs.simulate_scatter(p, 20.0, sp, n_photons=4_000_000, seed=5, prepared=only)
        fo = xfo.first_order_scatter(p, 20.0, sp, prepared=only)
        assert fo.scatter_rel.sum() == pytest.approx(mc.single_scatter_rel.sum(), rel=tol)
        assert (fo.compton if zeroed == "mu_coh" else fo.rayleigh).sum() > 0
        assert (fo.rayleigh if zeroed == "mu_coh" else fo.compton).sum() == 0


@needs_numba
def test_la_rejilla_antidifusora_quita_dispersa_igual_que_en_el_monte_carlo():
    p, _ = cylinder(0.05)
    sp = xray.tube_spectrum(100.0, 2.5)
    geom = FanGeometry(curved=True, **FAN)
    free = xfo.first_order_scatter(p, 0.0, sp, geom).scatter_rel.sum()
    grid = xfo.first_order_scatter(p, 0.0, sp, geom, grid_acceptance_deg=4.0).scatter_rel.sum()
    mc = xs.simulate_scatter(p, 0.0, sp, geom, n_photons=6_000_000, seed=2, grid_acceptance_deg=4.0)
    assert grid < 0.7 * free
    assert grid == pytest.approx(mc.single_scatter_rel.sum(), rel=0.06)


@needs_numba
def test_la_cuenta_no_depende_del_muestreo():
    p, _ = cylinder(0.05, bone=True)
    sp = xray.tube_spectrum(100.0, 2.5)
    base = xfo.first_order_scatter(p, 25.0, sp).scatter_rel.sum()
    for kw in (dict(n_energies=24), dict(n_y=7), dict(max_points=40000)):
        assert xfo.first_order_scatter(p, 25.0, sp, **kw).scatter_rel.sum() == pytest.approx(base, rel=0.02)
    with pytest.raises(ValueError):
        xfo.first_order_scatter(p, 25.0, sp, n_energies=0)


def test_las_energias_del_espectro_conservan_peso_y_energia_media():
    sp = xray.tube_spectrum(100.0, 2.5)
    for n in (1, 6, 12):
        e, w = xfo.energy_bins(sp, n)
        assert w.sum() == pytest.approx(1.0) and len(e) <= n
        assert np.sum(e * w) == pytest.approx(sp.mean_energy, rel=1e-9)
    e, w = xfo.energy_bins(xray.XraySpectrum(np.array([60.0]), np.array([1.0])), 6)
    np.testing.assert_allclose([e[0], w[0]], [60.0, 1.0])


# ----------------------------------------------------------------------------- en la corrección del TAC
@needs_numba
def test_scatter_sinogram_con_primer_orden_y_estimadores_desconocidos():
    p, g = cylinder(0.05)
    sp = xray.tube_spectrum(100.0, 2.5)
    geom = FanGeometry(curved=True, **FAN)
    opt = xs.ScatterOptions(n_views=4, slice_thickness=0.02)
    s, results = xs.scatter_sinogram(p, [0.0, 45.0, 200.0], sp, geom, None, opt, "first_order")
    assert s.shape == (3, 80) and len(results) == 4 and np.all(s > 0)
    with pytest.raises(ValueError, match="estimador"):
        xs.scatter_sinogram(p, [0.0], sp, geom, None, opt, "otro")
    with pytest.raises(ValueError, match="estimador"):
        xray.ct_scan(p, 10, sp, None, geometry=geom, scatter=opt, scatter_correction=1, correction_estimator="otro")


@needs_numba
def test_corregir_con_primer_orden_quita_la_parte_de_una_sola_dispersion():
    p, g = cylinder(0.07, "muscle", half=0.11, bone=True)
    X, Z = g.meshgrid()
    sp = xray.tube_spectrum(100.0, 3.0, **xray.CLINICAL_TUBE)
    geom = FanGeometry.covering(g, 0.6, 1.1, True)
    scat = xs.ScatterOptions(n_photons=600_000, n_views=4, slice_thickness=0.04)
    centro, hueso = np.hypot(X, Z) < 0.015, np.hypot(X - 0.035, Z) < 0.008
    ideal = xray.ct_scan(p, 120, sp, None, geometry=geom)
    error = {}
    for label, kw in (("ninguna", {}), ("primer orden", dict(scatter_correction=2, correction_estimator="first_order")),
                      ("montecarlo", dict(scatter_correction=2))):
        ct = xray.ct_scan(p, 120, sp, None, geometry=geom, scatter=scat, **kw)
        error[label] = [abs((ct.hu - ideal.hu)[m].mean()) for m in (centro, hueso)]
    # Medido: sin corregir 55 y 324 HU; con primer orden 20 y 110 (corrige 60-70 %, el resto es dispersión múltiple);
    # con el Monte Carlo que genera la medida, ~0 y ~2
    for k in (0, 1):
        assert 0.2 * error["ninguna"][k] < error["primer orden"][k] < 0.6 * error["ninguna"][k]
    assert error["montecarlo"][0] < error["primer orden"][0] and error["montecarlo"][1] < error["primer orden"][1]
