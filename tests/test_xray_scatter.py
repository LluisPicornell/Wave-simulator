"""Radiación dispersa: secciones eficaces por proceso y Monte Carlo de fotones X."""

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.em import xray
from wavesim.em import xray_scatter as xs
from wavesim.em.fanbeam import FanGeometry, fan_project
from wavesim.materials import xray as xd
from wavesim.materials import xray_processes as xpr
from wavesim.phantoms import TISSUE_INDEX, Phantom

try:
    import numba  # noqa: F401
    BACKENDS = ["numpy", "numba"]
except ImportError:  # pragma: no cover
    BACKENDS = ["numpy"]


def cylinder(radius=0.09, tissue="water", half=0.1, dx=0.004):
    g = Grid2D.from_size(2 * half, 2 * half, dx, x0=-half, z0=-half)
    X, Z = g.meshgrid()
    lab = np.full(g.shape, TISSUE_INDEX["air"], np.int16)
    lab[np.hypot(X, Z) <= radius] = TISSUE_INDEX[tissue]
    return Phantom(g, lab), g


# ----------------------------------------------------------------------------- secciones eficaces
def test_procesos_suman_el_total_y_son_positivos():
    e = np.array([10.0, 20.0, 30.0, 60.0, 100.0, 150.0, 200.0])
    for key in ("water", "muscle", "fat", "cortical_bone", "trabecular_bone", "air", "blood"):
        p = xpr.process_attenuation(key, e)
        total = xd.linear_attenuation(key, e)
        np.testing.assert_allclose(p["total"], total)
        np.testing.assert_allclose(p["photoelectric"] + p["incoherent"] + p["coherent"], total, rtol=1e-12 + 5e-3)
        assert all(np.all(p[n] > 0) for n in ("photoelectric", "incoherent", "coherent"))
        # Sin suelo: el modelo de Compton + Rayleigh no puede superar la atenuación total tabulada
        assert np.all(p["incoherent"] + p["coherent"] < total)


def test_limites_fisicos_del_factor_de_forma_y_de_la_funcion_s():
    for z in (1, 8, 20):
        assert xpr.form_factor(0.0, z) == pytest.approx(z, rel=1e-6)
        assert xpr.incoherent_function(0.0, z) == pytest.approx(0.0, abs=1e-6)
        assert xpr.form_factor(50.0, z) == pytest.approx(0.0, abs=1e-3)
        assert xpr.incoherent_function(50.0, z) == pytest.approx(z, rel=1e-3)


def test_compton_libre_es_klein_nishina():
    # Hidrógeno a 100 keV y 1 MeV: Klein-Nishina por electrón (0.4927 b y 0.2112 b) casi sin ligadura
    per_gram = xd.mass_attenuation({"H": 100.0}, np.array([100.0, 1000.0]))["compton"]
    np.testing.assert_allclose(per_gram * 1.008 / 6.02214e23 * 1e24, [0.4923, 0.2112], rtol=3e-3)


def test_fotoelectrico_domina_a_baja_energia_y_se_apaga_a_alta():
    lo = xpr.process_attenuation("water", 20.0)
    hi = xpr.process_attenuation("water", 200.0)
    assert lo["photoelectric"][0] > 2 * lo["incoherent"][0]
    assert hi["photoelectric"][0] < 0.01 * hi["total"][0]
    assert hi["coherent"][0] < 0.05 * hi["total"][0]
    bone = xpr.process_attenuation("cortical_bone", 30.0)
    assert bone["photoelectric"][0] > 2 * xpr.process_attenuation("water", 30.0)["photoelectric"][0]


def rayleigh_pdf(cosine, energy_kev):
    """Densidad (sin normalizar) del coseno en agua: Thomson por el factor de forma de sus átomos."""
    x = energy_kev / xpr.HC_KEV_A * np.sqrt(0.5 * (1 - cosine))
    return (1 + cosine**2) * (2 * xpr.form_factor(x, 1) ** 2 + xpr.form_factor(x, 8) ** 2)


def test_cdf_de_rayleigh_valida():
    cdf = xpr.rayleigh_cdf("water", 60.0)
    assert cdf[0] == 0.0 and cdf[-1] == pytest.approx(1.0) and np.all(np.diff(cdf) >= 0)
    # Hacia delante cae deprisa: una acumulada corrida media celda ponía un 20 % de más en los 3.6 grados de la última
    fine = np.linspace(-1, 1, 400_001)
    near = np.sum(rayleigh_pdf(fine, 60.0)[fine > 1 - 2 / (cdf.size - 1)]) / np.sum(rayleigh_pdf(fine, 60.0))
    assert 1.0 - cdf[-2] == pytest.approx(near, rel=0.01)
    # Dispersión muy hacia delante a 60 keV, pero menos a 20 keV
    c = np.linspace(-1, 1, cdf.size)
    mean = lambda e: float(np.sum(c * np.diff(xpr.rayleigh_cdf("water", e), prepend=0.0)))  # noqa: E731
    assert mean(60.0) > mean(20.0) > 0.5


# ----------------------------------------------------------------------------- Monte Carlo
@pytest.mark.parametrize("backend", BACKENDS)
def test_primario_mc_igual_a_beer_lambert_y_balance(backend):
    p, g = cylinder()
    sp = xray.tube_spectrum(100.0, 3.0)
    geom = FanGeometry.covering(g, 0.6, 1.1, True)
    n = 400_000 if backend == "numba" else 200_000
    r = xs.simulate_scatter(p, 0.0, sp, geom, n_photons=n, slice_thickness=0.01, backend=backend, seed=2)
    bal = r.balance()
    assert abs(bal["photons"]) < 1e-12 and abs(bal["energy"]) < 1e-9
    # Beer-Lambert exacto sobre el mismo mapa de vóxeles (agua) y el aire de la caja
    lw = fan_project((p.labels == TISSUE_INDEX["water"]).astype(float), g, geom, [0.0], step=0.0005)[0, 0]
    lbox = fan_project(np.ones(g.shape), g, geom, [0.0], step=0.0005)[0, 0]
    mu_w, mu_a = (xd.linear_attenuation(k, sp.energies_kev) for k in ("water", "air"))
    expo = np.array([np.sum(sp.weights * np.exp(-mu_w * a - mu_a * (b - a))) for a, b in zip(lw, lbox)])
    c = geom.n_det // 2
    for sl in (slice(c - 10, c + 11), slice(c + 22, c + 42)):
        obs, exp = r.prim[sl].sum(), expo[sl].sum() * r.open_beam
        assert abs(obs - exp) < 4.0 * np.sqrt(exp) + 0.01 * exp  # error estadístico (+1 % de geometría de vóxeles)
    assert r.scat.sum() > 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_distribucion_angular_y_energia_de_compton_y_rayleigh(backend):
    p, g = cylinder(radius=0.05)
    energy = 60.0
    sp = xray.monoenergetic(energy)
    prep = xs.prepare(p, sp)
    prep.scale = prep.scale * 0.03  # medio muy tenue: casi sólo una interacción por fotón
    geom = FanGeometry.covering(g, 0.6, 1.1, True)
    n = 1_500_000 if backend == "numba" else 600_000
    r = xs.simulate_scatter(p, 0.0, sp, geom, n_photons=n, backend=backend, seed=5, prepared=prep)
    c = r.counters
    assert c["n_compton"] > 4000 and c["n_rayleigh"] > 200
    # Valores esperados con las mismas S y F que el muestreo (agua, 60 keV), por integración directa
    cosg = np.linspace(-1, 1, 20001)
    k = energy / xpr.MEC2_KEV
    eps = 1 / (1 + k * (1 - cosg))
    xq = energy / xpr.HC_KEV_A * np.sqrt(0.5 * (1 - cosg))
    kn = eps**2 * (eps + 1 / eps - (1 - cosg**2)) * np.interp(xq, prep.tables.x_grid, prep.tables.s_over_z[0])
    mean_cos = np.sum(cosg * kn) / np.sum(kn)
    loss = energy * (1 - eps)
    mean_loss = np.sum(loss * kn) / np.sum(kn)
    sigma_loss = np.sqrt(np.sum(loss**2 * kn) / np.sum(kn) - mean_loss**2) / np.sqrt(c["n_compton"])
    sigma_cos = np.sqrt(np.sum(cosg**2 * kn) / np.sum(kn) - mean_cos**2) / np.sqrt(c["n_compton"])
    assert c["sum_cos_compton"] / c["n_compton"] == pytest.approx(mean_cos, abs=4 * sigma_cos)
    assert c["e_compton_electron"] / c["n_compton"] == pytest.approx(mean_loss, abs=4 * sigma_loss)
    ray_mean = np.sum(cosg * rayleigh_pdf(cosg, energy)) / np.sum(rayleigh_pdf(cosg, energy))
    assert c["sum_cos_rayleigh"] / c["n_rayleigh"] == pytest.approx(ray_mean, abs=4 * 0.5 / np.sqrt(c["n_rayleigh"]))


def test_backends_coinciden_estadisticamente():
    if len(BACKENDS) < 2:
        pytest.skip("Numba no está instalado")
    p, g = cylinder()
    sp = xray.tube_spectrum(100.0, 3.0)
    geom = FanGeometry.covering(g, 0.6, 1.1, True)
    a = xs.simulate_scatter(p, 0.0, sp, geom, n_photons=400_000, slice_thickness=0.04, backend="numpy", seed=1)
    b = xs.simulate_scatter(p, 0.0, sp, geom, n_photons=400_000, slice_thickness=0.04, backend="numba", seed=1)
    assert abs(a.scat.sum() - b.scat.sum()) < 4.5 * np.sqrt(a.scat.sum() + b.scat.sum())
    assert abs(a.prim.sum() - b.prim.sum()) < 4.5 * np.sqrt(a.prim.sum() + b.prim.sum())
    with pytest.raises(ValueError):
        xs.simulate_scatter(p, 0.0, sp, geom, n_photons=10, backend="gpu")


def test_spr_crece_con_el_grosor_el_tamano_y_baja_con_la_rejilla():
    sp = xray.tube_spectrum(100.0, 3.0)

    def spr(radius, thickness, grid_deg=None):
        p, g = cylinder(radius=radius)
        geom = FanGeometry.covering(g, 0.6, 1.1, True)
        r = xs.simulate_scatter(p, 0.0, sp, geom, n_photons=600_000, slice_thickness=thickness,
                                grid_acceptance_deg=grid_deg, backend=BACKENDS[-1], seed=7)
        c = geom.n_det // 2
        s = slice(c - 6, c + 7)
        return r.scat[s].sum() / r.prim[s].sum()

    base = spr(0.09, 0.02)
    assert spr(0.09, 0.08) > 1.5 * base  # colimación más abierta
    assert spr(0.05, 0.02) < 0.7 * base  # objeto más pequeño
    assert spr(0.09, 0.02, grid_deg=1.0) < 0.5 * base  # rejilla antidispersora


def test_el_largo_del_cuerpo_quita_la_dispersa_de_mas_del_corte_infinito():
    """Un bloque estrecho dispersa mucho menos que el mismo corte extruido sin fin.

    La referencia es el cono en 3D, que ve el bloque entero; el código 2D con el largo del bloque
    tiene que coincidir con él, y sin largo se queda muy alto. Mismo caso en
    ``benchmarks/cross_dispersa.py --estrecho``.
    """
    from wavesim.core.grid3d import Grid3D
    from wavesim.em.cone_scatter import ConeScatter, scatter_views
    from wavesim.em.conebeam import ConeGeometry
    from wavesim.phantoms.limb3d import Phantom3D

    dx, body, thick, side, cells = 0.01, 0.08, 0.16, 0.18, 6
    column = np.full(int(round(thick / dx)), TISSUE_INDEX["water"], np.int16)
    n = int(round(body / dx))
    block = Phantom3D(Grid3D(n, n, column.size, dx),
                      np.broadcast_to(column[:, None, None], (column.size, n, n)).copy())
    slab = Phantom(Grid2D(n, column.size, dx, -0.5 * dx * (n - 1)), np.repeat(column[:, None], n, axis=1))
    spectrum = xray.monoenergetic(60.0)
    cone = ConeGeometry(1.0, 1.2, 2 * cells, 2 * cells, 0.5 * side / cells)
    _, volume = scatter_views(block, 0.0, spectrum, cone, options=ConeScatter(1e6, cell=side / cells, seed=1))
    reference = float(volume[0].mean())

    fan = FanGeometry(1.0, 1.2, cells, side / cells, curved=False)

    def flat(length):
        r = xs.simulate_scatter(slab, 0.0, spectrum, fan, None, 1_000_000, side / 1.2, seed=1,
                                backend=BACKENDS[-1], object_length=length)
        return float(r.scat.sum() / r.n_emitted)

    assert flat(body) == pytest.approx(reference, rel=0.04)   # medido −0.2 %
    assert flat(None) > 1.6 * reference                       # medido +80 %
    assert flat(10.0) == pytest.approx(flat(None), rel=0.02)  # 10 m es como infinito


def test_haz_paralelo_y_porosidad_en_el_scatter():
    p, g = cylinder(dx=0.005)
    r = xs.simulate_scatter(p, 30.0, xray.tube_spectrum(100.0, 3.0), None, n_photons=200_000, slice_thickness=0.02,
                            backend=BACKENDS[-1])
    assert abs(r.balance()["photons"]) < 1e-12
    assert r.scat.sum() > 0 and r.prim.sum() > 0
    # El scatter de una vista a 30° es el de la vista a 210° con el detector invertido
    r2 = xs.simulate_scatter(p, 210.0, xray.tube_spectrum(100.0, 3.0), None, n_photons=200_000,
                             slice_thickness=0.02, backend=BACKENDS[-1], seed=9)
    assert abs(r.scat.sum() - r2.scat.sum()) < 5 * np.sqrt(r.scat.sum() + r2.scat.sum())


def test_ct_con_scatter_cupping_y_perdida_de_contraste():
    p, g = cylinder(radius=0.07, tissue="muscle", dx=0.005)
    X, Z = g.meshgrid()
    p.labels[np.hypot(X - 0.035, Z) <= 0.012] = TISSUE_INDEX["cortical_bone"]
    sp = xray.tube_spectrum(100.0, 3.0)
    geom = FanGeometry.covering(g, 0.6, 1.1, True)
    opt = xs.ScatterOptions(n_photons=150_000, n_views=4, slice_thickness=0.04, backend=BACKENDS[-1])
    ct0 = xray.ct_scan(p, 120, sp, None, geometry=geom)
    ct1 = xray.ct_scan(p, 120, sp, None, geometry=geom, scatter=opt)
    r = np.hypot(X, Z)
    centro = (r < 0.015)
    borde = (r > 0.05) & (r < 0.065) & (np.hypot(X - 0.035, Z) > 0.02)
    assert np.allclose(ct0.hu[centro].mean(), ct0.hu[borde].mean(), atol=15)  # sin scatter: plano
    cupping = ct1.hu[borde].mean() - ct1.hu[centro].mean()
    assert cupping > 15  # el centro baja más que el borde
    bone = np.hypot(X - 0.035, Z) < 0.008
    assert ct1.hu[bone].mean() - ct1.hu[centro].mean() < 0.97 * (ct0.hu[bone].mean() - ct0.hu[centro].mean())
    assert ct1.projections.scatter.shape == ct1.projections.line_integrals.shape
    assert np.all(ct1.projections.scatter >= 0)


def test_correccion_de_scatter_recupera_las_unidades_hounsfield():
    p, g = cylinder(radius=0.07, tissue="muscle", dx=0.004)
    X, Z = g.meshgrid()
    p.labels[np.hypot(X - 0.035, Z) <= 0.012] = TISSUE_INDEX["cortical_bone"]
    sp = xray.tube_spectrum(100.0, 3.0, **xray.CLINICAL_TUBE)
    kw = dict(geometry=FanGeometry.covering(g, 0.6, 1.1, True),
              scatter=xs.ScatterOptions(n_photons=200_000, n_views=4, slice_thickness=0.04, backend=BACKENDS[-1]))
    centro, hueso = np.hypot(X, Z) < 0.015, np.hypot(X - 0.035, Z) < 0.008
    ideal = xray.ct_scan(p, 120, sp, None, geometry=kw["geometry"])
    error = {}
    for n in (0, 2):
        ct = xray.ct_scan(p, 120, sp, None, scatter_correction=n, **kw)
        error[n] = [abs((ct.hu - ideal.hu)[m].mean()) for m in (centro, hueso)]
    # medido con 6 semillas: 55-68 y 350-386 HU sin corregir; corregido, 0-20 y 0-50 HU (ruido de tan pocos fotones)
    assert error[0][0] > 40 and error[0][1] > 300
    assert error[2][0] < 25 and error[2][1] < 80
    with pytest.raises(ValueError):
        xray.ct_scan(p, 10, sp, None, scatter_correction=1)


def test_segmentacion_de_una_reconstruccion_devuelve_los_tejidos_basicos():
    g = Grid2D(5, 1, 1e-3)
    keys = ("cortical_bone", "air", "muscle", "fat", "trabecular_bone")
    mu = np.array([[float(xd.linear_attenuation(k, 60.0)) for k in keys]])
    labels = xs.segment_ct(mu * 1.01, g, 60.0).labels[0]
    assert labels.tolist() == [TISSUE_INDEX[k] for k in keys]


def test_acquire_sin_scatter_no_cambia():
    p, g = cylinder(dx=0.005)
    a = xray.acquire(p, [0.0, 45.0], xray.tube_spectrum(80.0, 2.5), photons=None)
    assert a.primary is None and a.scatter is None


def test_el_largo_del_lenguaje_llega_al_monte_carlo(tmp_path):
    """«largo» en una radiografía o un TAC es la longitud del objeto que ve el Monte Carlo."""
    from wavesim.lang import Session

    session = Session(tmp_path)
    session.run("cuerpo brazo { anatomia: antebrazo, corte: transversal }\n"
                "radiografia sin_largo { cuerpo: brazo, dispersa: verdadero }\n"
                "radiografia con_largo = sin_largo con { largo: 240 mm }\n"
                "tac corte { cuerpo: brazo, largo: 240 mm }")
    assert session.names["sin_largo"]._length() is None
    assert session.names["con_largo"]._length() == pytest.approx(0.24)
    assert session.names["corte"]._length() == pytest.approx(0.24)
