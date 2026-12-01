"""Tejidos del cuerpo entero: cobertura de las tablas, rangos físicos, dieléctrica, rayos X y solvers.

OJO con las referencias: los valores de la tabla de Gabriel (1996), IT'IS y ICRU 44 se escribieron de
memoria porque la sesión que los añadió sólo tenía red hacia PyPI. Las comparaciones de ``test_gabriel_*``
son por tanto una comprobación de coherencia (los parámetros recordados reproducen los ε' y σ a 1 GHz que
se recordaban de IT'IS/FCC), no una validación independiente. Ver ``docs/validacion/tejidos_cuerpo.md``.
"""

import warnings

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.signals import gaussian_pulse
from wavesim.em import MaxwellTMSolver, recommended_dx
from wavesim.materials import ACOUSTIC, dielectric, dispersive, mri, optical, xray
from wavesim.materials.tissues import tissue_keys
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.ultrasound import ElasticSolver, Source
from wavesim.ultrasound.medium import SCATTER_STRENGTH

BODY = ["lung", "brain_grey", "brain_white", "csf", "liver", "kidney", "spleen", "heart", "stomach", "intestine",
        "bladder", "cartilage", "tendon", "disc", "vitreous", "lens", "tooth", "nerve", "red_marrow",
        "fat_visceral"]
SOLID = ["cartilage", "tendon", "tooth"]


def test_registro_incluye_los_tejidos_nuevos_al_final():
    keys = tissue_keys()
    assert keys[:13] == ["water", "air", "skin", "fat", "muscle", "blood", "cortical_bone", "trabecular_bone",
                         "marrow", "hematoma", "edema", "fascia", "periosteum"]
    assert keys[13:13 + len(BODY)] == BODY
    # después, los del hueso en crecimiento (fantomas pediátricos)
    assert keys[13 + len(BODY):] == ["physis", "epiphyseal_cartilage"]


@pytest.mark.parametrize("table", [ACOUSTIC, mri.MRI, optical.OPTICAL, SCATTER_STRENGTH, mri.SUSCEPTIBILITY_PPM,
                                   xray.DENSITY_G_CM3 | {k: 1.0 for k in xray.VOLUME_MIXTURES},
                                   dielectric.COLE_COLE | {k: 1.0 for k in dielectric.MIXTURES}])
def test_todas_las_tablas_cubren_los_tejidos_nuevos(table):
    assert set(BODY) <= set(table)


@pytest.mark.parametrize("tissue", BODY)
def test_todas_las_fisicas_dan_valores_finitos(tissue):
    assert np.isfinite(complex(dielectric.complex_permittivity(tissue, 1e9)))
    assert np.isfinite(xray.linear_attenuation(tissue, 60.0))
    assert np.isfinite(optical.mu_a(tissue, 800.0)) and np.isfinite(optical.mu_s_reduced(tissue, 800.0))
    assert np.all(np.isfinite(mri.MRI[tissue].at_field(3.0)))
    assert 0.0 <= dielectric.water_fraction(tissue) <= 1.0


@pytest.mark.parametrize("tissue", BODY)
def test_acustica_en_rangos_fisicos(tissue):
    a = ACOUSTIC[tissue]
    assert 300.0 < a.density < 2500.0
    assert 400.0 < a.c_p < 4500.0
    assert 0.0 <= a.alpha_p <= 50.0
    assert 0.0 <= a.y <= 2.0
    if a.c_s > 0:
        assert a.c_s < a.c_p / np.sqrt(2.0)  # coeficiente de Poisson positivo: c_s < c_p / sqrt(2)
        assert a.alpha_s == pytest.approx(a.alpha_p * a.c_p / a.c_s)  # mismo Q para P y S
    else:
        assert a.alpha_s == 0.0
    if tissue not in {"lung", "tooth"}:
        assert 880.0 < a.density < 1200.0
        assert 1440.0 < a.c_p < 1800.0


def test_solidos_tienen_onda_s_y_los_fluidos_no():
    for k in SOLID:
        assert ACOUSTIC[k].c_s > 0.0
    for k in set(BODY) - set(SOLID):
        assert ACOUSTIC[k].c_s == 0.0


def test_pulmon_es_el_tejido_de_menor_impedancia_y_mayor_atenuacion():
    z = {k: ACOUSTIC[k].impedance for k in BODY}
    assert min(z, key=z.get) == "lung"
    assert max(BODY, key=lambda k: ACOUSTIC[k].alpha_p) == "lung"
    # el pulmón con aire refleja mucho más que cualquier interfaz entre tejidos blandos
    from wavesim.materials import reflection_coefficient

    assert reflection_coefficient("muscle", "lung") < -0.7
    assert abs(reflection_coefficient("liver", "kidney")) < 0.05


def test_alias_de_tejidos_coinciden_con_su_original():
    for alias, orig in (("fat_visceral", "fat"), ("tendon", "fascia")):
        assert ACOUSTIC[alias].c_p == pytest.approx(ACOUSTIC[orig].c_p, rel=0.1)
        for f in (1e8, 1e9, 1e10):
            assert complex(dielectric.complex_permittivity(alias, f)) == pytest.approx(
                complex(dielectric.complex_permittivity(orig, f)))
        assert xray.linear_attenuation(alias, 60.0) == pytest.approx(xray.linear_attenuation(orig, 60.0))
    assert ACOUSTIC["fat_visceral"] == ACOUSTIC["fat"]


# --- dieléctrica ---------------------------------------------------------------------------------
# Referencias a 1 GHz: filas de Gabriel, Lau & Gabriel (1996) recalculadas desde la copia de IFAC-CNR (Appendix C,
# servida por el repo openSAHE; ver docs/validacion/tejidos_cuerpo.md). Tejidos con fila propia: tolerancia 1 %
# (redondeo). El tendón es la fila "Tendon" (45.6 / 0.76); fat_visceral = grasa (sustituto).
@pytest.mark.parametrize(
    "tissue, eps_ref, sigma_ref",
    [
        ("brain_grey", 52.3, 0.985),
        ("brain_white", 38.6, 0.622),
        ("csf", 68.4, 2.455),
        ("heart", 59.3, 1.284),
        ("lung", 21.8, 0.474),
        ("liver", 46.4, 0.897),
        ("kidney", 57.9, 1.450),
        ("spleen", 56.6, 1.323),
        ("stomach", 64.8, 1.232),
        ("intestine", 58.9, 2.218),
        ("cartilage", 42.3, 0.829),
        ("tendon", 45.6, 0.76),
        ("vitreous", 68.9, 1.667),
        ("bladder", 18.9, 0.397),
        ("lens", 46.4, 0.824),
        ("nerve", 32.3, 0.600),
        ("red_marrow", 11.2, 0.239),
        ("fat_visceral", 5.45, 0.0535),
    ],
)
def test_gabriel_a_1ghz(tissue, eps_ref, sigma_ref):
    eps, sigma = dielectric.permittivity_and_conductivity(tissue, 1e9)
    assert eps == pytest.approx(eps_ref, rel=0.01)
    assert sigma == pytest.approx(sigma_ref, rel=0.01)


# A 100 MHz: valores de los propios parámetros (regresión, no referencia independiente) con una tolerancia que
# sólo detecta cambios en los parámetros, más rangos físicos que no dependen de la memoria del autor.
@pytest.mark.parametrize(
    "tissue, eps_ref, sigma_ref",
    [("brain_grey", 80.1, 0.559), ("brain_white", 56.8, 0.324), ("csf", 88.9, 2.11), ("heart", 90.8, 0.733),
     ("liver", 69.0, 0.487), ("lung", 31.6, 0.306)],
)
def test_regresion_a_100mhz(tissue, eps_ref, sigma_ref):
    eps, sigma = dielectric.permittivity_and_conductivity(tissue, 1e8)
    assert eps == pytest.approx(eps_ref, rel=0.01)
    assert sigma == pytest.approx(sigma_ref, rel=0.02)


@pytest.mark.parametrize("tissue", [k for k in BODY if k not in ("fat_visceral",)])
def test_dielectrica_fisica(tissue):
    e_lo, s_lo = dielectric.permittivity_and_conductivity(tissue, 1e8)
    e_hi, s_hi = dielectric.permittivity_and_conductivity(tissue, 1e9)
    assert e_lo >= e_hi > 3.0  # la permitividad baja con la frecuencia (relajaciones)
    assert s_hi >= s_lo > 0.0  # y la conductividad sube
    assert e_hi < 90.0
    assert s_hi < 4.0


def test_ordenes_de_agua_en_dielectrica():
    # más agua, más permitividad y conductividad a 1 GHz
    e = {k: dielectric.permittivity_and_conductivity(k, 1e9)[0] for k in ("lung", "brain_white", "liver", "csf")}
    assert e["lung"] < e["brain_white"] < e["liver"] < e["csf"]
    assert dielectric.water_fraction("fat_visceral") < dielectric.water_fraction("liver")


@pytest.mark.parametrize("tissue", BODY)
def test_continuidad_en_100ghz(tissue):
    lo = dielectric.penetration_depth(tissue, 99.9e9)
    hi = dielectric.penetration_depth(tissue, 100.1e9)
    assert abs(hi - lo) / lo < 0.05


BAND = (1e8, 1e10)


@pytest.fixture(scope="module")
def modelo_debye():
    return dispersive.tissue_debye_model(BAND)


def test_debye_ajusta_los_tejidos_nuevos_con_error_menor_del_1_por_ciento(modelo_debye):
    assert modelo_debye.n_poles <= 8
    for k in BODY:
        err_eps, err_sig = modelo_debye.errors[k]
        assert err_eps <= 0.01, (k, err_eps)
        assert err_sig <= 0.01, (k, err_sig)
    # coeficientes no negativos: el medio es pasivo y el FDTD con ADE es estable
    for k in BODY:
        m = modelo_debye.tissues[k]
        assert m.eps_inf >= 1.0 and m.sigma >= 0.0 and np.all(m.delta_eps >= 0.0)


def test_debye_de_los_tejidos_originales_no_cambia(modelo_debye):
    # ampliar el registro no debe alterar el ajuste de los 13 tejidos de la extremidad: se compara con el
    # modelo que se obtiene ajustando sólo esos 13 con los mismos polos
    legacy = tuple(tissue_keys()[:13])
    solo = dispersive.tissue_debye_model(BAND, n_poles=modelo_debye.n_poles, tissues=list(legacy))
    np.testing.assert_allclose(solo.tau, modelo_debye.tau, rtol=1e-9)
    for k in legacy:
        a, b = solo.tissues[k], modelo_debye.tissues[k]
        np.testing.assert_allclose([a.eps_inf, a.sigma, *a.delta_eps], [b.eps_inf, b.sigma, *b.delta_eps],
                                   rtol=1e-9, atol=1e-12)


# --- rayos X -------------------------------------------------------------------------------------
@pytest.mark.parametrize("tissue", [k for k in BODY if k not in ("lung", "tooth", "red_marrow", "fat_visceral",
                                                                 "tendon", "disc", "lens", "cartilage")])
def test_rayos_x_tejido_blando_cerca_del_agua_a_100kev(tissue):
    # a 100 keV domina Compton: mu/rho de los órganos (agua + algo de C, N) está a pocos % del agua
    # (NIST: 0.1707 cm²/g). La referencia NIST de cada tejido no se pudo consultar (sin red), así que se
    # compara con el agua con una tolerancia amplia.
    mu_rho = xray.linear_attenuation(tissue, 100.0) / 100.0 / xray.DENSITY_G_CM3[tissue]
    assert mu_rho == pytest.approx(0.1707, rel=0.04)


def test_rayos_x_densidad_y_orden():
    mu = {k: xray.linear_attenuation(k, 60.0) for k in BODY}
    assert mu["lung"] < 0.3 * mu["liver"]  # el pulmón inflado pesa ~1/4
    assert mu["fat_visceral"] < mu["liver"] < mu["tooth"]
    assert mu["tooth"] > xray.linear_attenuation("cortical_bone", 60.0)  # el diente (2.2 g/cm³, 23 % Ca+P)
    assert xray.linear_attenuation("fat_visceral", 60.0) == pytest.approx(xray.linear_attenuation("fat", 60.0))


@pytest.mark.parametrize("tissue", [k for k in BODY if k in xray.COMPOSITION])
def test_rayos_x_composicion_normalizada(tissue):
    assert sum(xray.COMPOSITION[tissue].values()) == pytest.approx(100.0, abs=1.0)
    assert all(e in xray.ATOMIC for e in xray.COMPOSITION[tissue])


# --- óptica y RM ---------------------------------------------------------------------------------
@pytest.mark.parametrize("tissue", BODY)
def test_optica_en_rangos(tissue):
    ma = float(optical.mu_a(tissue, 800.0)) / 100.0  # 1/cm
    ms = float(optical.mu_s_reduced(tissue, 800.0)) / 100.0
    assert 0.0 <= ma < 5.0
    assert 0.0 <= ms < 60.0
    assert 0.0 < optical.OPTICAL[tissue].anisotropy < 1.0


def test_optica_ordenes():
    ms = {k: float(optical.mu_s_reduced(k, 800.0)) for k in ("csf", "vitreous", "lens", "brain_grey", "brain_white")}
    assert ms["csf"] == ms["vitreous"] == 0.0
    assert ms["lens"] < 0.05 * ms["brain_grey"] < ms["brain_white"]


@pytest.mark.parametrize("tissue", BODY)
@pytest.mark.parametrize("b0", [1.5, 3.0])
def test_rm_en_rangos(tissue, b0):
    pd, t1, t2, t2s = mri.MRI[tissue].at_field(b0)
    assert 0.0 < pd <= 1.0
    assert 100.0 < t1 < 5000.0
    assert 0.0 < t2s <= t2 < 3000.0
    assert t2 < t1


def test_rm_relaciones_conocidas():
    t1 = {k: mri.MRI[k].at_field(1.5)[1] for k in ("brain_white", "brain_grey", "csf", "liver", "fat_visceral")}
    assert t1["fat_visceral"] < t1["brain_white"] < t1["brain_grey"] < t1["csf"]
    assert t1["liver"] < t1["brain_grey"]  # el hígado tiene T1 corto
    assert mri.MRI["csf"].at_field(3.0)[2] > 10 * mri.MRI["brain_grey"].at_field(3.0)[2]
    assert mri.MRI["tendon"].at_field(1.5)[2] < 10.0  # T2 corto: negro en secuencias convencionales
    # pulmón: poca señal y T2* muy corto por la susceptibilidad aire-tejido
    pd, _, _, t2s = mri.MRI["lung"].at_field(1.5)
    assert pd < 0.4 and t2s < 3.0


# --- solvers con cada tejido ---------------------------------------------------------------------
F0 = 1e6


def _elastico_2d(tissue):
    """Agua arriba (fuente plana a 1 MHz) y ``tissue`` debajo, con la CPML y la atenuación GSLS por defecto."""
    dx = 1500.0 / F0 / 10
    g = Grid2D.from_size(8e-3, 14e-3, dx, x0=-4e-3)
    labels = np.full(g.shape, TISSUE_INDEX["water"], np.int16)
    labels[g.nz // 2:, :] = TISSUE_INDEX[tissue]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisa de pocos puntos por longitud de onda en el pulmón y en la onda S
        s = ElasticSolver(Phantom(g, labels), F0)
    nt = int(30e-6 / s.dt)
    j = g.index_of(0, 2e-3)[0]
    s.add_source(Source(np.full(g.nx, j), np.arange(g.nx), np.zeros(g.nx, int),
                        gaussian_pulse(s.time_axis(nt), F0)[None, :], "pressure"))
    return s, s.run(nt, track_peak=True)


@pytest.mark.parametrize("tissue", BODY)
def test_solver_elastico_2d_sin_nan(tissue):
    s, r = _elastico_2d(tissue)
    for field in (s.vx, s.vz, s.sxx, s.szz, s.sxz, r.peak_pressure):
        assert np.all(np.isfinite(field))
    # una inestabilidad haría crecer el pico muy por encima del de la misma simulación sólo con agua
    _, ref = _elastico_2d("water")
    assert 0.0 < float(r.peak_pressure.max()) < 3.0 * float(ref.peak_pressure.max())


@pytest.mark.parametrize("tissue", BODY)
def test_maxwell_2d_sin_nan(tissue):
    f0 = 1e9
    dx = recommended_dx(f0, [tissue, "water"], ppw=15)
    g = Grid2D.from_size(14 * dx, 60 * dx, dx, x0=-7 * dx)
    labels = np.full(g.shape, TISSUE_INDEX["water"], np.int16)
    labels[g.nz // 2:, :] = TISSUE_INDEX[tissue]
    s = MaxwellTMSolver(Phantom(g, labels), f0, npml=8)
    s.set_plane_wave_source(z=g.z0 + 14 * dx)
    r = s.run(n_periods_steady=1.5, settle_time=1.5 / f0)
    assert np.all(np.isfinite(r.phasor))
    amp = np.abs(r.phasor)
    assert 0.0 < amp.max() < 10.0  # la fuente es de amplitud unidad (como en el resto de tests)
    # el campo se atenúa dentro del tejido: hay pérdidas (σ > 0)
    assert amp[g.nz - 12, g.nx // 2] < amp[g.nz // 2 - 6, g.nx // 2] * 1.5


# --- verificación frente a fuentes publicadas (docs/validacion/tejidos_cuerpo.md) ------------------------------
@pytest.mark.parametrize(
    "tissue, t1_15, t1_3, t2_3",
    [("brain_white", 884, 1084, 69), ("brain_grey", 1100, 1820, 99), ("heart", 1030, 1471, 47),
     ("cartilage", 1024, 1168, 27), ("liver", 586, 809, 34), ("spleen", 1057, 1328, 61), ("nerve", 800, 1000, 78)],
)
def test_mri_stanisz_bazelaire(tissue, t1_15, t1_3, t2_3):
    # Stanisz 2005 (cerebro, corazón, cartílago, nervio) y de Bazelaire 2004 (hígado, bazo); tolerancia 3 %.
    assert mri.MRI[tissue].at_field(1.5)[1] == pytest.approx(t1_15, rel=0.03)
    assert mri.MRI[tissue].at_field(3.0)[1] == pytest.approx(t1_3, rel=0.03)
    assert mri.MRI[tissue].at_field(3.0)[2] == pytest.approx(t2_3, rel=0.03)


@pytest.mark.parametrize(
    "tissue, h, c, o",
    [("liver", 10.2, 13.2, 72.3), ("spleen", 10.3, 11.2, 74.3), ("heart", 10.4, 13.5, 72.2),
     ("kidney", 10.3, 12.6, 72.9), ("stomach", 10.5, 11.4, 75.0), ("bladder", 10.5, 9.6, 76.1),
     ("tooth", 2.3, 9.5, 42.6), ("cartilage", 9.6, 9.9, 74.4), ("lens", 9.6, 19.5, 64.6)],
)
def test_composicion_icrp110(tissue, h, c, o):
    comp = xray.COMPOSITION[tissue]
    assert (comp["H"], comp["C"], comp["O"]) == (h, c, o)
    assert sum(comp.values()) == pytest.approx(100.0, abs=0.6)
