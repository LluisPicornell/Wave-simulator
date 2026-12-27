"""Calor depositado por las ondas y ecuación de Pennes (docs/validacion/termico.md)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.lang import Session
from wavesim.materials import register_material
from wavesim.materials.acoustic import ACOUSTIC
from wavesim.materials.thermal import THERMAL
from wavesim.materials.tissues import TISSUES
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.materials.thermal import water_fraction
from wavesim.thermal import arrhenius_rate, cem43_rate, simulate_heating, vasodilation
from wavesim.ultrasound.elastic_fdtd import ElasticSolver

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import thermal_validation as tv  # noqa: E402

BOTH = [("muscle", -1.0), ("cortical_bone", -1e-3)]


@pytest.mark.parametrize("layers, options, tolerance", [
    (BOTH, {}, 0.005),
    (BOTH, {"kind": "force_x", "anisotropic_bone": True}, 0.005),
    ([("muscle", -1.0)], {"nonlinear": True, "amplitude": 1e6}, 0.015),
], ids=["interfaz", "ondas S y hueso anisótropo", "no lineal"])
def test_el_calor_es_la_energia_que_entra_y_no_sale(layers, options, tolerance):
    pytest.importorskip("numba", reason="con NumPy tarda minutos; test_calor_igual_con_numpy cubre el otro núcleo")
    heat, inflow = tv.energy_balance(layers, 0.1e-3, **options)
    assert inflow > 0
    assert heat == pytest.approx(inflow, rel=tolerance)


def test_calor_igual_con_numpy_y_nulo_sin_atenuacion():
    pytest.importorskip("numba")

    def heat(**kw):
        g = Grid2D(70, 70, 0.15e-3, 0.0, 0.0)
        labels = np.full(g.shape, TISSUE_INDEX["muscle"], np.uint8)
        labels[40:] = TISSUE_INDEX["cortical_bone"]
        s = ElasticSolver(Phantom(g, labels), 1e6, npml=10, scattering=0.0, **kw)
        s.vz[30, 35] = 1.0
        return s.run(150, track_heat=True).heat

    reference = heat(backend="numpy")
    assert reference.min() >= 0 and reference.max() > 0
    np.testing.assert_allclose(heat(backend="numba"), reference, atol=1e-4 * reference.max())
    assert not heat(attenuation=False).any()


def _spot_3d():
    return tv.gaussian_spot(0.5e-3, dimensions=3)


@pytest.mark.parametrize("case, tolerance", [
    (tv.uniform_heating, 0.002), (tv.gaussian_spot, 0.005), (_spot_3d, 0.015), (tv.cooled_layers, 0.002)])
def test_ecuacion_del_calor_frente_a_soluciones_exactas(case, tolerance):
    sim, exact = case()
    assert np.abs(sim - exact).max() < tolerance * exact.max()


def test_el_riego_que_sube_con_la_temperatura_frena_el_calentamiento():
    """Con la respuesta del tejido el músculo se calienta menos, y menos cuanto más caliente está."""
    g = Grid2D(12, 12, 1e-3, 0.0, 0.0)
    ph = Phantom(g, np.full(g.shape, TISSUE_INDEX["muscle"], np.uint8))
    for power, least in ((2e4, 0.85), (1e5, 0.5)):
        fixed, variable = (simulate_heating(ph, np.full(g.shape, power), 600.0, response=r).peak.max() - 37
                           for r in (False, True))
        assert least * fixed < variable < fixed
    # el riego de la tabla es el de reposo: a 37 °C no se toca, y llega a su máximo a 45 °C
    most = np.full(3, 4.0)
    np.testing.assert_allclose(vasodilation(np.array([37.0, 45.0, 60.0]), most), [1.0, 4.0, 4.0])
    assert 1.5 < vasodilation(np.array(40.0), np.array(4.0)) < 2.5


def test_coagulacion_y_ebullicion():
    """Arrhenius mata el tejido en el tiempo que toca, y el agua se lleva su calor latente antes de pasar de 100 °C."""
    assert arrhenius_rate(np.array(44.0)) == 0  # por debajo de 45 °C no se acumula daño (ver wavesim/thermal.py)
    seconds = 1 / arrhenius_rate(np.array([50.0, 60.0]))
    assert 30 < seconds[0] < 300 and 1 < seconds[1] < 10

    g = Grid2D(3, 3, 1e-3, 0.0, 0.0)
    ph = Phantom(g, np.full(g.shape, TISSUE_INDEX["muscle"], np.uint8))
    power = 4e7  # tanta que la celda sólo pierde una parte pequeña por los lados
    r = simulate_heating(ph, np.full(g.shape, power), 200.0, samples=400)
    assert r.necrosis.min() > 0.999
    rho, p = ACOUSTIC["muscle"].density, THERMAL["muscle"]
    warm = rho * p.heat_capacity * (100.0 - 37.0) / power  # hasta que hierve
    boiling = rho * water_fraction(p) * 2.26e6 / power  # lo que dura la meseta
    at = lambda t: r.hottest[min(int(np.searchsorted(r.t, t)), len(r.t) - 1)]  # noqa: E731
    assert at(0.8 * warm) < 100.0
    assert at(1.2 * warm) == pytest.approx(100.0, abs=0.5) and at(0.9 * (warm + boiling)) == pytest.approx(100.0, abs=1)
    assert at(1.3 * (warm + boiling)) > 150.0


def test_dosis_termica():
    np.testing.assert_allclose(cem43_rate(np.array([42.0, 43.0, 44.0, 46.0])), [0.25, 1.0, 2.0, 8.0])
    g = Grid2D(4, 4, 1e-3, 0.0, 0.0)
    ph = Phantom(g, np.full(g.shape, TISSUE_INDEX["hematoma"], np.uint8))
    r = simulate_heating(ph, np.zeros(g.shape), 600.0, baseline=43.0)
    np.testing.assert_allclose(r.dose, 10.0, rtol=1e-9)
    assert r.t[-1] == pytest.approx(600.0)


def test_agrupar_celdas_no_cambia_la_energia():
    g = Grid2D(80, 80, 0.1e-3, 0.0, 0.0)
    ph = Phantom(g, np.full(g.shape, TISSUE_INDEX["muscle"], np.uint8))
    q = np.random.default_rng(0).uniform(0, 1e5, g.shape)
    fine, coarse = (simulate_heating(ph, q, 5.0, dx=dx) for dx in (None, 0.4e-3))
    assert coarse.grid.shape == (20, 20) and coarse.grid.x[0] == pytest.approx(0.15e-3)
    assert (coarse.final - 37).mean() == pytest.approx((fine.final - 37).mean(), rel=1e-3)


def test_entradas_que_no_valen():
    g = Grid2D(4, 4, 1e-3, 0.0, 0.0)
    ph = Phantom(g, np.zeros(g.shape, np.uint8))
    with pytest.raises(ValueError, match="exposición"):
        simulate_heating(ph, np.zeros(g.shape), 0.0)
    with pytest.raises(ValueError, match="celdas"):
        simulate_heating(ph, np.zeros((3, 4)), 1.0)
    with pytest.raises(ValueError, match="convección"):
        simulate_heating(ph, np.zeros(g.shape), 1.0, convection=0.0)


def test_todos_los_tejidos_tienen_propiedades_termicas():
    assert {k for k in TISSUES if "·" not in k} <= THERMAL.keys()
    key = register_material("gel frío", "water", thermal_conductivity=2.0, perfusion=5.0)
    assert (THERMAL[key].conductivity, THERMAL[key].heat_capacity, THERMAL[key].perfusion) == (2.0, 4178.0, 5.0)


# --- en el lenguaje ---------------------------------------------------------
BLOCK = "cuerpo b { anatomia: vacio, ancho: 12 mm, profundidad: 12 mm, relleno: musculo }\n"


def wave(emitter: str) -> str:
    return BLOCK + ("onda w { cuerpo: b, resolucion: 0.15 mm, moteado: falso, emisor { posicion: [0, 1] mm, "
                    f"ancho: 8 mm, frecuencia: 1 MHz, {emitter} }} }}\n")


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    return Session(tmp_path_factory.mktemp("calor"))


def test_calentamiento_con_ultrasonido(session):
    """Con «riego: fijo» (la ecuación lineal) el calor va con el cuadrado de la presión."""
    rise = []
    for pressure in (50, 100):
        session.run(wave(f"senal: continua, amplitud: {pressure} kPa")
                    + "calentamiento c { origen: w, duracion: 20 s, riego: fijo }\n")
        rise.append(session.names["c"].get("aumento").data.max())
    assert rise[1] == pytest.approx(4 * rise[0], rel=1e-3) and rise[0] > 0.01
    # donde la onda es casi plana la potencia es 2 alfa I, con la intensidad que da la presión de ese punto
    a = ACOUSTIC["muscle"]
    alpha = a.alpha_p * 100 / 8.686
    d = session.names["w"].data
    cells = np.ix_(np.abs(d["gz"] - 6e-3) < 1e-3, np.abs(d["gx"]) < 2e-3)
    plane = 2 * alpha * d["peak"][cells] ** 2 / (2 * a.density * a.c_p)
    assert d["heat"][cells].mean() == pytest.approx(plane.mean(), rel=0.05)


def test_calentamiento_con_pulsos_y_con_microondas(session):
    code = wave("amplitud: 1000 kPa") + "".join(
        f"calentamiento c{k} {{ origen: w, duracion: 5 s, repeticion: {k} kHz, riego: fijo }}\n" for k in (1, 3))
    code += "microondas m { cuerpo: b, frecuencia: 2.45 GHz }\n" + "".join(
        f"calentamiento m{k} {{ origen: m, duracion: 30 s, densidad: {k} W/m2, riego: fijo }}\n" for k in (10, 50))
    session.run(code)
    for low, high, ratio in (("c1", "c3", 3), ("m10", "m50", 5)):
        a, b = (session.names[n].get("aumento").data.max() for n in (low, high))
        assert a > 0 and b == pytest.approx(ratio * a, rel=1e-3)
    assert session.names["c1"].get("curva").y[0] == pytest.approx(37.0)


@pytest.mark.parametrize("signal, options, message", [
    ("senal: continua", "repeticion: 1 kHz", "sólo vale"), ("ancho_banda: 60 %", "densidad: 1 W/m2", "microondas"),
    ("ancho_banda: 60 %", "repeticion: 900 kHz", "no caben")])
def test_errores_del_calentamiento(session, signal, options, message):
    check = session.check(wave(signal) + f"calentamiento c {{ origen: w, {options} }}\n")
    assert message in check.errors[0].message
