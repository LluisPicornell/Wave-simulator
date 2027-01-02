"""No linealidad acústica: armónicos, imagen armónica y su puerta en el lenguaje."""

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.lang import Session
from wavesim.materials import register_material
from wavesim.materials.acoustic import ACOUSTIC
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.ultrasound import ElasticMedium, ElasticSolver, LinearArray, Receiver, Source, simulate_scan
from wavesim.ultrasound.elastic3d import ElasticSolver3D, Receiver3D, Source3D, elastic_medium_3d
from wavesim.ultrasound.matrix import MatrixArray, simulate_volume
from wavesim.ultrasound.medium import elastic_medium

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("nonlinear_validation", ROOT / "benchmarks" / "nonlinear_validation.py")
nv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nv)

BACKENDS = ["numpy", pytest.param("numba", marks=pytest.mark.skipif(importlib.util.find_spec("numba") is None,
                                                                    reason="sin Numba"))]


def homogeneous(key: str, n=(90, 60), dx=0.1e-3) -> Phantom:
    g = Grid2D(n[1], n[0], dx)
    return Phantom(g, np.full(g.shape, TISSUE_INDEX[key], np.int16))


@pytest.mark.parametrize("backend", BACKENDS)
def test_onda_plana_sigue_la_solucion_de_fubini(backend):
    """Sin pérdidas y antes del choque, los armónicos son los de la serie de Fubini."""
    p0 = 5e6
    x_s = nv.shock_distance(p0, nv.F0, 1000.0, 1500.0, 3.5)
    sim, x = nv.plane_wave_harmonics(np.array([0.2, 0.4, 0.6]) * x_s, p0, 24, backend=backend)
    exact = np.array([[nv.fubini(n, s) for n in range(1, 4)] for s in x / x_s])
    error = np.abs(sim[:, :3] / exact - 1)
    assert error[:, 0].max() < 0.001
    assert error[:, 1].max() < 0.006
    assert error[:, 2].max() < 0.02


def test_segundo_armonico_con_atenuacion():
    """Generación, atenuación y desfase por dispersión a la vez, con la malla justa (8 celdas por λ en 2 f0)."""
    m = ACOUSTIC["muscle"]
    sim, x = nv.plane_wave_harmonics([20e-3, 40e-3], 2e5, 16, m.density, m.c_p, m.beta, m.alpha_p, m.y)
    exact = nv.quasilinear_second_harmonic(x, 2e5, m.density, m.c_p, m.beta, m.alpha_p, m.y)
    np.testing.assert_allclose(sim[:, 1], exact, rtol=0.01)


def test_haz_enfocado_en_capas_frente_a_kwave():
    """Haz de 1 MPa a través de agua, grasa y músculo, frente a datos guardados de k-Wave.

    Con dx = 0.1 mm (15 celdas por λ); con 0.05 mm las diferencias bajan de 3 a 5 veces (docs/validacion/no_lineal.md).
    """
    pytest.importorskip("numba", reason="con NumPy tarda minutos; su término no lineal lo cubre la prueba de Fubini")
    data = np.load(nv.DATA / "haz_kwave.npz")
    ref = data["components"]
    dx = float(data["dx"])
    t, plus, _ = nv.beam_wavesim(dx, 1.0)
    _, minus, _ = nv.beam_wavesim(dx, -1.0)
    sim = nv.beam_components(t, plus, minus)
    # picos de presión positivo y negativo, fundamental y 2.º armónico
    for k, tolerance in enumerate((0.035, 0.035, 0.045, 0.03)):
        assert np.abs(sim[k] - ref[k]).max() < tolerance * ref[k].max()
    # el armónico crece al avanzar hasta ser una quinta parte de la fundamental
    assert ref[3, 17] / ref[2, 17] > 0.2 > ref[3, 0] / ref[2, 0]


def _pulse(key: str, amplitude: float, **kw) -> np.ndarray:
    ph = homogeneous(key)
    kw.setdefault("dispersion_correction", False)  # lineal y no lineal se comparan sobre el mismo esquema
    s = ElasticSolver(ph, 1e6, npml=10, scattering=0.0, n_mechanisms=2, **kw)
    t = s.time_axis(500)
    s.add_source(Source(np.full(60, 14), np.arange(60), np.zeros(60, int),
                        amplitude * np.sin(2 * np.pi * 1e6 * t)[None] * (t < 2e-6)))
    s.add_receiver("r", Receiver(np.array([60]), np.array([30]), np.array([0]), 1))
    return s.run(500).traces["r"][0] / amplitude


def test_a_poca_presion_o_en_un_solido_es_lineal():
    linear = _pulse("water", 1.0, cfl=0.5)
    np.testing.assert_allclose(_pulse("water", 1.0, cfl=0.5, nonlinear=True), linear, atol=1e-5)
    assert np.abs(_pulse("water", 1e7, cfl=0.5, nonlinear=True) - linear).max() > 0.01
    # en el hueso el coeficiente es nulo: mismo resultado bit a bit aunque la presión sea enorme
    np.testing.assert_array_equal(_pulse("cortical_bone", 1e7, cfl=0.5, nonlinear=True),
                                  _pulse("cortical_bone", 1e7, cfl=0.5))


def test_numba_y_numpy_coinciden():
    pytest.importorskip("numba")
    a, b = (_pulse("fat", 3e6, nonlinear=True, backend=k) for k in ("numpy", "numba"))
    np.testing.assert_allclose(a, b, atol=2e-5 * np.abs(a).max())


def test_paso_que_mantiene_en_fase_los_armonicos():
    """El paso por defecto se acorta en modo no lineal, pero nunca pasa del estable; un ``cfl`` dado se respeta."""
    ph = homogeneous("muscle", dx=0.095e-3)  # 16 celdas por λ a 1 MHz
    kw = dict(scattering=0.0)
    linear = ElasticSolver(ph, 1e6, **kw).dt
    matched = ElasticSolver(ph, 1e6, nonlinear=True, **kw).dt
    assert 0.4 * linear < matched < 0.7 * linear
    assert ElasticSolver(ph, 1e6, nonlinear=True, cfl=0.9, **kw).dt > 0.95 * linear
    # con hueso manda la estabilidad
    ph.labels[40:60] = TISSUE_INDEX["cortical_bone"]
    assert ElasticSolver(ph, 1e6, nonlinear=True, **kw).dt <= ElasticSolver(ph, 1e6, cfl=0.9, nonlinear=True, **kw).dt


def test_avisos_y_errores_del_modo_no_lineal():
    ph = homogeneous("muscle", dx=0.15e-3)  # 10.5 celdas por λ a f0: bien en lineal, corto para 2 f0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ElasticSolver(ph, 1e6)
    with pytest.warns(UserWarning, match="2.º armónico"):
        ElasticSolver(ph, 1e6, nonlinear=True)
    ph = homogeneous("muscle", dx=0.08e-3)
    m = elastic_medium(ph, 1e6)
    bare = ElasticMedium(m.rho, m.cp, m.cs, m.tau_p, m.tau_s, m.tau_sigma, m.f0)
    with pytest.raises(ValueError, match="beta"):
        ElasticSolver(ph, 1e6, medium=bare, nonlinear=True)


# --------------------------------------------------------------------------
# En volumen
# --------------------------------------------------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_onda_plana_en_3d_sigue_la_solucion_de_fubini(axis, backend):
    p0 = 5e6
    x_s = nv.shock_distance(p0, nv.F0, 1000.0, 1500.0, 3.5)
    sim, x = nv.plane_wave_harmonics_3d(axis, np.array([0.2, 0.4]) * x_s, p0, 24, backend=backend)
    exact = np.array([[nv.fubini(n, s) for n in range(1, 4)] for s in x / x_s])
    error = np.abs(sim[:, :3] / exact - 1)
    assert error[:, 0].max() < 0.001
    assert error[:, 1].max() < 0.006
    assert error[:, 2].max() < 0.02


def _block(top: str, bottom: str) -> Phantom3D:
    g = Grid3D(28, 30, 60, 0.12e-3)
    labels = np.full(g.shape, TISSUE_INDEX[top], np.int16)
    labels[34:] = TISSUE_INDEX[bottom]
    return Phantom3D(g, labels)


def _pulse_3d(amplitude: float, top="muscle", bottom="fat", **kw) -> np.ndarray:
    s = ElasticSolver3D(_block(top, bottom), 0.8e6, npml=8, **{"n_mechanisms": 2, "cfl": 0.5, **kw})
    t = s.time_axis(420)
    j, i = (a.ravel() for a in np.mgrid[10:20, 9:19])
    s.add_source(Source3D(np.full(j.size, 12), j, i, np.zeros(j.size, int),
                          amplitude * np.sin(2 * np.pi * 0.8e6 * t)[None] * (t < 2.5e-6)))
    s.add_receiver("r", Receiver3D(np.array([12, 44]), np.array([15, 15]), np.array([14, 14]), np.array([0, 1]), 2))
    return s.run(420).traces["r"] / amplitude


@pytest.mark.parametrize("backend", BACKENDS)
def test_en_3d_a_poca_presion_o_en_un_solido_es_lineal(backend):
    kw = dict(backend=backend)
    linear = _pulse_3d(1.0, **kw)
    np.testing.assert_allclose(_pulse_3d(1.0, nonlinear=True, **kw), linear, atol=1e-5)
    assert np.abs(_pulse_3d(1e7, nonlinear=True, **kw) - linear).max() > 0.01
    bone = dict(top="cortical_bone", bottom="trabecular_bone", **kw)
    np.testing.assert_array_equal(_pulse_3d(1e7, nonlinear=True, **bone), _pulse_3d(1e7, **bone))


def test_numba_y_numpy_coinciden_en_3d():
    pytest.importorskip("numba")
    a, b = (_pulse_3d(3e6, bottom="cortical_bone", nonlinear=True, backend=k) for k in ("numpy", "numba"))
    np.testing.assert_allclose(a, b, atol=2e-5 * np.abs(a).max())


def test_opciones_del_modo_no_lineal_en_3d():
    ph = _block("muscle", "fat")
    linear, matched = (ElasticSolver3D(ph, 0.8e6, npml=8, nonlinear=on) for on in (False, True))
    assert matched.n_mech == linear.n_mech + 1  # la banda que hay que atenuar bien llega al 2.º armónico
    assert 0.4 * linear.dt < matched.dt < 0.9 * linear.dt
    assert ElasticSolver3D(ph, 0.8e6, npml=8, nonlinear=True, cfl=0.9).dt == pytest.approx(linear.dt, rel=0.02)
    with pytest.raises(ValueError, match="beta"):
        ElasticSolver3D(ph, 0.8e6, npml=8, medium=elastic_medium_3d(ph, 0.8e6), nonlinear=True)
    with pytest.raises(ValueError, match="continua"):
        ElasticSolver3D(ph, 0.8e6, npml=8, period=1 / 0.8e6, nonlinear=True)
    with pytest.warns(UserWarning, match="2.º armónico"):
        ElasticSolver3D(ph, 1.6e6, npml=8, nonlinear=True)


def test_imagen_armonica_en_volumen():
    f0, dx = 1e6, 1540.0 / 2e6 / 7
    side, up = 58, 14
    g = Grid3D(side, side, up + 76, dx, -0.5 * (side - 1) * dx, -0.5 * (side - 1) * dx, -up * dx)
    labels = np.full(g.shape, TISSUE_INDEX["muscle"], np.int16)
    labels[g.z >= 6e-3] = TISSUE_INDEX["fat"]
    low, high = (simulate_volume(Phantom3D(g, labels), MatrixArray((8, 8), 4 * dx, f0=f0, pressure=p), npml=12,
                                 scattering=0.0, harmonic=True) for p in (1e5, 4e5))
    rf = high.rf[0].reshape(64, -1)
    spectrum = np.abs(np.fft.rfft(rf, 4 * rf.shape[1])).mean(axis=0)
    peak = np.fft.rfftfreq(4 * rf.shape[1], high.t[1] - high.t[0])[spectrum.argmax()]
    assert len(high.rf) == 1 and peak == pytest.approx(2 * f0, rel=0.1)  # se escucha al doble de lo emitido
    # y el eco crece con el cuadrado de la presión
    assert np.abs(rf).max() / np.abs(low.rf[0]).max() == pytest.approx(16, rel=0.05)
    # los vóxeles son los de la frecuencia que se escucha, y la interfaz sale en su sitio
    assert high.grid.dx == pytest.approx(1540.0 / (2 * f0) / 4)
    line = high.envelope[:, high.grid.ny // 2, high.grid.nx // 2]
    assert high.grid.z[line.argmax()] == pytest.approx(6e-3, abs=0.3e-3)


def test_parametro_de_no_linealidad_de_los_materiales():
    assert ACOUSTIC["water"].beta == pytest.approx(3.5)
    assert ACOUSTIC["cortical_bone"].beta == 0.0
    assert ACOUSTIC["fat"].b_over_a > ACOUSTIC["muscle"].b_over_a > ACOUSTIC["water"].b_over_a
    gel = register_material("gel no lineal", "water", b_over_a=6.5)
    assert ACOUSTIC[gel].b_over_a == 6.5
    assert elastic_medium(homogeneous(gel), 1e6).beta[0, 0] == pytest.approx(4.25)


# --------------------------------------------------------------------------
# Imagen armónica
# --------------------------------------------------------------------------
def _harmonic_scan(amplitude: float, **kw):
    f0, dx = 2e6, 1540.0 / 4e6 / 7
    g = Grid2D(int(9e-3 / dx), int(11e-3 / dx), dx)
    labels = np.full(g.shape, TISSUE_INDEX["muscle"], np.int16)
    labels[int(7.5e-3 / dx):] = TISSUE_INDEX["fat"]
    probe = LinearArray(16, 1540.0 / 4e6, z=23 * dx, x_center=4.5e-3, f0=f0, amplitude=amplitude)
    return simulate_scan(Phantom(g, labels), f0, array=probe, scattering=0.0, **kw)


def test_imagen_armonica_por_inversion_de_pulso():
    low, high = _harmonic_scan(1e5, harmonic=True), _harmonic_scan(4e5, harmonic=True)
    assert len(low.results) == 2 and len(low.rf) == 1
    rf = high.rf[0]
    spectrum = np.abs(np.fft.rfft(rf, 4 * rf.shape[1])).mean(axis=0)
    peak = np.fft.rfftfreq(4 * rf.shape[1], high.t[1] - high.t[0])[spectrum.argmax()]
    assert peak == pytest.approx(4e6, rel=0.1)  # se escucha al doble de lo emitido
    # y el eco crece con el cuadrado de la presión
    assert np.abs(rf).max() / np.abs(low.rf[0]).max() == pytest.approx(16, rel=0.05)
    # la interfaz con la grasa sale en su sitio
    env = high.image.envelope.mean(axis=1)
    assert high.image.z[env.argmax()] == pytest.approx(7.5e-3, abs=0.3e-3)


def test_imagen_armonica_pide_una_sonda_sin_respuesta_propia():
    from wavesim.ultrasound import ElementResponse

    ph = homogeneous("water")
    probe = LinearArray(8, 0.3e-3, z=2.4e-3, x_center=3e-3, f0=2e6, response=ElementResponse(2e6))
    with pytest.raises(ValueError, match="response"):
        simulate_scan(ph, 2e6, array=probe, harmonic=True)


# --------------------------------------------------------------------------
# Lenguaje
# --------------------------------------------------------------------------
BLOCK = "cuerpo b { anatomia: vacio, relleno: musculo, ancho: 8 mm, profundidad: 10 mm }\n"


@pytest.fixture()
def session(tmp_path):
    s = Session(tmp_path)
    s.events = []
    s.emit = lambda kind, data: s.events.append((kind, data))
    return s


def test_onda_no_lineal_en_el_lenguaje(session):
    wave = "onda {} {{ cuerpo: b, no_lineal: {}, moteado: falso, emisor {{ posicion: [0, 1] mm, ancho: 7 mm, " \
           "frecuencia: 2 MHz, amplitud: 2000 kPa }}, receptor r {{ posicion: [0, 9] mm }} }}\n"
    session.run(BLOCK + wave.format("si_lineal", "falso") + wave.format("curvada", "verdadero") + """
funcion armonico(w) { devolver maximo(recortar(espectro(w.senales["r"]), 3.6 MHz, 4.4 MHz)) }
sea veces = armonico(curvada) / armonico(si_lineal)
""")
    assert session.names["veces"] > 5
    assert session.names["curvada"].dx == pytest.approx(session.names["si_lineal"].dx / 2)


def test_avisos_de_presion(session):
    def warnings_at(pressure):
        return [text for text, _ in session.check(
            BLOCK + "onda w { cuerpo: b, no_lineal: verdadero, emisor { posicion: [0, 1] mm, frecuencia: 3 MHz, "
                    f"ancho: 6 mm, amplitud: {pressure} }} }}").warnings]

    assert "apenas hay efectos" in warnings_at("1 kPa")[0]
    assert "choque" in warnings_at("20 MPa")[0]
    assert not warnings_at("500 kPa")


def test_ecografia_armonica_en_el_lenguaje(session):
    session.run(BLOCK + "ecografia e { cuerpo: b, frecuencia: 1 MHz, armonico: verdadero, profundidad: 9 mm }")
    eco = session.names["e"]
    assert "armónica" in eco.get("imagen").name
    check = session.check(BLOCK + "ecografia e { cuerpo: b, frecuencia: 1 MHz, presion: 500 kPa }")
    assert "armónica" in check.errors[0].message and "verdadero" in check.errors[0].hint


def test_decibelios_de_una_curva(session):
    session.run("sea c = db(curva([0, 1, 2], [0, 5, 10]) / 10)")
    np.testing.assert_allclose(session.names["c"].y, [-120, 20 * np.log10(0.5), 0])
    assert "cociente" in session.check("sea c = db(curva([0, 1] s, [1, 2] kPa))").errors[0].message
