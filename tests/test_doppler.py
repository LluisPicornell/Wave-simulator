"""Doppler color y espectral: el moteado de la sangre corre entre emisiones y la fase del eco lo cuenta.

Un vaso recto inclinado dentro de músculo, a 5 MHz: cada tanda son unas cuantas simulaciones pequeñas.
"""

import importlib.util

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.ultrasound.doppler import (BloodFlow, Pulse, cardiac_curve, doppler_scan, flow_fraction, gate_spectrum,
                                        moved_noise, vector_doppler_scan, vector_velocity, velocity_map, wall_filter)

F0, C0 = 5e6, 1540.0
needs_numba = pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="necesita Numba")


def _vessel(angle_deg: float, radius: float = 3e-3, nx: int = 200, nz: int = 240, profile: str = "tapon",
            speed: float = 0.3, seed: int = 7):
    """Músculo con un vaso recto que cruza el corte a ``angle_deg`` del eje del haz, y su flujo."""
    g = Grid2D(nx, nz, C0 / F0 / 8)
    labels = np.full((nz, nx), TISSUE_INDEX["muscle"], np.uint8)
    Z, X = np.meshgrid(g.z, g.x, indexing="ij")
    angle = np.deg2rad(angle_deg)
    way = (float(np.sin(angle)), float(np.cos(angle)))
    middle = (0.5 * (g.x[0] + g.x[-1]), 0.5 * (g.z[0] + g.z[-1]))
    across = (X - middle[0]) * way[1] - (Z - middle[1]) * way[0]
    labels[np.abs(across) <= radius] = TISSUE_INDEX["blood"]
    noise = np.random.default_rng(seed).standard_normal((nz, nx)).astype(np.float32)
    return Phantom(g, labels, heterogeneity=noise), BloodFlow(speed, way, profile=profile), middle, way


def test_el_perfil_de_poiseuille_va_de_cero_en_la_pared_a_uno_en_el_eje():
    """El tapón mueve toda la sangre igual; el perfil parabólico, cada lámina a lo suyo."""
    phantom, flow, *_ = _vessel(0.0, profile="poiseuille")
    blood = phantom.labels == TISSUE_INDEX["blood"]
    part = flow_fraction(phantom, flow)
    assert np.all(part[~blood] == 0.0)
    assert part[blood].max() == pytest.approx(1.0, abs=0.02)
    assert part[blood].min() < 0.2  # la primera capa, pegada a la pared
    # En el corte, el vaso es una franja, y la media de la parábola a lo ancho de una franja son dos tercios
    assert part[blood].mean() == pytest.approx(2 / 3, abs=0.05)
    flat = flow_fraction(phantom, BloodFlow(flow.speed, flow.direction, profile="tapon"))
    assert np.array_equal(flat, blood.astype(np.float32))


@pytest.mark.parametrize("angle, along", [(0.0, 0), (90.0, 1)])
def test_el_perfil_varia_a_lo_ancho_del_vaso_y_no_a_lo_largo(angle, along):
    """Un vaso vertical y otro horizontal que salen de la imagen: el borde no es pared."""
    phantom, flow, *_ = _vessel(angle, radius=1e-3, profile="poiseuille")
    part = flow_fraction(phantom, flow)
    assert np.ptp(part, axis=along).max() == 0.0
    across = part.take(0, axis=along)
    assert across.max() == pytest.approx(1.0)
    assert across[across > 0].mean() == pytest.approx(2 / 3, abs=0.02)


def test_lo_que_se_mueve_es_solo_la_sangre():
    """Fuera del vaso el moteado se queda clavado, y dentro cambia pero conserva su fuerza."""
    phantom, flow, *_ = _vessel(30.0)
    blood = phantom.labels == TISSUE_INDEX["blood"]
    moved = moved_noise(phantom, flow, 1e-3)
    assert np.array_equal(moved[~blood], phantom.heterogeneity[~blood])
    assert not np.allclose(moved[blood], phantom.heterogeneity[blood])
    # El desplazamiento es por fase, así que la varianza del moteado no se suaviza
    assert moved[blood].std() == pytest.approx(phantom.heterogeneity[blood].std(), rel=0.1)
    assert np.array_equal(moved_noise(phantom, flow, 0.0), phantom.heterogeneity)


def test_el_filtro_de_pared_se_lleva_lo_que_no_se_mueve():
    """Una rampa en el tiempo es lo que deja un eco fijo que se va apagando, y el filtro de grado 1 la borra."""
    n, shape = 8, (3, 4)
    still = np.linspace(1.0, 2.0, n)[:, None, None] * np.ones(shape)
    turning = np.exp(2j * np.pi * 0.2 * np.arange(n))[:, None, None] * np.ones(shape)
    out = wall_filter(still + turning, order=1)
    assert np.abs(out).max() < 1.2  # queda lo que gira, no la rampa
    assert np.allclose(wall_filter(still, order=1), 0.0, atol=1e-9)
    with pytest.raises(ValueError, match="más de"):
        wall_filter(np.ones((2, 2, 2)), order=1)


def test_kasai_mide_la_fase_que_se_le_pone():
    """Sin simular nada: un desfase constante entre emisiones es una velocidad conocida."""
    prf, n = 4e3, 10
    limit = C0 * prf / (4 * F0)
    for share in (0.4, -0.6):  # ciclos enteros en la tanda, así que el filtro de grado 0 no tiene nada que quitar
        phase = np.pi * share
        frames = np.exp(1j * phase * np.arange(n))[:, None, None] * np.ones((1, 2, 2))
        out = velocity_map(frames, F0, prf, np.zeros(2), np.zeros(2), order=0)
        assert np.allclose(out.velocity, share * limit, rtol=1e-6)
        assert np.all(out.spread < 1e-6)  # una sola velocidad: el espectro no tiene anchura


@needs_numba
@pytest.mark.parametrize("angle, speed", [(60.0, 0.3), (120.0, 0.3)])
def test_el_doppler_mide_la_velocidad_a_lo_largo_del_haz(angle, speed):
    """La velocidad medida es la componente axial, con el signo de la convención: positiva hacia la sonda."""
    phantom, flow, middle, way = _vessel(angle, speed=speed)
    image = doppler_scan(phantom, flow, f0=F0, prf=4e3, ensemble=8, keep_frames=True,
                         max_depth=0.9 * phantom.grid.nz * phantom.grid.dx)
    Z, X = np.meshgrid(image.z, image.x, indexing="ij")
    inside = np.abs((X - middle[0]) * way[1] - (Z - middle[1]) * way[0]) <= 2e-3
    want = -speed * way[1]
    assert np.median(image.velocity[inside]) == pytest.approx(want, rel=0.15)
    quiet = np.abs((X - middle[0]) * way[1] - (Z - middle[1]) * way[0]) > 3.2e-3  # ya fuera de la pared
    # El filtro de pared deja el vaso más de 20 dB por encima del tejido quieto (medido: unos 25)
    assert np.median(image.power[inside]) > 20 * np.median(image.power[quiet])
    speeds, spectrum = gate_spectrum(image, inside & (np.abs(Z - middle[1]) < 1e-3))
    assert speeds[np.argmax(spectrum)] == pytest.approx(want, abs=1.5 * (speeds[1] - speeds[0]))


@needs_numba
def test_sin_componente_axial_no_hay_doppler():
    """Un vaso paralelo a la sonda no da velocidad, aunque la sangre corra."""
    phantom, flow, middle, way = _vessel(90.0, speed=0.4)
    image = doppler_scan(phantom, flow, f0=F0, prf=4e3, ensemble=8,
                         max_depth=0.9 * phantom.grid.nz * phantom.grid.dx)
    Z, X = np.meshgrid(image.z, image.x, indexing="ij")
    inside = np.abs((X - middle[0]) * way[1] - (Z - middle[1]) * way[0]) <= 2e-3
    assert abs(float(np.median(image.velocity[inside]))) < 0.1 * image.nyquist


@needs_numba
def test_por_encima_de_nyquist_el_signo_se_da_la_vuelta():
    """Lo que pasa de la velocidad de Nyquist se envuelve, como en cualquier Doppler pulsado."""
    phantom, flow, middle, way = _vessel(30.0, speed=0.8)
    image = doppler_scan(phantom, flow, f0=F0, prf=4e3, ensemble=8,
                         max_depth=0.9 * phantom.grid.nz * phantom.grid.dx)
    Z, X = np.meshgrid(image.z, image.x, indexing="ij")
    inside = np.abs((X - middle[0]) * way[1] - (Z - middle[1]) * way[0]) <= 2e-3
    axial = -0.8 * way[1]
    wrapped = axial - 2 * image.nyquist * np.round(axial / (2 * image.nyquist))
    assert abs(axial) > image.nyquist, "el caso tiene que pasarse de Nyquist"
    assert np.median(image.velocity[inside]) == pytest.approx(wrapped, abs=0.3 * image.nyquist)


def test_lo_que_el_doppler_necesita():
    phantom, flow, *_ = _vessel(30.0)
    with pytest.raises(ValueError, match="perfil desconocido"):
        BloodFlow(0.2, (1.0, 0.0), profile="plano")
    with pytest.raises(ValueError, match="no puede ser cero"):
        BloodFlow(0.2, (0.0, 0.0))
    with pytest.raises(ValueError, match="no tiene moteado"):
        moved_noise(Phantom(phantom.grid, phantom.labels), flow, 1e-3)
    with pytest.raises(ValueError, match="no tiene blood"):
        flow_fraction(Phantom(phantom.grid, np.zeros_like(phantom.labels), heterogeneity=phantom.heterogeneity), flow)
    image = velocity_map(np.ones((4, 2, 2), complex), F0, 4e3, np.zeros(2), np.zeros(2), order=0)
    with pytest.raises(ValueError, match="keep_frames"):
        gate_spectrum(image, np.ones((2, 2), bool))


# --- pulso cardiaco ---------------------------------------------------------
def test_la_forma_del_pulso_tiene_el_pico_y_el_suelo_que_se_le_piden():
    pulse = Pulse.arterial(rate=1.2, resistive_index=0.7)
    wave = np.array(pulse.shape)
    assert wave.max() == pytest.approx(1.0, abs=1e-3) and wave.min() == pytest.approx(0.3, abs=1e-3)
    assert (wave.max() - wave.min()) / wave.max() == pytest.approx(0.7, abs=1e-3)  # el índice de resistencia
    assert float(pulse.speed(0.0)) == pytest.approx(float(pulse.speed(1.0)))  # periódico, sin salto al volver
    assert float(pulse.speed(2.25)) == pytest.approx(float(pulse.speed(0.25)))
    assert wave.min() < pulse.mean < 1.0
    assert float(np.argmax(wave)) / wave.size == pytest.approx(0.12, abs=0.01)  # el pico, al final de la subida
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError, match="índice de resistencia"):
            Pulse.arterial(resistive_index=bad)
    with pytest.raises(ValueError, match="frecuencia positiva"):
        Pulse(0.0, (1.0,) * 8)


def test_lo_que_avanza_la_sangre_es_la_integral_del_pulso():
    pulse = Pulse.arterial(rate=1.2)
    cycle = 1 / pulse.rate
    assert pulse.travel(cycle) == pytest.approx(pulse.mean * cycle, rel=1e-3)  # un ciclo entero, la media
    assert pulse.travel(7 * cycle) == pytest.approx(7 * pulse.mean * cycle, rel=1e-3)
    # aditivo: lo que corre en dos tramos seguidos es lo que corre de golpe
    whole = pulse.travel(0.30, 0.10)
    assert whole == pytest.approx(pulse.travel(0.12, 0.10) + pulse.travel(0.18, 0.10 + 0.12 * pulse.rate), rel=1e-6)
    # en un tramo corto es la velocidad de ese punto por el tiempo
    assert pulse.travel(1e-4, 0.05) == pytest.approx(float(pulse.speed(0.05)) * 1e-4, rel=0.02)
    flat = Pulse(2.0, (1.0,) * 16)
    assert flat.travel(0.123, 0.3) == pytest.approx(0.123)


def test_con_el_pulso_el_ruido_corre_lo_que_dice_la_forma_de_onda():
    """Con un pulso plano da lo mismo que sin pulso; con el arterial, lo que avanza en esa fase."""
    phantom, flow, *_ = _vessel(30.0, profile="tapon", speed=0.4)
    steady = BloodFlow(flow.speed, flow.direction, profile="tapon", pulse=Pulse(1.0, (1.0,) * 16))
    assert np.allclose(moved_noise(phantom, steady, 2e-3, phase=0.37), moved_noise(phantom, flow, 2e-3), atol=1e-5)
    beating = BloodFlow(flow.speed, flow.direction, profile="tapon", pulse=Pulse.arterial())
    assert beating.travel(2e-3, 0.0) == pytest.approx(0.4 * beating.pulse.travel(2e-3, 0.0))
    slow = beating.travel(2e-3, 0.5)  # a media diástole va más despacio que en el pico
    fast = beating.travel(2e-3, 0.10)
    assert fast > 1.5 * slow
    assert np.allclose(moved_noise(phantom, beating, 2e-3, phase=0.10),
                       moved_noise(phantom, BloodFlow(fast / 2e-3, flow.direction, profile="tapon"), 2e-3), atol=1e-5)
    assert beating.speed_at(0.5) == pytest.approx(0.4 * float(beating.pulse.speed(0.5)))


@needs_numba
def test_la_velocidad_medida_sigue_el_latido():
    """Una tanda en cada fase del ciclo: la velocidad axial va con la forma de onda, picos y suelo incluidos."""
    phantom, flow, middle, way = _vessel(60.0, profile="tapon", speed=0.3)
    beating = BloodFlow(flow.speed, flow.direction, profile="tapon", pulse=Pulse.arterial(rate=1.2))
    phases = (0.0, 0.07, 0.3, 0.6)
    ensemble, prf = 12, 4e3
    # filtro de grado 0: con el de grado 1 y 8 emisiones la diástole (0.05 m/s) sale a 0.07, un 48 % alta, porque el
    # filtro se lleva parte de la sangre lenta (con 16 emisiones y grado 1, 3 % alta)
    measured = cardiac_curve(phantom, beating, phases, f0=F0, prf=prf, ensemble=ensemble, order=0,
                             max_depth=0.9 * phantom.grid.nz * phantom.grid.dx)
    # la tanda dura 2 ms de un latido de 830 ms: la velocidad es la de la mitad de la tanda
    mid = np.array(phases) + 0.5 * ensemble / prf * beating.pulse.rate
    want = -0.3 * way[1] * beating.pulse.speed(mid)
    assert abs(want).max() / abs(want).min() > 2.5, "el caso tiene que tener un pulso marcado"
    assert measured == pytest.approx(want, abs=0.1 * abs(want).max())  # medido: a 0.003 m/s como mucho
    with pytest.raises(ValueError, match="no lleva pulso"):
        cardiac_curve(phantom, flow, phases)


# --- Doppler vectorial ------------------------------------------------------
@pytest.mark.parametrize("angles", [(-15.0, 15.0), (0.0, 20.0), (-12.0, 0.0, 12.0)])
def test_dos_o_mas_angulos_dan_las_dos_componentes(angles):
    """Sin simular nada: lo que mediría cada ángulo (fórmula de la bisectriz) devuelve la velocidad que lo generó."""
    lateral, toward = np.array([[0.3, -0.1], [0.0, 0.2]]), np.array([[0.1, 0.25], [-0.2, 0.0]])
    theta = np.radians(angles)[:, None, None]
    measured = 0.5 * (-lateral * np.sin(theta) + toward * (1 + np.cos(theta)))
    got_lateral, got_toward = vector_velocity(measured, angles)
    assert np.allclose(got_lateral, lateral) and np.allclose(got_toward, toward)
    # con ruido y tres ángulos, mínimos cuadrados: el error baja con más ángulos
    noisy = measured + 0.002 * np.random.default_rng(3).standard_normal(measured.shape)
    assert np.abs(vector_velocity(noisy, angles)[0] - lateral).max() < 0.1


def test_el_doppler_vectorial_pide_angulos_distintos():
    with pytest.raises(ValueError, match="al menos dos ángulos"):
        vector_velocity(np.zeros((1, 3)), (10.0,))
    with pytest.raises(ValueError, match="al menos dos ángulos"):
        vector_velocity(np.zeros((2, 3)), (10.0, 10.0))
    phantom, flow, *_ = _vessel(30.0)
    with pytest.raises(ValueError, match="al menos dos ángulos"):
        vector_doppler_scan(phantom, flow, angles=(5.0,))


@needs_numba
@pytest.mark.parametrize("angle", [60.0, 30.0])
def test_el_doppler_vectorial_mide_el_vector_y_el_doppler_solo_la_componente_axial(angle):
    phantom, flow, middle, way = _vessel(angle, speed=0.3)
    image = vector_doppler_scan(phantom, flow, angles=(-15.0, 15.0), f0=F0, prf=4e3, ensemble=8,
                                max_depth=0.9 * phantom.grid.nz * phantom.grid.dx)
    Z, X = np.meshgrid(image.z, image.x, indexing="ij")
    inside = np.abs((X - middle[0]) * way[1] - (Z - middle[1]) * way[0]) <= 2e-3
    lateral, toward = 0.3 * way[0], -0.3 * way[1]
    # medido: 0.230 frente a 0.260 y 0.161 frente a 0.150 de lateral, y 1.4 % y 5 % de error en la axial
    assert np.median(image.lateral[inside]) == pytest.approx(lateral, abs=0.04)
    assert np.median(image.axial[inside]) == pytest.approx(toward, abs=0.02)
    assert np.median(image.speed[inside]) == pytest.approx(0.3, rel=0.15)
    assert np.median(image.direction[inside]) == pytest.approx(np.degrees(np.arctan2(lateral, toward)), abs=12.0)
    assert image.mask()[inside].mean() > 0.9
