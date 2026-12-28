"""Doppler color y espectral: el moteado de la sangre corre entre emisiones y la fase del eco lo cuenta.

Un vaso recto inclinado dentro de músculo, a 5 MHz: cada tanda son unas cuantas simulaciones pequeñas.
"""

import importlib.util

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.ultrasound.doppler import (BloodFlow, doppler_scan, flow_fraction, gate_spectrum, moved_noise,
                                        velocity_map, wall_filter)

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
