"""Corrección de la dispersión numérica (``wavesim.ultrasound.dispersion``) frente a la onda plana exacta."""

import warnings

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.signals import gaussian_pulse
from wavesim.phantoms.limb3d import Grid3D, homogeneous_phantom
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.ultrasound import ElasticSolver, Receiver, Source
from wavesim.ultrasound.dispersion import _fourier_at, correct, predistort
from wavesim.ultrasound.elastic3d import ElasticSolver3D, Receiver3D, Source3D
from wavesim.ultrasound.medium import ElasticMedium

F0, RHO, C, NPML = 1e6, 1000.0, 1500.0, 20
N_LAMBDA = 15


def _pulse(t):
    return gaussian_pulse(t, F0, t0=5e-6)


def _plane_wave_error(ppw, kind="pressure", quantity="p", c=C, **kw):
    """Error L2 de la traza a ``N_LAMBDA`` longitudes de onda de una fila de celdas emisoras en un fluido.

    ``c``: velocidad del fluido; ``ppw`` y ``N_LAMBDA`` se refieren siempre a ``C``. Sin pedirla no se corrige.
    """
    kw.setdefault("dispersion_correction", False)
    dx = C / F0 / ppw
    j0 = NPML + 3 * ppw
    j1 = j0 + N_LAMBDA * ppw
    g = Grid2D(6, j1 + 3 * ppw + NPML, dx)
    zero = np.zeros(g.shape)
    med = ElasticMedium(np.full(g.shape, RHO), np.full(g.shape, c), zero, zero, zero, np.zeros(0), F0)
    ph = Phantom(g, np.full(g.shape, TISSUE_INDEX["water"], np.int16))
    s = ElasticSolver(ph, F0, npml=NPML, medium=med, **kw)
    nt = int((N_LAMBDA * C / F0 / c + 10e-6) / s.dt)
    t = s.time_axis(nt)
    source = Source(np.full(6, j0), np.arange(6), np.zeros(6, int), _pulse(t)[None], kind)
    s.add_source(source)
    s.add_receiver("r", Receiver(np.array([j1]), np.array([3]), np.array([0]), 1, quantity))
    before = source.signals
    y = s.run(nt, track_peak=False).traces["r"][0]
    assert source.signals is before  # la corrección no toca las señales del usuario
    # vz está en j + 1/2, y la fuente de fuerza también
    path = (j1 - j0 + 0.5 * (quantity == "vz") - 0.5 * (kind == "force_z")) * dx
    exact = _pulse(t - path / c)
    if kind == "pressure" and quantity == "vz":
        exact = exact / (RHO * c)
    elif kind == "force_z" and quantity == "p":
        exact = exact * RHO * c
    return np.linalg.norm(y - exact) / np.linalg.norm(exact)


@pytest.mark.parametrize("kind", ["pressure", "force_z"])
@pytest.mark.parametrize("quantity", ["p", "vz"])
def test_solo_queda_el_error_espacial_de_cuarto_orden(kind, quantity):
    """Con cualquier fuente y receptor: cae ~16 veces al doblar la malla, a CFL fija (sin corregir, ~4)."""
    e12, e24 = (_plane_wave_error(n, kind, quantity, dispersion_correction=True) for n in (12, 24))
    assert e24 < 0.005
    assert e12 / e24 == pytest.approx(16, rel=0.1)
    assert _plane_wave_error(24, kind, quantity) > 15 * e24


def test_por_defecto_se_corrige_en_lineal_y_no_en_no_lineal():
    ph = Phantom(Grid2D(60, 60, 1e-4), np.full((60, 60), TISSUE_INDEX["water"], np.int16))
    for kw, expected in (({}, True), ({"nonlinear": True}, False), ({"dispersion_correction": False}, False),
                         ({"nonlinear": True, "dispersion_correction": True}, True)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert ElasticSolver(ph, F0, npml=10, **kw).dispersion_correction is expected, kw


def test_da_lo_mismo_con_cualquier_cfl():
    errors = [_plane_wave_error(12, dispersion_correction=True, cfl=c) for c in (0.3, 0.9)]
    assert errors[0] == pytest.approx(errors[1], rel=0.02)


def test_la_velocidad_de_referencia_quita_tambien_el_error_espacial():
    """Con el paso de tiempo que impone el hueso (CFL 0.4 en el tejido blando) y pocos puntos por longitud de onda, los
    errores temporal y espacial se compensan en parte: quitar sólo el temporal empeora."""
    raw, temporal, full = (_plane_wave_error(8, cfl=0.4, **kw) for kw in (
        {}, {"dispersion_correction": True}, {"dispersion_correction": True, "reference_speed": C}))
    assert temporal > 1.5 * raw
    assert full < 0.02 < raw / 5
    # En un medio un 6 % más lento o más rápido que la referencia sigue ganando a las otras dos
    for c in (0.94 * C, 1.06 * C):
        raw, temporal, full = (_plane_wave_error(8, c=c, cfl=0.4, **kw) for kw in (
            {}, {"dispersion_correction": True}, {"dispersion_correction": True, "reference_speed": C}))
        assert full < 0.75 * min(raw, temporal)


def test_corrige_tambien_el_solver_3d():
    ppw = 12
    dx = C / F0 / ppw
    k0, k1 = NPML + 2 * ppw, NPML + 14 * ppw
    g = Grid3D(4, 4, k1 + 2 * ppw + NPML, dx)
    k, j, i = (a.ravel() for a in np.meshgrid([k0], range(4), range(4), indexing="ij"))
    errors = {}
    for name, kw in (("sin", {}), ("temporal", {"dispersion_correction": True}),
                     ("completa", {"dispersion_correction": True, "reference_speed": C})):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = ElasticSolver3D(homogeneous_phantom(g), F0, npml=(NPML, 0, 0), attenuation=False, **kw)
        c = float(s.medium.cp.flat[0])
        nt = int(((k1 - k0) * dx / c + 10e-6) / s.dt)
        t = s.time_axis(nt)
        s.add_source(Source3D(k, j, i, np.zeros(16, int), _pulse(t)[None]))
        s.add_receiver("r", Receiver3D(np.array([k1]), np.array([2]), np.array([2]), np.array([0]), 1))
        y = s.run(nt).traces["r"][0]
        exact = _pulse(t - (k1 - k0) * dx / c)
        errors[name] = np.linalg.norm(y - exact) / np.linalg.norm(exact)
    assert errors["temporal"] < 0.05 and errors["sin"] > 5 * errors["temporal"]
    assert errors["completa"] < 0.01


@pytest.mark.parametrize("spacing", [None, (1.5e-4, C)])
def test_predistort_y_correct_son_inversas(spacing):
    dt = 2e-8
    t = (np.arange(1500) + 1) * dt
    x = np.stack([_pulse(t - d) for d in (0.0, 4e-6, 15e-6)])
    back = correct(predistort(x, dt, 0.0, spacing), dt, 0.0, spacing)
    assert np.abs(back - x).max() < 1e-4
    assert not predistort(np.zeros((2, 50)), dt, 0.5).any()


@pytest.mark.parametrize("n", [1, 2, 7, 100, 1001])
def test_transformada_no_uniforme_es_la_suma_directa(n):
    rng = np.random.default_rng(n)
    x, theta = rng.standard_normal((3, n)), np.sort(rng.uniform(0, np.pi, 40))
    direct = x @ np.exp(-1j * np.outer(np.arange(n), theta))
    assert np.abs(_fourier_at(x, theta) - direct).max() < 1e-11 * np.abs(direct).max()
