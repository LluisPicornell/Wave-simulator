"""Monte Carlo de luz en 3D: soluciones exactas, MCML, difusión y coherencia interna."""

from pathlib import Path

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.em import montecarlo3d as mc
from wavesim.em.montecarlo3d import LightDetector, LightSource, VoxelMedium, simulate_light
from wavesim.materials import optical
from wavesim.particles._transport import HAS_NUMBA

pytestmark = pytest.mark.skipif(not HAS_NUMBA, reason="sin Numba, estos fotones tardan minutos")
DATA = Path(__file__).parents[1] / "benchmarks" / "data" / "cross_optica"


def _slab(mua, mus, g, n, thickness, dx, width, n_outer=1.0):
    nx, nz = int(round(width / dx)) | 1, int(round(thickness / dx))
    grid = Grid3D(nx, nx, nz, dx, -(nx // 2) * dx, -(nx // 2) * dx, 0.5 * dx)
    return VoxelMedium(np.zeros(grid.shape, np.uint8), *(np.array([float(v)]) for v in (mua, mus, g, n)), grid, n_outer)


def _ball(radius, n_cells, mua, n=1.4):
    grid = Grid3D(n_cells, n_cells, n_cells, 1.0, *3 * (-(n_cells - 1) / 2,))
    z, y, x = np.meshgrid(grid.z, grid.y, grid.x, indexing="ij")
    labels = (x * x + y * y + z * z < radius**2).astype(np.uint8)
    return VoxelMedium(labels, np.array([0.0, mua]), np.array([0.0, 1e-9]), np.zeros(2), np.array([1.0, n]), grid)


DOWN = LightSource((0.0, 0.0, -1e-3), (0.0, 0.0, 1.0))


def test_van_de_hulst_slab():
    """Losa de profundidad óptica 2, albedo 0.9 y g = 0.75, sin salto de índice: R + T = 0.09739 + 0.66096."""
    r = simulate_light(_slab(1e3, 9e3, 0.75, 1.0, 2e-4, 2e-5, 6e-3), DOWN, 400_000)
    assert r.escaped == pytest.approx(0.75835, abs=4 * r.sem["escaped"] + 2e-4)
    assert r.balance == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("name, n", [("a", 1.0), ("c", 1.4)])
def test_deep_muscle_against_mcml(name, n):
    """Reflectancia y fluencia por planos de un músculo de 5 cm, con y sin salto de índice, frente a MCML."""
    g = optical.OPTICAL["muscle"].anisotropy
    mua, mus = optical.mu_a("muscle", 800.0), optical.mu_s_reduced("muscle", 800.0) / (1 - g)
    medium = _slab(mua, mus, g, n, 0.05, 5e-4, 0.06)
    r = simulate_light(medium, DOWN, 200_000)
    with np.load(DATA / f"mcml_{name}_semi.npz") as d:
        specular, diffuse = d["tot"].mean(axis=0)[:2]
        plane = d["phi_int"].mean(axis=0).reshape(-1, 5).mean(axis=1)[:20]
    assert r.reflected == pytest.approx(specular, abs=4 * r.sem["reflected"] + 1e-9)
    assert r.escaped == pytest.approx(diffuse, abs=4 * r.sem["escaped"] + 5e-4)
    ours = r.fluence.sum(axis=(1, 2))[:20] * medium.grid.dx**2
    np.testing.assert_allclose(ours, plane, rtol=0.02)


def test_point_source_follows_diffusion():
    """Lejos de un punto en un medio infinito: P exp(-r mu_eff) / (4 pi D r)."""
    mua, reduced, g = 5.0, 1e3, 0.9
    medium = _slab(mua, reduced / (1 - g), g, 1.0, 0.06, 1e-3, 0.06)
    medium.grid = Grid3D(61, 61, 60, 1e-3, -0.03, -0.03, -0.0295)
    r = simulate_light(medium, LightSource((0.0, 0.0, 0.0)), 60_000)
    z, y, x = np.meshgrid(medium.grid.z, medium.grid.y, medium.grid.x, indexing="ij")
    radius = np.sqrt(x * x + y * y + z * z)
    d = 1 / (3 * (mua + reduced))
    exact = np.exp(-radius * np.sqrt(mua / d)) / (4 * np.pi * d * radius)
    shell = (radius > 6e-3) & (radius < 15e-3)
    assert r.fluence[shell].sum() == pytest.approx(exact[shell].sum(), rel=0.02)


@pytest.mark.parametrize("smooth", [True, False])
def test_light_leaves_a_ball_through_a_smooth_surface(smooth):
    """Desde el centro de una bola transparente todo llega perpendicular: sale T (1 - R) / (1 - R T²)."""
    r = simulate_light(_ball(25.0, 60, 0.02), LightSource((0.0, 0.0, 0.0)), 60_000, smooth_normals=smooth)
    t, back = np.exp(-0.02 * 25), (0.4 / 2.4) ** 2
    exact = t * (1 - back) / (1 - back * t * t)
    if smooth:
        assert r.escaped == pytest.approx(exact, abs=0.004)
    else:  # con las caras de las celdas se queda atrapada mucha luz: por eso se suavizan
        assert r.escaped < exact - 0.08


def test_a_ball_bends_the_beam():
    """Un haz que entra a medio radio llega a 30 grados: al cruzar la bola se desvía dos veces lo que da Snell.

    Sale un 9 % menos: el suavizado no borra del todo los escalones, que miran hacia el haz.
    """
    medium = _ball(20.0, 101, 0.0)
    r = simulate_light(medium, LightSource((10.0, 0.0, -50.0), (0.0, 0.0, 1.0), 4.0), 60_000)
    planes = np.arange(75, 100)
    middle = [np.average(medium.grid.x, weights=r.fluence[k, 40:61].sum(axis=0) * (np.abs(medium.grid.x) < 25))
              for k in planes]
    angle = np.degrees(np.arctan(-np.polyfit(planes, middle, 1)[0]))
    assert angle == pytest.approx(2 * (30 - np.degrees(np.arcsin(0.5 / 1.4))), abs=2.0)


def test_path_in_tissue_is_the_derivative_of_the_signal():
    """Camino medio de la luz detectada = -d ln(señal) / d mu_a, que es la base de la oximetría."""
    detector = (LightDetector((0.008, 0.0, 0.0), 6e-3),)
    a, b = (simulate_light(_slab(mua, 5e3, 0.8, 1.4, 0.03, 1e-3, 0.05), DOWN, 200_000, detector).detectors[0]
            for mua in (19.8, 20.2))
    assert np.log(a.fraction / b.fraction) / 0.4 == pytest.approx(0.5 * (a.path[0] + b.path[0]), rel=0.02)
    assert a.time == pytest.approx(1.4 * a.path[0] / mc.C0)


def test_error_estimate_covers_the_spread():
    medium = _slab(50.0, 5e3, 0.8, 1.4, 0.02, 1e-3, 0.03)
    runs = [simulate_light(medium, DOWN, 4000, seed=s) for s in range(12)]
    spread = np.std([r.escaped for r in runs], ddof=1)
    assert spread == pytest.approx(np.mean([r.sem["escaped"] for r in runs]), rel=0.6)


def test_same_photons_with_any_number_of_threads(monkeypatch):
    medium = _slab(50.0, 5e3, 0.8, 1.4, 0.01, 1e-3, 0.02)
    a = simulate_light(medium, DOWN, 3000)
    monkeypatch.setattr(mc, "map_threads", lambda f, items: [f(i) for i in items])
    np.testing.assert_allclose(simulate_light(medium, DOWN, 3000).fluence, a.fluence, rtol=1e-12)


def test_oblique_beam_misses_and_reflects():
    medium = _slab(50.0, 5e3, 0.8, 1.4, 0.01, 1e-3, 0.02)
    assert simulate_light(medium, LightSource((0.05, 0.0, -1e-3), (0.0, 0.0, 1.0)), 50).missed == 1.0
    way = (np.sin(1.4), 0.0, np.cos(1.4))
    grazing = simulate_light(medium, LightSource((-1e-3 * np.tan(1.4), 0.0, -1e-3), way), 20_000)
    expected = mc._fresnel(1.0, 1.4, np.cos(1.4))[0]
    assert grazing.reflected == pytest.approx(expected, abs=4 * grazing.sem["reflected"])


def test_errors():
    medium = _ball(5.0, 21, 0.1)
    with pytest.raises(ValueError, match="dentro de un tejido"):
        simulate_light(medium, LightSource((9.0, 9.0, 9.0)), 100)
    with pytest.raises(ValueError, match="n_photons"):
        simulate_light(medium, DOWN, 0)
