"""Tests rápidos de la óptica 3D (``em/optics3d.py``): Monte Carlo de fotones en vóxeles y difusión."""

from pathlib import Path

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.em import montecarlo as mc
from wavesim.em import optics3d as o
from wavesim.materials import optical
from wavesim.phantoms import TISSUE_INDEX, Phantom
from wavesim.phantoms.limb3d import Phantom3D, extrude, homogeneous_phantom

DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "cross_optica"


def _props(key, lam=800.0):
    g = optical.OPTICAL[key].anisotropy
    return float(optical.mu_a(key, lam)), float(optical.mu_s_reduced(key, lam)) / (1.0 - g), g


def test_balance_losa_periodica():
    """Toda la potencia tiene destino: reflejada + transmitida + absorbida + especular = 1."""
    m = o.slab_medium3d(500.0, 10_000.0, 0.9, 2e-3, n=1.4, dx=1e-4, nxy=3)
    r = o.simulate_mc3d(m, 5000, "top", periodic=(True, True), n_batches=5)
    assert abs(r.balance - 1.0) < 1e-3
    assert r.lateral == 0.0 and r.missed == 0.0
    assert r.fluence.shape == m.shape and np.all(r.fluence >= 0)


@pytest.mark.parametrize("caso", ["a_slab", "c_slab"])
def test_losa_frente_a_mcml(caso):
    """Totales de una losa periódica 3D = MCML (losa infinita), guardados en benchmarks/data/cross_optica."""
    ref = np.load(DATA / f"mcml_{caso}.npz")["tot"].mean(0)  # especular, reflectancia, absorbida, transmitancia
    a, s, g = _props("muscle")
    n = 1.0 if caso.startswith("a") else 1.4
    m = o.slab_medium3d(a, s, g, 1e-2, n=n, dx=2.5e-4, nxy=2)
    r = o.simulate_mc3d(m, 30_000, "top", periodic=(True, True), n_batches=6, seed=3)
    for val, esp in zip((r.specular, r.reflectance, r.absorbed_total, r.transmittance), ref):
        assert abs(val - esp) < 0.012, (val, esp)


def test_extruido_frente_a_mc_2d():
    """Un fantoma 2D extruido (infinito en y) da lo mismo en 3D que el Monte Carlo 2D con x periódica."""
    dx = 1e-3
    lab = np.full((12, 4), TISSUE_INDEX["air"], int)
    lab[1:3] = TISSUE_INDEX["fat"]
    lab[3:11] = TISSUE_INDEX["muscle"]
    ph2 = Phantom(Grid2D(4, 12, dx), lab)
    r2 = mc.simulate(mc.medium_from_phantom(ph2, 800.0), 30_000, "top", periodic_x=True, seed=1, backend="numba")
    ph3 = extrude(ph2, ny=4)
    r3 = o.simulate_mc3d(o.medium3d_from_phantom(ph3, 800.0), 30_000, "top", periodic=(True, True), seed=2)
    assert abs(r3.reflectance - r2.reflectance) < 0.012
    assert abs(r3.absorbed_total - r2.absorbed_total) < 0.012
    assert abs(r3.specular - r2.specular) < 1e-9


def test_fuente_oblicua_desde_el_exterior():
    """Un haz que entra desde fuera en ángulo pierde exactamente la reflectancia de Fresnel a esa incidencia."""
    m = o.slab_medium3d(500.0, 5000.0, 0.8, 4e-3, n=1.4, dx=5e-4, nxy=40)
    th = np.deg2rad(50.0)
    d = (np.sin(th), 0.0, np.cos(th))
    centro = 0.5 * 40 * 5e-4
    pos = (centro, centro, -0.5e-3)  # parte de fuera de la malla
    r = o.simulate_mc3d(m, 2000, "pencil", position=pos, direction=d, n_batches=2)
    esperado = float(mc.fresnel(1.0, 1.4, np.cos(th))[0])
    assert r.specular == pytest.approx(esperado, rel=1e-9)
    assert abs(r.balance - 1.0) < 2e-3 and r.missed == 0.0


def test_haz_que_no_toca_la_malla():
    m = o.slab_medium3d(500.0, 5000.0, 0.8, 2e-3, dx=5e-4, nxy=8)
    r = o.simulate_mc3d(m, 300, "gaussian", position=(1.0, 1.0, -1e-3), direction=(0, 0, 1), radius=1e-4,
                        n_batches=1)
    assert r.missed == pytest.approx(1.0) and r.absorbed_total == 0.0


def test_fuentes_gaussiana_y_plana_y_isotropa():
    m = o.slab_medium3d(300.0, 5000.0, 0.8, 4e-3, dx=5e-4, nxy=30)
    c = 0.5 * 30 * 5e-4
    for fuente, kw in (("gaussian", dict(radius=1e-3)), ("plane", dict(radius=2e-3)), ("isotropic", {})):
        r = o.simulate_mc3d(m, 1500, fuente, position=(c, c, 1e-3 if fuente == "isotropic" else -1e-3),
                            n_batches=3, **kw)
        assert abs(r.balance - 1.0) < 3e-3, fuente
    with pytest.raises(ValueError):
        o.simulate_mc3d(m, 10, "pencil")


def test_fuente_isotropa_en_agua_falla():
    ph = homogeneous_phantom(Grid3D(6, 6, 6, 1e-3), "water")
    with pytest.raises(ValueError):
        o.simulate_mc3d(o.medium3d_from_phantom(ph, 800.0), 10, "isotropic", position=(0.0, 0.0, 2e-3))


def test_backend_python_puro_coincide_en_balance():
    m = o.slab_medium3d(500.0, 5000.0, 0.8, 1e-3, n=1.4, dx=2.5e-4, nxy=3)
    r = o.simulate_mc3d(m, 150, "top", periodic=(True, True), backend="numpy", n_batches=1)
    assert r.backend == "numpy" and abs(r.balance - 1.0) < 1e-3


def test_difusion_frente_a_fuente_puntual_analitica():
    """Fuente puntual en medio infinito: Phi = exp(-mu_eff r) / (4 pi D r), a 1-6 mm de la fuente."""
    n, dx = 41, 6e-4
    g = Grid3D(n, n, n, dx, x0=-(n // 2) * dx, y0=-(n // 2) * dx, z0=-(n // 2) * dx)
    ph = homogeneous_phantom(g, "muscle")
    res = o.solve_diffusion3d(ph, 800.0, source=(0.0, 0.0, 0.0))
    a, s = float(optical.mu_a("muscle", 800.0)), float(optical.mu_s_reduced("muscle", 800.0))
    k, j, i = np.indices(g.shape)
    r = np.sqrt((i - n // 2) ** 2 + (j - n // 2) ** 2 + (k - n // 2) ** 2) * dx
    sel = (r >= 3 * dx) & (r <= 6e-3)
    err = res.fluence[sel] / o.point_source_infinite(r[sel], a, s) - 1.0
    assert abs(err.mean()) < 0.01 and np.sqrt((err**2).mean()) < 0.03


def test_difusion_exitancia_y_fuente_fuera_del_tejido():
    lab = np.full((10, 12, 12), TISSUE_INDEX["air"], np.int16)
    lab[2:9, 1:11, 1:11] = TISSUE_INDEX["muscle"]
    ph = Phantom3D(Grid3D(12, 12, 10, 1e-3), lab)
    res = o.solve_diffusion3d(ph, 800.0, source="top", tol=1e-9)
    assert res.reflected_map.sum() > 0 and res.transmitted_map.sum() >= 0
    assert res.reflected_map[:, 0].sum() == 0  # columna de aire: sin exitancia
    with pytest.raises(ValueError):
        o.solve_diffusion3d(ph, 800.0, source=(0.0, 0.0, 0.0))
