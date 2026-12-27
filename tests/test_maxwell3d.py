"""FDTD de Maxwell en 3D: onda plana en el vacío, esfera de Mie, antena, gprMax y SAR en 10 gramos."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.em.analytic import mie_sphere
from wavesim.em.maxwell3d import (C0, EPS0, HAS_NUMBA, Dipole, Loop, MaxwellSolver3D, PlaneWave,
                                  tissue_permittivities)
from wavesim.em.sar import averaged_sar
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX

needs_numba = pytest.mark.skipif(not HAS_NUMBA, reason="las microondas en 3D necesitan Numba")
AIR, MUSCLE = TISSUE_INDEX["air"], TISSUE_INDEX["muscle"]
F = 900e6


def _cube(n, dx):
    g = Grid3D(n, n, n, dx, *([-0.5 * (n - 1) * dx] * 3))
    return g, np.full(g.shape, AIR, np.uint8)


def _points(g):
    z, y, x = np.meshgrid(g.z, g.y, g.x, indexing="ij")
    return np.stack([x, y, z], axis=-1)


def test_absorption_of_the_sphere_is_the_integral_of_its_field():
    """Las dos salen de sumas distintas de la serie de Mie."""
    eps, radius = 55 - 19j, 0.05
    g, _ = _cube(40, 2 * radius / 40)
    p = _points(g).reshape(-1, 3)
    p = p[np.linalg.norm(p, axis=1) < radius]
    field, absorbed = mie_sphere(p, radius, eps, F)
    heat = 0.5 * 2 * np.pi * F * EPS0 * 19 * np.sum(np.abs(field) ** 2, axis=1)
    assert heat.sum() * g.dx**3 == pytest.approx(absorbed, rel=2e-3)


@needs_numba
def test_plane_wave_crosses_vacuum_untouched():
    """Oblicua: 1 V/m en toda la caja, con la fase de una onda que avanza."""
    g, labels = _cube(12, 0.02)
    r = MaxwellSolver3D(Phantom3D(g, labels), F).run(PlaneWave((0.6, 0.0, 0.8), (0.8, 0.0, -0.6)), tol=1e-4)
    assert r.absorbed_power == 0.0
    ex = np.abs(r.edges[0][:, :, :-1])
    assert ex.max() == pytest.approx(0.8, rel=2e-3) and ex.min() == pytest.approx(0.8, rel=2e-3)
    assert np.abs(r.edges[1]).max() < 1e-3
    turn = r.edges[0][1:, 5, 5] / r.edges[0][:-1, 5, 5]
    assert np.angle(turn) == pytest.approx(-2 * np.pi * F / C0 * 0.8 * g.dx, rel=0.01)


@needs_numba
def test_sphere_of_muscle_matches_mie():
    """Absorbe de más, por la superficie en escalera, y el error baja con la malla."""
    radius, excess, errors = 0.05, [], []
    for dx in (0.005, 0.0033):
        g, labels = _cube(2 * int(np.ceil(radius / dx)) + 2, dx)
        p = _points(g)
        inside = np.linalg.norm(p, axis=-1) < radius
        labels[inside] = MUSCLE
        solver = MaxwellSolver3D(Phantom3D(g, labels), F)
        r = solver.run(PlaneWave((0, 0, 1), (1, 0, 0)))
        field, absorbed = mie_sphere(p[inside], radius, solver.permittivity[MUSCLE], F)
        excess.append(r.absorbed_power / absorbed - 1)
        core = np.linalg.norm(p[inside], axis=1) < radius - 1.5 * dx
        errors.append(np.linalg.norm(r.center[:, inside].T[core] - field[core]) / np.linalg.norm(field[core]))
    assert 0 < excess[1] < 0.6 * excess[0] < 0.12 and errors[1] < 0.55 * errors[0] < 0.08


@needs_numba
def test_all_that_the_antenna_gives_ends_in_the_tissue_around_it():
    """Un dipolo en un hueco dentro del músculo: lo que entrega es lo que se absorbe.

    Está muy desadaptado: casi toda la potencia va y vuelve, y un error pequeño en la tensión se notaría mucho.
    """
    g, labels = _cube(44, 0.005)
    labels[:] = MUSCLE
    labels[14:30, 14:30, 4:40] = AIR
    r = MaxwellSolver3D(Phantom3D(g, labels), F).run(Dipole((0.0, 0.0, 0.0), 0.1), tol=1e-4)
    assert r.absorbed_power == pytest.approx(r.input_power, rel=3e-3)
    assert abs(r.impedance.imag) > 5 * r.impedance.real > 0


@needs_numba
def test_la_espira_entrega_al_tejido_todo_lo_que_radia():
    """Una espira en un hueco dentro del músculo: lo que entrega es lo que se absorbe, y es casi inductiva pura."""
    g, labels = _cube(44, 0.005)
    labels[:] = MUSCLE
    labels[14:30, 14:30, 4:40] = AIR
    r = MaxwellSolver3D(Phantom3D(g, labels), F).run(Loop((0.0, 0.0, 0.0), 0.015, axis=1), tol=1e-4)
    assert r.absorbed_power == pytest.approx(r.input_power, rel=3e-3)
    assert r.impedance.imag > r.impedance.real > 0


@needs_numba
def test_la_espira_y_el_dipolo_no_dan_el_mismo_campo():
    """La espira tiene el campo magnético donde el dipolo tiene el eléctrico: en su eje no hay campo eléctrico."""
    g, labels = _cube(40, 0.006)
    solver = MaxwellSolver3D(Phantom3D(g, labels), F)
    r = solver.run(Loop((0.0, 0.0, 0.0), 0.018, axis=1), tol=1e-3)
    c = [n // 2 for n in r.edges.shape[1:]]
    on_axis = np.abs(r.edges[:, c[0], c[1] - 2:c[1] + 3, c[2]]).max()
    in_plane = np.abs(r.edges[:, c[0], c[1], c[2] - 2:c[2] + 3]).max()
    assert on_axis < 0.5 * in_plane


@needs_numba
def test_the_antenna_needs_room():
    g, labels = _cube(20, 0.005)
    labels[10:] = MUSCLE
    solver = MaxwellSolver3D(Phantom3D(g, labels), F)
    with pytest.raises(ValueError, match="toca el cuerpo"):
        solver.run(Dipole((0.0, 0.0, 0.02), 0.05))
    with pytest.raises(ValueError, match="se sale"):
        solver.run(Dipole((0.0, 0.0, -0.03), 1.0))
    with pytest.raises(ValueError, match="dirección de la onda"):
        solver.run(PlaneWave((1, 0, 0), (1, 0, 0)))
    with pytest.raises(ValueError, match="toca el cuerpo"):
        solver.run(Loop((0.0, 0.0, 0.02), 0.02))
    with pytest.raises(ValueError, match="se sale"):
        solver.run(Loop((0.0, 0.0, -0.03), 0.5))


@needs_numba
def test_dipole_before_a_flat_phantom_matches_gprmax():
    """Los datos de gprMax, y cómo se sacaron, en ``benchmarks/cross_maxwell3d.py``."""
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "cross_maxwell3d.py"
    spec = importlib.util.spec_from_file_location("cross_maxwell3d", path)
    bench = importlib.util.module_from_spec(spec)
    sys.modules["cross_maxwell3d"] = bench
    spec.loader.exec_module(bench)
    (theirs, z), (mine, own) = bench.reference(900), bench.run_wavesim(900)
    np.testing.assert_allclose(mine, theirs, rtol=2e-3)
    assert abs(own - z) < 0.005 * abs(z)


@needs_numba
def test_ten_gram_average():
    dx, density = 0.002, 1000.0
    g, _ = _cube(40, dx)
    solid = np.ones(g.shape, bool)
    solid[:5] = False
    rho = np.where(solid, density, 1.2)
    # Uniforme: la misma en todas partes, también en la piel
    even = averaged_sar(np.where(solid, 500.0, 0.0), rho, solid, dx)
    assert even[solid] == pytest.approx(0.5, rel=0.12) and not even[~solid].any()
    # Que decae hacia dentro: el cubo de más es el que toca la piel, de 21.5 mm de lado
    decay, side = 100.0, (0.01 / density) ** (1 / 3)
    depth = (np.arange(g.nz) - 5) * dx + dx / 2
    heat = np.where(solid, 1000.0 * np.exp(-decay * depth)[:, None, None], 0.0)
    top = averaged_sar(heat, rho, solid, dx).max()
    # el cubo puede llevar hasta un 10 % de aire por delante
    exact = [(1 - np.exp(-decay * (side - air))) / (decay * (side - air)) for air in (0.0, 0.1 * side)]
    assert exact[0] * 0.98 < top < exact[1] * 1.02


def test_tissue_permittivities_lose_power():
    p = tissue_permittivities(F)
    assert p[AIR] == 1 and np.all(p.imag <= 0) and p[MUSCLE].real == pytest.approx(55, abs=1)
