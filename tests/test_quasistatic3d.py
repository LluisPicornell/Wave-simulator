"""Corrientes de baja frecuencia en 3D: frente a soluciones exactas."""

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.em.eit import reconstruct_greit
from wavesim.em.quasistatic import admittivity
from wavesim.em.quasistatic3d import (FIBRE_ACROSS, FIBRE_ALONG, HAS_NUMBA, Pad, QuasiStaticSolver3D, adjacent_patterns,
                                      dipole_potential, dipole_voltages, measured_voltages, sensitivity_3d,
                                      solve_electrodes)
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX

pytestmark = pytest.mark.skipif(not HAS_NUMBA, reason="las corrientes en 3D necesitan Numba")
F = 50e3
SIGMA = admittivity("muscle", F)
AIR, MUSCLE, BLOOD = (TISSUE_INDEX[k] for k in ("air", "muscle", "blood"))


def _sphere(radius: float, dx: float) -> Phantom3D:
    n = 2 * int(round(radius / dx + 3))
    g = Grid3D(n, n, n, dx, *3 * [-0.5 * (n - 1) * dx])
    r = np.sqrt(g.x**2 + g.y[:, None] ** 2 + g.z[:, None, None] ** 2)
    return Phantom3D(g, np.where(r <= radius, MUSCLE, AIR).astype(np.uint8))


def _neumann(r: np.ndarray, q: np.ndarray, radius: float) -> complex:
    """Potencial en el punto ``r`` de la superficie de una bola aislada con 1 A entrando en ``q``, salvo constante."""
    d = np.linalg.norm(r - q)
    return (2 / d + np.log(2 * radius**2 / (radius**2 - r @ q + radius * d)) / radius) / (4 * np.pi * SIGMA)


def _on_sphere(ways: np.ndarray, radius: float, dx: float):
    pads = [Pad(tuple(radius * u), tuple(-u), 4e-3, 1.0) for u in ways]  # con mucho contacto, un electrodo es un punto
    return solve_electrodes(QuasiStaticSolver3D(_sphere(radius, dx), F, pads))


def test_insulated_sphere_with_point_electrodes():
    turn = np.radians([0, 50, 95, 130, 180, -60])
    ways = np.stack([np.cos(turn), 0.955 * np.sin(turn), 0.2955 * np.sin(turn)], axis=1)
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    fields = _on_sphere(ways, 0.05, 2e-3)
    got = fields.voltages([1, 0, 0, 0, -1, 0])[[1, 2, 3, 5]]
    p = 0.05 * ways
    want = np.array([_neumann(p[k], p[0], 0.05) - _neumann(p[k], p[4], 0.05) for k in (1, 2, 3, 5)])
    assert np.abs(got - got.mean() - want + want.mean()).max() < 0.02 * np.abs(want - want.mean()).max()


def test_dipole_in_a_sphere():
    ways = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0.6, 0.8], [0.6, 0, -0.8]], float)
    fields = _on_sphere(ways, 0.05, 2e-3)
    g, moment, h = fields.solver.grid, np.array([0.3e-6, -1e-6, 0.6e-6]), 1e-5
    k, j, i = g.index_of(0.021, 0.013, -0.009)
    q = np.array([g.x[i], g.y[j], g.z[k]])
    source = fields.solver.dipole_source(tuple(q), tuple(moment))
    got = dipole_voltages(fields, source)
    want = np.array([sum(m * (_neumann(0.05 * u, q + h * e, 0.05) - _neumann(0.05 * u, q - h * e, 0.05)) / (2 * h)
                         for m, e in zip(moment, np.eye(3))) for u in ways])
    want -= want.mean()
    assert np.linalg.norm(got - want) < 0.035 * np.linalg.norm(want)
    # y el campo resuelto con el dipolo dentro da lo mismo en los electrodos que la reciprocidad
    phi = dipole_potential(fields, source).ravel()
    seen = [np.sum(w * phi[c]) / np.sum(w) for w, c in zip(fields.solver.contact, fields.solver.cells)]
    assert np.allclose(seen, got, atol=2e-3 * np.abs(got).max())
    with pytest.raises(ValueError, match="fuera del tejido"):
        fields.solver.dipole_source((0.0, 0.0, 0.055), tuple(moment))


@pytest.mark.parametrize("contact, size, tol", [(0.0, 1.0, 0.01), (0.05, 1.0, 0.01), (0.0, 0.5, 0.02)])
def test_cylinder_between_discs(contact, size, tol):
    """Resistencia de un cilindro con un disco en cada tapa; si uno es menor, con la de la estrechez (Yovanovich)."""
    b, length, dx = 0.02, 0.04, 1e-3
    n = 2 * int(round(b / dx + 2))
    g = Grid3D(n, n, int(round(length / dx)) + 4, dx, -0.5 * (n - 1) * dx, -0.5 * (n - 1) * dx, -1.5 * dx)
    labels = np.full(g.shape, AIR, np.uint8)
    labels[2:-2][:, np.hypot(g.x[None], g.y[:, None]) <= b] = MUSCLE
    pads = [Pad((0, 0, 0), (0, 0, 1), 2 * size * b, contact), Pad((0, 0, length), (0, 0, -1), 2 * b, contact)]
    u = solve_electrodes(QuasiStaticSolver3D(Phantom3D(g, labels), F, pads)).voltages([1, -1])
    area, a = np.pi * b**2, size * b
    psi = 1 - 1.40978 * size + 0.34406 * size**3 + 0.0435 * size**5 + 0.02271 * size**7
    want = length / (SIGMA * area) + psi / (4 * SIGMA * a) + contact / area + contact / (np.pi * a**2)
    assert abs((u[0] - u[1]) / want - 1) < tol


def test_coarse_cells_keep_thin_layers():
    """Capas finas en serie y en paralelo: con celdas del doble la resistencia no cambia."""
    g = Grid3D(24, 12, 12, 1e-3, 0.0, 0.0, 0.0)
    labels = np.full(g.shape, MUSCLE, np.uint8)
    labels[:, :, 5] = TISSUE_INDEX["skin"]
    labels[3] = TISSUE_INDEX["cortical_bone"]
    labels[np.hypot(g.y - 0.0055, g.z[:, None] - 0.0055) > 0.006] = AIR
    y = np.full(labels.max() + 1, SIGMA)
    y[TISSUE_INDEX["skin"]], y[TISSUE_INDEX["cortical_bone"]] = 0.02, 0.05
    middle = (0.0055, 0.0055)
    pads = [Pad((-5e-4, *middle), (1, 0, 0), 0.012), Pad((0.0235, *middle), (-1, 0, 0), 0.012)]
    ohms = []
    for m in (1, 2):
        solver = QuasiStaticSolver3D(Phantom3D(g, labels), F, pads, m, y)
        ohms.append(np.diff(solve_electrodes(solver).voltages([-1, 1]))[0])
    assert ohms[1] == pytest.approx(ohms[0], rel=0.02)


def test_muscle_fibres_conduct_better_along():
    g = Grid3D(12, 12, 12, 2e-3, 0.0, 0.0, 0.0)
    ph, fibres = Phantom3D(g, np.full(g.shape, MUSCLE, np.uint8)), np.ones(g.shape, bool)
    c = 0.011
    ohms = []
    for way in ((1, 0, 0), (0, 1, 0)):
        ends = [Pad(tuple(c - s * 0.012 * np.array(way)), tuple(s * v for v in way), 0.05) for s in (1, -1)]
        for f in (fibres, None):
            u = solve_electrodes(QuasiStaticSolver3D(ph, F, ends, fibres=f)).voltages([1, -1])
            ohms.append(u[0] - u[1])
    assert ohms[1] / ohms[0] == pytest.approx(FIBRE_ALONG, rel=1e-6)
    assert ohms[3] / ohms[2] == pytest.approx(FIBRE_ACROSS, rel=1e-6)


def _tank(ball=None, dx=2.5e-3, radius=0.05, length=0.15) -> Phantom3D:
    n, nx = 2 * int(round(radius / dx + 2)), int(round(length / dx))
    g = Grid3D(nx, n, n, dx, -0.5 * (nx - 1) * dx, -0.5 * (n - 1) * dx, -0.5 * (n - 1) * dx)
    flat = np.where(np.hypot(g.y[None], g.z[:, None]) <= radius, MUSCLE, AIR).astype(np.uint8)
    labels = np.repeat(flat[..., None], nx, axis=2)
    if ball:
        x, y, z, r = ball
        labels[(g.x - x) ** 2 + (g.y[:, None] - y) ** 2 + (g.z[:, None, None] - z) ** 2 <= r**2] = BLOOD
    return Phantom3D(g, labels)


def _rings(xs, n=16, radius=0.05) -> list[Pad]:
    turns = 2 * np.pi * np.arange(n) / n
    return [Pad((x, radius * np.sin(t), -radius * np.cos(t)), (0, -np.sin(t), np.cos(t)), 8e-3, 0.02)
            for x in xs for t in turns]


def test_transfer_is_symmetric_and_conserves_current():
    fields = solve_electrodes(QuasiStaticSolver3D(_tank(), F, _rings((0.0,), 8)))
    t = fields.transfer
    assert np.abs(t - t.T).max() < 1e-6 * np.abs(t).max() and np.abs(t.sum(axis=0)).max() < 1e-6 * np.abs(t).max()
    assert fields.iterations < 25
    # la potencia de los tejidos y la de los contactos es la que se pone
    i = np.array([1, 0, 0, -1, 0, 0, 0, 0]) * 1e-3
    u, s = fields.voltages(i), fields.solver
    phi = fields.potential(i)
    power = fields.absorbed_power(phi, u).sum() * s.grid.dx**3
    for pad, g, c, v in zip(s.pads, s.contact, s.cells, u):
        in_contact = 0.02 / (0.25 * np.pi * pad.diameter**2 / c.size)
        power += 0.5 * in_contact * np.sum(np.abs(g * (v - phi.ravel()[c])) ** 2)
    assert power == pytest.approx(0.5 * np.sum(u * i).real, rel=1e-5)
    with pytest.raises(ValueError, match="sumar cero"):
        fields.voltages([1, 0, 0, 0, 0, 0, 0, 0])


def test_sensitivity_matches_finite_differences():
    """Con celdas del doble, fibras y electrodos incluidos."""
    rng = np.random.default_rng(1)
    g = Grid3D(24, 18, 18, 2e-3, 0.0, 0.0, 0.0)
    blocks = np.arange(1, 9 * 9 * 3 + 1).reshape(9, 9, 3)
    labels = blocks.repeat(2, axis=0).repeat(2, axis=1).repeat(8, axis=2).astype(np.uint8)
    fibres = np.zeros(g.shape, bool)
    fibres[:, :, 8:16] = True
    y = np.concatenate([[0], SIGMA * (0.3 + rng.random(243))])
    pads = [Pad((x, w, z), (0, 0, s), 8e-3, 3e-3) for z, s in ((-1e-3, 1), (0.035, -1)) for x in (0.008, 0.038)
            for w in (0.008, 0.026)]
    inject, measure = adjacent_patterns(8)

    def volts(values):
        fields = solve_electrodes(QuasiStaticSolver3D(Phantom3D(g, labels), F, pads, 2, values, fibres), 1e-11)
        return fields, measured_voltages(fields, inject, measure)

    sens = sensitivity_3d(volts(y)[0], inject, measure, 1)
    change, h = 0.02 * rng.standard_normal(244), 1e-2
    slope = (volts(y * (1 + h * change))[1] - volts(y * (1 - h * change))[1]) / (2 * h)
    linear = sens.matrix @ change[labels[::2, ::2, ::2][sens.active]]
    assert np.linalg.norm(linear - slope) < 1e-5 * np.linalg.norm(slope)


@pytest.mark.parametrize("xs, ball", [((0.0,), (0.0, 0.025, 0.0, 0.009)), ((-0.02, 0.02), (0.012, 0.0, -0.027, 0.009))])
def test_tomography_finds_a_ball_of_blood(xs, ball):
    pads = _rings(xs)
    ref, hit = (solve_electrodes(QuasiStaticSolver3D(_tank(b), F, pads), 1e-6) for b in (None, ball))
    inject, measure = adjacent_patterns(len(pads), len(xs))
    dv = measured_voltages(hit, inject, measure) - measured_voltages(ref, inject, measure)
    sens = sensitivity_3d(ref, inject, measure, 3, (min(xs) - 0.03, max(xs) + 0.03))
    image, g = sens.to_image(reconstruct_greit(sens, dv)), ref.solver.grid
    assert image.max() > 2 * -image.min()
    high = np.argwhere(image > 0.5 * image.max())
    weights = image[tuple(high.T)]
    k, j, i = g.dx * (3 * (weights @ high) / weights.sum() + 1.0)
    assert np.allclose([g.x0 + i, g.y0 + j, g.z0 + k], ball[:3], atol=0.007)


def test_bad_electrodes():
    ph = _tank()
    with pytest.raises(ValueError, match="se tocan"):
        QuasiStaticSolver3D(ph, F, _rings((0.0, 0.002)))
    with pytest.raises(ValueError, match="no toca"):
        QuasiStaticSolver3D(ph, F, [Pad((0.0, 0.2, 0.0), (0, 1, 0), 5e-3), *_rings((0.0,), 4)])
    with pytest.raises(ValueError, match="al menos dos"):
        QuasiStaticSolver3D(ph, F, _rings((0.0,), 1))
    with pytest.raises(ValueError, match="1 o par"):
        QuasiStaticSolver3D(ph, F, _rings((0.0,), 4), 3)
