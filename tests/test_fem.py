"""Elementos finitos en 2D: malla ajustada al contorno, electrodos y sistema por bloques."""

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.em import QuasiStaticSolver, ring_electrodes, sensitivity_matrix, simulate_eit
from wavesim.em.eit import disc_cem_series
from wavesim.em.fem import (BlockTridiagonal, fem_sensitivity, mesh_level, mesh_phantom, ring_arcs, simulate_fem,
                            surface_arcs, triangle_admittivity)
from wavesim.em.quasistatic import admittivity
from wavesim.phantoms import RingFracture, cross_section_limb, longitudinal_limb
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom

F, N, CURRENT = 50e3, 16, 1e-3


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def _disc(radius, h):
    return mesh_level(lambda x, z: np.hypot(x, z) - radius, (-radius, radius), (-radius, radius), h)


def test_la_malla_del_disco_sigue_el_contorno():
    mesh = _disc(0.02, 1e-3)
    shape, area = mesh.shape()
    assert (area > 0).all()
    assert area.sum() == pytest.approx(np.pi * 0.02**2, rel=1e-3)
    assert np.hypot(*mesh.nodes[mesh.outline()].T) == pytest.approx(0.02, rel=2e-3)
    assert np.ptp(mesh.row[mesh.triangles], axis=1).max() == 1  # el sistema es tridiagonal por bloques
    assert shape.sum(axis=1) == pytest.approx(0.0, abs=1e-6)


def test_el_sistema_por_bloques_da_lo_mismo_que_uno_denso():
    mesh = _disc(0.01, 2e-3)
    shape, area = mesh.shape()
    stiff = np.einsum("m,mad,mbd->mab", (1 + 0.3j) * area, shape, shape)
    i, j = np.repeat(mesh.triangles, 3, axis=1).ravel(), np.tile(mesh.triangles, (1, 3)).ravel()
    i, j = np.append(i, 0), np.append(j, 0)
    values = np.append(stiff.ravel(), 1.0)
    dense = np.zeros((len(mesh.nodes),) * 2, dtype=complex)
    np.add.at(dense, (i, j), values)
    rhs = np.random.default_rng(0).standard_normal((len(mesh.nodes), 3))
    assert BlockTridiagonal(mesh.row, i, j, values).solve(rhs) == pytest.approx(np.linalg.solve(dense, rhs), rel=1e-9)


@pytest.mark.parametrize("z_c", [0.003, 0.3])
def test_el_modelo_completo_de_electrodo_sigue_la_serie_exacta_del_disco(z_c):
    radius, width = 0.02, 2e-3
    sigma = admittivity("muscle", F)
    mesh = _disc(radius, 1e-3)
    result = simulate_fem(mesh, np.full(len(mesh.triangles), sigma), ring_arcs(mesh, N, width), CURRENT, z_c)
    arcs = [(2 * np.pi * k / N - width / (2 * radius), 2 * np.pi * k / N + width / (2 * radius)) for k in range(N)]
    currents = np.zeros(N, complex)
    currents[0], currents[1] = CURRENT, -CURRENT
    exact, _ = disc_cem_series(radius, sigma, z_c, arcs, currents, n_modes=200)
    first = result.frames == 0
    assert _rel(result.voltages[first], exact[result.meas[first, 0]] - exact[result.meas[first, 1]]) < 0.01


def _layered_disc_exact(theta, frames, meas, radius, skin_width, width, core, skin, modes=4000):
    """Serie del disco con una capa: ``u(R) = sum T_n J_n``, con electrodos de corriente uniforme de anchura dada."""
    n = np.arange(1, modes + 1)
    mu = (skin - core) / (skin + core)
    rho = ((radius - skin_width) / radius) ** (2 * n)
    transfer = radius / (skin * n) * (1 + mu * rho) / (1 - mu * rho)
    spread = np.sinc(n * width / (2 * radius) / np.pi)
    out = []
    for p, (a, b) in zip(frames, meas):
        q = (p + 1) % N
        waves = (np.cos(n * (theta[a] - theta[p])) - np.cos(n * (theta[a] - theta[q]))
                 - np.cos(n * (theta[b] - theta[p])) + np.cos(n * (theta[b] - theta[q])))
        out.append(CURRENT / (np.pi * radius) * np.sum(transfer * spread**2 * waves))
    return np.array(out)


def test_desde_un_fantoma_de_pixeles_con_piel_fina_se_parece_a_la_solucion_exacta():
    radius, skin_width, width, dx = 0.04, 1.5e-3, 8e-3, 0.5e-3
    grid = Grid2D.from_size(0.09, 0.09, dx, x0=-0.045, z0=-0.045)
    r = np.hypot(*grid.meshgrid())
    labels = np.where(r < radius - skin_width, TISSUE_INDEX["muscle"],
                      np.where(r < radius, TISSUE_INDEX["skin"], TISSUE_INDEX["water"])).astype(np.int16)
    phantom = Phantom(grid, labels)
    mesh = mesh_phantom(phantom, dx)
    result = simulate_fem(mesh, triangle_admittivity(mesh, phantom, F), ring_arcs(mesh, N, width), CURRENT)
    theta = 2 * np.pi * np.arange(N) / N
    exact = _layered_disc_exact(theta, result.frames, result.meas, radius, skin_width, width,
                                admittivity("muscle", F), admittivity("skin", F))
    assert _rel(result.voltages, exact) < 0.03


@pytest.fixture(scope="module")
def leg():
    healthy = cross_section_limb("pierna", None, dx=1e-3, seed=3)
    broken = cross_section_limb("pierna", RingFracture(angle_deg=0.0), dx=1e-3, seed=3)
    mesh = mesh_phantom(healthy, 1.5e-3)
    electrodes = ring_arcs(mesh, N, 8e-3)
    sigma = triangle_admittivity(mesh, healthy, F)
    return healthy, broken, mesh, electrodes, sigma


@pytest.mark.parametrize("z_c", [None, 0.03])
def test_reciprocidad_e_igual_que_las_diferencias_finitas(leg, z_c):
    healthy, _, mesh, electrodes, sigma = leg
    result = simulate_fem(mesh, sigma, electrodes, CURRENT, z_c)
    pairs = {(int(p), int(a)): v for p, (a, _), v in zip(result.frames, result.meas, result.voltages)}
    assert [pairs[a, p] for p, a in pairs] == pytest.approx(list(pairs.values()), rel=1e-6)
    fd = simulate_eit(QuasiStaticSolver(healthy, F), ring_electrodes(healthy, N, 8e-3), CURRENT, contact_impedance=z_c)
    assert _rel(result.voltages, fd.voltages) < 0.2


@pytest.mark.parametrize("z_c", [None, 0.03])
def test_el_jacobiano_es_la_derivada_de_las_tensiones(leg, z_c):
    healthy, _, mesh, electrodes, sigma = leg
    base = simulate_fem(mesh, sigma, electrodes, CURRENT, z_c)
    sens = fem_sensitivity(base, healthy, factor=8)
    block = np.argmax(np.linalg.norm(sens.matrix, axis=0))
    j, i = np.argwhere(sens.active)[block]
    c = mesh.centroids()
    g = healthy.grid
    column, line = (((c[:, k] - origin) / g.dx + 0.5).astype(int) // 8 for k, origin in ((0, g.x0), (1, g.z0)))
    inside = (column == i) & (line == j)
    step = 1e-4
    moved = simulate_fem(mesh, np.where(inside, sigma * (1 + step), sigma), electrodes, CURRENT, z_c)
    assert _rel(sens.matrix[:, block], (moved.voltages - base.voltages) / step) < 1e-3


def test_la_tomografia_en_elementos_finitos_localiza_la_fractura(leg):
    healthy, broken, mesh, electrodes, sigma = leg
    a = simulate_fem(mesh, sigma, electrodes, CURRENT)
    mesh_b = mesh_phantom(broken, 1.5e-3)
    b = simulate_fem(mesh_b, triangle_admittivity(mesh_b, broken, F), ring_arcs(mesh_b, N, 8e-3), CURRENT)
    sens = fem_sensitivity(a, healthy, factor=4)
    fd = sensitivity_matrix(simulate_eit(QuasiStaticSolver(healthy, F), ring_electrodes(healthy, N, 8e-3), CURRENT), 4)
    assert sens.coarse_shape == fd.coarse_shape
    from wavesim.em.eit import reconstruct_greit
    image = sens.to_image(reconstruct_greit(sens, b.voltages - a.voltages), 0.0)
    j, i = np.unravel_index(np.argmax(np.abs(image)), image.shape)
    X, Z = healthy.grid.meshgrid()
    hematoma = broken.masks["hematoma"]
    cell, g = 4 * healthy.grid.dx, healthy.grid
    found = np.array([g.x0 - g.dx / 2 + (i + 0.5) * cell, g.z0 - g.dx / 2 + (j + 0.5) * cell])
    assert np.linalg.norm(found - [X[hematoma].mean(), Z[hematoma].mean()]) < 8e-3


def test_los_pixeles_fuera_de_la_malla_quedan_sin_valor(leg):
    healthy, _, mesh, electrodes, sigma = leg
    result = simulate_fem(mesh, sigma, electrodes, CURRENT)
    potential, density = result.on_pixels(0, healthy.grid.x, healthy.grid.z)
    inside = np.isfinite(potential)
    tissue = healthy.labels != TISSUE_INDEX["water"]
    assert inside.sum() == pytest.approx(tissue.sum(), rel=0.03)
    assert (density[inside] > 0).all() and np.isnan(density[~inside]).all()


def test_en_un_corte_longitudinal_los_electrodos_van_arriba():
    phantom = longitudinal_limb("tibia", None, width=0.06, dx=1e-3, depth=0.04, seed=1)
    mesh = mesh_phantom(phantom, 1.5e-3)
    electrodes = surface_arcs(mesh, 8, 3e-3)
    top = mesh.nodes[:, 1].min()
    assert (electrodes.centers[:, 1] < top + 3e-3).all()
    assert np.all(np.diff(electrodes.centers[:, 0]) > 0)
    assert [electrodes.load(k, len(mesh.nodes))[1] for k in range(8)] == pytest.approx([3e-3] * 8)


def test_no_admite_electrodos_que_se_tocan():
    mesh = _disc(0.02, 1e-3)
    with pytest.raises(ValueError, match="se tocan"):
        ring_arcs(mesh, 16, 9e-3)
