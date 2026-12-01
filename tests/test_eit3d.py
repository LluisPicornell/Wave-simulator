"""Tests rápidos de la EIT 3D (``wavesim.em.eit3d``)."""

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.em import QuasiStaticSolver, ring_electrodes, simulate_eit
from wavesim.em.eit3d import (
    EIT3DModel, gauss_newton_3d,
    QuasiStatic3DSolver, box_dipole_potential, extrude_x, reconstruct_difference_3d, ring_electrodes_3d,
    sensitivity_matrix_3d, simulate_eit_3d,
)
from wavesim.em.quasistatic import admittivity
from wavesim.phantoms import cross_section_limb, limb_3d
from wavesim.phantoms.limb3d import homogeneous_phantom
from wavesim.phantoms.phantom import TISSUE_INDEX

F = 50e3


def _dipolo(n=16, nz=10):
    g = Grid3D(n, n, nz, 4e-3)
    b = np.zeros(g.shape, complex)
    b[0, n // 2, n // 3], b[0, n // 2, 2 * n // 3] = 1.0, -1.0
    return homogeneous_phantom(g, "muscle"), b


def test_backends_y_precondicionadores_coinciden():
    ph, b = _dipolo()
    ref = QuasiStatic3DSolver(ph, F, backend="numpy", preconditioner="jacobi").solve(b, tol=1e-12)
    for be, pc in (("numba", "jacobi"), ("numba", "ssor"), ("numba", "mg")):
        r = QuasiStatic3DSolver(ph, F, backend=be, preconditioner=pc).solve(b, tol=1e-12)
        assert np.abs(r.phi - ref.phi).max() < 1e-8 * np.abs(ref.phi).max()
    ssor = QuasiStatic3DSolver(ph, F, backend="numba", preconditioner="ssor").solve(b, tol=1e-12)
    assert ssor.iterations < ref.iterations


def test_multigrid_iteraciones_casi_constantes_con_dx():
    """El V-ciclo no debe empeorar al afinar la malla (SSOR crece ~ 1/dx) y debe ganar a SSOR en iteraciones."""
    its = {}
    for dx in (4e-3, 2e-3):
        ph = limb_3d("pierna", None, length=24e-3, dx=dx)
        el = ring_electrodes_3d(ph, 8, 10e-3, 10e-3)
        b = np.zeros(ph.grid.shape, complex)
        b.flat[el.cells[0]], b.flat[el.cells[3]] = 1.0 / len(el.cells[0]), -1.0 / len(el.cells[3])
        for pc in ("ssor", "mg"):
            its[pc, dx] = QuasiStatic3DSolver(ph, F, preconditioner=pc).solve(b, tol=1e-8).iterations
    assert its["mg", 4e-3] * 3 < its["ssor", 4e-3]
    assert its["mg", 2e-3] <= its["mg", 4e-3] + 6
    assert its["ssor", 2e-3] > 1.5 * its["ssor", 4e-3]


def test_multigrid_con_contacto_cem_coincide():
    ph = limb_3d("pierna", None, length=24e-3, dx=4e-3)
    el = ring_electrodes_3d(ph, 8, 10e-3, 10e-3)
    v = {pc: simulate_eit_3d(QuasiStatic3DSolver(ph, F, preconditioner=pc), el, tol=1e-11).voltages
         for pc in ("ssor", "mg")}
    assert np.abs(v["mg"] - v["ssor"]).max() < 1e-7 * np.abs(v["ssor"]).max()


def test_argumentos_invalidos():
    ph, b = _dipolo(8, 6)
    with pytest.raises(ValueError):
        QuasiStatic3DSolver(ph, F, backend="gpu")
    with pytest.raises(ValueError):
        QuasiStatic3DSolver(ph, F, backend="numpy", preconditioner="ssor")
    with pytest.raises(ValueError):
        QuasiStatic3DSolver(ph, F).solve(np.where(b != 0, 1.0, 0.0))  # corriente neta no nula en Neumann puro


def test_caja_homogenea_frente_a_imagenes():
    ph, b = _dipolo()
    g = ph.grid
    r = QuasiStatic3DSolver(ph, F).solve(b, tol=1e-12)
    src, snk = np.array([g.nx // 3, g.ny // 2, 0]) * g.dx, np.array([2 * g.nx // 3, g.ny // 2, 0]) * g.dx
    # El primer punto (lejos de la fuente) es la referencia; todos a >= 3 celdas de fuente y sumidero
    pts = np.array([(8, 8, 9), (1, 8, 0), (8, 12, 0), (8, 8, 4), (13, 4, 3), (15, 8, 0)])
    an = box_dipole_potential(pts * g.dx, src, snk, (g.nx * g.dx, g.ny * g.dx, g.nz * g.dx), (-g.dx / 2,) * 3,
                              admittivity("muscle", F), 1.0)
    num = r.phi[pts[:, 2], pts[:, 1], pts[:, 0]]
    err = np.abs((num - num[0]) - (an - an[0])) / np.abs(an - an[0]).max()
    assert err.max() < 0.03


def test_extruido_en_x_coincide_con_el_2d():
    ph = cross_section_limb("antebrazo", None, dx=3e-3, seed=1)
    v2 = simulate_eit(QuasiStaticSolver(ph, F), ring_electrodes(ph, 8, 8e-3), 1e-3, contact_impedance=0.02).voltages
    p3 = extrude_x(ph, 6e-3)
    length = p3.grid.nx * p3.grid.dx
    el = ring_electrodes_3d(p3, 8, 8e-3, length)
    v3 = simulate_eit_3d(QuasiStatic3DSolver(p3, F), el, 1e-3 * length, 0.02).voltages
    assert np.abs(v3 / v2 - 1).max() < 1e-5


@pytest.fixture(scope="module")
def pierna():
    ph = limb_3d("pierna", None, length=30e-3, dx=4e-3)
    el = ring_electrodes_3d(ph, 8, 12e-3, 12e-3)
    r0 = simulate_eit_3d(QuasiStatic3DSolver(ph, F), el, 1e-3, 0.02, tol=1e-12)
    return ph, el, r0


def test_electrodos_y_cem(pierna):
    ph, el, r0 = pierna
    assert len(el) == 8 and all(c.size > 0 for c in el.cells)
    # Los electrodos están sobre tejido y las tensiones de metal tienen suma nula (referencia)
    assert not np.isin(ph.labels.ravel()[np.concatenate(el.cells)], [TISSUE_INDEX["water"], TISSUE_INDEX["air"]]).any()
    assert r0.residual < 1e-9
    assert abs(r0.electrode_potentials.sum(axis=1)).max() < 1e-9 * abs(r0.electrode_potentials).max()
    # Reciprocidad: V(inyecta p, mide q) = V(inyecta q, mide p) (matriz de transferencia simétrica)
    n = len(el)
    p, q = 1, 4
    vpq = r0.electrode_potentials[p, q] - r0.electrode_potentials[p, (q + 1) % n]
    vqp = r0.electrode_potentials[q, p] - r0.electrode_potentials[q, (p + 1) % n]
    assert abs(vpq - vqp) < 1e-6 * abs(vpq)


def test_jacobiano_frente_a_diferencias_finitas(pierna):
    ph, el, r0 = pierna
    sens = sensitivity_matrix_3d(r0, 3)
    act = np.argwhere(sens.active)
    fz, fy, fx = sens.factor
    for ib in np.argsort(np.abs(sens.matrix).sum(0))[::-1][[0, 20]]:
        kb, jb, i_b = act[ib]
        d = 1e-4
        y = r0.solver.y.copy()
        y[kb * fz:(kb + 1) * fz, jb * fy:(jb + 1) * fy, i_b * fx:(i_b + 1) * fx] *= 1 + d
        r1 = simulate_eit_3d(QuasiStatic3DSolver(ph, F, admittivity_map=y), el, 1e-3, 0.02, tol=1e-12)
        fd = (r1.voltages - r0.voltages) / d
        assert np.abs(fd - sens.matrix[:, ib]).max() < 1e-3 * np.abs(fd).max()


def test_reconstruccion_localiza_inclusion(pierna):
    ph, el, r0 = pierna
    g = ph.grid
    sens = sensitivity_matrix_3d(r0, 3)
    Z, Y, X = np.meshgrid(g.z, g.y, g.x, indexing="ij")
    cen = np.array([0.0, -0.012, 0.025])
    m = (np.sqrt((X - cen[0]) ** 2 + (Y - cen[1]) ** 2 + (Z - cen[2]) ** 2) <= 8e-3) & \
        (ph.labels == TISSUE_INDEX["muscle"])
    labels = np.where(m, TISSUE_INDEX["hematoma"], ph.labels)
    bad = type(ph)(g, labels, {}, ph.meta)
    r1 = simulate_eit_3d(QuasiStatic3DSolver(bad, F), el, 1e-3, 0.02)
    k, j, i = np.nonzero(m)
    truth = np.array([g.x0 + i.mean() * g.dx, g.y0 + j.mean() * g.dx, g.z0 + k.mean() * g.dx])
    d = reconstruct_difference_3d(sens, r1.voltages - r0.voltages, 1e-2)
    pk = sens.block_centers(g)[np.argmax(np.abs(d))]
    assert np.linalg.norm(pk - truth) < 1.5 * sens.factor[0] * g.dx * 2  # a menos de ~2 bloques
    with pytest.raises(ValueError):
        reconstruct_difference_3d(sens, r1.voltages - r0.voltages, kind="otro")


def _caso_gn(dx=5e-3):
    """Pierna pequeña con una esfera de hematoma: (modelo, v sano, v enfermo, centroide verdadero)."""
    ph = limb_3d("pierna", None, length=30e-3, dx=dx)
    g = ph.grid
    z, y, x = np.meshgrid(g.z, g.y, g.x, indexing="ij")
    c = (-0.002, 0.010, 0.040)
    m = (np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) <= 8e-3) & (ph.labels == TISSUE_INDEX["muscle"])
    bad = type(ph)(g, np.where(m, TISSUE_INDEX["hematoma"], ph.labels), {}, ph.meta)
    k, j, i = np.nonzero(m)
    truth = np.array([g.x0 + i.mean() * dx, g.y0 + j.mean() * dx, g.z0 + k.mean() * dx])
    el = ring_electrodes_3d(ph, 12, 10e-3, 10e-3, x_center=truth[0])
    model = EIT3DModel(ph, F, el, factor=2)
    v0 = simulate_eit_3d(QuasiStatic3DSolver(ph, F), el, 1e-3, 0.02).voltages
    v1 = simulate_eit_3d(QuasiStatic3DSolver(bad, F), el, 1e-3, 0.02).voltages
    return model, v0, v1, truth


def test_operador_de_aristas_3d():
    from wavesim.em.eit import _edge_operator

    d = _edge_operator(np.ones((2, 2, 2), bool))
    assert d.shape == (12, 8) and np.all(d.sum(axis=1) == 0) and np.all(np.abs(d).sum(axis=1) == 2)
    assert _edge_operator(np.ones((3, 4), bool)).shape == (17, 12)  # 2D: 3*3 + 2*4 aristas, sin cambios


def test_gauss_newton_3d_diferencias_localiza_y_baja_el_coste():
    model, v0, v1, truth = _caso_gn()
    r = gauss_newton_3d(model, v1, data_ref=v0, reg="laplaciano", lam=1e-2, n_iter=2)
    assert r.cost[-1] < 0.1 * r.cost[0]
    pk = model.block_centers()[np.argmax(np.abs(r.p))]
    assert np.linalg.norm(pk - truth) < 15e-3
    img = r.image()
    assert img.shape == model.phantom.grid.shape and np.all(img[~model.tissue] == 0)


def test_gauss_newton_3d_absoluto_y_curva_l():
    model, v0, v1, _ = _caso_gn()
    r = gauss_newton_3d(model, v1, reg="tikhonov", lam="lcurve", n_iter=1)
    assert r.lcurve is not None and r.residual[-1] < r.residual[0]
    # Con el modelo ya igual a los datos (p = 0 y datos sanos) no hay nada que corregir
    r0 = gauss_newton_3d(model, v0, reg="tikhonov", lam=1e-2, n_iter=1)
    assert np.abs(r0.p).max() < 1e-6


def test_noser_con_suelo_penaliza_los_bloques_oscuros():
    from wavesim.em.eit import _Regularizer

    act = np.ones((2, 2, 2), bool)
    hess = np.diag([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    assert _Regularizer("noser", act, hess).matrix(np.zeros(8))[7, 7] == 0.0
    assert _Regularizer("noser", act, hess, noser_floor=0.1).matrix(np.zeros(8))[7, 7] > 0.0
