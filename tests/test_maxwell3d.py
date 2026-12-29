"""FDTD de Maxwell en 3D: onda plana en el vacío, esfera de Mie, antena, gprMax y SAR en 10 gramos."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.em.analytic import mie_sphere
from wavesim.em.maxwell3d import (C0, EPS0, HAS_NUMBA, MU0, Chassis, Dipole, Loop, MaxwellSolver3D, Patch, Slot,
                                  PlaneWave, _chassis_cells, _chassis_solid, _from_center, _wire_edges, spiral_wire,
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


def _coil_edges(turns, half=4, step=1):
    """Las aristas del hilo, como pares (eje, vértice), de una bobina centrada en el vértice (20, 20, 20)."""
    edges = _wire_edges(spiral_wire([20, 20, 20], 1, half, turns, step))
    return [(along, tuple(int(i[k]) for i in node)) for along, node in edges for k in range(len(node[0]))]


@pytest.mark.parametrize("turns", [1, 2, 4])
def test_el_hilo_de_la_bobina_es_uno_solo(turns):
    """El hilo se encadena vértice a vértice, se cierra sobre sí mismo y no pasa dos veces por la misma arista."""
    points = spiral_wire([20, 20, 20], 1, 8, turns, 2)
    assert points[0] == points[-1], "el hilo no se cierra"
    for start, end in zip(points, points[1:]):
        assert sum(a != b for a, b in zip(start, end)) == 1, "el hilo salta en diagonal"
    edges = _coil_edges(turns, half=8, step=2)
    assert len(set(edges)) == len(edges), "el hilo pasa dos veces por la misma arista"
    # Todo está en el plano de la bobina menos el puente de vuelta, que sube al de al lado
    planes = {node[1] for _, node in edges}
    assert planes == ({20} if turns == 1 else {20, 21})


def test_las_vueltas_de_la_bobina_se_separan_el_paso_que_se_pide():
    """Cortando el devanado por el centro, el metal sale cada «paso» celdas y entre medias queda aire."""
    rows = sorted({node[2] for along, node in _coil_edges(3, half=8, step=2) if along == 0 and node[0] == 20})
    assert rows == [12, 14, 16, 24, 26, 28], "las vueltas no están donde deberían"
    assert len(_coil_edges(3, half=8, step=2)) > len(_coil_edges(1, half=8, step=2))


@needs_numba
def test_la_bobina_da_la_inductancia_que_dicen_las_formulas():
    """Una vuelta frente a la fórmula de Grover y dos frente a la de Mohan (IEEE JSSC 34:1419, 1999)."""
    f, dx, half = 200e6, 0.006, 3
    g, labels = _cube(34, dx)
    side, mu0 = 2 * half * dx, 4e-7 * np.pi
    grover = (2 * mu0 * side / np.pi) * (np.log(side / (0.2 * dx)) - 0.774)  # hilo de radio 0.2 celdas
    mohan = (mu0 * 4 * 0.5 * (side + side * 2 / 3) * 1.27 / 2) * (np.log(2.07 / 0.2) + 0.18 * 0.2 + 0.13 * 0.04)
    got = {}
    for turns in (1, 2):
        r = MaxwellSolver3D(Phantom3D(g, labels), f).run(
            Loop((0.0, 0.0, 0.0), half * dx, axis=1, turns=turns, pitch=dx), tol=3e-3, max_periods=24)
        got[turns] = r.impedance.imag / (2 * np.pi * f)
        assert r.impedance.real > 0 and got[turns] > 0, "una bobina pasiva no entrega energía"
    assert got[1] == pytest.approx(grover, rel=0.15)
    assert got[2] == pytest.approx(mohan, rel=0.15)
    assert got[2] > 2 * got[1], "dos vueltas tienen que dar bastante más que el doble de camino"


def _patch_resonance(length, width, height, eps=1.0):
    """La frecuencia a la que resuena un parche, con la permitividad efectiva y la extensión de los bordes (Balanis)."""
    ratio = width / height
    eff = 0.5 * (eps + 1) + 0.5 * (eps - 1) / np.sqrt(1 + 12 / ratio)
    delta = 0.412 * height * (eff + 0.3) * (ratio + 0.264) / ((eff - 0.258) * (ratio + 0.8))
    return C0 / (2 * (length + 2 * delta) * np.sqrt(eff))


@needs_numba
def test_el_parche_resuena_donde_dice_la_formula():
    """En su frecuencia la resistencia es mucho mayor que fuera de ella, y la sonda del centro casi no la ve."""
    g, labels = _cube(48, 0.002)
    size, height = (0.025, 0.020), 0.004
    res = _patch_resonance(*size, height)
    assert 4.5e9 < res < 5.5e9  # un parche de 25 mm cae en la banda de 5 GHz
    got = {}
    for share, feed in ((1.0, 0.4 * size[0]), (0.75, 0.4 * size[0]), (1.0, 0.04 * size[0])):
        r = MaxwellSolver3D(Phantom3D(g, labels), share * res).run(
            Patch((0.0, 0.0, 0.0), size, height, axis=2, feed=feed, margin=0.006), tol=2e-3, max_periods=40)
        got[(share, round(feed, 4))] = r.impedance
        assert r.impedance.real > 0, "una antena pasiva no entrega energía"
    on, off, middle = (got[k] for k in got)
    assert on.real > 5 * off.real, "fuera de la resonancia tiene que acoplar mucho menos"
    assert on.real > 5 * middle.real, "pinchada en el centro del parche casi no se ve el modo"


@needs_numba
def test_el_sustrato_del_parche_baja_la_resonancia():
    """Con FR-4 debajo, el parche resuena donde manda la permitividad efectiva, y en el aire ahí ya no acopla."""
    g, labels = _cube(48, 0.002)
    size, height, eps = (0.025, 0.020), 0.004, 4.4
    f = _patch_resonance(*size, height, eps)
    assert f == pytest.approx(0.558 * _patch_resonance(*size, height), rel=0.02)  # baja con la raíz de eps_eff
    got = [MaxwellSolver3D(Phantom3D(g, labels), f).run(
        Patch((0.0, 0.0, 0.0), size, height, axis=2, feed=0.4 * size[0], margin=0.006, substrate=s),
        tol=2e-3, max_periods=60).impedance for s in (eps, 1.0)]
    assert got[0].real > 5 * got[1].real, "con el sustrato tiene que acoplar mucho más a esa frecuencia"
    with pytest.raises(ValueError, match="permitividad del sustrato"):
        MaxwellSolver3D(Phantom3D(g, labels), f).run(Patch((0.0, 0.0, 0.0), size, height, substrate=0.5))


@needs_numba
def test_el_chasis_llena_de_metal_lo_que_ocupa():
    """La caja deja sin aristas libres todo su volumen, y una chapa, sólo las dos direcciones de su plano."""
    g, labels = _cube(40, 0.01)
    for size, want in (((0.1, 0.06, 0.0), 10 * 7 + 11 * 6), ((0.1, 0.06, 0.02), None)):
        solver = MaxwellSolver3D(Phantom3D(g, labels), F)
        free = [int(np.count_nonzero(b)) for b in solver.b]
        solver._chassis(Chassis((0.0, 0.0, 0.0), size))
        gone = sum(f - int(np.count_nonzero(b)) for f, b in zip(free, solver.b))
        if want is not None:
            assert gone == want, "la chapa no cubre su rectángulo"
        else:  # la caja: las aristas de dentro de los tres ejes, cada una de un vértice al siguiente
            assert gone == 10 * 7 * 3 + 11 * 6 * 3 + 11 * 7 * 2


def _inner_edges(cells):
    """Las aristas que no tocan la frontera de una caja de ``cells`` celdas, en los tres ejes."""
    return sum(np.prod([n if m == along else n - 1 for m, n in enumerate(cells)]) for along in range(3))


def test_la_carcasa_hueca_solo_llena_sus_paredes():
    """Lo que la caja maciza deja sin aristas libres, menos lo que no toca el hueco de dentro."""
    g, labels = _cube(40, 0.01)
    cells, wall = (10, 8, 6), 0.01
    for size, want in ((cells, _inner_edges((8, 6, 4))), ((10, 8, 2), 0)):  # el último, tan plano que sale macizo
        solver = MaxwellSolver3D(Phantom3D(g, labels), F)
        free = [int(np.count_nonzero(b)) for b in solver.b]
        solver._chassis(Chassis((0.0, 0.0, 0.0), tuple(0.01 * n for n in size)))
        solid = sum(f - int(np.count_nonzero(b)) for f, b in zip(free, solver.b))
        solver = MaxwellSolver3D(Phantom3D(g, labels), F)
        solver._chassis(Chassis((0.0, 0.0, 0.0), tuple(0.01 * n for n in size), wall=wall))
        hollow = sum(f - int(np.count_nonzero(b)) for f, b in zip(free, solver.b))
        assert solid - hollow == want, "la pared no deja libre justo lo de dentro"
    hollow_cells = _chassis_cells((10, 8, 6), "box", 0.0, 1)
    assert np.count_nonzero(hollow_cells) == 10 * 8 * 6 - 8 * 6 * 4, "la carcasa son sus seis caras"
    assert np.all(_chassis_cells((10, 8, 2), "box", 0.0, 1)), "sin hueco, una caja maciza"


def test_el_chasis_con_forma_ocupa_lo_que_dice_la_cuenta():
    """El volumen de la forma escalonada se acerca al exacto conforme la malla se afina."""
    side = (0.1, 0.05, 0.03)
    corner = 0.012
    off = []
    for dx in (0.004, 0.001):
        counts = tuple(int(round(s / dx)) for s in side)
        real = tuple(n * dx for n in counts)
        rounded = _chassis_cells(counts, "rounded", corner / dx, 0).sum() * dx**3
        cylinder = _chassis_cells(counts, "cylinder", 0.0, 0).sum() * dx**3
        off.append((rounded / ((real[0] * real[1] - (4.0 - np.pi) * corner**2) * real[2]) - 1,
                    cylinder / (0.25 * np.pi * real[1] * real[2] * real[0]) - 1))
    assert all(abs(v) < 0.07 for v in off[0]), "con celdas de 4 mm, a menos de un 7 % de la cuenta exacta"
    assert all(abs(v) < 0.01 for v in off[1]), "y con celdas de 1 mm, a menos de un 1 %"
    assert all(abs(fine) < abs(coarse) for fine, coarse in zip(off[1], off[0])), "afinar la malla acerca"


def test_la_pared_de_un_chasis_con_forma_no_tiene_agujeros():
    """El hueco es la forma encogida, así que la pared mantiene su grosor también donde la pieza se curva."""
    counts, wall = (40, 24, 16), 3
    for shape, corner in (("box", 0.0), ("rounded", 6.0), ("cylinder", 0.0)):
        solid = _chassis_solid(counts, shape, corner)
        hollow = _chassis_cells(counts, shape, corner, wall)
        hole = solid & ~hollow
        assert np.any(hole), "la carcasa tiene hueco"
        for axis in range(3):  # desde el hueco, cada camino hacia fuera cruza pared
            for step in (1, -1):
                moved = np.roll(hole, step, axis=axis)
                assert not np.any(moved & ~solid), f"el hueco de {shape} asoma por el eje {axis}"
        near = np.zeros_like(hole)
        for axis in range(3):
            for step in (1, -1):
                near |= np.roll(hole, step, axis=axis)
        assert np.all(hollow[near & ~hole]), "lo que rodea al hueco es pared"


@needs_numba
def test_la_carcasa_con_forma_apantalla_igual_hueca_que_maciza():
    """Dentro de un conductor perfecto no hay campo, así que por fuera las dos tienen que dar lo mismo."""
    g, labels = _cube(44, 0.01)
    box = Chassis((0.0, 0.0, -0.05), (0.2, 0.12, 0.04), shape="rounded", corner=0.02)
    out = [MaxwellSolver3D(Phantom3D(g, labels), F).run(Dipole((0.0, 0.0, 0.0), 0.15, axis=0), tol=3e-3,
                                                        max_periods=40, chassis=replace(box, wall=wall))
           for wall in (None, 0.02)]
    assert out[1].impedance.real == pytest.approx(out[0].impedance.real, rel=1e-3)
    assert np.allclose(out[1].edges, out[0].edges, atol=1e-6 * np.abs(out[0].edges).max())


def test_formas_de_chasis_imposibles():
    """Lo que no se puede pedir: una forma que no existe, cantos sin redondeo, y cantos que no caben."""
    g, labels = _cube(40, 0.01)
    bad = ((Chassis((0.0, 0.0, 0.0), (0.1, 0.06, 0.02), shape="estrella"), "forma de 'estrella'"),
           (Chassis((0.0, 0.0, 0.0), (0.1, 0.06, 0.02), corner=0.01), "sólo lo redondeado"),
           (Chassis((0.0, 0.0, 0.0), (0.1, 0.06, 0.02), shape="rounded"), "necesita el radio"),
           (Chassis((0.0, 0.0, 0.0), (0.1, 0.06, 0.02), shape="rounded", corner=0.04), "más radio que la mitad"),
           (Chassis((0.0, 0.0, 0.0), (0.1, 0.06, 0.0), shape="cylinder"), "una celda en cada lado"))
    for box, message in bad:
        solver = MaxwellSolver3D(Phantom3D(g, labels), F)
        with pytest.raises(ValueError, match=message):
            solver._chassis(box)


def test_el_chasis_de_material_deja_el_sustrato_del_parche_y_el_hueco_de_la_fuente():
    """El material se pone por celdas, así que hay que devolver lo que ya habían puesto la antena y su sustrato."""
    g, labels = _cube(40, 0.005)
    solver = MaxwellSolver3D(Phantom3D(g, labels), F)
    solver._patch(Patch((0.0, 0.0, 0.0), (0.04, 0.04), 0.01, substrate=4.0))
    hole, (was_a, was_b) = solver._gap, (solver.a.copy(), solver.b.copy())
    vacuum = 1.0 / (EPS0 / solver.dt * g.dx)
    substrate = (was_b != 0.0) & ~np.isclose(was_b, vacuum, rtol=1e-3)  # ni metal ni aire: el dieléctrico
    assert np.count_nonzero(substrate) > 0, "el parche tiene sustrato"
    solver._chassis(Chassis((0.0, 0.0, -0.06), (0.06, 0.06, 0.01), permittivity=3.0, conductivity=0.1))
    assert (solver.a[hole], solver.b[hole]) == (was_a[hole], was_b[hole]), "el hueco de la fuente se queda igual"
    assert np.array_equal(solver.b == 0.0, was_b == 0.0), "y el metal, también"
    assert np.allclose(solver.b[substrate], was_b[substrate]), "el sustrato sigue ahí"


@needs_numba
def test_la_carcasa_de_metal_hueca_se_porta_como_la_maciza():
    """Dentro del conductor perfecto no hay campo, así que por fuera dan lo mismo: con una celda de pared basta."""
    wave = C0 / 1e9
    n = int(round(2.7 * wave / 0.01))
    g = Grid3D(n, n, n, 0.01, *([-0.5 * n * 0.01] * 3))
    labels = np.full(g.shape, AIR, np.uint8)
    got = []
    for wall in (None, 0.01):
        box = Chassis((0.0, 0.0, -0.425 * wave), (1.5 * wave, 1.5 * wave, 0.6 * wave), wall=wall)
        got.append(MaxwellSolver3D(Phantom3D(g, labels), 1e9).run(
            Dipole((0.0, 0.0, 0.0), 0.5 * wave, axis=0), tol=2e-3, max_periods=60, chassis=box).impedance)
    assert got[1] == pytest.approx(got[0], rel=1e-3), "la carcasa hueca tiene que dar la misma impedancia"


@needs_numba
def test_el_chasis_con_perdidas_atenua_lo_que_dicen_las_tres_capas():
    """Una lámina de material entre aire y aire: se compara con la solución exacta de la incidencia normal."""
    f, dx, eps_r, sigma = 1e9, 0.006, 4.0, 0.5
    omega = 2 * np.pi * f
    eps_c = eps_r - 1j * sigma / (omega * EPS0)
    eta0, eta1 = np.sqrt(MU0 / EPS0), np.sqrt(MU0 / (EPS0 * eps_c))
    gamma = 1j * omega * np.sqrt(MU0 * EPS0 * eps_c)
    thick = dx * round(3.0 / gamma.real / dx)  # tres profundidades de piel: lo que vuelve del fondo ya no cuenta
    back = (eta0 - eta1) / (eta0 + eta1) * np.exp(-2 * gamma * thick)
    front = eta1 * (eta0 + eta1 * np.tanh(gamma * thick)) / (eta1 + eta0 * np.tanh(gamma * thick))
    enters = (1.0 + (front - eta0) / (front + eta0)) / (1.0 + back)
    wave = C0 / f
    nx, nz = int(round(1.8 * wave / dx)), int(round((thick + 1.6 * wave) / dx))
    g = Grid3D(nx, nx, nz, dx, -0.5 * nx * dx, -0.5 * nx * dx, -0.5 * nz * dx)
    labels = np.full(g.shape, AIR, np.uint8)
    box = Chassis((0.0, 0.0, 0.0), (1.5 * wave, 1.5 * wave, thick), permittivity=eps_r, conductivity=sigma)
    solver = MaxwellSolver3D(Phantom3D(g, labels), f)
    out = solver.run(PlaneWave((0, 0, 1), (1, 0, 0)), tol=1e-3, max_periods=60, chassis=box)
    middle = (out.edges.shape[2] // 2, out.edges.shape[3] // 2)
    line = np.abs(out.edges[0][:, middle[0], middle[1]])
    # La cara de entrada, de los coeficientes: el redondeo de la caja puede dejarla media celda a un lado
    coef = solver.b[0][solver.pad:solver.pad + g.shape[0] + 1, solver.pad + middle[0], solver.pad + middle[1]]
    face = np.nonzero(~np.isclose(coef * EPS0 / solver.dt * dx, 1.0, atol=1e-3))[0][0]
    deep = dx * (np.arange(line.size) - face)  # desde la cara de entrada
    part = (deep > 0.4 / gamma.real) & (deep < 1.4 / gamma.real)  # ni la cara, ni donde manda lo que rodea la caja
    want = np.abs(enters * (np.exp(-gamma * deep[part]) + back * np.exp(gamma * deep[part])))
    got = line[part]
    assert np.all(np.abs(got / want - 1) < 0.15), f"el campo dentro se va de la teoría: {got / want}"
    slope = np.polyfit(deep[part], np.log(got), 1)[0]
    assert -slope == pytest.approx(gamma.real, rel=0.15), "y la atenuación tiene que ser la de la teoría"


@needs_numba
def test_la_chapa_de_detras_resta_lo_que_dice_la_teoria_de_imagenes():
    """A un octavo de onda el dipolo ve su imagen en contrafase, y su resistencia baja; a un cuarto, sube."""
    wave = C0 / 1e9
    n = int(round(2.7 * wave / 0.01))
    g = Grid3D(n, n, n, 0.01, *([-0.5 * n * 0.01] * 3))
    labels = np.full(g.shape, AIR, np.uint8)
    plate = (1.5 * wave, 1.5 * wave, 0.0)
    got = []
    for share in (None, 0.125, 0.25):
        box = None if share is None else Chassis((0.0, 0.0, -share * wave), plate)
        got.append(MaxwellSolver3D(Phantom3D(g, labels), 1e9).run(
            Dipole((0.0, 0.0, 0.0), 0.5 * wave, axis=0), tol=2e-3, max_periods=60, chassis=box).impedance)
    assert got[1].real < 0.75 * got[0].real, "la imagen en contrafase tiene que restar resistencia"
    assert got[1].imag > got[0].imag, "y dejar la antena más inductiva"
    assert got[2].real > 1.2 * got[0].real, "a un cuarto de onda la imagen suma"


def _material_of(box: Chassis) -> np.ndarray:
    """Los coeficientes que quedan en la malla al poner ``box`` en un cubo de aire de 40 celdas de 1 cm."""
    g, labels = _cube(40, 0.01)
    solver = MaxwellSolver3D(Phantom3D(g, labels), F)
    solver._chassis(box)
    return solver.b.copy()


def test_girar_un_cuarto_de_vuelta_es_intercambiar_los_lados():
    """Celda a celda: un chasis girado 90 grados es el que tiene esos dos lados cambiados, también si es una chapa."""
    at = (0.0, 0.0, 0.0)
    for thick in (0.04, 0.0):
        turned = _material_of(Chassis(at, (0.1, 0.06, thick), turn=90.0))
        assert np.array_equal(turned, _material_of(Chassis(at, (0.06, 0.1, thick))))
        assert not np.array_equal(turned, _material_of(Chassis(at, (0.1, 0.06, thick))))
    # media vuelta lo deja como estaba, y una ranura gira con su chasis
    slot = (Slot((0.02, 0.02, 0.0), (0.03, 0.0, 0.0)),)
    half = _material_of(Chassis(at, (0.1, 0.06, 0.04), turn=180.0, slots=slot))
    other = _material_of(Chassis(at, (0.1, 0.06, 0.04), slots=(replace(slot[0], center=(-0.03, 0.0, 0.0)),)))
    assert np.array_equal(half, other)


def test_el_chasis_girado_ocupa_lo_mismo():
    """Las celdas de una caja inclinada suman su volumen, y el bloque en el que caben es el que dice su contorno."""
    counts = (40, 24, 8)
    # a 45 grados justos los centros caen en planos de la malla, y la pieza puede perder una capa en diagonal
    for turn, axis, off in ((20.0, 2, 0.01), (30.0, 0, 0.01), (60.0, 1, 0.01), (45.0, 0, 0.06)):
        box = Chassis((0.0, 0.0, 0.0), counts, turn=turn, turn_axis=axis)
        block = tuple(2 * int(np.ceil(v - 1e-6)) for v in box.half_extent)
        cells = _chassis_cells(counts, "box", 0.0, 0, _from_center(block, box.rotation))
        assert cells.shape == block[::-1]
        assert np.count_nonzero(cells) == pytest.approx(np.prod(counts), rel=off)


def test_la_ranura_quita_las_celdas_que_dice():
    """Atraviesa lo que se le pida, y en una chapa deja libres sólo las aristas de dentro del hueco."""
    slot = (np.array([0.0, 0.0, 0.0]), np.array([4.0, 2.0, 0.0]))
    whole = _chassis_cells((10, 8, 6), "box", 0.0, 0)
    cut = _chassis_cells((10, 8, 6), "box", 0.0, 0, slots=[slot])
    assert np.count_nonzero(whole) - np.count_nonzero(cut) == 4 * 2 * 6
    assert not cut[:, 3:5, 3:7].any(), "de lado a lado, por el medio"
    plate = (0.1, 0.06, 0.0)
    intact = _material_of(Chassis((0.0, 0.0, 0.0), plate))
    holed = _material_of(Chassis((0.0, 0.0, 0.0), plate, slots=(Slot((0.04, 0.01, 0.0), (0.0, 0.005, 0.0)),)))
    freed = [int(np.count_nonzero(holed[m]) - np.count_nonzero(intact[m])) for m in range(3)]
    assert freed == [0, 3, 0], "una ranura de una celda libera las aristas que la cruzan, menos las dos de sus puntas"


def test_la_ranura_abre_la_caja_que_encierra_la_antena():
    """Sin ranura no saldría nada y no se admite; con ella, sí. Y en la ranura de una chapa puede ir la fuente."""
    g, labels = _cube(40, 0.01)
    closed = Chassis((0.0, 0.0, 0.0), (0.2, 0.16, 0.12), wall=0.01)
    wire = Dipole((0.0, 0.0, 0.0), 0.05, axis=0)
    for box, message in ((closed, "queda encerrada"), (replace(closed, slots=(Slot((0.1, 0.02, 0.06),),)), None)):
        solver = MaxwellSolver3D(Phantom3D(g, labels), F)
        solver._dipole(wire)
        if message:
            with pytest.raises(ValueError, match=message):
                solver._chassis(box)
        else:  # la ranura, en la tapa: la fuente sigue dentro, y el hueco no corta ninguna de sus aristas
            with pytest.raises(ValueError, match="no corta el chasis"):
                solver._chassis(box)
            solver._chassis(replace(closed, slots=(Slot((0.1, 0.02, 0.04), (0.0, 0.0, 0.06)),)))
    o = -0.195  # el vértice 20 cae en el cero, y la arista a la que va la fuente, medio centímetro más allá
    g = Grid3D(40, 40, 40, 0.01, o, o, o)
    feed = Dipole((0.0, 0.005, 0.0), 0.03, axis=1)
    for slots, message in (((), "tapa el hueco"), ((Slot((0.14, 0.01, 0.0), (0.0, 0.005, 0.0)),), None)):
        solver = MaxwellSolver3D(Phantom3D(g, np.full(g.shape, AIR, np.uint8)), F)
        solver._dipole(feed)
        plate = Chassis((0.0, 0.0, 0.0), (0.2, 0.2, 0.0), slots=slots)
        if message:
            with pytest.raises(ValueError, match=message):
                solver._chassis(plate)
        else:
            solver._chassis(plate)
            assert solver.b[solver._gap] != 0.0, "la arista de la fuente sigue libre"


def test_giros_y_ranuras_imposibles():
    g, labels = _cube(40, 0.01)
    box = Chassis((0.0, 0.0, 0.0), (0.1, 0.06, 0.02))
    bad = ((replace(box, turn=10.0, turn_axis=3), "alrededor del eje 0, 1 o 2"),
           (Chassis((0.0, 0.0, 0.0), (0.1, 0.06, 0.0), turn=30.0, turn_axis=0), "sólo puede girar en su plano"),
           (replace(box, slots=(Slot((0.0, 0.0, 0.0)),)), "cada ranura son tres lados"),
           (replace(box, slots=(Slot((0.02, -0.01, 0.0)),)), "cada ranura son tres lados"),
           (replace(box, slots=(Slot((0.02, 0.02, 0.0), (0.2, 0.0, 0.0)),)), "no corta el chasis"))
    for chassis, message in bad:
        with pytest.raises(ValueError, match=message):
            MaxwellSolver3D(Phantom3D(g, labels), F)._chassis(chassis)


@needs_numba
def test_la_chapa_inclinada_es_un_espejo_a_la_distancia_que_le_toca():
    """Inclinada 45 grados sobre el eje del dipolo, una chapa grande se ve como una paralela a ``d cos 45``."""
    wave = C0 / 1e9
    n = int(round(2.7 * wave / 0.01))
    g = Grid3D(n, n, n, 0.01, *([-0.5 * n * 0.01] * 3))
    ph = Phantom3D(g, np.full(g.shape, AIR, np.uint8))
    size = (1.5 * wave, 1.5 * wave, 0.02)
    wire = Dipole((0.0, 0.0, 0.0), 0.5 * wave, axis=0)
    tilted, near, far = (MaxwellSolver3D(ph, 1e9).run(wire, tol=2e-3, max_periods=60, chassis=box).impedance
                         for box in (Chassis((0.0, 0.0, -0.085), size, turn=45.0, turn_axis=0),
                                     Chassis((0.0, 0.0, -0.06), size), Chassis((0.0, 0.0, -0.085), size)))
    assert abs(tilted - near) < 0.05 * abs(near)
    assert abs(tilted - far) > 0.25 * abs(near), "y nada que ver con la paralela a la distancia de su centro"


@needs_numba
def test_la_ranura_y_su_dipolo_cumplen_babinet():
    """``Z_ranura * Z_dipolo = eta**2 / 4``: una ranura de 14 celdas es la complementaria de un hilo de 13 aristas."""
    dx = 0.01
    zs = []
    for n, source, chassis in (
            (60, Dipole((0.5 * dx, 0.0, 0.0), 13 * dx, axis=0), None),
            (70, Dipole((0.0, 0.5 * dx, 0.0), 3 * dx, axis=1),
             Chassis((0.0, 0.0, 0.0), (0.45, 0.45, 0.0), slots=(Slot((14 * dx, dx, 0.0), (0.0, 0.5 * dx, 0.0)),)))):
        o = -(n // 2) * dx + 0.5 * dx  # el vértice del medio cae en el cero
        g = Grid3D(n, n, n, dx, o, o, o)
        solver = MaxwellSolver3D(Phantom3D(g, np.full(g.shape, AIR, np.uint8)), 1e9)
        zs.append(solver.run(source, tol=2e-3, max_periods=80, chassis=chassis).impedance)
    product = zs[0] * zs[1] / (MU0 / EPS0 / 4.0)
    assert abs(product - 1.0) < 0.3, f"Babinet: {product}"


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
    # Cada chasis va en un solver limpio: el metal de la antena anterior se queda puesto
    for box, message in ((Chassis((0.0, 0.0, -0.03), (0.2, 0.2, 0.0)), "chasis se sale"),
                         (Chassis((0.0, 0.0, 0.02), (0.02, 0.02, 0.0)), "chasis toca el cuerpo"),
                         (Chassis((0.0, 0.0, -0.03), (0.02, 0.02, 0.0)), "tapa el hueco"),
                         (Chassis((0.0, 0.0, -0.02), (0.02, -0.02, 0.0)), "lados negativos"),
                         (Chassis((0.0, 0.0, -0.02), (0.02, 0.02, 0.01), wall=0.0), "pared del chasis"),
                         (Chassis((0.0, 0.0, -0.02), (0.02, 0.02, 0.01), permittivity=0.5), "material del chasis"),
                         (Chassis((0.0, 0.0, -0.02), (0.02, 0.02, 0.01), conductivity=-1.0), "material del chasis"),
                         (Chassis((0.0, 0.0, -0.03), (0.03, 0.03, 0.03), wall=0.005), "queda encerrada"),
                         (Chassis((0.0, 0.0, -0.03), (0.02, 0.02, 0.0), permittivity=2.0), "una celda de grueso")):
        with pytest.raises(ValueError, match=message):
            MaxwellSolver3D(Phantom3D(g, labels), F).run(Dipole((0.0, 0.0, -0.03), 0.02), chassis=box)
    with pytest.raises(ValueError, match="se sale"):
        solver.run(Loop((0.0, 0.0, -0.03), 0.5))
    with pytest.raises(ValueError, match="turns"):
        solver.run(Loop((0.0, 0.0, 0.0), 0.02, turns=0))
    with pytest.raises(ValueError, match="no caben tantas vueltas"):
        solver.run(Loop((0.0, 0.0, 0.0), 0.02, turns=4, pitch=0.005))
    with pytest.raises(ValueError, match="lados mayores que cero"):
        solver.run(Patch((0.0, 0.0, -0.02), (0.02, 0.02), 0.0))
    with pytest.raises(ValueError, match="sonda se sale"):
        solver.run(Patch((0.0, 0.0, -0.02), (0.02, 0.02), 0.004, feed=0.02))
    with pytest.raises(ValueError, match="se sale de la malla"):
        solver.run(Patch((0.0, 0.0, -0.02), (0.2, 0.2), 0.004))
    with pytest.raises(ValueError, match="toca el cuerpo"):
        solver.run(Patch((0.0, 0.0, 0.02), (0.02, 0.02), 0.004))


@needs_numba
def test_what_goes_in_stays_in_a_lossy_box():
    """Dentro de una caja gruesa y con pérdidas no escapa nada: lo que entrega la antena se reparte entre ella y el
    sustrato del parche. La fuente y los campos se miden cada uno por su lado."""
    g, labels = _cube(23, 0.006)
    box = Chassis((0.0, 0.0, 0.0), (0.12, 0.12, 0.12), wall=0.024, conductivity=1.0)
    patch = Patch((0.0, 0.0, 0.0), (0.028, 0.032), 0.008, feed=0.008, margin=0.008, substrate=4.4, loss_tangent=0.02)
    wire = MaxwellSolver3D(Phantom3D(g, labels), 2.45e9).run(Dipole((0.0, 0.0, 0.0), 0.05), chassis=box, tol=1e-3)
    assert wire.part_power[0] == pytest.approx(wire.input_power, rel=0.01) and wire.substrate_power == 0.0
    fed = MaxwellSolver3D(Phantom3D(g, labels), 2.45e9).run(patch, chassis=box, tol=1e-3)
    assert 0.2 < fed.substrate_power / fed.input_power < 0.45
    assert fed.part_power[0] + fed.substrate_power == pytest.approx(fed.input_power, rel=0.01)


def test_the_parts_go_in_order_and_metal_stays():
    """Donde dos piezas se pisan manda la última, pero el metal que ya había sigue siendo metal."""
    g, labels = _cube(24, 0.005)
    solver = MaxwellSolver3D(Phantom3D(g, labels), F)
    solver._chassis(Chassis((0.0, 0.0, 0.0), (0.04, 0.04, 0.0)))
    metal = solver.b == 0.0
    solver._chassis(Chassis((0.0, 0.0, 0.0), (0.02, 0.02, 0.02), conductivity=1.0), 1)
    assert np.array_equal(solver.b == 0.0, metal) and metal.any()
    solver._chassis(Chassis((0.0, 0.0, 0.0), (0.01, 0.01, 0.01), permittivity=3.0), 2)
    cells = {owner: int((solver._owner == owner).sum()) for owner in (3, 4)}
    assert cells == {3: 4**3 - 2**3, 4: 2**3}
    assert [part.owner for part in solver._lossy_parts()] == [3]  # la última no tiene pérdidas


def test_three_angles_turn_about_x_then_y_then_z():
    size = (0.04, 0.02, 0.01)
    for axis, turn in enumerate(np.eye(3) * 30.0):
        one = Chassis((0.0, 0.0, 0.0), size, turn=30.0, turn_axis=axis)
        assert Chassis((0.0, 0.0, 0.0), size, turn=tuple(turn)).rotation == pytest.approx(one.rotation)
    both = Chassis((0.0, 0.0, 0.0), size, turn=(90.0, 90.0, 0.0)).rotation
    assert both @ (1.0, 0.0, 0.0) == pytest.approx((0.0, 0.0, -1.0))  # x no lo mueve el primer giro
    assert both @ (0.0, 0.0, 1.0) == pytest.approx((0.0, -1.0, 0.0))  # z sí, y el segundo ya no lo toca
    g, labels = _cube(24, 0.005)
    solver = MaxwellSolver3D(Phantom3D(g, labels), F)
    solver._chassis(Chassis((0.0, 0.0, 0.0), (0.04, 0.02, 0.0), turn=(0.0, 0.0, 30.0)))  # sigue en su plano
    with pytest.raises(ValueError, match="girar en su plano"):
        solver._chassis(Chassis((0.0, 0.0, 0.0), (0.04, 0.02, 0.0), turn=(10.0, 0.0, 30.0)))


@needs_numba
def test_substrate_losses_need_a_substrate_and_parts_are_named():
    g, labels = _cube(24, 0.005)
    labels[18:] = MUSCLE
    for antenna, message in ((Patch((0.0, 0.0, -0.02), (0.02, 0.02), 0.01, loss_tangent=0.02), "falta su permitividad"),
                             (Patch((0.0, 0.0, -0.02), (0.02, 0.02), 0.01, substrate=2.0, loss_tangent=-1.0),
                              "no pueden ser negativas")):
        with pytest.raises(ValueError, match=message):
            MaxwellSolver3D(Phantom3D(g, labels), F).run(antenna)
    ground = Chassis((0.0, 0.0, -0.03), (0.02, 0.02, 0.0))
    for label, message in (("", "la pieza 1 toca el cuerpo"), ("la batería", "la batería toca el cuerpo")):
        inside = Chassis((0.0, 0.0, 0.035), (0.02, 0.02, 0.01), label=label)
        with pytest.raises(ValueError, match=message):
            MaxwellSolver3D(Phantom3D(g, labels), F).run(Dipole((0.0, 0.0, -0.01), 0.02), chassis=[ground, inside])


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
