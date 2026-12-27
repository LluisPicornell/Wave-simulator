"""Ultrasonido focalizado en 3D: contra la integral de Rayleigh, O'Neil y la solución exacta de una placa."""

import importlib.util

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.materials.acoustic import ACOUSTIC
from wavesim.phantoms.limb3d import CutCells, Phantom3D, homogeneous_phantom
from wavesim.phantoms.phantom import TISSUE_INDEX
from wavesim.ultrasound.elastic3d import ElasticSolver3D, Source3D, tone_stencil
from wavesim.ultrasound.focused import Transducer, settling_time, simulate_focused, tone_weights

F = 5e5
WATER = ACOUSTIC["water"]
BOWL = Transducer.focused_at((0.0, 0.0, 0.02), (0, 0, 1), 0.02, 0.02)
needs_numba = pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="sin Numba")


def _grid(dx, wide=0.026, z0=-0.0045, z1=0.03):
    n = 2 * round(wide / dx / 2) + 1
    return Grid3D(n, n, round((z1 - z0) / dx), dx, -(n // 2) * dx, -(n // 2) * dx, z0)


# --------------------------------------------------------------------------
# Solución exacta: cuenco delante de una placa elástica en agua
# --------------------------------------------------------------------------
def _j0(x):
    phi = (np.arange(120) + 0.5) * np.pi / 120
    return np.cos(np.multiply.outer(x, np.sin(phi))).mean(-1)


def _down(q):
    """Raíz de ``q`` cuya onda ``exp(-i·raíz·z)`` se apaga al alejarse."""
    root = np.sqrt(q + 0j)
    return -root if root.imag > 0 else root


def _plate(kr, w, thick, key):
    """Transmisión en presión de una placa sólida en agua para cada número de onda lateral ``kr``, exp(iωt).

    Potenciales de las ondas P y S que suben y bajan dentro de la placa y continuidad del desplazamiento normal y de
    las tensiones en las dos caras.
    """
    m, f = ACOUSTIC[key], w / (2 * np.pi)
    kf = w / WATER.c_p - 1j * WATER.alpha_np_per_m(f)
    kl, ks = w / m.c_p - 1j * m.alpha_np_per_m(f), w / m.c_s - 1j * m.alpha_np_per_m(f, shear=True)
    mu = m.density * (w / ks) ** 2
    lam = m.density * (w / kl) ** 2 - 2 * mu
    out = np.empty(kr.shape, complex)
    for n, k in enumerate(kr):
        a, b, g = (_down(q**2 - k**2) for q in (kl, ks, kf))

        def sides(z):
            """Desplazamiento normal y tensiones normal y tangencial de cada una de las cuatro ondas."""
            waves = np.exp([-1j * a * z, 1j * a * (z - thick), -1j * b * z, 1j * b * (z - thick)])
            p = -(lam * kl**2 + 2 * mu * a * a)
            return (waves * [-1j * a, 1j * a, -1j * k, -1j * k],
                    waves * [p, p, -2 * mu * k * b, 2 * mu * k * b],
                    waves * mu * np.array([-2 * k * a, 2 * k * a, b * b - k * k, b * b - k * k]))

        y = 1j * g / (WATER.density * w * w)
        (u0, s0, t0), (u1, s1, t1) = sides(0.0), sides(thick)
        # incógnitas: las cuatro ondas, la reflejada y la transmitida
        system = np.array([[*u0, -y, 0], [*s0, 1, 0], [*t0, 0, 0], [*u1, 0, y], [*s1, 0, 1], [*t1, 0, 0]])
        right = np.array([-y, -1, 0, 0, 0, 0])
        rows = np.abs(system).max(axis=1)
        system, right = system / rows[:, None], right / rows
        columns = np.abs(system).max(axis=0)
        out[n] = (np.linalg.solve(system / columns, right) / columns)[5]
    return out


def _bowl_behind_plate(z, bowl, f, top, thick, key="cortical_bone"):
    """Presión en el eje, detrás de la placa: integral de Hankel de las ondas planas que emite el cuenco."""
    w = 2 * np.pi * f
    k, n = w / WATER.c_p, 200
    depth = (np.arange(n) + 0.5) / n * bowl.height
    across, ring = np.sqrt(2 * bowl.radius * depth - depth**2), 2 * np.pi * bowl.radius * bowl.height / n
    angle, u = (np.arange(500) + 0.5) / 500 * np.pi / 2, (np.arange(80) + 0.5) / 80
    total = 0.0
    for kr, kz, step in ((k * np.sin(angle), k * np.cos(angle), k * np.sin(angle) * np.pi / 2 / 500),
                         (k * np.cosh(u), -1j * k * np.sinh(u), 1j * k * np.cosh(u) / 80)):  # evanescentes
        source = (_j0(np.outer(kr, across)) * np.exp(-1j * np.outer(kz, top - depth))).sum(axis=1) * ring
        total = total + np.exp(-1j * np.outer(z - top - thick, kz)) @ (source * _plate(kr, w, thick, key) * step)
    return k / (2 * np.pi) * total


# --------------------------------------------------------------------------
# Transductor
# --------------------------------------------------------------------------
def test_la_integral_de_rayleigh_da_la_ganancia_de_oneil():
    """En el centro de curvatura todo llega a la vez: p = p0·k·h, con h lo que sobresale el borde."""
    k = 2 * np.pi * F / WATER.c_p
    damped = np.exp(-WATER.alpha_np_per_m(F) * BOWL.radius)
    assert abs(BOWL.in_water(0.0, 0.0, 0.02, F)) == pytest.approx(k * BOWL.height * damped, rel=2e-3)


def test_el_disco_plano_en_su_eje_sigue_la_formula_exacta():
    disc = Transducer((0, 0, 0), (0, 0, 1), 0.02)
    z = np.linspace(0.008, 0.08, 9)
    k = 2 * np.pi * F / WATER.c_p
    exact = 2 * np.abs(np.sin(0.5 * k * (np.hypot(z, 0.01) - z)))
    np.testing.assert_allclose(np.abs(disc.in_water(0 * z, 0 * z, z, F)), exact, atol=0.02)


def test_las_celdas_emiten_la_misma_onda_que_la_superficie():
    """Cada elemento, hacia cualquier lado: la suma de sus celdas con la fase de una onda plana en esa dirección."""
    t = Transducer.focused_at((0, 0, 0.02), (0.2, 0.1, 1), 0.012, 0.02, elements=16)
    grid = _grid(4e-4)
    k, j, i, element, weight = t.source_cells(grid, F)
    cells = np.stack([grid.x[i], grid.y[j], grid.z[k]], axis=1)
    where, own, area = t.points(0.5 * grid.dx)
    for way in ((0, 0, 1), (1, 0, 0), (0.6, 0, 0.8), (0.3, -0.4, 0.866)):
        wave = 2j * np.pi * F / WATER.c_p * np.array(way)
        for n in range(16):
            exact = area * np.exp(where[own == n] @ wave).sum()
            got = grid.dx**2 * (weight * np.exp(cells @ wave))[element == n].sum()
            assert abs(got - exact) < 0.005 * t.area / 16
    per = np.bincount(element, weight)
    assert per.size == 16 and per.std() / per.mean() < 0.25


@pytest.mark.parametrize("ppw, stencil_error, weights_error", [(6, 8e-4, 8e-3), (8, 2.5e-4, 2.5e-3)])
def test_los_pesos_para_una_frecuencia_fallan_menos_que_los_cubicos(ppw, stencil_error, weights_error):
    """Todas las ondas hasta la más corta: derivada escalonada e interpolación entre cuatro celdas."""
    q = 2 * np.pi / ppw * np.linspace(0.01, 1, 100)

    def slope(c1, c2):
        return np.abs((2 * c1 * np.sin(q / 2) + 2 * c2 * np.sin(1.5 * q)) / q - 1).max()

    assert slope(*tone_stencil(ppw)) < stencil_error < slope(9 / 8, -1 / 24) / 6
    t = np.linspace(0, 1, 21)
    waves = np.exp(1j * q * (np.arange(-1, 3)[None, :, None] - t[:, None, None]))
    tuned = np.einsum("pa,pak->pk", tone_weights(t[:, None], ppw)[..., 0], waves)
    cubic = np.einsum("pa,pak->pk", tone_weights(t[:, None], 1e9)[..., 0], waves)  # ondas larguísimas
    assert np.abs(tuned - 1).max() < weights_error < np.abs(cubic - 1).max() / 3


def test_errores_del_transductor():
    with pytest.raises(ValueError, match="no puede medir más"):
        Transducer((0, 0, 0), (0, 0, 1), 0.05, 0.02)
    with pytest.raises(ValueError, match="nula"):
        Transducer((0, 0, 0), (0, 0, 0), 0.05)
    with pytest.raises(ValueError, match="se sale de la malla"):
        BOWL.source_cells(_grid(4e-4, wide=0.012), F)


# --------------------------------------------------------------------------
# Campo
# --------------------------------------------------------------------------
@needs_numba
def test_el_foco_en_agua_coincide_con_rayleigh():
    grid = _grid(WATER.c_p / F / 8)
    r = simulate_focused(homogeneous_phantom(grid), BOWL, F, 1e5)
    n = grid.nx // 2
    axis = np.nonzero((grid.z > 0.012) & (grid.z < 0.025))[0]
    exact = BOWL.in_water(0.0, 0.0, grid.z[axis], F, 1e5)
    np.testing.assert_allclose(np.abs(r.amplitude[axis, n, n]), np.abs(exact), atol=0.006 * np.abs(exact).max())
    assert np.abs(np.angle(r.amplitude[axis, n, n] / exact)).max() < np.radians(1.0)
    # en un fluido la potencia absorbida es 2αI, con I = p²/(2ρc)
    inner = np.s_[grid.index_of(0, 0, 0.004)[0]:-12, 12:-12, 12:-12]  # sin las celdas que emiten
    expected = WATER.alpha_np_per_m(F) * r.pressure**2 / (WATER.density * WATER.c_p)
    assert r.heat[inner].sum() == pytest.approx(expected[inner].sum(), rel=0.015)


@needs_numba
def test_la_absorcion_en_tejido_es_2_alfa_i():
    grid = _grid(ACOUSTIC["liver"].c_p / F / 9)
    m = ACOUSTIC["liver"]
    r = simulate_focused(homogeneous_phantom(grid, "liver"), BOWL, F, 1e5)
    k, j, i = grid.index_of(0.0, 0.0, 0.018)
    near = np.s_[k - 4:k + 5, j - 2:j + 3, i - 2:i + 3]
    expected = m.alpha_np_per_m(F) * r.pressure[near] ** 2 / (m.density * m.c_p)
    np.testing.assert_allclose(r.heat[near], expected, rtol=0.01)


@needs_numba
def test_el_foco_detras_de_una_placa_de_hueso_coincide_con_la_solucion_exacta():
    """Hueso cortical de 3 mm: ondas longitudinales, transversales y sus conversiones."""
    dx = 3e-3 / 9
    grid = _grid(dx, wide=0.028, z0=0.008 - 37.5 * dx)  # las caras de la placa, entre dos celdas
    labels = np.full(grid.shape, TISSUE_INDEX["water"], np.uint8)
    inside = (grid.z > 0.008) & (grid.z < 0.011)
    assert inside.sum() == 9
    labels[inside] = TISSUE_INDEX["cortical_bone"]
    r = simulate_focused(Phantom3D(grid, labels), BOWL, F, 1.0)
    n = grid.nx // 2
    axis = np.nonzero((grid.z > 0.0135) & (grid.z < 0.026))[0]
    exact = _bowl_behind_plate(grid.z[axis], BOWL, F, 0.008, 0.003)
    top = np.abs(exact).max()
    np.testing.assert_allclose(np.abs(r.amplitude[axis, n, n]), np.abs(exact), atol=0.025 * top)
    assert np.abs(r.amplitude[axis, n, n] - exact).max() < 0.045 * top
    # y la placa se nota: sin ella habría bastante más
    assert top < 0.75 * np.abs(BOWL.in_water(0.0, 0.0, grid.z[axis], F)).max()


@needs_numba
def test_una_placa_girada_no_se_ve_como_una_escalera():
    """Hueso de 6.5 mm inclinado 20° respecto a la malla. Con celdas de un solo tejido el error es del 60 %."""
    way = np.array([0.3, 0.2, 1.0]) / np.linalg.norm([0.3, 0.2, 1.0])
    bowl = Transducer.focused_at((0, 0, 0), tuple(way), 0.02, 0.02)
    grid = Grid3D(75, 71, 69, 0.5e-3, -0.0201, -0.0188, -0.0245)

    def labels_at(g: Grid3D) -> np.ndarray:
        depth = 0.02 + way[0] * g.x + way[1] * g.y[:, None] + way[2] * g.z[:, None, None]
        bone = (depth > 0.008) & (depth < 0.0145)
        return np.where(bone, TISSUE_INDEX["cortical_bone"], TISSUE_INDEX["water"]).astype(np.uint8)

    labels = labels_at(grid)
    r = simulate_focused(Phantom3D(grid, labels, cut=CutCells.find(grid, labels, labels_at)), bowl, F, 1.0)
    s = np.linspace(0.017, 0.026, 19)
    at = ((np.array(bowl.vertex) + s[:, None] * way) - [grid.x0, grid.y0, grid.z0]) / grid.dx
    base = np.floor(at).astype(int)
    weights = tone_weights(at - base, WATER.c_p / F / grid.dx)
    on_axis = sum(weights[:, a, 0] * weights[:, b, 1] * weights[:, c, 2]
                  * r.amplitude[base[:, 2] + c - 1, base[:, 1] + b - 1, base[:, 0] + a - 1]
                  for a, b, c in np.ndindex(4, 4, 4))
    exact = np.abs(_bowl_behind_plate(s, bowl, F, 0.008, 0.0065))
    np.testing.assert_allclose(np.abs(on_axis), exact, atol=0.07 * exact.max())


@needs_numba
def test_corregir_las_fases_recupera_el_foco_tras_un_hueso_desigual():
    grid = _grid(WATER.c_p / F / 6)
    labels = np.full(grid.shape, TISSUE_INDEX["water"], np.uint8)
    half = (grid.z > 0.007) & (grid.z < 0.0095)  # retrasa media vuelta sólo a la mitad del haz
    labels[np.ix_(half, np.arange(grid.ny), grid.x > 0)] = TISSUE_INDEX["cortical_bone"]
    ph, focus = Phantom3D(grid, labels), (0.0, 0.0, 0.02)
    at = grid.index_of(*focus)
    many = Transducer.focused_at(focus, (0, 0, 1), 0.02, 0.02, elements=32)
    plain = simulate_focused(ph, many, F, 1e5)
    fixed = simulate_focused(ph, many, F, 1e5, correct_to=focus)
    assert np.ptp(fixed.phases) > 1.0 and not plain.phases.any()
    assert fixed.pressure[at] > 1.15 * plain.pressure[at]
    fixed_peak = np.array(np.unravel_index(np.argmax(fixed.pressure[at[0]]), grid.shape[1:]))
    assert np.abs(fixed_peak - at[1:]).max() <= 1  # el máximo del plano focal vuelve a su sitio


# --------------------------------------------------------------------------
# Medidores y pasos por periodo
# --------------------------------------------------------------------------
def _bone_block():
    grid = Grid3D(34, 32, 36, 4e-4)
    labels = np.full(grid.shape, TISSUE_INDEX["muscle"], np.uint8)
    labels[20:28] = TISSUE_INDEX["cortical_bone"]
    return Phantom3D(grid, labels)


def _measured(backend):
    solver = ElasticSolver3D(_bone_block(), F, npml=6, period=1 / F, backend=backend)
    nt = 8 * solver.period_steps
    t = solver.time_axis(nt)
    solver.add_source(Source3D(np.array([10]), np.array([16]), np.array([17]), np.zeros(1, int),
                               1e5 * np.sin(2 * np.pi * F * t)[None], weight=np.array([0.7])))
    return solver, solver.run(nt, track_amplitude=True, track_heat=True, measure_from=nt - 2 * solver.period_steps)


@needs_numba
def test_numpy_y_numba_miden_lo_mismo():
    (_, a), (_, b) = _measured("numpy"), _measured("numba")
    np.testing.assert_allclose(b.amplitude, a.amplitude, atol=2e-5 * np.abs(a.amplitude).max())
    np.testing.assert_allclose(b.heat, a.heat, atol=2e-5 * a.heat.max())


def test_la_amplitud_es_la_de_la_presion_en_regimen():
    """``amplitude`` se saca sobre la marcha; tiene que dar la onda que se ve en las fotos del último periodo."""
    solver = ElasticSolver3D(_bone_block(), F, npml=6, period=1 / F, backend="numpy")
    n = solver.period_steps
    nt, t = 8 * n, solver.time_axis(8 * n)
    solver.add_source(Source3D(np.array([10]), np.array([16]), np.array([17]), np.zeros(1, int),
                               np.sin(2 * np.pi * F * t)[None]))
    r = solver.run(nt, track_amplitude=True, measure_from=nt - n, snapshot_every=1, snapshot_plane=("y", 16))
    last, times = np.array(r.snapshots[-n:]), np.array(r.snapshot_times[-n:])
    wave = np.imag(r.amplitude[:, 16] * np.exp(2j * np.pi * F * times)[:, None, None])
    assert np.abs(last - wave).max() < 0.03 * np.abs(last).max()


def test_el_paso_cabe_justo_en_el_periodo():
    grid = Grid3D(20, 20, 20, 3e-4)
    free = ElasticSolver3D(homogeneous_phantom(grid), F, npml=5, backend="numpy")
    fit = ElasticSolver3D(homogeneous_phantom(grid), F, npml=5, period=1 / F, backend="numpy")
    assert fit.period_steps % 4 == 0 and fit.dt * fit.period_steps == pytest.approx(1 / F)
    assert 0.8 * free.dt < fit.dt <= free.dt * (1 + 1e-9)
    with pytest.raises(ValueError):
        ElasticSolver3D(homogeneous_phantom(grid), F, npml=5, period=1 / F, dt=1e-8, backend="numpy")
    with pytest.raises(ValueError, match="periodo"):
        fit.run(fit.period_steps, track_amplitude=True, measure_from=3)
    with pytest.raises(ValueError, match="period"):
        free.run(20, track_amplitude=True)


def test_el_tiempo_de_espera_cubre_la_esquina_mas_lejana():
    """Llegar a la esquina, a unos 29 mm del borde del cuenco, y otro tanto para los ecos."""
    assert settling_time(_grid(4e-4), BOWL) * WATER.c_p == pytest.approx(2 * 0.0286, rel=0.02)
