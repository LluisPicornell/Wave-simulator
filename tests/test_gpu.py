"""Cálculo en la GPU: el mismo resultado que en la CPU.

Sin tarjeta gráfica se puede probar en el procesador con pocl: ``pip install pyopencl pocl-binary-distribution`` y
``WAVESIM_GPU=0 pytest tests/test_gpu.py``.
"""

import numpy as np
import pytest

from wavesim.core import gpu
from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.em import conebeam as cb
from wavesim.particles import Beam, Precision, simulate_dose
from wavesim.particles import _transport as tr
from wavesim.particles.tables import build_tables
from wavesim.phantoms import TISSUE_INDEX, Phantom
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.ultrasound import simulate_bmode
from wavesim.ultrasound.elastic3d import ElasticSolver3D, Receiver3D, Source3D
from wavesim.ultrasound.elastic_fdtd import ElasticSolver, Receiver, Source
from wavesim.ultrasound.matrix import Emission, MatrixArray, image_grid, simulate_volume

needs_gpu = pytest.mark.skipif(not gpu.available(), reason="no hay GPU con OpenCL (ver la cabecera)")


def test_without_a_card_the_message_says_what_to_install(monkeypatch):
    monkeypatch.setattr(gpu, "cl", None)
    assert gpu.devices() == [] and not gpu.available()
    with pytest.raises(RuntimeError, match="pyopencl"):
        gpu.gpu()


@needs_gpu
def test_unknown_device_is_rejected(monkeypatch):
    monkeypatch.setenv("WAVESIM_GPU", "ninguna así")
    with pytest.raises(RuntimeError, match="WAVESIM_GPU"):
        gpu.gpu()


# --------------------------------------------------------------------------
# Elástico 3D
# --------------------------------------------------------------------------
def _tube(nx=56, ny=44, nz=44, dx=0.3e-3):
    """Tubo de cortical con médula en agua y un hueco que lo corta por la mitad."""
    grid = Grid3D(nx, ny, nz, dx, 0.0, -0.5 * (ny - 1) * dx, -0.5 * (nz - 1) * dx)
    r = np.hypot(grid.y[:, None], grid.z[:, None, None])
    labels = np.full(grid.shape, TISSUE_INDEX["water"], np.uint8)
    labels[np.broadcast_to(r <= 3e-3, grid.shape)] = TISSUE_INDEX["cortical_bone"]
    labels[np.broadcast_to(r <= 1.6e-3, grid.shape)] = TISSUE_INDEX["marrow"]
    labels[(labels == TISSUE_INDEX["cortical_bone"]) & (np.abs(grid.x - 9e-3) < 6e-4)] = TISSUE_INDEX["hematoma"]
    return Phantom3D(grid, labels, meta={"bone_axis": "x"})


def _run(backend, **options):
    phantom = _tube()
    solver = ElasticSolver3D(phantom, 0.8e6, **{"npml": 8, "backend": backend, **options})
    nt, g = 260, phantom.grid
    j, i = np.arange(18, 26), np.arange(14, 22)
    signal = np.sin(2 * np.pi * 0.8e6 * solver.time_axis(nt)) * np.exp(-((solver.time_axis(nt) - 2e-6) / 8e-7) ** 2)
    signals = np.array([signal, -0.5 * signal])
    # una celda repetida: suma dos veces, también en la GPU
    k_src, j_src, i_src = np.full(9, 10), np.append(j, j[0]), np.append(i, i[0])
    solver.add_source(Source3D(k_src, j_src, i_src, np.arange(9) % 2, signals))
    solver.add_source(Source3D(np.array([g.nz // 2]), np.array([g.ny // 2]), np.array([30]), np.array([0]), signals,
                               "force_x"))
    solver.add_receiver("p", Receiver3D(np.full(8, 10), j, i + 16, np.array([2, 0, 1, 2, 0, 1, 2, 0]), 3))
    solver.add_receiver("vz", Receiver3D(np.full(8, 11), j, i, np.zeros(8, int), 1, "vz"))
    return solver, solver.run(nt, snapshot_every=100, snapshot_plane=("z", 12), track_peak=True)


@needs_gpu
@pytest.mark.parametrize("options", [{}, {"anisotropic_bone": True}, {"attenuation": False},
                                     {"interface_correction": False, "n_mechanisms": 1}, {"pml_ratio": 0.2},
                                     {"pml_ratio": 0.2, "npml": (8, 0, 6)}], ids=str)
def test_elastic_solver_gives_the_same_on_the_card(options):
    (a, here), (b, there) = _run("auto", **options), _run("gpu", **options)
    for name in ("vx", "vy", "vz", "sxx", "syy", "szz", "sxy", "sxz", "syz"):
        x, y = getattr(a, name), getattr(b, name)
        assert np.abs(x - y).max() < 2e-5 * np.abs(x).max(), name
    for name, trace in here.traces.items():
        assert np.abs(trace - there.traces[name]).max() < 2e-5 * np.abs(trace).max(), name
    assert np.abs(there.peak_pressure - here.peak_pressure).max() < 2e-5 * here.peak_pressure.max()
    for x, y in zip(here.snapshots, there.snapshots):
        assert np.abs(x - y).max() <= 2e-5 * max(np.abs(x).max(), 1e-30)


@needs_gpu
def test_two_runs_in_a_row_continue_from_the_same_state():
    a, b = (_run(backend)[0] for backend in ("auto", "gpu"))
    for solver in (a, b):
        solver.run(40)
    assert np.abs(a.vz - b.vz).max() < 2e-5 * np.abs(a.vz).max()


@needs_gpu
def test_the_continuous_wave_is_measured_the_same_on_the_card():
    """Amplitud, fase y calor, con hueso y con la fuente repartida por pesos."""
    def run(backend):
        solver = ElasticSolver3D(_tube(), 0.8e6, npml=8, period=1 / 0.8e6, backend=backend)
        nt = 10 * solver.period_steps
        signal = 1e5 * np.sin(2 * np.pi * 0.8e6 * solver.time_axis(nt))[None]
        solver.add_source(Source3D(np.array([10, 11]), np.array([22, 22]), np.array([28, 28]), np.zeros(2, int), signal,
                                   weight=np.array([0.7, 0.3])))
        return solver.run(nt, track_amplitude=True, track_heat=True, measure_from=nt - 2 * solver.period_steps)

    here, there = run("auto"), run("gpu")
    assert np.abs(there.amplitude - here.amplitude).max() < 2e-5 * np.abs(here.amplitude).max()
    assert np.abs(there.heat - here.heat).max() < 2e-5 * here.heat.max()


@needs_gpu
def test_volume_scan_gives_the_same_on_the_card():
    array, dx = MatrixArray((6, 6), 1e-3, f0=0.5e6), 0.35e-3
    grid = Grid3D(48, 48, 60, dx, -23.5 * dx, -23.5 * dx, -14 * dx)
    labels = np.full(grid.shape, TISSUE_INDEX["muscle"], np.int16)
    labels[40:46] = TISSUE_INDEX["cortical_bone"]
    cpu, card = (simulate_volume(Phantom3D(grid, labels), array, (Emission((6.0, 0.0)),), image_grid(array, 9e-3),
                                 npml=12, backend=b) for b in ("auto", "gpu"))
    np.testing.assert_allclose(card.rf[0], cpu.rf[0], atol=1e-5 * np.abs(cpu.rf[0]).max())
    np.testing.assert_allclose(card.envelope, cpu.envelope, atol=1e-5 * cpu.envelope.max())


@needs_gpu
def test_nonlinear_propagation_gives_the_same_on_the_card():
    array, dx = MatrixArray((6, 6), 1e-3, f0=0.5e6, pressure=2e6), 0.2e-3
    grid = Grid3D(66, 66, 70, dx, -32.5 * dx, -32.5 * dx, -14 * dx)
    labels = np.full(grid.shape, TISSUE_INDEX["muscle"], np.int16)
    labels[50:54] = TISSUE_INDEX["cortical_bone"]
    cpu, card = (simulate_volume(Phantom3D(grid, labels), array, npml=12, backend=b, harmonic=True)
                 for b in ("auto", "gpu"))
    # la imagen es la suma de dos emisiones que casi se anulan: el redondeo pesa más que en la lineal
    np.testing.assert_allclose(card.rf[0], cpu.rf[0], atol=1e-4 * np.abs(cpu.rf[0]).max())


def test_what_the_card_does_not_do_is_said():
    phantom = _tube(40, 40, 40)
    with pytest.raises(ValueError, match="float32"):
        ElasticSolver3D(phantom, 0.5e6, backend="gpu", dtype=np.float64)


# --------------------------------------------------------------------------
# Elástico 2D (la ecografía)
# --------------------------------------------------------------------------
def _slab(nx=150, nz=110, dx=0.2e-3):
    """Agua sobre músculo con una losa de cortical que cruza la CPML, con médula y un hematoma."""
    grid = Grid2D(nx, nz, dx, -0.5 * nx * dx, 0.0)
    labels = np.full(grid.shape, TISSUE_INDEX["muscle"], np.int16)
    labels[:20] = TISSUE_INDEX["water"]
    labels[60:70] = TISSUE_INDEX["cortical_bone"]
    labels[62:68, 60:90] = TISSUE_INDEX["marrow"]
    labels[64:66, 70:74] = TISSUE_INDEX["hematoma"]
    return Phantom(grid, labels, meta={"view": "longitudinal"})


def _run2d(backend, nt=300, **options):
    solver = ElasticSolver(_slab(), 1.5e6, **{"npml": 12, "backend": backend, **options})
    t = solver.time_axis(nt)
    signal = 1e5 * np.sin(2 * np.pi * 1.5e6 * t) * np.exp(-(((t - 1.2e-6) / 5e-7) ** 2))
    # una celda repetida: suma dos veces, también en la GPU
    j, i = np.full(11, 8), np.append(np.arange(10) + 70, 70)
    solver.add_source(Source(j, i, np.arange(11) % 2, np.array([signal, -0.5 * signal])))
    # la fuerza es una velocidad (m/s): una amplitud de presión la haría inestable con la no linealidad
    solver.add_source(Source(np.array([30]), np.array([40]), np.array([0]), 1e-6 * signal[None], "force_x"))
    solver.add_receiver("p", Receiver(np.full(8, 12), np.arange(8) + 60, np.array([0, 1, 2, 0, 1, 2, 0, 1]), 3))
    solver.add_receiver("vz", Receiver(np.full(5, 40), np.arange(5) + 50, np.zeros(5, int), 1, "vz"))
    return solver, solver.run(nt, snapshot_every=100, track_peak=True, track_heat=True)


@needs_gpu
@pytest.mark.parametrize("options", [{}, {"anisotropic_bone": True}, {"attenuation": False}, {"pml_ratio": 0.2},
                                     {"n_mechanisms": 1}, {"dispersion_correction": True, "reference_speed": 1540.0}],
                         ids=str)
def test_2d_elastic_solver_gives_the_same_on_the_card(options):
    (a, here), (b, there) = _run2d("auto", **options), _run2d("gpu", **options)
    for name in ("vx", "vz", "sxx", "szz", "sxz"):
        x, y = getattr(a, name), getattr(b, name)
        assert np.abs(x - y).max() < 2e-5 * np.abs(x).max(), name
    for name, trace in here.traces.items():
        assert np.abs(trace - there.traces[name]).max() < 2e-5 * np.abs(trace).max(), name
    assert np.abs(there.peak_pressure - here.peak_pressure).max() < 2e-5 * here.peak_pressure.max()
    if options.get("attenuation", True):
        assert here.heat.max() > 0
    assert np.abs(there.heat - here.heat).max() <= 2e-5 * max(here.heat.max(), 1e-30)
    for x, y in zip(here.snapshots, there.snapshots):
        assert np.abs(x - y).max() <= 2e-5 * max(np.abs(x).max(), 1e-30)


@needs_gpu
def test_2d_runs_in_a_row_and_nonlinear_propagation_give_the_same_on_the_card():
    a, b = (_run2d(backend, nonlinear=True)[0] for backend in ("auto", "gpu"))
    for solver in (a, b):
        solver.run(40)
    assert np.abs(a.sxx - b.sxx).max() < 2e-5 * np.abs(a.sxx).max()


@needs_gpu
def test_a_b_mode_image_gives_the_same_on_the_card():
    dx = 0.1e-3
    grid = Grid2D(200, 150, dx, -100 * dx, 0.0)
    labels = np.full(grid.shape, TISSUE_INDEX["muscle"], np.int16)
    labels[90:96] = TISSUE_INDEX["cortical_bone"]
    cpu, card = (simulate_bmode(Phantom(grid, labels), 2e6, npml=12, backend=b) for b in ("auto", "gpu"))
    np.testing.assert_allclose(card.rf[0], cpu.rf[0], atol=1e-5 * np.abs(cpu.rf[0]).max())
    np.testing.assert_allclose(card.image.envelope, cpu.image.envelope, atol=1e-4 * cpu.image.envelope.max())


@needs_gpu
def test_the_scene_language_runs_the_wave_and_the_echo_on_the_card(tmp_path):
    from wavesim.lang import Session

    session = Session(tmp_path)
    session.emit = lambda kind, data: None
    scene = "cuerpo c { ancho: 14 mm, profundidad: 16 mm, fractura { tipo: desplazada } }\n"
    session.run(scene + """
        onda cpu { cuerpo: c, duracion: 3 us, emisor { posicion: [0, 1] mm, ancho: 6 mm }
                   receptor { posicion: [0, 12] mm } }
        onda tarjeta = cpu con { calculo: grafica }
        ecografia eco_cpu { cuerpo: c, frecuencia: 1.5 MHz }
        ecografia eco_tarjeta = eco_cpu con { calculo: grafica }
    """)
    names = session.names
    a, b = (np.asarray(names[k].data["traces"]) for k in ("cpu", "tarjeta"))
    assert np.abs(a - b).max() < 2e-4 * np.abs(a).max()
    a, b = (names[k].data["envelope"] for k in ("eco_cpu", "eco_tarjeta"))
    assert np.abs(a - b).max() < 2e-3 * a.max()
    assert ", en la tarjeta gráfica" in names["tarjeta"].estimate().detail


def test_2d_card_needs_single_precision():
    with pytest.raises(ValueError, match="float32"):
        ElasticSolver(_slab(), 1.5e6, backend="gpu", dtype=np.float64)


# --------------------------------------------------------------------------
# Haz cónico
# --------------------------------------------------------------------------
@needs_gpu
@pytest.mark.parametrize("axis", ["x", "y"])
def test_cone_beam_gives_the_same_on_the_card(axis):
    phantom = _tube(40, 34, 30, 0.6e-3)
    geometry = cb.ConeGeometry.covering(phantom.grid, 0.2, 0.3, axis)
    maps = np.stack([phantom.labels, phantom.labels > 3]).astype(np.float32)
    angles = [0.0, 37.0, 90.0, 201.0]
    here, there = (cb.cone_project(maps, phantom.grid, geometry, angles, axis, backend=k) for k in ("auto", "gpu"))
    assert there == pytest.approx(here, abs=1e-5 * float(here.max()))
    here, there = (cb.fdk(here[0], angles, geometry, phantom.grid, axis, backend=k) for k in ("auto", "gpu"))
    assert there == pytest.approx(here, abs=1e-5 * float(np.abs(here).max()))


@needs_gpu
def test_the_whole_scan_can_run_on_the_card():
    phantom = _tube(30, 30, 30, 0.8e-3)
    here, there = (cb.cbct_scan(phantom, 60, backend=k) for k in ("auto", "gpu"))
    # el ruido sale de las mismas intensidades, pero un fotón de más o de menos por redondeo cambia un píxel
    assert np.abs(there.hu - here.hu).mean() < 1.0


# --------------------------------------------------------------------------
# Partículas
# --------------------------------------------------------------------------
def _block(kind, energy, count, **options):
    """``(Numba, tarjeta)``: MeV por celda que deja un haz fino en agua, hueso y pulmón."""
    from wavesim.particles._opencl_transport import Transport

    precision = Precision(electron_cut=0.1)
    tables = build_tables(["water", "cortical_bone", "lung"], precision=precision)
    cells = np.zeros((20, 9, 9), np.uint8)
    cells[6:9], cells[9:14] = 1, 2
    h = np.array([1.0, 1.0, 0.8])
    size, cuts = h * [9, 9, 20], np.array([precision.photon_cut, precision.electron_cut])
    particles = np.tile([kind, energy, 4.51, 4.52, -3.0, 0.0, 0.0, 1.0, 1.0], (count, 1))
    here = np.zeros(cells.shape)
    tr.run_batch(particles, 7, 50, tables, cells, size, h, here, cuts)
    return here, Transport(tables, cells, size, h, cuts, **options).run(particles, 7, 50)


BEAMS = [(tr.PHOTON, 0.06), (tr.PHOTON, 6.0), (tr.ELECTRON, 12.0), (tr.POSITRON, 5.0), (tr.PROTON, 150.0)]


@needs_gpu
@pytest.mark.parametrize("kind, energy", BEAMS)
def test_every_history_is_the_same_in_double_precision(kind, energy):
    pytest.importorskip("numba")
    if not gpu.gpu().doubles:
        pytest.skip("la tarjeta no calcula en doble precisión")
    here, there = _block(kind, energy, 1500, doubles=True)
    assert np.abs(there - here).max() < 1e-6 * here.max()


@needs_gpu
@pytest.mark.parametrize("kind, energy", BEAMS)
def test_single_precision_changes_less_than_the_noise(kind, energy):
    pytest.importorskip("numba")
    here, there = _block(kind, energy, 20000)
    assert there.sum() == pytest.approx(here.sum(), rel=1e-3)
    # las historias son casi las mismas: sin eso, el ruido de una celda sería diez veces mayor
    assert np.abs(there - here).max() < 0.01 * here.max()


@needs_gpu
def test_particles_that_do_not_fit_in_the_stack_are_not_lost():
    pytest.importorskip("numba")
    here, there = _block(tr.ELECTRON, 30.0, 20000, depth=1)
    assert there.sum() == pytest.approx(here.sum(), rel=0.01)


@needs_gpu
def test_dose_on_the_card():
    pytest.importorskip("numba")
    phantom = _tube(30, 30, 30, 1e-3)
    beam = Beam(1.0, (0.0135, 0.0, 0.0), field=0.01)
    here, there = (simulate_dose(phantom, beam, 2e5, backend=k) for k in ("auto", "gpu"))
    assert there.deposited == pytest.approx(here.deposited, rel=2e-3)
    for tissue, (dose, error) in here.regions.items():
        assert there.regions[tissue][0] == pytest.approx(dose, rel=2 * error), tissue
