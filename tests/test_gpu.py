"""Cálculo en la GPU: el mismo resultado que en la CPU.

Sin tarjeta gráfica se puede probar en el procesador con pocl: ``pip install pyopencl pocl-binary-distribution`` y
``WAVESIM_GPU=0 pytest tests/test_gpu.py``.
"""

import numpy as np
import pytest

from wavesim.core import gpu
from wavesim.core.grid3d import Grid3D
from wavesim.em import conebeam as cb
from wavesim.phantoms import TISSUE_INDEX
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.ultrasound.elastic3d import ElasticSolver3D, Receiver3D, Source3D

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
    solver = ElasticSolver3D(phantom, 0.8e6, npml=8, backend=backend, **options)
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
                                     {"interface_correction": False, "n_mechanisms": 1}], ids=str)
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
def test_what_the_card_does_not_do_is_said():
    phantom = _tube(40, 40, 40)
    with pytest.raises(ValueError, match="pml_ratio"):
        ElasticSolver3D(phantom, 0.5e6, backend="gpu", pml_ratio=0.1)
    with pytest.raises(ValueError, match="float32"):
        ElasticSolver3D(phantom, 0.5e6, backend="gpu", dtype=np.float64)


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
