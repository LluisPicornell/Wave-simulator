"""El backend Numba de los proyectores de rayos X debe dar lo mismo que el de NumPy salvo redondeo."""

import numpy as np
import pytest

pytest.importorskip("numba")

from wavesim.core.grid import Grid2D  # noqa: E402
from wavesim.em import fanbeam as fb  # noqa: E402
from wavesim.em import projection as pr  # noqa: E402

RTOL = 1e-11


def _max_rel(a, b):
    return np.abs(a - b).max() / np.abs(a).max()


@pytest.fixture(scope="module", params=[(60, 47), (33, 64)])
def case(request):
    nz, nx = request.param
    grid = Grid2D(nx, nz, 1e-3, -0.021, 0.004)  # descentrada y no cuadrada
    return grid, np.random.default_rng(0).random((2, nz, nx))


def test_haz_paralelo(case):
    grid, maps = case
    # 0 y 90 grados son los casos degenerados: rayos paralelos a los ejes de la malla
    angles = np.arange(0.0, 180.0, 7.5)
    det = pr.detector_axis(grid)
    a, b = (pr.project(maps, grid, angles, det, backend=k) for k in ("numpy", "numba"))
    assert _max_rel(a, b) < RTOL
    c, d = (pr.fbp(a[0], angles, det, grid, backend=k) for k in ("numpy", "numba"))
    assert _max_rel(c, d) < RTOL


@pytest.mark.parametrize("curved", [True, False])
def test_abanico(case, curved):
    grid, maps = case
    geom = fb.FanGeometry.covering(grid, 0.3, 0.5, curved)
    angles = np.arange(0.0, 360.0, 15.0)
    a, b = (fb.fan_project(maps, grid, geom, angles, backend=k) for k in ("numpy", "numba"))
    assert _max_rel(a, b) < RTOL
    sino = np.random.default_rng(1).random(a[0].shape)
    for fn in (lambda k: fb.fan_back(sino, grid, geom, angles, backend=k),
               lambda k: fb.fan_fbp(a[0], angles, geom, grid, backend=k),
               lambda k: fb.os_sart(a[0], angles, geom, grid, n_iter=2, subset_size=4, tv_weight=1e-3, backend=k)):
        assert _max_rel(fn("numpy"), fn("numba")) < RTOL


def test_rayos_que_no_tocan_la_malla(case):
    grid, maps = case
    det = np.array([-1.0, 0.0, 1.0])
    for backend in ("numpy", "numba"):
        p = pr.project(maps, grid, [0.0, 90.0, 45.0], det, backend=backend)
        assert np.all(p[:, :, [0, 2]] == 0.0) and np.all(p[:, :, 1] > 0.0)


def test_backend_desconocido(case):
    grid, maps = case
    with pytest.raises(ValueError, match="backend desconocido"):
        pr.project(maps, grid, [0.0], backend="cuda")
