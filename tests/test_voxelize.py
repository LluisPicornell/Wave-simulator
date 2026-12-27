"""Voxelizado de mallas y morfología 3D (``datasets.voxelize`` y ``core.morphology``)."""

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.core.morphology import close_gaps, distance_inside, flood, grow
from wavesim.datasets.voxelize import mesh_volume, read_obj, surface_cells, voxelize


def sphere(radius, n=24, inward=False):
    theta, phi = np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    v = np.array([[radius * np.sin(t) * np.cos(p), radius * np.sin(t) * np.sin(p), radius * np.cos(t)]
                  for t in theta for p in phi])
    faces = []
    for i in range(n):
        for j in range(2 * n):
            a, b = i * 2 * n + j, i * 2 * n + (j + 1) % (2 * n)
            faces += [(a, a + 2 * n, b), (b, a + 2 * n, b + 2 * n)]
    f = np.array(faces)
    return v, f[:, ::-1] if inward else f


GRID = Grid3D(50, 50, 50, 1e-3, -24.5e-3, -24.5e-3, -24.5e-3)


def test_voxel_volume_matches_the_mesh():
    v, f = sphere(0.02)
    mask, box = voxelize(v, f, GRID)
    assert mask.sum() * 1e-9 == pytest.approx(mesh_volume(v, f), rel=0.01)
    full = np.zeros(GRID.shape, bool)
    full[box] = mask
    k, j, i = np.nonzero(full)
    assert np.allclose([GRID.x[i].mean(), GRID.y[j].mean(), GRID.z[k].mean()], 0.0, atol=2e-5)


def test_inner_surface_leaves_a_cavity():
    v, f = sphere(0.02)
    w, g = sphere(0.012, inward=True)
    mask, box = voxelize(np.vstack([v, w]), np.vstack([f, g + len(v)]), GRID)
    assert mask.sum() * 1e-9 == pytest.approx(mesh_volume(v, f) - mesh_volume(w, g), rel=0.01)
    center = tuple(25 - s.start for s in box)
    assert not mask[center]


def test_mesh_partly_outside_the_grid_is_cut():
    v, f = sphere(0.02)
    half = Grid3D(25, 50, 50, 1e-3, 0.5e-3, -24.5e-3, -24.5e-3)
    mask, _ = voxelize(v, f, half)
    assert mask.sum() * 1e-9 == pytest.approx(0.5 * mesh_volume(v, f), rel=0.01)
    far = Grid3D(5, 5, 5, 1e-3, 0.1, 0.1, 0.1)
    assert voxelize(v, f, far)[0].size == 0


def test_thin_shell_is_watertight_as_a_surface():
    # una lámina de 0.2 mm en celdas de 1 mm: por el centro de las celdas tiene agujeros, su superficie no
    v, f = sphere(0.02)
    shell = surface_cells(v, f, GRID)
    border = np.zeros(GRID.shape, bool)
    border[0] = True
    outside = flood(~shell, border)
    assert outside[0, 0, 0] and not outside[25, 25, 25]


def test_read_obj_with_quads_and_negative_indices(tmp_path):
    path = tmp_path / "cubo.obj"
    path.write_text("# cubo\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
                    "f 4 3 2 1\nf 5/1/1 6/1/1 7/1/1 8/1/1\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf -5 -8 -4 -1\n")
    v, f = read_obj(path)
    assert f.shape == (12, 3)
    assert mesh_volume(v, f) == pytest.approx(1.0)
    (tmp_path / "vacio.obj").write_text("v 0 0 0\n")
    with pytest.raises(ValueError, match="no tiene caras"):
        read_obj(tmp_path / "vacio.obj")


def test_distance_inside_is_euclidean_up_to_the_reach():
    rng = np.random.default_rng(0)
    mask = rng.random((9, 10, 11)) > 0.05
    d = distance_inside(mask, 4)
    outside = np.argwhere(~np.pad(mask, 1))
    for idx in np.argwhere(mask):
        exact = np.sqrt(((outside - idx - 1) ** 2).sum(axis=1).min())
        assert d[tuple(idx)] == pytest.approx(min(exact, 5.0), abs=1e-5)
    assert not d[~mask].any()


def test_grow_and_close():
    m = np.zeros((9, 21, 21), bool)
    m[2:7, 4:9, 3:18] = True
    m[2:7, 11:16, 3:18] = True
    assert grow(m, 1).sum() > m.sum()
    single = np.zeros((9, 9, 9), bool)
    single[4, 4, 4] = True
    assert grow(single, 2).sum() == 33  # celdas a distancia <= 2 de una
    closed = close_gaps(m, 2)
    assert closed[4, 9:11, 10].all()  # la rendija de dos celdas se cierra
    assert closed[m].all() and not closed[4, 1, 10]
