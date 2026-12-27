"""Radiación dispersa: el Monte Carlo 3D y el 2D contra Geant4, y su efecto en la radiografía y el TAC de haz cónico."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.em import conebeam as cb
from wavesim.em.cone_scatter import ConeScatter, scatter_views
from wavesim.em.xray import monoenergetic
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX

_spec = importlib.util.spec_from_file_location(
    "cross_dispersa", Path(__file__).parents[1] / "benchmarks" / "cross_dispersa.py")
cross = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cross
_spec.loader.exec_module(cross)

needs_numba = pytest.mark.skipif(not importlib.util.find_spec("numba"), reason="sin Numba tarda minutos")


def cylinder(radius=0.08, length=0.10, dx=4e-3, tissue="water"):
    """Cilindro de agua en aire, con el eje a lo largo de x."""
    n = int(round(2.4 * radius / dx))
    grid = Grid3D(int(round(length / dx)), n, n, dx, -0.5 * length + dx / 2, -(n - 1) / 2 * dx, 0.0)
    z = grid.z - grid.z.mean()
    inside = np.hypot(z[:, None], grid.y) <= radius
    labels = np.where(inside, TISSUE_INDEX[tissue], TISSUE_INDEX["air"]).astype(np.int16)
    return Phantom3D(grid, np.repeat(labels[:, :, None], grid.nx, axis=2))


@needs_numba
@pytest.mark.parametrize("name", cross.CASES)
def test_matches_geant4(name):
    # Geant4 ve el agua un 0.3 % menos opaca que las tablas del NIST; en 20 cm son un 1 % más de fotones
    direct, scattered, _ = cross.reference(name)
    ours = cross.simulate(name, 6e6)
    assert ours[0].mean() == pytest.approx(direct.mean(), rel=0.03)
    assert ours[1].mean() == pytest.approx(scattered.mean(), rel=0.04)
    if scattered.shape == (18, 18):
        assert cross.rings(ours[1]) == pytest.approx(cross.rings(scattered), rel=0.05)


@needs_numba
@pytest.mark.parametrize("name", cross.WIDE)
def test_2d_monte_carlo_matches_geant4(name):
    direct, scattered, _ = cross.reference(name)
    ours = cross.simulate_2d(name, 3e6)
    assert ours[0] == pytest.approx(direct.mean(), rel=0.03)
    assert ours[1] == pytest.approx(scattered.mean(), rel=0.06)  # con la tabla de Rayleigh corrida, +9.7 % en el fino


@needs_numba
def test_direct_photons_follow_the_projection():
    phantom = cylinder(length=0.16)
    geometry = cb.ConeGeometry(1.0, 1.4, 64, 32, 5e-3)
    spectrum = monoenergetic(80.0)
    direct = scatter_views(phantom, 30.0, spectrum, geometry, options=ConeScatter(4e6))[0][0]
    exact = np.exp(-cb.acquire(phantom, 30.0, spectrum, None, geometry).line_integrals[0])
    rows, columns = direct.shape
    blocks = exact.reshape(rows, 32 // rows, columns, 64 // columns).mean(axis=(1, 3))
    assert direct == pytest.approx(blocks, abs=0.03)
    assert direct.mean() == pytest.approx(blocks.mean(), rel=0.005)


def test_empty_field_and_thread_independence():
    grid = Grid3D(6, 6, 6, 0.02)
    empty = Phantom3D(grid, np.full(grid.shape, TISSUE_INDEX["air"], np.int16))
    water = Phantom3D(grid, np.full(grid.shape, TISSUE_INDEX["water"], np.int16))
    geometry = cb.ConeGeometry(1.0, 1.2, 8, 8, 0.02)
    direct, scattered = scatter_views(empty, 0.0, monoenergetic(60.0), geometry, options=ConeScatter(400, cell=0.08))
    assert direct.sum() + scattered.sum() == pytest.approx(direct.size, rel=0.03)
    assert scattered.sum() < 0.03 * direct.size
    again = [scatter_views(water, 0.0, monoenergetic(60.0), geometry, options=ConeScatter(400, seed=s))[1]
             for s in (1, 1, 2)]
    assert np.array_equal(again[0], again[1]) and not np.array_equal(again[0], again[2])


@needs_numba
def test_both_axes_give_the_same_image():
    along_x = cylinder(length=0.12)
    g = along_x.grid
    along_y = Phantom3D(Grid3D(g.ny, g.nx, g.nz, g.dx), along_x.labels.transpose(0, 2, 1))
    geometry, options = cb.ConeGeometry(0.8, 1.2, 60, 30, 5e-3), ConeScatter(3e6)
    spectrum = monoenergetic(60.0)
    a = scatter_views(along_x, 0.0, spectrum, geometry, "x", options)
    b = scatter_views(along_y, 0.0, spectrum, geometry, "y", options)
    assert a[1].mean() == pytest.approx(b[1].mean(), rel=0.01)
    assert np.abs(a[0] - b[0]).max() < 0.03


@needs_numba
def test_grid_stops_the_scatter_and_not_the_beam():
    phantom, geometry = cylinder(), cb.ConeGeometry(1.0, 1.2, 60, 30, 5e-3)
    free, r8, r12 = (scatter_views(phantom, 0.0, monoenergetic(80.0), geometry, options=ConeScatter(2e6, grid_ratio=r))
                     for r in (None, 8.0, 12.0))
    assert np.array_equal(free[0], r8[0])
    assert r12[1].sum() < r8[1].sum() < 0.35 * free[1].sum()


@needs_numba
def test_radiograph_adds_it_before_the_logarithm():
    phantom, geometry = cylinder(), cb.ConeGeometry(1.0, 1.2, 60, 30, 5e-3)
    clean = cb.radiograph(phantom, 0.0, monoenergetic(80.0), photons=None, geometry=geometry)
    foggy = cb.radiograph(phantom, 0.0, monoenergetic(80.0), photons=None, geometry=geometry,
                          scatter=ConeScatter(1e6))
    assert clean.scatter is None
    assert np.exp(-foggy.line_integrals) == pytest.approx(np.exp(-clean.line_integrals) + foggy.scatter, abs=1e-5)
    assert foggy.scatter[0, 15, 30] > 0.2 * np.exp(-clean.line_integrals[0, 15, 30])


@needs_numba
def test_correction_brings_the_water_back():
    phantom = cylinder(dx=5e-3)  # a medio metro del detector; pegado, sería mucho peor
    geometry = cb.ConeGeometry.covering(phantom.grid, 1.0, 1.5)
    middle = np.s_[phantom.grid.nz // 2 - 2:phantom.grid.nz // 2 + 2, phantom.grid.ny // 2 - 2:phantom.grid.ny // 2 + 2,
                   phantom.grid.nx // 2]

    def scan(**options):
        return cb.cbct_scan(phantom, 90, monoenergetic(70.0), None, geometry=geometry, **options).hu[middle].mean()

    clean, options = scan(), ConeScatter(1e6)
    foggy, fixed = scan(scatter=options), scan(scatter=options, scatter_correction=2)
    assert foggy < clean - 60
    assert abs(fixed - clean) < 0.15 * abs(foggy - clean)


def test_wrong_arguments():
    phantom, geometry = cylinder(dx=0.02), cb.ConeGeometry(1.0, 1.2, 8, 8, 0.02)
    with pytest.raises(ValueError, match="nada que corregir"):
        cb.cbct_scan(phantom, 30, scatter_correction=1)
    with pytest.raises(ValueError, match="1000 keV"):
        scatter_views(phantom, 0.0, monoenergetic(6000.0), geometry)
    with pytest.raises(ValueError, match="grid_ratio"):
        ConeScatter(grid_ratio=0.0)
    with pytest.raises(ValueError, match="positivos"):
        ConeScatter(n_photons=0)
