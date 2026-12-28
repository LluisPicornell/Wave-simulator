"""Sonda matricial: retardos, formación de imagen en volumen y nivel del moteado."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.core.signals import gaussian_pulse
from wavesim.materials.acoustic import ACOUSTIC
from wavesim.phantoms.limb3d import homogeneous_phantom
from wavesim.ultrasound.elastic3d import ElasticSolver3D, Receiver3D, Source3D, elastic_medium_3d
from wavesim.ultrasound.matrix import (METHODS, Emission, MatrixArray, array_peak,
                                       backscatter_coefficient, beamform, image_grid, scan_duration, simulate_volume,
                                       speckle_density)
from wavesim.ultrasound.medium import SCATTER_EXPONENT

F0, C0 = 1.5e6, 1500.0
ARRAY = MatrixArray((12, 8), 0.5e-3, f0=F0)
POINT = np.array([0.7e-3, -0.4e-3, 8e-3])


def _echo(emission: Emission, t: np.ndarray) -> np.ndarray:
    """Lo que oye cada elemento de un punto que devuelve el pulso tal cual."""
    x, y = np.meshgrid(ARRAY.x, ARRAY.y)
    first = emission.path(x, y, 0.0)[emission.active(x, y)].min()
    out = emission.path(*POINT, ARRAY) - first
    back = np.sqrt((ARRAY.x - POINT[0]) ** 2 + (ARRAY.y[:, None] - POINT[1]) ** 2 + POINT[2] ** 2)
    return gaussian_pulse(t - (out + back)[..., None] / C0, F0)


EMISSIONS = (Emission((8.0, -5.0)), Emission(source=10e-3), Emission(focus=tuple(POINT + [0, 0, 1e-3])),
             Emission(source=0.25e-3, center=(-1.5e-3, 1e-3), aperture=0.5e-3))
T = np.arange(700) * 3e-8


@pytest.mark.parametrize("emission", EMISSIONS)
def test_a_point_shows_where_it_is(emission):
    h = 0.05e-3
    fine = Grid3D(41, 41, 21, h, *(POINT - np.array([20, 20, 10]) * h))
    for method in METHODS:
        image = np.abs(beamform([_echo(emission, T)], T, ARRAY, (emission,), fine, C0, method=method))
        k, j, i = np.unravel_index(np.argmax(image), image.shape)
        assert np.abs(np.array([i, j, k]) - [20, 20, 10]).max() <= 1
        assert image.max() == pytest.approx(1.0, abs=0.03)  # sumados en fase, los canales dan la amplitud del eco


def test_numba_and_numpy_beamformers_agree():
    pytest.importorskip("numba")
    rng = np.random.default_rng(3)
    rf = [rng.standard_normal((8, 12, T.size)) for _ in EMISSIONS]
    grid = Grid3D(5, 4, 6, 0.6e-3, -1.2e-3, -0.9e-3, 2e-3)
    for method in METHODS:
        fast, slow = (beamform(rf, T, ARRAY, EMISSIONS, grid, C0, method=method, backend=b) for b in ("numba", "numpy"))
        np.testing.assert_allclose(fast, slow, rtol=2e-4, atol=1e-6 * np.abs(slow).max())
    with pytest.raises(ValueError, match="slsc"):
        beamform(rf, T, ARRAY, EMISSIONS, grid, C0, method="slsc")


def test_emissions_start_at_the_probe_and_last_long_enough():
    assert Emission().path(1.0, 2.0, 3e-3) == pytest.approx(3e-3)
    tilted = Emission((10.0, 0.0))
    assert np.ptp(tilted.path(ARRAY.x, 0.0, 0.0)) == pytest.approx(np.sin(np.radians(10)) * np.ptp(ARRAY.x))
    curved = Emission(source=5e-3)
    assert curved.path(0.0, 0.0, 2e-3) == pytest.approx(7e-3)
    with pytest.raises(ValueError, match="detrás"):
        Emission(source=-1e-3)
    # El último eco es el del fondo en el elemento más lejano que lo oye
    assert scan_duration(ARRAY, (tilted,), 20e-3) > scan_duration(ARRAY, (Emission(),), 20e-3) > 2 * 20e-3 / 1500


def test_a_focused_beam_gathers_and_opens_again():
    focus = (0.5e-3, -1e-3, 9e-3)
    beam, x, y = Emission(focus=focus), *np.meshgrid(ARRAY.x, ARRAY.y)
    away = np.sqrt((x - focus[0]) ** 2 + (y - focus[1]) ** 2 + focus[2] ** 2)
    np.testing.assert_allclose(beam.start(ARRAY) + away, away.max())  # los pulsos llegan a la vez
    line = np.array(focus) / focus[2]
    assert beam.path(*(2 * focus[2] * line)) == pytest.approx(-beam.path(0.0, 0.0, 0.0))
    # Ilumina un doble cono: lo que mide la sonda en su cara, casi nada en el foco y otra vez todo al doble de hondo
    half = 0.5 * ARRAY.size[0]
    for depth, inside, outside in ((0.0, 0.95, 1.05), (0.5, 0.45, 0.55), (1.0, 0.0, 0.3), (2.0, 0.95, 1.05)):
        z = depth * focus[2]
        assert beam.reaches(line[0] * z + inside * half, line[1] * z, z, ARRAY)
        assert not beam.reaches(line[0] * z + outside * half, line[1] * z, z, ARRAY)
    for wrong in ({"source": 1e-3}, {"center": (1e-3, 0.0)}, {"aperture": 1e-3}):
        with pytest.raises(ValueError, match="foco"):
            Emission(focus=focus, **wrong)


def test_what_a_beam_does_not_reach_is_empty():
    """Fuera del doble cono no hay imagen, y dentro la suma de varios haces no depende de cuántos llegan."""
    grid = Grid3D(41, 1, 1, 0.1e-3, -2e-3, 0.0, 8e-3)
    beams = tuple(Emission(focus=(x, 0.0, 8e-3)) for x in (-1e-3, 1e-3))
    rf = [np.broadcast_to(gaussian_pulse(T - 9e-6, F0), (8, 12, T.size))] * 2
    reached = [b.reaches(grid.x, 0.0, 8e-3, ARRAY) for b in beams]
    both = np.abs(beamform(rf, T, ARRAY, beams, grid, C0)).ravel()
    assert not both[~(reached[0] | reached[1])].any() and both[reached[0] ^ reached[1]].all()
    alone = np.abs(beamform(rf[:1], T, ARRAY, beams[:1], grid, C0)).ravel()
    only = reached[0] & ~reached[1]
    np.testing.assert_allclose(both[only], 2 * alone[only], rtol=1e-5)


def test_part_of_the_probe_can_emit():
    one = Emission(source=0.25e-3, center=(-1.5e-3, 1e-3), aperture=0.5e-3)
    x, y = np.meshgrid(ARRAY.x, ARRAY.y)
    on = np.isfinite(one.start(ARRAY))
    assert on.sum() == 4 and np.mean(x[on]) == pytest.approx(-1.5e-3) and np.mean(y[on]) == pytest.approx(1e-3)
    middle = replace(one, center=(0.0, 0.0))  # desde una esquina, el eco de la opuesta tarda más
    assert scan_duration(ARRAY, (one,), 6e-3) > scan_duration(ARRAY, (middle,), 6e-3)
    with pytest.raises(ValueError, match="ningún elemento"):
        Emission(center=(0.1, 0.0), aperture=0.5e-3).start(ARRAY)


def test_elements_cover_their_cells():
    g = Grid3D(80, 60, 10, 0.125e-3, -39.5 * 0.125e-3, -29.5 * 0.125e-3, -4 * 0.125e-3)
    k, j, i, element = ARRAY.cells(g)
    assert set(k) == {4} and np.bincount(element).tolist() == [16] * 96  # 4 x 4 celdas cada uno
    first = element == 0
    assert g.x[i[first]].mean() == pytest.approx(ARRAY.x[0]) and g.y[j[first]].mean() == pytest.approx(ARRAY.y[0])
    second = element == 1  # el elemento siguiente está al lado en x
    assert g.x[i[second]].mean() == pytest.approx(ARRAY.x[1]) and g.y[j[second]].mean() == pytest.approx(ARRAY.y[0])
    with pytest.raises(ValueError, match="estrechos"):
        MatrixArray((4, 4), 0.05e-3).cells(g)


def test_speckle_level_does_not_depend_on_the_mesh():
    """Lo que devuelve un volumen es la densidad espectral de la densidad en ``2k``: la misma con cualquier celda."""
    f, density = np.array([1e6, 2e6]), []
    for dx in (0.2e-3, 0.1e-3):
        ph = homogeneous_phantom(Grid3D(72, 72, 72, dx), "liver")
        base = elastic_medium_3d(ph, F0, 0, False)
        rho = speckle_density(ph, base, rng=np.random.default_rng(1)).rho / base.rho - 1
        seen = 0.5 * (1 + np.cos(2 * np.pi * F0 / 1540 * dx))  # lo que dispersa una celda respecto a un punto
        power = np.abs(np.fft.fftn(rho * seen)) ** 2 * dx**3 / rho.size
        freq = np.fft.fftfreq(72, dx)
        wave = np.sqrt(freq[:, None, None] ** 2 + freq[:, None] ** 2 + freq**2)
        density.append([power[np.abs(wave - 2 * v / ACOUSTIC["liver"].c_p) < 150].mean() for v in f])
    np.testing.assert_allclose(density[0], density[1], rtol=0.1)
    # Lo devuelto es ``k⁴ S(2k) / 4π²``, y crece con el exponente publicado para el hígado
    k = 2 * np.pi * f / ACOUSTIC["liver"].c_p
    back = k**4 * np.mean(density, axis=0) / (4 * np.pi**2)
    np.testing.assert_allclose(back, [backscatter_coefficient("liver", v) for v in f], rtol=0.1)
    assert np.log2(back[1] / back[0]) == pytest.approx(SCATTER_EXPONENT["liver"], abs=0.15)
    water = homogeneous_phantom(Grid3D(8, 8, 8, 1e-4))
    medium = elastic_medium_3d(water, F0, 0, False)
    assert np.array_equal(speckle_density(water, medium).rho, medium.rho)
    # Hígado sano a 3 MHz: (2.9 ± 1.8)·10⁻⁴ y 5·10⁻⁴ cm⁻¹ sr⁻¹ (Wear 1995 y Lu 1999, citados en PMC3640816)
    assert 1.1e-4 < 0.01 * backscatter_coefficient("liver", 3e6) < 6e-4


def test_a_cell_scatters_as_born_says():
    """Un cambio de densidad en una celda devuelve ``2 k² V δ / 4π`` por metro, menos lo que promedia la malla."""
    pytest.importorskip("numba")
    dx, npml, change = 1500 / F0 / 8, 12, 0.05
    n = 2 * npml + 56
    ph = homogeneous_phantom(Grid3D(n, n, n, dx))
    medium, middle = elastic_medium_3d(ph, F0, 0, False), n // 2
    cell, ear = middle + 14, middle - 10
    rho = medium.rho.copy()
    rho[cell, middle, middle] *= 1 + change
    traces = []
    for m in (medium, replace(medium, rho=rho)):
        solver = ElasticSolver3D(ph, F0, npml=npml, medium=m, dispersion_correction=True, reference_speed=1500.0)
        steps = int(8.5e-6 / solver.dt)
        j, i = (a.ravel() for a in np.indices((n, n)))
        pulse = gaussian_pulse(solver.time_axis(steps), F0)[None]
        solver.add_source(Source3D(np.full(j.size, npml + 3), j, i, np.zeros(j.size, int), pulse, "force_z"))
        solver.add_receiver("p", Receiver3D(np.array([cell, ear]), *(np.full(2, middle),) * 2, np.arange(2), 2))
        traces.append(solver.run(steps).traces["p"])
    at_f0 = np.exp(-2j * np.pi * F0 * solver.time_axis(steps))
    ratio = abs((traces[1] - traces[0])[1] @ at_f0) / abs(traces[0][0] @ at_f0)
    k = 2 * np.pi * F0 / 1500
    contrast = 0.5 * (np.cos(k * dx) * change / (1 + change / 2) + change / (1 + change))
    assert ratio * (cell - ear) * dx == pytest.approx(2 * contrast * k**2 * dx**3 / (4 * np.pi), rel=0.02)


def test_scan_of_a_point_in_water():
    """La simulación entera pone un punto en su sitio, y donde no hay nada apenas se oye."""
    pytest.importorskip("numba")
    array, npml, depth = MatrixArray((10, 10), 4 * 1540 / 1e6 / 8, f0=1e6), 12, 11e-3
    dx = array.pitch / 4
    n = 2 * (20 + 4 + npml)
    g = Grid3D(n, n, int(depth / dx) + 2 * npml + 6, dx, -(n - 1) / 2 * dx, -(n - 1) / 2 * dx, -(npml + 3) * dx)
    ph = homogeneous_phantom(g)
    medium = elastic_medium_3d(ph, 1e6, 0, False)
    k, j, i = g.index_of(0.8e-3, -0.5e-3, 7e-3)
    rho = medium.rho.copy()
    rho[k, j, i] *= 2
    image = image_grid(array, 10e-3, 1500.0)
    seen, done = [], []
    for m in (medium, replace(medium, rho=rho)):
        s = simulate_volume(ph, array, (Emission((5.0, 0.0)),), image, 1500.0, npml, medium=m, tgc_db_per_cm=0.0,
                            progress=done.append)
        seen.append(s.envelope)
    a, b, c = np.unravel_index(np.argmax(np.where(image.z[:, None, None] > 4e-3, seen[1], 0)), seen[1].shape)
    found, real = np.array([image.x[c], image.y[b], image.z[a]]), np.array([g.x[i], g.y[j], g.z[k]])
    assert np.abs(found - real).max() < 0.75 * image.dx
    deep = image.z > 5e-3
    assert seen[0][deep].max() < 0.05 * seen[1][deep].max()
    assert s.rf[0].shape == (10, 10, s.t.size) and 0 < max(done) <= 1
    assert not s.rf[0][:, :, s.t < array_peak(array)].any()  # mientras emite no escucha


def test_noise_and_gain():
    pytest.importorskip("numba")
    array = MatrixArray((6, 6), 1e-3, f0=0.5e6)
    g = Grid3D(48, 48, 60, 0.35e-3, -23.5 * 0.35e-3, -23.5 * 0.35e-3, -14 * 0.35e-3)
    ph, image = homogeneous_phantom(g), image_grid(array, 9e-3)
    loud = simulate_volume(ph, array, image=image, npml=12, noise_db=-40.0, tgc_db_per_cm=6.0)
    assert loud.noise_rms == pytest.approx(0.01 * array.pressure)
    assert np.std(loud.rf[0][..., -50:]) == pytest.approx(loud.noise_rms, rel=0.15)
    gain = loud.envelope / np.abs(loud.iq)
    assert 20 * np.log10(gain[-1, 0, 0] / gain[0, 0, 0]) == pytest.approx(600 * np.ptp(image.z), rel=1e-3)
    with pytest.raises(ValueError, match="por encima de la sonda"):
        simulate_volume(homogeneous_phantom(Grid3D(48, 48, 60, 0.35e-3)), array)


def test_channels_and_image_match_kwave():
    """Los datos de k-Wave, y cómo se sacaron, en ``benchmarks/cross_ecografia3d.py``."""
    pytest.importorskip("numba")
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "cross_ecografia3d.py"
    spec = importlib.util.spec_from_file_location("cross_ecografia3d", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    seen = bench.compare()
    assert seen["correlation"] > 0.99 and abs(seen["shift"]) < 8e-9
    assert seen["rms"] == pytest.approx(seen["rms_kwave"], rel=0.02)
    assert seen["image"] < 0.04 and seen["db95"] < 1.5
