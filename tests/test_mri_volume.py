"""Resonancia en 3D: contra el simulador 2D, el perfil del pulso y el campo exacto de una esfera."""

from types import SimpleNamespace

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.mri import bloch_scan, mri_volume, spatial, tissue_signal
from wavesim.mri.susceptibility import dipole_field_3d, sphere_field
from wavesim.mri.volume import _neighbours, slice_centers, slice_turns
from wavesim.phantoms import Phantom
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX as T


def _limb(nx=12):
    """Un muslo muy simplificado: el mismo corte repetido en x."""
    dx, ny, nz = 1e-3, 24, 20
    y, z = (np.arange(ny) - 11.5) * dx, (np.arange(nz) - 9.5) * dx
    r = np.hypot(y, z[:, None])
    cut = np.full((nz, ny), T["air"], np.uint8)
    cut[r < 8.5e-3], cut[r < 7e-3] = T["fat"], T["muscle"]
    cut[np.hypot(y - 2e-3, z[:, None]) < 2.5e-3] = T["marrow"]
    flat = Phantom(Grid2D(ny, nz, dx, y[0], z[0]), cut, {}, np.zeros((nz, ny), np.float32), {"view": "cross_section"})
    return flat, Phantom3D(Grid3D(nx, ny, nz, dx, 0.0, y[0], z[0]), np.repeat(cut[:, :, None], nx, axis=2))


@pytest.mark.parametrize("sequence, bandwidth", [("T1", 130.0), ("STIR", 130.0), ("GRE", 260.0)])
def test_a_uniform_limb_gives_the_2d_image_in_every_cut(sequence, bandwidth):
    """Si nada cambia a lo largo de x, el volumen repite la imagen 2D, con su grasa desplazada y su campo."""
    flat, solid = _limb()
    options = dict(snr=0, bandwidth=bandwidth)
    expected = bloch_scan(flat, sequence, 1.5, 2e-3, texture=0, **options).magnitude
    done = []
    volume = mri_volume(solid, sequence, 1.5, 2e-3, 3e-3, acquisition="volume", progress=done.append, **options)
    assert done[-1] == 1.0
    assert volume.magnitude.shape == (10, 12, 4) and volume.normal == "x"
    np.testing.assert_allclose(volume.magnitude, np.repeat(expected[:, :, None], 4, 2), atol=2e-3 * expected.max())
    if sequence == "T1":
        cut = mri_volume(solid, sequence, 1.5, 2e-3, 4e-3, centers=np.array([5.5e-3]), **options).magnitude[:, :, 0]
        gain = (cut * expected).sum() / (expected**2).sum()
        # en los bordes del corte el pulso gira menos y, repetido cada 500 ms, los deja saturados: se pierde un 10 %
        assert 0.85 < gain < 0.95
        assert np.linalg.norm(cut - gain * expected) < 0.02 * np.linalg.norm(expected)


@pytest.mark.parametrize("sequence, trajectory", [("UTE", "radial"), ("GRE", "spiral")])
def test_radial_and_spiral_volumes_repeat_the_2d_image(sequence, trajectory):
    flat, solid = _limb()
    options = dict(snr=0, trajectory=trajectory, correct_field=True)
    expected = bloch_scan(flat, sequence, 1.5, 2e-3, texture=0, **options).magnitude
    volume = mri_volume(solid, sequence, 1.5, 2e-3, 3e-3, acquisition="volume", **options).magnitude
    np.testing.assert_allclose(volume, np.repeat(expected[:, :, None], 4, 2), atol=5e-3 * expected.max())


def test_neighbour_slices_saturate_the_edges():
    """Con cortes pegados el músculo pierde señal, menos en T2, que da más tiempo a recuperarse; con hueco, nada."""
    solid = Phantom3D(Grid3D(28, 8, 8, 1e-3), np.full((8, 8, 28), T["muscle"], np.uint8))

    def lost(sequence, gap):
        middle = slice_centers(solid, "transversal", 4e-3, gap).size // 2
        alone, packed = (mri_volume(solid, sequence, 1.5, 2e-3, 4e-3, gap, snr=0, refocusing=1.5, crosstalk=c)
                         .magnitude[:, :, middle].mean() for c in (False, True))
        return 1 - packed / alone

    assert 0.08 < lost("T1", 0.0) < 0.16
    assert 0.03 < lost("T2", 0.0) < 0.07
    assert abs(lost("T1", 2e-3)) < 0.01


def test_slices_take_turns():
    """Primero los impares; los que no caben en el TR van en otra tanda, y los vecinos no coinciden en ella."""
    batch, turn, turns = slice_turns(9, 1.0, 0.1)
    assert turns == 9 and not batch.any() and list(np.argsort(turn)) == [0, 2, 4, 6, 8, 1, 3, 5, 7]
    batch, turn, turns = slice_turns(9, 1.0, 0.2)
    assert turns == 5 and list(batch) == [0, 1] * 4 + [0] and turn.max() < turns


def test_neighbours_follow_the_events_one_by_one():
    """El estado estacionario con los pulsos de un vecino, contra repetir el TR hasta que se asienta."""
    y = np.linspace(-3e-3, 3e-3, 31)
    iso = spatial.Isochromats(0 * y, 0 * y, 1 + 0 * y, 0.5 + 0 * y, 0.05 + 0 * y, y=y)
    seq, selection = spatial.resolve("T1", 1.5), spatial.SliceSelection(4e-3, refocusing=1.5)
    reader = SimpleNamespace(seq=seq, selection=selection)
    events, gap, before = spatial.preparation(seq, 1.5, selection)
    cycle = [*events, spatial.Free(gap), *_neighbours(reader, [(0.25, 4e-3)])(before + seq.te * 1e-3)]
    _, state = spatial.simulate(iso, cycle * 40)
    np.testing.assert_allclose(state.mz(), spatial.steady_state_mz(iso, cycle), atol=1e-9)
    # el vecino gira el lado que toca y deja el otro como estaba
    alone = spatial.steady_state_mz(iso, [*events, spatial.Free(gap), spatial.Spoil(),
                                          spatial.Free(seq.tr * 1e-3 - before - seq.te * 1e-3)])
    assert abs(state.mz()[0] - alone[0]) < 1e-3 < 0.1 < alone[-1] - state.mz()[-1]


def test_the_slice_has_the_thickness_asked_for():
    y = np.linspace(-10e-3, 10e-3, 2001)
    one = np.ones(y.size)
    iso = spatial.Isochromats(0 * y, 0 * y, one, 1e3 * one, 1e3 * one, y=y)
    selection = spatial.SliceSelection(5e-3)
    events, gap, _ = spatial.preparation(spatial.resolve("T2", 1.5), 1.5, selection)
    _, state = spatial.simulate(iso, [*events, spatial.Free(gap)])
    echo = state.f.sum(axis=0)
    wide = y[np.abs(echo) > 0.5 * np.abs(echo).max()]
    assert wide[-1] - wide[0] == pytest.approx(5e-3, rel=0.02)
    # sin fase a lo ancho del corte: lo que suma es casi todo lo que hay
    assert abs(echo.sum()) > 0.97 * np.abs(echo).sum()


def test_the_pulse_table_is_the_pulse():
    pulse = spatial.SliceSelection(3e-3).pulse(np.pi / 2)
    y = np.linspace(-4e-3, 4e-3, 5000)
    iso = spatial.Isochromats(0 * y, 0 * y, 1 + 0 * y, 1 + 0 * y, 1 + 0 * y, y=y)
    exact = spatial._pulse_rotation(pulse, spatial.GAMMA * pulse.gy * y, 1.0)
    for a, b in zip(spatial._shaped_coefficients(iso, pulse), exact):
        np.testing.assert_allclose(a, b, atol=3e-5)


def test_fat_comes_from_a_shifted_slice():
    """La grasa resuena a otra frecuencia, así que el gradiente la elige en otro sitio."""
    grid = Grid3D(40, 8, 8, 0.5e-3, -9.75e-3)
    centers = []
    for tissue in ("muscle", "fat"):
        profile = []
        for j in range(8, 32):
            labels = np.full(grid.shape, T["air"], np.uint8)
            labels[:, :, j] = T[tissue]
            image = mri_volume(Phantom3D(grid, labels), "T1", 1.5, 0.5e-3, 5e-3, snr=0, bandwidth=300.0,
                               susceptibility=False, centers=np.array([0.0]))
            profile.append(image.magnitude.sum())
        centers.append(np.average(grid.x[8:32], weights=profile))
    selection = spatial.SliceSelection(5e-3)
    expected = 3.4e-6 * 1.5 * spatial.GAMMA / (spatial.GAMMA * selection.pulse(1.0).gy)
    assert centers[0] == pytest.approx(0.0, abs=5e-5)
    # y el pulso de eco, de gradiente más flojo, tira de ella todavía más lejos
    assert expected < centers[1] < 1.25 * expected


def test_analytic_engine_noise_and_positions():
    grid = Grid3D(20, 16, 12, 2e-3, 0.0, -15e-3, 0.0)
    ph = Phantom3D(grid, np.full(grid.shape, T["muscle"], np.uint8))
    assert slice_centers(ph, "transversal", 6e-3, 2e-3) == pytest.approx(np.array([3, 11, 19, 27, 35]) * 1e-3)
    signal = tissue_signal("muscle", "T1", 3.0)
    clean = mri_volume(ph, "T1", 3.0, 2e-3, 6e-3, plane="coronal", snr=0, engine="analytic")
    np.testing.assert_allclose(clean.magnitude, signal, rtol=1e-5)
    assert clean.magnitude.shape == (clean.z.size, clean.y.size, clean.x.size) == (4, 16, 20)
    noisy = mri_volume(ph, "T1", 3.0, 2e-3, 2e-3, snr=20, engine="analytic", rng=np.random.default_rng(3))
    assert noisy.magnitude.std() == pytest.approx(signal / 20, rel=0.05)
    with pytest.raises(ValueError, match="orientación"):
        mri_volume(ph, plane="oblicua")
    with pytest.raises(ValueError, match="gradiente"):
        mri_volume(ph, "UTE", acquisition="volume", trajectory="cartesian")
    with pytest.raises(ValueError, match="elegir un corte"):
        mri_volume(ph, "UTE")


@pytest.mark.parametrize("direction", ["x", "y", "z"])
def test_the_field_of_a_sphere(direction):
    grid = Grid3D(40, 40, 40, 1e-3, *3 * (-19.5e-3,))
    z, y, x = np.meshgrid(grid.z, grid.y, grid.x, indexing="ij")
    radius, r = 8e-3, np.sqrt(x**2 + y**2 + z**2)
    field = dipole_field_3d(np.where(r < radius, 9.0, 0.0), direction, reference=0.0, padding=0.5)
    exact = sphere_field(x, y, z, radius, 9.0, direction)
    away = np.abs(r - radius) > 2e-3
    assert np.abs(field - exact)[away].max() < 0.07 * 3.0  # el polo vale 2·Δχ/3 = 6
