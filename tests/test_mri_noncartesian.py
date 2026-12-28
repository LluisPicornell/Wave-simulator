"""Lecturas radial, espiral y eco-planar del simulador de Bloch (``wavesim.mri.noncartesian``)."""

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.materials.mri import GAMMA_BAR
from wavesim.mri import mri_scan, spatial, tissue_signal
from wavesim.mri import noncartesian as nc
from wavesim.mri.sequences import resolve
from wavesim.mri.spatial import ADC, GAMMA, BlochPhysics, Free, Isochromats
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom

NONE = BlochPhysics.none()


def disc(tissue: str, radius: float, size: float = 24e-3, dx: float = 0.25e-3) -> Phantom:
    g = Grid2D.from_size(size, size, dx, x0=-size / 2, z0=-size / 2)
    x, z = g.meshgrid()
    labels = np.full(g.shape, TISSUE_INDEX["air"], np.int16)
    labels[np.hypot(x, z) <= radius] = TISSUE_INDEX[tissue]
    return Phantom(g, labels)


def radii(im):
    return np.hypot(*np.meshgrid(im.x, im.z))


@pytest.mark.parametrize("path, sequence", [("radial", "GRE"), ("center", "GRE"), ("spiral", "T1"),
                                            ("radial", "STIR")])
def test_signal_matches_the_event_simulator(path, sequence):
    """Cada muestra coincide con la de simular el TR evento a evento, con grasa, susceptibilidad y T2'."""
    ph = disc("cortical_bone", 5e-3, dx=0.5e-3)
    x, z = ph.grid.meshgrid()
    ph.labels[np.hypot(x - 1e-3, z) < 3e-3] = TISSUE_INDEX["marrow"]
    seq = resolve(sequence, 1.5)
    field = spatial.field_map_hz(ph, 1.5, BlochPhysics())
    iso = spatial.phantom_isochromats(ph, 1.5, chemical_shift=True, field_hz=field)
    traj = (nc.spiral_trajectory(30e-3, 2e-3, 3) if path == "spiral"
            else nc.radial_trajectory(30e-3, 2e-3, 400.0, 5, center_out=path == "center"))
    got = nc.acquire(iso, seq, 1.5, traj)
    pre, gap, before = spatial.preparation(seq, 1.5)
    n = traj.kx.shape[1]
    rest = seq.tr * 1e-3 - before - seq.te * 1e-3 - (n - traj.echo) * traj.dwell
    start = [*pre, Free(gap - traj.echo * traj.dwell)]
    tr = [*start, Free(n * traj.dwell), spatial.Spoil(), Free(rest)]
    steady = spatial._State.longitudinal(spatial.steady_state_mz(iso, tr))
    for shot in (0, traj.shots - 1):
        k = np.stack([traj.kx[shot], traj.kz[shot]])
        first = Free(start[-1].duration, *(k[:, 0] / GAMMA))
        g = np.diff(k, axis=1, append=k[:, -1:]) / (GAMMA * traj.dwell)
        signal, _ = spatial.simulate(iso, [*pre, first, *(ADC(1, traj.dwell, *g[:, m]) for m in range(n))], steady,
                                     "numpy")
        np.testing.assert_allclose(got[shot], np.concatenate(signal), rtol=0, atol=1e-10 * np.abs(got).max())


@pytest.mark.parametrize("trajectory", ["radial", "spiral"])
@pytest.mark.parametrize("tissue, sequence", [("muscle", "T1"), ("fat", "T2"), ("muscle", "UTE")])
def test_uniform_tissue_gives_its_signal(trajectory, tissue, sequence):
    im = mri_scan(disc(tissue, 9e-3), sequence, voxel=0.75e-3, snr=0, texture=0, engine="bloch", physics=NONE,
                  trajectory=trajectory)
    inside, outside = radii(im) < 6e-3, radii(im) > 11e-3
    signal = tissue_signal(tissue, sequence)
    assert im.magnitude[inside].mean() == pytest.approx(signal, rel=0.03)
    assert im.magnitude[outside].mean() < 0.04 * signal


def test_enough_shots_cover_k_space():
    for traj in (nc.radial_trajectory(40e-3, 0.5e-3, 130.0), nc.spiral_trajectory(40e-3, 0.5e-3),
                 nc.radial_trajectory(40e-3, 0.5e-3, 130.0, center_out=True)):
        edge = np.pi / 0.5e-3
        assert np.hypot(traj.kx, traj.kz).max() == pytest.approx(edge, rel=0.02)
        assert traj.area.sum() == pytest.approx(np.pi * edge**2, rel=0.03)


def test_spiral_respects_the_gradient_system():
    traj = nc.spiral_trajectory(60e-3, 0.5e-3, 8, g_max=30e-3, slew_max=120.0)
    k = traj.kx[0] + 1j * traj.kz[0]
    g = np.diff(k) / (GAMMA * traj.dwell)
    slew = np.diff(g) / traj.dwell
    assert 0.98 * 30e-3 < np.abs(g).max() < 1.01 * 30e-3
    assert 0.9 * 120 < np.abs(slew).max() < 1.1 * 120
    turns, radius = np.unwrap(np.angle(k[1:])), np.abs(k[1:])
    outer, inner = np.interp([turns[-1] - 1, turns[-1] - 1 - 2 * np.pi], turns, radius)
    assert (outer - inner) / 8 == pytest.approx(2 * np.pi / 60e-3, rel=0.01)


def test_la_epi_recorre_las_lineas_en_zigzag():
    traj = nc.epi_trajectory((40e-3, 30e-3), 2e-3, 1000.0)
    kx, kz = traj.kx[0].reshape(-1, traj.line), traj.kz[0].reshape(-1, traj.line)
    assert kx.shape == (20, 16), "20 líneas en z (40 mm) de 16 muestras en x (30 mm)"
    assert np.all(np.diff(kx[0]) > 0) and np.all(np.diff(kx[1]) < 0)
    assert np.all(np.diff(kz[:, 0]) > 0) and np.all(kz == kz[:, :1])
    assert traj.dwell * traj.line == pytest.approx(1e-3)
    assert traj.kx[0, traj.echo] == 0 and traj.kz[0, traj.echo] == 0


def test_la_epi_por_lineas_da_la_senal_de_sumar_cada_isocromato():
    """La suma rápida (unos instantes por línea e interpolación) contra la exacta, muestra a muestra."""
    rng = np.random.default_rng(3)
    n = 300
    x, z = (rng.integers(-10, 10, n) * 1e-3 for _ in range(2))
    dw, rate = 2 * np.pi * rng.uniform(-300, 300, n), 1 / rng.uniform(0.02, 0.2, n)
    iso = Isochromats(x, z, np.ones(n), np.ones(n), 1 / rate, dw=dw)
    seq = resolve("T2", 1.5)
    traj = nc.plan("epi", seq, 1.5, (30e-3, 30e-3), 2e-3)[0]
    fast = nc.acquire(iso, seq, 1.5, traj)[0]
    t = (np.arange(traj.kx.size) - traj.echo) * traj.dwell  # con 180°, el desfase es cero en el eco
    slow = np.array([np.sum(np.exp(-1j * (kx * x + kz * z + dw * at) - (seq.te * 1e-3 + at) * rate))
                     for kx, kz, at in zip(traj.kx[0], traj.kz[0], t)])
    slow *= fast[traj.echo] / slow[traj.echo]  # la misma magnetización de partida
    assert np.abs(fast - slow).max() < 1e-3 * np.abs(slow).max()


def test_ute_shows_cortical_bone_without_being_asked_for_radial():
    bone = disc("cortical_bone", 9e-3)
    im = mri_scan(bone, "UTE", voxel=0.75e-3, snr=0, texture=0, engine="bloch", physics=NONE)
    assert im.trajectory.kind == "radial" and im.trajectory.echo == 0
    ute = im.magnitude[radii(im) < 6e-3].mean()
    assert ute == pytest.approx(tissue_signal("cortical_bone", "UTE"), rel=0.15)
    gre = mri_scan(bone, "GRE", voxel=0.75e-3, snr=0, texture=0, engine="bloch", physics=NONE, trajectory="radial")
    assert gre.trajectory.echo > 0
    dark = gre.magnitude[radii(gre) < 6e-3].mean()
    assert ute / tissue_signal("muscle", "UTE") > 10 * dark / tissue_signal("muscle", "GRE")


def test_off_resonance_blurs_instead_of_shifting():
    """Un punto de grasa: en la cartesiana se mueve Δf/BW píxeles; en la radial se abre en un anillo de ese radio."""
    dot = disc("fat", 0.8e-3)
    options = dict(voxel=0.75e-3, snr=0, texture=0, engine="bloch", bandwidth=40.0,
                   physics=BlochPhysics(susceptibility=False))
    moved = mri_scan(dot, "GRE", **{**options, "bandwidth": 110.0})
    ring = mri_scan(dot, "T1", trajectory="radial", **options)
    x, z = np.meshgrid(moved.x, moved.z)
    center = (moved.magnitude**2 * x).sum() / (moved.magnitude**2).sum()
    assert center == pytest.approx(moved.fat_shift_px * 0.75e-3, abs=0.2e-3)
    x, z = np.meshgrid(ring.x, ring.z)
    power = ring.magnitude**2
    assert abs((power * x).sum() / power.sum()) < 0.2e-3 and abs((power * z).sum() / power.sum()) < 0.2e-3
    r = np.hypot(x, z)
    profile = [ring.magnitude[np.abs(r - q) < 0.375e-3].mean() for q in np.arange(0, 8e-3, 0.75e-3)]
    assert np.argmax(profile) * 0.75e-3 == pytest.approx(abs(ring.fat_shift_px) * 0.75e-3, abs=0.8e-3)


def test_few_spokes_leave_streaks_and_noise_matches_the_snr():
    ph = disc("muscle", 5e-3)
    options = dict(voxel=0.75e-3, texture=0, engine="bloch", physics=NONE, trajectory="radial")
    full, few = mri_scan(ph, "T1", snr=0, **options), mri_scan(ph, "T1", snr=0, shots=9, **options)
    outside = radii(full) > 7e-3
    assert few.trajectory.shots == 9
    assert few.magnitude[outside].std() > 3 * full.magnitude[outside].std()
    for trajectory in ("radial", "spiral"):
        noisy = mri_scan(ph, "T1", snr=20, **{**options, "trajectory": trajectory})
        clean = mri_scan(ph, "T1", snr=0, **{**options, "trajectory": trajectory})
        noise = noisy.complex_image - clean.complex_image
        assert noise.real.std() == pytest.approx(tissue_signal("muscle", "T1") / 20, rel=0.12)


def test_impossible_requests_say_why():
    ph = disc("muscle", 5e-3, dx=1e-3)
    for options, message in (({"trajectory": "rosette"}, "trayectoria desconocida"), ({"shots": 8}, "matrix"),
                             ({"trajectory": "radial", "mode": "events"}, "steady"),
                             ({"trajectory": "spiral", "shots": 1, "voxel": 0.1e-3, "sequence": "UTE",
                               "matrix": (256, 256)}, "más disparos")):
        with pytest.raises(ValueError, match=message):
            mri_scan(ph, **{"voxel": 1e-3, "engine": "bloch", **options})
    assert GAMMA_BAR * nc.G_MAX * 0.4e-3 == pytest.approx(681, rel=0.01)  # Hz/píxel del UTE por defecto a 0.4 mm
