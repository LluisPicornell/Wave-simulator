"""Movimiento, flujo y desvío del campo en la resonancia."""

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.mri import bloch_scan, mri_volume, noncartesian
from wavesim.mri.dynamics import Flow, Motion, inflow_magnetization
from wavesim.mri.sequences import resolve
from wavesim.mri.spatial import BlochPhysics, Isochromats, acquire, cartesian_sequence
from wavesim.phantoms import Phantom
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX as T

PLAIN = BlochPhysics.none()


def _box(tissue="muscle", dx=1e-3, vessel=False):
    lab = np.full((64, 48), T["air"])
    lab[24:40, 12:36] = T[tissue]
    if vessel:
        lab[29:35, 21:27] = T["blood"]
    return Phantom(Grid2D(48, 64, dx, -23.5 * dx, 0.0), lab, {}, None, {"view": "cross_section"})


def test_inflow_against_moving_spins():
    """Sangre que avanza un 30 % del corte cada TR: la fórmula, contra seguir cada espín desde que entra."""
    flip, tr, t1, turnover = np.radians(40), 0.1, 1.4, 0.3
    e1 = np.exp(-tr / t1)
    a, b = np.array([np.cos(flip) * e1]), np.array([1 - e1])
    mz = np.ones(3000)
    place = (np.arange(3000) + 0.5) / 3000
    for _ in range(8):  # más que las que tarda en renovarse entero
        mz = a * mz + b
        place = place + turnover
        mz[place >= 1] = 1.0
        place = np.where(place >= 1, place - 1, place)
        # los que entran ocupan el sitio que dejan los que salen, a la misma distancia de la entrada
    assert inflow_magnetization(a, b, np.ones(1), turnover)[0] == pytest.approx(mz.mean(), abs=2e-3)
    assert inflow_magnetization(a, b, np.ones(1), 1.2)[0] == 1.0
    assert inflow_magnetization(a, b, np.ones(1), 1e-4)[0] == pytest.approx(b[0] / (1 - a[0]), abs=2e-3)


def test_vessels_are_bright_in_gradient_echo_and_black_in_spin_echo():
    ph = _box(vessel=True)
    options = dict(snr=0, texture=0, physics=PLAIN)

    def vessel(sequence, speed):
        image = bloch_scan(ph, sequence, 1.5, 1e-3, flow=Flow(speed, 5e-3), **options).magnitude
        return image[31:33, 23:25].mean() / image[26, 14]

    assert vessel("GRE", 0.3) > 1.3 * vessel("GRE", 0.0)
    assert vessel("T2", 0.3) < 0.02 < 0.5 < vessel("T2", 0.0)
    still = bloch_scan(ph, "GRE", 1.5, 1e-3, **options).magnitude
    np.testing.assert_allclose(bloch_scan(ph, "GRE", 1.5, 1e-3, flow=Flow(0.0), **options).magnitude, still, rtol=1e-12)


@pytest.mark.parametrize("trajectory", ["cartesian", "radial"])
def test_phase_contrast_gives_the_velocity(trajectory):
    ph = _box(vessel=True)
    options = dict(snr=60, texture=0, physics=PLAIN, trajectory=trajectory)
    image = bloch_scan(ph, "GRE", 1.5, 1e-3, flow=Flow(0.2), venc=0.5, **options)
    assert image.velocity[31:33, 23:25].mean() == pytest.approx(0.2, abs=0.01)
    assert abs(image.velocity[26:28, 13:19].mean()) < 0.01
    turned = bloch_scan(ph, "GRE", 1.5, 1e-3, flow=Flow(0.2), venc=0.15, **options)
    assert turned.velocity[31:33, 23:25].mean() == pytest.approx(0.2 - 0.3, abs=0.01)  # da la vuelta
    with pytest.raises(ValueError, match="flow"):
        bloch_scan(ph, "GRE", venc=0.5)


def test_la_sangre_corre_mas_en_el_eje_del_vaso():
    ph = _box(vessel=True)  # vaso de 6 x 6 celdas
    options = dict(snr=60, texture=0, physics=PLAIN, venc=0.5)

    def velocity(profile):
        return bloch_scan(ph, "GRE", 1.5, 1e-3, flow=Flow(0.2, profile=profile), **options).velocity[29:35, 21:27]

    parabolic, flat = velocity("poiseuille"), velocity("tapon")
    np.testing.assert_allclose(flat[1:5, 1:5], 0.2, atol=0.015)
    assert parabolic[2:4, 2:4].mean() == pytest.approx(0.2, abs=0.01)
    assert parabolic[1:5, 1].mean() < 0.17 and parabolic[1, 1:5].mean() < 0.17


def test_a_jump_mixes_two_positions():
    """Un salto a mitad: las primeras líneas son del cuerpo donde estaba, y las demás, del cuerpo movido."""
    seq = resolve("T1", 1.5)
    z = np.arange(20, 40) * 1e-3
    one = np.ones(z.size)
    here, there = (Isochromats(0 * z, z + d, one, one, 0.05 * one) for d in (0.0, -3e-3))
    cseq = cartesian_sequence(seq, 1.5, (32, 8), (64e-3, 16e-3), 400.0)
    moved = acquire(here, cseq, motion=Motion(3e-3, 15.5 * cseq.tr, "jump"))
    first, last = acquire(here, cseq), acquire(there, cseq)
    np.testing.assert_allclose(moved[:16], first[:16], atol=1e-9)
    np.testing.assert_allclose(moved[16:], last[16:], atol=1e-9)
    # leyendo a lo largo del movimiento, el cambio es de fase en la lectura
    sideways = cartesian_sequence(seq, 1.5, (32, 8), (64e-3, 64e-3), 400.0, "z")
    moved = acquire(here, sideways, motion=Motion(3e-3, 15.5 * cseq.tr, "jump"))
    np.testing.assert_allclose(moved[16:], acquire(there, sideways)[16:], atol=1e-9)
    with pytest.raises(ValueError, match="respiración"):
        acquire(here, sideways, motion=Motion(3e-3))


def test_breathing_leaves_ghosts_where_they_should_be():
    """Copias separadas ``FOV·TR/periodo`` en la dirección de fase; lo que se apoya no se mueve."""
    ph = _box()
    tr = resolve("T1", 1.5).tr * 1e-3
    options = dict(snr=0, texture=0, physics=PLAIN)
    still = bloch_scan(ph, "T1", 1.5, 1e-3, **options).magnitude
    ghost = bloch_scan(ph, "T1", 1.5, 1e-3, motion=Motion(4e-3, 4 * tr), **options).magnitude  # copias a 16 mm
    column = ghost[:, 20:28].mean(axis=1)
    assert column[:20].max() > 0.05 * still.max() > 20 * still[:20, 20:28].max()
    # la del borde de arriba, que es el que más se mueve: va de 20 a 24 mm, y su copia está 16 mm más allá
    assert column[4:8].min() > 2 * max(column[:4].max(), column[8:20].max())
    share = Motion(1.0).share(np.array([0.0, 1.0, 4.0]))
    assert share == pytest.approx([1.0, 0.75, 0.0])


@pytest.mark.parametrize("acquisition, trajectory", [("slices", "cartesian"), ("volume", "radial")])
def test_velocity_in_a_volume(acquisition, trajectory):
    ph = _box(vessel=True)
    solid = Phantom3D(Grid3D(12, 48, 64, 1e-3, 0.0, ph.grid.x0, 0.0), np.repeat(ph.labels[:, :, None], 12, axis=2))
    r = mri_volume(solid, "GRE", 1.5, 1e-3, 4e-3, acquisition=acquisition, trajectory=trajectory, snr=60,
                   susceptibility=False, flow=Flow(0.2), venc=0.5)
    assert r.velocity.shape == r.magnitude.shape
    assert r.velocity[31:33, 23:25].mean() == pytest.approx(0.2, abs=0.01)
    assert abs(r.velocity[26:28, 13:19].mean()) < 0.01
    with pytest.raises(ValueError, match="flow"):
        mri_volume(solid, "GRE", venc=0.5)


def test_motion_in_slices_of_a_volume():
    ph = _box()
    solid = Phantom3D(Grid3D(12, 48, 64, 1e-3, 0.0, ph.grid.x0, 0.0), np.repeat(ph.labels[:, :, None], 12, axis=2))
    motion = Motion(4e-3, 2.0)
    options = dict(snr=0, motion=motion, chemical_shift=False, susceptibility=False)
    flat = bloch_scan(ph, "T1", 1.5, 1e-3, snr=0, texture=0, physics=PLAIN, motion=motion).magnitude
    cut = mri_volume(solid, "T1", 1.5, 1e-3, 4e-3, centers=np.array([5.5e-3]), **options).magnitude[:, :, 0]
    gain = (cut * flat).sum() / (flat**2).sum()
    assert np.linalg.norm(cut - gain * flat) < 0.02 * np.linalg.norm(flat)
    with pytest.raises(ValueError, match="cortes"):
        mri_volume(solid, "GRE", acquisition="volume", motion=motion)
    with pytest.raises(ValueError, match="coronal"):
        mri_volume(solid, "T1", 1.5, 2e-3, 8e-3, plane="coronal", **options)


def test_la_epi_desplaza_en_fase_lo_que_esta_fuera_de_resonancia():
    """40 Hz de más con 20 Hz por píxel en la dirección de fase: el objeto se corre dos píxeles en z."""
    ph = _box()
    seq, g = resolve("T2", 1.5), ph.grid
    path, bandwidth = noncartesian.plan("epi", seq, 1.5, (g.depth, g.width), 1e-3, bandwidth=1280.0)
    X, Z = g.meshgrid()
    inside = ph.labels == T["muscle"]
    one = np.ones(inside.sum())

    def image(hz):
        iso = Isochromats(X[inside], Z[inside], one, one, 10 * one, dw=2 * np.pi * hz * one)
        return np.abs(noncartesian.reconstruct(noncartesian.acquire(iso, seq, 1.5, path), path, g.x, g.z))

    per_pixel = bandwidth / (path.kx.size // path.line)
    right, moved = image(0.0), image(2 * per_pixel)
    shift = min(range(-4, 5), key=lambda s: np.abs(np.roll(right, s, axis=0) - moved).max())
    assert abs(shift) == 2
    assert np.abs(np.roll(right, shift, axis=0) - moved).max() < 0.05 * right.max()


@pytest.mark.parametrize("trajectory", ["radial", "spiral"])
def test_the_field_map_undoes_the_blur(trajectory):
    """Un campo que sube 400 Hz a lo ancho emborrona la imagen; con el mapa vuelve a su sitio."""
    ph = _box()
    seq, g = resolve("GRE", 1.5), ph.grid
    path, _ = noncartesian.plan(trajectory, seq, 1.5, float(np.hypot(g.width, g.depth)), 1e-3)
    X, Z = g.meshgrid()
    inside = ph.labels == T["muscle"]
    field = 400.0 * X / g.width
    one = np.ones(inside.sum())

    def image(hz, seen=None):
        iso = Isochromats(X[inside], Z[inside], one, one, 10 * one, dw=2 * np.pi * hz * field[inside])
        from wavesim.mri.noncartesian import acquire as read
        return np.abs(noncartesian.reconstruct(read(iso, seq, 1.5, path), path, g.x, g.z, seen))

    right, blurred, fixed = image(0.0), image(1.0), image(1.0, field)
    assert np.linalg.norm(blurred - right) > 0.08 * np.linalg.norm(right)
    assert np.linalg.norm(fixed - right) < 0.25 * np.linalg.norm(blurred - right)
    with pytest.raises(ValueError, match="radial"):
        bloch_scan(ph, "GRE", correct_field=True)
