"""Haz cónico: proyector, reconstrucción FDK y TAC de un segmento de pierna."""

from dataclasses import replace
from importlib.util import find_spec

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.em import conebeam as cb
from wavesim.em import fanbeam as fb
from wavesim.em.xray_detector import DetectorModel, frequency_at_mtf, mtf_from_edge_samples, slanted_edge_samples
from wavesim.phantoms import TISSUE_INDEX
from wavesim.phantoms.limb3d import Phantom3D, TransverseFracture3D, homogeneous_phantom, leg_segment

BACKENDS = ["numpy", pytest.param("numba", marks=pytest.mark.skipif(not find_spec("numba"), reason="sin Numba"))]


def rays(geom: cb.ConeGeometry, theta_deg: float):
    """Fuente y direcciones unitarias ``(n_v, n_u, 3)`` en ``(t, z, eje)``, con origen en el isocentro."""
    th = np.radians(theta_deg)
    d, n = np.array([np.sin(th), np.cos(th), 0]), np.array([np.cos(th), -np.sin(th), 0])
    ends = geom.sdd * d + geom.u[:, None] * n + geom.v[:, None, None] * np.array([0, 0, 1.0])
    return -geom.sid * d, ends / np.linalg.norm(ends, axis=-1, keepdims=True)


def ball_views(geom, angles, center, radius):
    """Cuerdas exactas de una bola."""
    out = []
    for th in angles:
        src, dirs = rays(geom, th)
        to = np.asarray(center) - src
        near = np.sum(to**2) - (dirs @ to) ** 2
        out.append(2 * np.sqrt(np.maximum(radius**2 - near, 0)))
    return np.array(out)


def ball(grid, center, radius):
    """La misma bola en la malla (giro alrededor de x), con el volumen parcial de las celdas del borde."""
    y, z, x = grid.y, grid.z - grid.z.mean(), grid.x
    r = np.sqrt((y[None, :, None] - center[0]) ** 2 + (z[:, None, None] - center[1]) ** 2 + (x - center[2]) ** 2)
    return np.clip((radius - r) / grid.dx + 0.5, 0, 1), r


@pytest.fixture(scope="module")
def grid():
    return Grid3D.from_size(20e-3, 36e-3, 30e-3, 0.5e-3, -9.75e-3, -17.75e-3, 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("axis", ["x", "y"])
def test_projection_of_an_extrusion_is_the_fan_beam(backend, axis):
    """Lo que no cambia a lo largo del eje se proyecta como en 2D, alargado por la inclinación del rayo."""
    g2 = Grid2D(33, 27, 1e-3, -0.016, 0.002)
    plane = np.random.default_rng(0).random(g2.shape)
    volume = np.repeat(plane[:, :, None], 9, axis=2)
    shape = (9, 33, 27) if axis == "x" else (33, 9, 27)
    volume = volume if axis == "x" else volume.transpose(0, 2, 1)
    g3 = Grid3D(*shape, 1e-3)
    geom = cb.ConeGeometry.covering(g3, 0.2, 0.3, axis)
    angles = np.arange(0.0, 360.0, 40.0)
    got = cb.cone_project(volume, g3, geom, angles, axis, backend=backend)[0]
    fan = fb.fan_project(plane, g2, geom.central_fan, angles)[0]
    flat = np.hypot(geom.sdd, geom.u)
    longer = np.sqrt(flat**2 + geom.v[:, None] ** 2) / flat
    np.testing.assert_allclose(got, fan[:, None] * longer, rtol=1e-11, atol=1e-14)
    # y la FDK de todas las rebanadas es la FBP de abanico
    mu = cb.fdk(got, angles, geom, g3, axis, backend=backend)
    mu = mu.transpose(0, 2, 1) if axis == "y" else mu
    expected = fb.fan_fbp(fan, angles, geom.central_fan, g2)
    np.testing.assert_allclose(mu, np.repeat(expected[:, :, None], 9, axis=2), atol=1e-11 * np.abs(expected).max())


def test_backends_agree():
    pytest.importorskip("numba")
    small = Grid3D(11, 17, 13, 1e-3)
    maps = np.random.default_rng(1).random((2, *small.shape))
    geom = cb.ConeGeometry.covering(small, 0.1, 0.17)
    angles = [0.0, 33.0, 90.0, 215.0]
    a, b = (cb.cone_project(maps, small, geom, angles, backend=k) for k in ("numpy", "numba"))
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-15)
    a, b = (cb.fdk(a[0], angles, geom, small, backend=k) for k in ("numpy", "numba"))
    np.testing.assert_allclose(a, b, atol=1e-11 * np.abs(a).max())


def test_projection_converges_to_the_exact_chords_of_a_ball():
    center, radius = (5e-3, -3e-3, 3e-3), 4e-3  # descentrada en los tres ejes
    angles, error = np.arange(0.0, 360.0, 60.0), []
    for dx in (1e-3, 0.5e-3):
        g = Grid3D.from_size(20e-3, 36e-3, 30e-3, dx, -10e-3 + dx / 2, -18e-3 + dx / 2, 0.0)
        geom = cb.ConeGeometry.covering(g)
        exact = ball_views(geom, angles, center, radius)
        got = cb.cone_project(ball(g, center, radius)[0], g, geom, angles)[0]
        error.append(np.sqrt(np.mean((got - exact) ** 2)))
    assert error[1] < 0.55 * error[0]
    assert got.sum() == pytest.approx(exact.sum(), rel=0.01)


def test_fdk_of_the_exact_chords_of_a_ball(grid):
    center, radius = (5e-3, -3e-3, 3e-3), 4e-3
    _, r = ball(grid, center, radius)
    geom = cb.ConeGeometry.covering(grid)
    angles = np.arange(0.0, 360.0, 3.0)
    exact = ball_views(geom, angles, center, radius)
    mu = cb.fdk(exact, angles, geom, grid)
    assert mu[r < radius - 1e-3].mean() == pytest.approx(1.0, abs=0.01)
    assert abs(mu[(r > radius + 1.5e-3)].mean()) < 0.01
    # En la dirección del eje, por encima y por debajo de la bola, el haz cónico deja más error que en el plano
    assert np.abs(mu[r > radius + 1.5e-3]).max() < 0.15


def test_short_scan_matches_the_full_turn(grid):
    center, radius = (4e-3, 2e-3, 0.0), 5e-3
    _, r = ball(grid, center, radius)
    geom = cb.ConeGeometry.covering(grid)
    arc = geom.central_fan.short_scan_deg
    images = []
    for angles, short in ((np.arange(120) * 3.0, False), (np.arange(70) * arc / 70, True)):
        images.append(cb.fdk(ball_views(geom, angles, center, radius), angles, geom, grid, short_scan=short))
    inside = r < radius - 1e-3
    assert images[1][inside].mean() == pytest.approx(images[0][inside].mean(), abs=0.01)


def test_water_reads_zero_and_the_noise_follows_the_photons():
    water = homogeneous_phantom(Grid3D.from_size(6e-3, 24e-3, 24e-3, 0.8e-3))
    clean = cb.cbct_scan(water, n_angles=90, photons=None)
    middle = clean.hu[8:22, 8:22]
    assert abs(middle.mean()) < 8
    noise = [(cb.cbct_scan(water, n_angles=90, photons=n).hu[8:22, 8:22] - middle).std() for n in (1e4, 4e4)]
    assert noise[0] / noise[1] == pytest.approx(2.0, rel=0.1)


def test_partial_fracture_is_seen_only_on_its_side():
    """Una fractura que corta un lado del tubo: algo que un corte 2D extruido no puede representar."""
    kw = dict(length=16e-3, dx=0.5e-3, margin=1e-3)
    broken = leg_segment("radio", TransverseFracture3D(gap=1.5e-3, arc_deg=120.0), **kw)
    image = cb.cbct_scan(broken, n_angles=180, photons=None)
    intact = cb.cbct_scan(leg_segment("radio", **kw), n_angles=180, photons=None)
    drop = intact.hu - image.hu
    x = broken.grid.x
    cut = broken.slice_x(0.0)
    assert cut.fracture_mask.any() and cut.grid.shape == image.hu.shape[:2]
    assert not broken.slice_x(5e-3).fracture_mask.any()
    ring, gap = intact.hu > 1200, np.abs(x) < 0.5e-3
    assert ring.any() and image.projections.axis == "x"
    assert drop[broken.fracture_mask].mean() > 700
    # La cara opuesta del mismo tubo, en las mismas rebanadas, no cambia
    opposite = ring & gap & (np.arange(broken.grid.nz)[:, None, None] > broken.fracture_mask.nonzero()[0].max() + 2)
    assert opposite.any() and np.abs(drop[opposite]).mean() < 40


def test_radiograph_shows_the_gap_between_two_walls():
    kw = dict(length=20e-3, dx=0.5e-3)
    leg = leg_segment("tibia", TransverseFracture3D(gap=2e-3), **kw)
    view = cb.radiograph(leg, photons=None).line_integrals[0]
    geom = cb.ConeGeometry.covering(leg.grid)
    x = geom.v * geom.sid / geom.sdd
    center = view[:, geom.n_u // 2]
    assert center[np.abs(x) < 0.5e-3].mean() < 0.8 * center[np.abs(x) > 4e-3].mean()


def test_el_panel_desenfoca_la_radiografia_del_cono():
    """Con «detector», la MTF del sistema es la del muestreo y la del panel sumadas en cuadratura."""
    n, dx = 80, 1e-3
    z, y, x = np.meshgrid(*(np.arange(k) for k in (n, n, n)), indexing="ij")
    sheet = (z > 0.4 * n) & (z < 0.5 * n) & (y < 0.5 * n + 0.08 * x)  # borde inclinado, para medir la MTF
    labels = np.where(sheet, TISSUE_INDEX["cortical_bone"], TISSUE_INDEX["air"]).astype(np.uint8)
    phantom = Phantom3D(Grid3D(n, n, n, dx), labels, meta={"bone_axis": "x"})
    geometry = cb.ConeGeometry(0.5, 1.0, 120, 120, 0.8e-3)
    panel = DetectorModel(pixel_pitch=0.8e-3, blur_sigma=0.4e-3)

    def half_mtf(detector):
        view = cb.radiograph(phantom, 0.0, geometry=geometry, photons=None, detector=detector).line_integrals[0]
        freq, mtf = mtf_from_edge_samples(*slanted_edge_samples(view, geometry.det_spacing, axis=1),
                                          geometry.det_spacing)
        return frequency_at_mtf(freq, mtf, 0.5), freq

    bare, _ = half_mtf(None)
    with_panel, freq = half_mtf(panel)
    alone = frequency_at_mtf(freq, panel.mtf(freq), 0.5)
    assert with_panel < bare
    assert with_panel == pytest.approx((bare ** -2 + alone ** -2) ** -0.5, rel=0.05)
    # con ruido electrónico la imagen cambia, y el camino sigue dando atenuaciones finitas
    noisy = cb.radiograph(phantom, 0.0, geometry=geometry, photons=1e4,
                          detector=replace(panel, electronic_noise=20.0)).line_integrals[0]
    assert np.isfinite(noisy).all()


def test_wrong_arguments(grid):
    with pytest.raises(ValueError, match="fuera del cilindro"):
        cb.ConeGeometry.covering(grid, 0.02, 0.3)
    with pytest.raises(ValueError, match="eje de giro"):
        cb.ConeGeometry.covering(grid, axis="z")
    with pytest.raises(ValueError, match="sid < sdd"):
        cb.ConeGeometry(0.5, 0.4, 10, 10, 1e-3)
