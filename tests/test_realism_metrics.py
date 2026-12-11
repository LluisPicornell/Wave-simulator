"""Métricas de realismo de ecografía (``wavesim.datasets.realism_metrics``) sobre imágenes sintéticas conocidas."""

import numpy as np
import pytest

from wavesim.datasets.realism_metrics import (
    RAYLEIGH_LOG_SKEW, RAYLEIGH_LOG_STD_DB, RAYLEIGH_SNR, db_to_gray, detect_bone_surface, feature_matrix,
    frechet_distance, gray_to_db, image_metrics, load_gray, speckle_stats,
)

PX = (0.1, 0.1)  # mm


def _speckle(shape, sz, sx, seed=0):
    """Envolvente de speckle de Rayleigh con PSF gaussiana (sigma en píxeles sobre la IQ)."""
    rng = np.random.default_rng(seed)
    iq = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    kz = np.exp(-0.5 * (np.fft.fftfreq(shape[0]) * 2 * np.pi * sz) ** 2)
    kx = np.exp(-0.5 * (np.fft.fftfreq(shape[1]) * 2 * np.pi * sx) ** 2)
    return np.abs(np.fft.ifft2(np.fft.fft2(iq) * kz[:, None] * kx[None, :]))


def test_gray_db_round_trip():
    db = np.linspace(-60, 0, 11)
    assert np.allclose(gray_to_db(db_to_gray(db, 60.0), 60.0), db)
    assert db_to_gray(np.array([-80.0, 5.0]), 60.0).tolist() == [0.0, 1.0]


def test_rayleigh_speckle_statistics_and_grain():
    env = _speckle((300, 300), 1.5, 3.0)
    g = db_to_gray(20 * np.log10(env / env.max()), 90.0)  # rango amplio: sin recorte
    st = speckle_stats(g, np.ones(g.shape, bool), PX, 90.0, patch_mm=3.0)
    assert st["speckle_log_std_db"] == pytest.approx(RAYLEIGH_LOG_STD_DB, abs=0.4)
    assert st["speckle_snr"] == pytest.approx(RAYLEIGH_SNR, abs=0.15)
    assert st["nakagami_m"] == pytest.approx(1.0, abs=0.15)
    # PSF el doble de ancha en lateral → grano lateral ~2x el axial
    assert 1.6 < st["grain_lateral_mm"] / st["grain_axial_mm"] < 2.4


def test_speckle_skew_separates_smoothing_from_dynamic_range():
    """Un rango dinámico mayor baja la desviación del gris pero no la asimetría; suavizar la envolvente, las dos."""
    from wavesim.datasets.scanner import _gauss_blur

    env = _speckle((300, 300), 1.5, 3.0)
    db = 20 * np.log10(env / env.max())
    stats = {}
    for name, d, dr in (("60", db, 60.0), ("110", db, 110.0),
                        ("suave", 20 * np.log10(_gauss_blur(env, 2.0) / env.max()), 60.0)):
        g = db_to_gray(d, dr)
        stats[name] = speckle_stats(g, np.ones(g.shape, bool), PX, dr, patch_mm=3.0)
    assert stats["60"]["speckle_gray_skew"] == pytest.approx(RAYLEIGH_LOG_SKEW, abs=0.25)
    assert stats["110"]["speckle_gray_skew"] == pytest.approx(stats["60"]["speckle_gray_skew"], abs=1e-6)
    assert stats["110"]["speckle_gray_std"] < 0.6 * stats["60"]["speckle_gray_std"]
    assert stats["suave"]["speckle_gray_std"] < 0.7 * stats["60"]["speckle_gray_std"]
    assert stats["suave"]["speckle_gray_skew"] > RAYLEIGH_LOG_SKEW + 0.4


def _bone_image(depth_px=60, nz=200, nx=150, seed=1):
    """Tejido de speckle, línea brillante (hueso) y sombra oscura debajo."""
    env = _speckle((nz, nx), 1.0, 2.0, seed)
    db = 20 * np.log10(env / env.max()) - 20.0
    db[depth_px:depth_px + 3] = -2.0
    db[depth_px + 3:] -= 25.0
    return db_to_gray(db, 60.0)


def test_bone_surface_detector_and_metrics():
    g = _bone_image()
    surf = detect_bone_surface(g, PX)
    found = np.isfinite(surf)
    assert found.mean() > 0.9
    assert np.median(np.abs(surf[found] - 61)) <= 2
    m = image_metrics(g, PX, 60.0, wavelength_mm=0.3)
    assert m["surface_depth_mm"] == pytest.approx(6.1, abs=0.2)
    assert m["bone_contrast_db"] > 15
    assert m["shadow_contrast_db"] < -15
    assert m["bone_thickness_mm"] == pytest.approx(0.3, abs=0.15)  # línea de 3 px
    assert m["bone_thickness_lambda"] == pytest.approx(m["bone_thickness_mm"] / 0.3)


def test_detector_ignores_speckle_without_bone():
    env = _speckle((200, 150), 1.0, 2.0, 2)
    g = db_to_gray(20 * np.log10(env / env.max()), 60.0)
    assert np.isfinite(detect_bone_surface(g, PX)).mean() < 0.05
    assert np.isnan(image_metrics(g, PX, 60.0)["bone_contrast_db"])


def test_frechet_distance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(400, 3))
    b = rng.normal(size=(400, 3))
    assert frechet_distance(a, a) == pytest.approx(0.0, abs=1e-6)
    near = frechet_distance(a, b)
    far = frechet_distance(a, b + np.array([2.0, 0.0, 0.0]))
    assert near < 0.1 < far
    rows = [{"x": 1.0, "y": np.nan}, {"x": 2.0, "y": 3.0}]
    assert feature_matrix(rows, ("x", "y")).shape == (1, 2)


def test_load_gray_png(tmp_path):
    import matplotlib.pyplot as plt

    a = np.linspace(0, 1, 64).reshape(8, 8)
    plt.imsave(tmp_path / "x.png", a, cmap="gray", vmin=0, vmax=1)
    g = load_gray(tmp_path / "x.png", crop=(0, 8, 0, 6))
    assert g.shape == (8, 6)
    assert np.allclose(g, a[:, :6], atol=0.02)
