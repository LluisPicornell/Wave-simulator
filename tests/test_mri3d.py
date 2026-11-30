"""Tests rápidos de la RM 3D (``mri/mri3d.py``): campo de susceptibilidad, cortes, adquisición y desplazamiento."""

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.materials.mri import GAMMA_BAR
from wavesim.mri import mri3d as m
from wavesim.mri import mri_scan
from wavesim.mri.susceptibility import dipole_field
from wavesim.phantoms import TISSUE_INDEX, Phantom
from wavesim.phantoms.limb3d import Phantom3D, extrude, homogeneous_phantom


def _fantoma_2d():
    lab = np.full((30, 40), TISSUE_INDEX["water"], int)
    lab[4:9] = TISSUE_INDEX["skin"]
    lab[9:15] = TISSUE_INDEX["fat"]
    lab[15:27, 6:34] = TISSUE_INDEX["muscle"]
    lab[18:24, 16:24] = TISSUE_INDEX["cortical_bone"]
    return Phantom(Grid2D(40, 30, 1e-3), lab)


def test_esfera_de_susceptibilidad_frente_a_la_solucion_analitica():
    """Campo de una esfera: 0 dentro y dipolo (Δχ/3)(a/r)³(3cos²θ-1) fuera, B0 según z."""
    n, a = 48, 6.0
    g = np.arange(n) - n // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    chi = np.where(X**2 + Y**2 + Z**2 <= a * a, 1.0, 0.0)
    f = m.dipole_field3d(chi, "z", reference=0.0, padding=1.0)
    an = m.sphere_field(X, Y, Z, a, 1.0, "z")
    r = np.sqrt(X**2 + Y**2 + Z**2)
    fuera = (r >= 1.5 * a) & (r < 3 * a)
    assert np.abs(f[fuera] - an[fuera]).mean() < 0.004 * np.abs(an[fuera]).max() + 1e-3
    assert np.abs(f[fuera] - an[fuera]).max() < 0.02
    assert np.abs(f[r < a - 2]).max() < 0.03  # dentro: campo nulo salvo la escalera del borde


def test_cilindro_oblicuo_3d_frente_a_la_solucion_analitica():
    """Cilindro largo (eje y) con B0 a 60° del eje, algo que el 2D (invariante en y) no resuelve por la longitud."""
    nx, ny, a = 40, 64, 5.0
    gx, gy = np.arange(nx) - nx // 2, np.arange(ny) - ny // 2
    Z, Y, X = np.meshgrid(gx, gy, gx, indexing="ij")
    chi = np.where(X**2 + Z**2 <= a * a, 1.0, 0.0)
    b = (np.sin(np.radians(60)), np.cos(np.radians(60)), 0.0)
    f = m.dipole_field3d(chi, b, reference=0.0, padding=(1, 0, 1))
    an = m.cylinder_field3d(X, Y, Z, a, 1.0, "y", b)
    rho = np.sqrt(X**2 + Z**2)
    fuera = (rho > a + 1.5) & (rho < 3 * a)
    assert np.abs(f[fuera] - an[fuera]).mean() < 0.003
    assert abs(f[rho < a - 2].mean() - an[rho < a - 2].mean()) < 0.005


def test_dipolo_3d_de_un_volumen_extruido_es_el_dipolo_2d():
    """Invariante en y, el núcleo 3D se reduce al 2D: mismo campo (B0 con componente en y incluida)."""
    ph2 = _fantoma_2d()
    ph3 = extrude(ph2, ny=4)
    chi3 = m.susceptibility_map3d(ph3)
    from wavesim.mri.susceptibility import susceptibility_map
    b = (0.6, 0.0, 0.8)
    f3 = m.dipole_field3d(chi3, b, padding=(1.0, 0.0, 1.0))
    f2 = dipole_field(susceptibility_map(ph2), b, padding=1.0)
    # sólo difiere el término k = 0 (constante: frontera cilíndrica en 2D, esférica en 3D): frecuencia central
    assert np.ptp(f3[:, 1, :] - f2) < 1e-9
    assert np.abs(f3 - f3[:, :1, :]).max() < 1e-9  # invariante en y


def test_corte_de_un_volumen_extruido_es_el_2d_existente():
    ph2 = _fantoma_2d()
    ph3 = extrude(ph2, ny=6)
    for seq in ("T2", "T1"):
        r2 = mri_scan(ph2, seq, 1.5, voxel=2e-3, snr=0, texture=0)
        for grosor in (0.0, 3e-3):
            s = m.slice_scan(ph3, seq, 1.5, voxel=2e-3, snr=0, thickness=grosor, normal=(0, 1, 0))
            assert s.magnitude.shape == r2.magnitude.shape
            assert np.abs(s.ideal - r2.ideal).max() < 1e-12
            assert np.abs(s.magnitude - r2.magnitude).max() < 1e-12


def test_corte_oblicuo_de_un_campo_lineal_y_cuadratico():
    """Orientación y grosor: un campo lineal se reproduce exacto y el promedio de s² en el grosor T es T²/12."""
    g = Grid3D(30, 30, 30, 1.0)
    K, J, X = np.indices(g.shape).astype(float)
    n = np.array([0.0, 0.6, 0.8])
    c = np.array([15.0, 15.0, 15.0])
    lin = 2 * X + 3 * J + 5 * K + 1
    img, a, b, (u, v, nn) = m.resample_slice(lin, g, c, n, fov=(10.0, 10.0))
    pts = c + a[None, :, None] * u + b[:, None, None] * v
    assert np.abs(img - (2 * pts[..., 0] + 3 * pts[..., 1] + 5 * pts[..., 2] + 1)).max() < 1e-9
    assert np.allclose(nn, n) and abs(u @ nn) < 1e-12 and abs(v @ nn) < 1e-12 and v[2] >= 0
    s2 = (n[0] * (X - c[0]) + n[1] * (J - c[1]) + n[2] * (K - c[2])) ** 2
    t = 8.0
    img2, *_ = m.resample_slice(s2, g, c, n, fov=(6.0, 6.0), profile=m.ideal_slice_profile(t, 0.25))
    assert img2.mean() == pytest.approx(t**2 / 12, rel=0.05)


def test_perfil_de_corte_de_bloch():
    """Selección de corte con el motor de Bloch: pico en el centro, simétrico, colas pequeñas y FWHM pedida."""
    th = 4e-3
    p = m.bloch_slice_profile(th)
    assert p.fwhm == pytest.approx(th, rel=1e-6)
    assert abs(p.s[np.argmax(p.w)]) < 1e-9
    assert np.allclose(p.w, p.w[::-1], rtol=1e-6, atol=1e-9)
    assert p.w[np.abs(p.s) <= th / 2].sum() > 0.85 and p.w[np.abs(p.s) > 1.5 * th].sum() < 0.02
    assert 0.5 < p.fwhm_nominal / th < 1.5
    # un corte con ese perfil de un volumen que sólo depende de la profundidad es el valor del plano
    ph = extrude(_fantoma_2d(), ny=12)
    s = m.slice_scan(ph, "T2", 1.5, voxel=1e-3, snr=0, thickness=th, profile=p)
    s0 = m.slice_scan(ph, "T2", 1.5, voxel=1e-3, snr=0, thickness=0.0)
    assert np.abs(s.ideal - s0.ideal).max() < 1e-9


def test_desplazamiento_quimico_y_conservacion_de_la_senal():
    """La grasa se desplaza Δf/BW píxeles (-3.4 ppm a 1.5 T y 130 Hz/píxel = -1.67 píxeles) y la señal se conserva."""
    g = Grid3D(24, 12, 12, 1e-3)
    lab = np.full(g.shape, TISSUE_INDEX["water"], np.int16)
    lab[4:8, 4:8, 8:12] = TISSUE_INDEX["fat"]
    ph = Phantom3D(g, lab)
    fis = m.MRI3DPhysics(chemical_shift=True)
    sin = m.mri_scan3d(ph, "T1", 1.5, voxel=1e-3, snr=0)
    con = m.mri_scan3d(ph, "T1", 1.5, voxel=1e-3, snr=0, physics=fis)
    assert con.ideal.sum() == pytest.approx(sin.ideal.sum(), rel=1e-12)
    x = np.arange(g.nx, dtype=float)
    dm = ((con.ideal - sin.ideal).sum(axis=(0, 1)) * x).sum()  # momento de primer orden perdido por el cambio
    water, fat = m.signal_volumes(ph, sin.sequence, 1.5)
    esperado = -3.4e-6 * GAMMA_BAR * 1.5 / 130.0
    assert dm / fat.sum() == pytest.approx(esperado, rel=1e-9)
    # la lectura en y no mueve nada en x
    cy = m.mri_scan3d(ph, "T1", 1.5, voxel=1e-3, snr=0, physics=fis, readout="y")
    assert np.abs(cy.ideal.sum(axis=(0, 1)) - sin.ideal.sum(axis=(0, 1))).max() < 1e-9


def test_acumulacion_de_senal_conserva_el_total():
    v = np.zeros((1, 1, 8))
    v[0, 0, 2:6] = 1.0
    s = np.array([[[0.0, 1.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0]]])
    out = m.displace_along_axis(v, s, 2)
    assert out.sum() == pytest.approx(v.sum())
    assert m.displace_along_axis(v, 1.0, 2)[0, 0].tolist() == [0, 0, 0, 1, 1, 1, 1, 0]


def test_adquisicion_3d_recorta_el_kspace():
    ph = homogeneous_phantom(Grid3D(16, 12, 20, 1e-3), "muscle")
    full = m.mri_scan3d(ph, "T2", 1.5, voxel=1e-3, snr=0)
    assert full.magnitude.shape == ph.grid.shape and np.abs(full.magnitude - full.ideal).max() < 1e-12
    gruesa = m.mri_scan3d(ph, "T2", 1.5, voxel=(2e-3, 3e-3, 2e-3), snr=0)
    assert gruesa.magnitude.shape == (10, 4, 8) and gruesa.voxel == pytest.approx((2e-3, 3e-3, 2e-3))
    assert gruesa.magnitude.mean() == pytest.approx(full.ideal.mean(), rel=1e-12)  # el centro de k conserva la media
    ruido = m.mri_scan3d(ph, "T2", 1.5, voxel=2e-3, snr=20, rng=np.random.default_rng(1))
    assert ruido.magnitude.std() > 0


def test_fisica_completa_en_el_antebrazo():
    from wavesim.phantoms import limb_3d
    ph = limb_3d("antebrazo", dx=2e-3, length=40e-3)
    v = m.mri_scan3d(ph, "T2", 1.5, voxel=2e-3, snr=30, physics=m.MRI3DPhysics.all())
    assert v.magnitude.shape == ph.grid.shape and np.isfinite(v.magnitude).all()
    from wavesim.mri.spatial import _WATER_TISSUES
    water = np.isin(ph.labels, [TISSUE_INDEX[k] for k in _WATER_TISSUES])
    assert abs(np.median(v.field_hz[water])) < 1e-6  # frecuencia central ajustada a los tejidos acuosos
    assert np.abs(v.field_hz).max() > 1.0


def test_corte_oblicuo_de_un_cilindro_es_una_elipse():
    """Un cilindro de radio a cortado con la normal inclinada θ de su eje da una elipse de área πa²/cos θ."""
    n, a = 48, 8.0
    g = Grid3D(n, n, n, 1e-3, x0=-(n // 2) * 1e-3, y0=-(n // 2) * 1e-3, z0=-(n // 2) * 1e-3)
    K, J, X = np.indices(g.shape) - n // 2
    lab = np.full(g.shape, TISSUE_INDEX["water"], np.int16)
    lab[(J**2 + K**2) <= a * a] = TISSUE_INDEX["muscle"]  # eje a lo largo de x
    ph = Phantom3D(g, lab)
    for grados in (0.0, 30.0, 50.0):
        th = np.radians(grados)
        s = m.slice_scan(ph, "T1", 1.5, voxel=1e-3, center=(0.0, 0.0, 0.0), normal=(np.cos(th), np.sin(th), 0.0),
                         thickness=0.0, snr=0, fov=(0.036, 0.036))
        sig_m, sig_w = s.ideal.max(), s.ideal.min()
        area = ((s.ideal - sig_w) / (sig_m - sig_w)).sum() * (1e-3) ** 2  # fracción de músculo por píxel
        assert area == pytest.approx(np.pi * (a * 1e-3) ** 2 / np.cos(th), rel=0.04), grados
