from dataclasses import replace

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.materials.mri import MRI
from wavesim.mri import SEQUENCES, adc_map, bloch, mri_scan, resolve, signal, tissue_signal
from wavesim.phantoms import RingFracture, cross_section_limb
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom

T1 = np.array([250.0, 600.0, 1200.0, 3000.0])
T2 = np.array([40.0, 60.0, 100.0, 1500.0])


def test_spin_echo_equation_matches_bloch():
    seq = SEQUENCES["T1"]
    analytic = signal(1.0, T1, T2, T2, seq)
    numeric = bloch.spin_echo_steady_state(T1, T2, seq.tr, seq.te)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6)


def test_inversion_recovery_equation_matches_bloch():
    seq = resolve("STIR", 1.5)
    analytic = signal(1.0, T1, T2, T2, seq)
    numeric = bloch.inversion_recovery_steady_state(T1, T2, seq.tr, seq.te, seq.ti)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6)


@pytest.mark.parametrize("b0", [1.5, 3.0])
def test_stir_nulls_fat_and_shows_edema(b0):
    assert tissue_signal("fat", "STIR", b0) < 0.02 * tissue_signal("muscle", "STIR", b0)
    assert tissue_signal("edema", "STIR", b0) > 1.5 * tissue_signal("marrow", "STIR", b0)


def test_la_difusion_apaga_cada_tejido_por_su_adc():
    """La señal cae con exp(-b·ADC): el líquido se va y el cerebro se queda."""
    for tissue in ("csf", "white_matter", "liver", "fat"):
        plain = tissue_signal(tissue, replace(SEQUENCES["DWI"], b=0.0))
        weighted = tissue_signal(tissue, SEQUENCES["DWI"])
        want = np.exp(-1000.0 * MRI[tissue].adc * 1e-3)
        assert weighted / plain == pytest.approx(want, rel=1e-9)
    # el contraste de la difusión: a b = 1000 el agua libre se va y el cerebro pasa a ser lo más brillante
    at_1000 = {t: tissue_signal(t, "DWI") for t in ("csf", "white_matter", "gray_matter", "muscle")}
    assert at_1000["csf"] < 0.3 * at_1000["white_matter"], "el líquido cefalorraquídeo se apaga"
    assert tissue_signal("csf", "T2") > 2 * tissue_signal("white_matter", "T2"), "y en T2 es al revés"
    assert at_1000["gray_matter"] > at_1000["white_matter"] > at_1000["muscle"]


def test_el_modelo_completo_suma_la_perfusion_y_la_curtosis():
    """Con perfusión y curtosis el ADC entre 0 y 1000 sigue siendo el de la tabla; fuera de ahí, ya no."""
    for tissue in ("liver", "kidney", "spleen", "pancreas", "muscle", "gray_matter", "white_matter"):
        left = MRI[tissue].diffusion_left(1000.0, "full")
        assert -np.log(left) == pytest.approx(MRI[tissue].adc, rel=2e-3), tissue
    liver, brain = MRI["liver"], MRI["white_matter"]
    # con b pequeño se apaga la sangre de los capilares, que corre: el ADC sale varias veces mayor
    assert -np.log(liver.diffusion_left(50.0, "full")) / 0.05 > 3 * liver.adc
    # la curtosis deja más señal a b alto que la exponencial de la misma difusión inicial, y nunca vuelve a subir
    f, _ = brain.ivim
    start = -np.log((brain.diffusion_left(400.0, "full") / (1 - f))) / 0.4
    assert brain.diffusion_left(3000.0, "full") > (1 - f) * np.exp(-3.0 * start)
    curve = [brain.diffusion_left(b, "full") for b in range(0, 10001, 500)]
    assert np.all(np.diff(curve) <= 0)
    # sin datos de perfusión ni de curtosis, el modelo completo es el de siempre
    assert MRI["csf"].diffusion_left(800.0, "full") == pytest.approx(MRI["csf"].diffusion_left(800.0))
    weighted = replace(SEQUENCES["DWI"], diffusion_model="full", b=50.0)
    assert tissue_signal("liver", weighted) < tissue_signal("liver", replace(weighted, diffusion_model="simple"))


def test_a_lo_largo_de_las_fibras_se_difunde_mas():
    muscle = MRI["muscle"]
    along, across, mean = (-np.log(muscle.diffusion_left(800.0, gradient=g)) / 0.8
                           for g in ("along", "across", "mean"))
    assert along > mean > across and (along + 2 * across) / 3 == pytest.approx(mean)
    assert MRI["liver"].diffusion_left(800.0, gradient="along") == MRI["liver"].diffusion_left(800.0)
    with pytest.raises(ValueError, match="difusión desconocida"):
        muscle.diffusion_left(800.0, gradient="oblicuo")


def test_el_mapa_de_adc_devuelve_el_coeficiente_de_cada_tejido():
    """De dos imágenes con distinto peso sale el ADC de la tabla, que es como se mide en el equipo."""
    g = Grid2D.from_size(40e-3, 40e-3, 0.5e-3, x0=-20e-3, z0=0.0)
    lab = np.full(g.shape, TISSUE_INDEX["air"], np.int16)
    X, Z = g.meshgrid()
    bands = {"muscle": (-18e-3, -6e-3), "csf": (-5e-3, 5e-3), "liver": (6e-3, 18e-3)}
    for tissue, (x0, x1) in bands.items():
        lab[(X >= x0) & (X < x1) & (Z > 5e-3) & (Z < 35e-3)] = TISSUE_INDEX[tissue]
    ph = Phantom(g, lab)
    images = [mri_scan(ph, replace(SEQUENCES["DWI"], b=b), voxel=1e-3, snr=0, texture=0).magnitude
              for b in (0.0, 1000.0)]
    adc = adc_map(*images, 1000.0, floor=0.02)
    x = np.linspace(-20e-3, 20e-3, adc.shape[1])
    for tissue, (x0, x1) in bands.items():
        inside = (x >= x0 + 3e-3) & (x < x1 - 3e-3)
        assert np.median(adc[:, inside]) == pytest.approx(MRI[tissue].adc, rel=0.05), f"el ADC de {tissue}"
    assert np.all(adc >= 0.0), "el equipo no enseña difusión negativa"
    with pytest.raises(ValueError, match="más peso de difusión"):
        adc_map(images[0], images[1], 0.0)


def test_sin_peso_de_difusion_nada_cambia():
    """Las secuencias de siempre no llevan gradientes de difusión, así que dan lo que daban."""
    for name in ("T1", "T2", "STIR", "GRE", "UTE"):
        assert SEQUENCES[name].b == 0.0
    assert tissue_signal("liver", "T2") == pytest.approx(
        float(signal(*MRI["liver"].at_field(1.5), SEQUENCES["T2"], MRI["liver"].adc)))


def test_cortical_bone_dark_except_ute():
    assert tissue_signal("cortical_bone", "T2") < 0.01 * tissue_signal("muscle", "T2")
    assert tissue_signal("cortical_bone", "UTE") > 0.2 * tissue_signal("muscle", "UTE")


def test_mri_scan_resolution_and_noise():
    p = cross_section_limb("antebrazo", RingFracture(), dx=0.2e-3).replace_tissue("water", "air")
    im = mri_scan(p, "STIR", voxel=0.5e-3, snr=20)
    assert im.magnitude.shape[0] == pytest.approx(p.grid.depth / 0.5e-3, abs=1)
    air = im.magnitude[:5, :5]
    assert air.mean() > 0  # ruido de Rice en el fondo


@pytest.mark.parametrize("voxel", [0.4e-3, 0.5e-3, 0.8e-3])
def test_mri_axes_locate_a_block_within_a_quarter_voxel(voxel):
    # Con k-space recortado, la muestra k está en x0 + k·W/n: el centroide de un bloque
    # reconstruido, medido con im.x / im.z, debe coincidir con el real.
    g = Grid2D.from_size(24e-3, 22e-3, 0.2e-3, x0=-12e-3, z0=1e-3)
    lab = np.full(g.shape, TISSUE_INDEX["air"], np.int16)
    X, Z = g.meshgrid()
    blk = (X >= -3e-3) & (X < 5e-3) & (Z >= 6e-3) & (Z < 14e-3)
    lab[blk] = TISSUE_INDEX["water"]
    im = mri_scan(Phantom(g, lab), "PD", voxel=voxel, snr=0, texture=0)
    mag = im.magnitude
    assert im.x.size == mag.shape[1] and im.z.size == mag.shape[0]
    cx = np.sum(mag.sum(axis=0) * im.x) / mag.sum()
    cz = np.sum(mag.sum(axis=1) * im.z) / mag.sum()
    assert abs(cx - X[blk].mean()) < 0.25 * im.voxel
    assert abs(cz - Z[blk].mean()) < 0.25 * im.voxel
    ext = im.extent_mm
    assert ext[0] == pytest.approx((im.x[0] - im.voxel / 2) * 1e3, rel=1e-6)
    assert ext[3] == pytest.approx((im.z[0] - np.diff(im.z)[0] / 2) * 1e3, rel=1e-6)
