"""Dataset de transmisión axial (``wavesim.datasets.axial``) y funciones del FAS (``wavesim.ultrasound.axial``)."""

import hashlib
import json
import warnings

import numpy as np
import pytest

from wavesim.core.signals import gaussian_pulse, pulse_peak_time
from wavesim.datasets.axial import (PLACEMENTS, AxialDevice, ReferenceProtocol, axial_visible, generate_axial_dataset,
                                    generate_axial_sample, in_path, kind_detectable, min_separable_offset, place_probe,
                                    reference_amplitude, sample_device)
from wavesim.ultrasound.axial import axial_features, direct_wave_limit, first_arrival

# Aparato barato para los tests: 0.5 MHz, 1 emisor, 2 receptores cerca
_DEV = AxialDevice(f0=0.5e6, n_tx=1, n_rx=2, pitch=3e-3, offset=40e-3, snr_db=40.0)
_CHEAP = dict(f_range=(0.5e6, 0.5e6), n_tx_choices=(1,), n_rx_choices=(2,), offset_range=(36e-3, 38e-3))


@pytest.fixture(autouse=True)
def _sin_aviso_de_malla():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sólo .* puntos por longitud de onda")
        yield


def test_imagen_por_defecto_bit_a_bit():
    # Huellas de generate_sample (semilla 7, con fractura) calculadas con el código de antes del dataset axial
    from wavesim.datasets import generate_sample

    s = generate_sample(np.random.default_rng(7), "ct", fracture=True)
    h = hashlib.sha1(np.ascontiguousarray(s["image"]).tobytes() + s["mask_present"].tobytes()).hexdigest()
    assert h == "d65ba908d95475217c8843d5a63d22d3e631408f"


def test_hash_de_configuracion_de_imagen_sin_cambios(tmp_path):
    # Calculados con el código anterior al dataset axial (generate_dataset con 0 muestras sólo escribe el índice)
    from wavesim.datasets import generate_dataset

    for mod, kw, ref in (("ultrasound", {"randomize": True}, "7b1b0e694e78"), ("ct", {}, "263901544f62")):
        out = generate_dataset(tmp_path / mod, 0, mod, seed=3, verbose=False, **kw)
        assert json.loads((out / "index.json").read_text())["config_hash"] == ref


def test_primer_arribo_de_un_pulso_sintetico():
    f0, dt = 1e6, 1e-8
    t = np.arange(1, 4001) * dt
    tof0 = 12e-6
    s = 0.2 * gaussian_pulse(t - tof0, f0) + 5.0 * gaussian_pulse(t - 30e-6, f0)  # FAS débil y onda directa
    tof, amp = first_arrival(s, t, 26e-6, 0.0, f0)
    assert tof0 + pulse_peak_time(f0) - 1.5 / f0 < tof < tof0 + pulse_peak_time(f0)
    assert amp == pytest.approx(20 * np.log10(0.2), abs=1.0)
    assert np.isnan(first_arrival(s, t, 13e-6, 0.0, f0)[0])  # el pulso no cabe antes del límite


def test_rasgos_de_una_onda_sintetica():
    # FAS a 3000 m/s que decae 0.5 dB/mm en 4 receptores; el apilado se refiere al más lejano
    f0, dt = 1e6, 1e-8
    t = np.arange(1, 6001) * dt
    off = np.array([[45e-3, 48e-3, 51e-3, 54e-3]])
    amp = 10 ** (-0.5 * (off - 45e-3) * 1e3 / 20)
    tr = np.stack([[a * gaussian_pulse(t - o / 3000.0, f0) for a, o in zip(amp[0], off[0])]])
    f = axial_features(tr, t, off, f0, 0.0)
    assert f["velocity"][0] == pytest.approx(3000.0, rel=0.02)
    assert f["atten_db_m"][0] == pytest.approx(500.0, rel=0.05)
    assert f["stack_n"][0] == 4 and f["stack_tof"][0] == pytest.approx(f["tof"][0, -1], abs=50e-9)
    assert np.all(f["tof"] < direct_wave_limit(f0, off))


def test_medida_frente_al_gemelo_sintetica():
    from wavesim.datasets.axial import measure_against_twin

    f0, dt = 1e6, 1 / 20e6
    t = np.arange(1, 1201) * dt
    off = np.array([[50e-3]])
    h = gaussian_pulse(t - 16e-6, f0)[None, None]
    same = measure_against_twin(h, h, t, off, f0, 0.01)
    assert same["dprime"][0] == 0 and not same["detectable"]
    late = measure_against_twin(gaussian_pulse(t - 16.3e-6, f0)[None, None], h, t, off, f0, 0.01)
    assert late["detectable"] and late["rho"][0] > 0.5 and late["dtof"][0] == pytest.approx(0.3e-6, abs=20e-9)
    assert not measure_against_twin(1.02 * h, h, t, off, f0, 0.001)["detectable"]  # 2 %: debajo de rho_min
    assert not measure_against_twin(2 * h, h, t, off, f0, 10.0)["detectable"]  # enterrado en el ruido


def test_aparato_reproducible_y_en_rango():
    a = sample_device(np.random.default_rng(3))
    assert a == sample_device(np.random.default_rng(3))
    for k in range(20):
        d = sample_device(np.random.default_rng(k))
        assert 0.5e6 <= d.f0 <= 1e6 and d.n_tx in (1, 2) and d.n_rx in (1, 2, 4, 8)
        assert 35e-3 <= d.offset <= 55e-3 and 20 <= d.snr_db <= 40
        assert len(d.gain_rx_db) == d.n_rx and len(d.jitter_u) == d.n_tx + d.n_rx
        tx, rx = d.layout()
        assert tx[0] == 0 and rx[0] == pytest.approx(d.offset) and tx.size == d.n_tx
        if d.n_tx == 2:
            assert tx[1] - rx[-1] == pytest.approx(d.offset)


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_colocacion_de_la_sonda(placement):
    dev = AxialDevice(n_tx=2, n_rx=4, pitch=2e-3, offset=40e-3)
    tx, rx = dev.layout()
    probs = [float(p == placement) for p in PLACEMENTS]
    for k in range(30):
        p, u = place_probe(np.random.default_rng(k), dev, probs)
        assert p == placement
        if p == "entre":
            assert (3e-3 <= u <= 37e-3) or (tx[1] - 37e-3 <= u <= tx[1] - 3e-3)
        elif p == "bajo":
            assert rx[0] - 2e-3 <= u <= rx[-1] + 2e-3
        else:
            assert u < -3e-3 or u > tx[1] + 3e-3


def test_criterio_de_visibilidad():
    soft, f0 = 5e-3, 1e6
    tx, rx = np.array([0.0]), np.array([50e-3])
    assert min_separable_offset(soft, f0) < 50e-3 < min_separable_offset(3 * soft, 0.5e6)
    assert min_separable_offset(soft, 0.5e6) > min_separable_offset(soft, 1e6)  # más periodos a baja frecuencia
    # Tramo emisor-receptor con 3 mm de holgura
    assert in_path(25e-3, tx, rx) and in_path(-2e-3, tx, rx) and in_path(52e-3, tx, rx)
    assert not in_path(-4e-3, tx, rx) and not in_path(54e-3, tx, rx)
    fr = {"kind": "fisura", "gap": 1e-4, "span": None}
    assert axial_visible(fr, 25e-3, tx, rx) and not axial_visible(fr, 70e-3, tx, rx)
    assert not axial_visible(None, 25e-3, tx, rx)
    assert kind_detectable({"kind": "intracortical"}) and kind_detectable({"kind": "salter_harris_1"})
    assert kind_detectable({"kind": "deformacion_plastica"}) and not kind_detectable({"kind": "contusion_osea"})
    assert not kind_detectable({"kind": "intracortical", "span": (0.3, 0.7)})  # cerrada: no llega al endostio
    assert not kind_detectable({"kind": "rodete", "buckle": 0.6e-3})
    assert kind_detectable({"kind": "rodete", "buckle": 1.2e-3})


def test_cortical_lejana_opcional_y_no_visible():
    from wavesim.phantoms import random_fracture

    fr = random_fracture(np.random.default_rng(0), kind="cortical_lejana")
    assert not kind_detectable(fr)  # medido: 0/14 cambian el FAS frente a la gemela
    with pytest.raises(ValueError):  # por defecto la malla no llega a la cortical lejana
        generate_axial_sample(np.random.default_rng(1), fracture=True, device=_DEV, fracture_kinds=("cortical_lejana",))


def test_referencia_interpolada():
    assert reference_amplitude(1e6) == pytest.approx(3.03)
    assert reference_amplitude(0.5e6) > reference_amplitude(0.7e6) > reference_amplitude(1e6)


def test_muestra_con_fractura_y_gemelo():
    s = generate_axial_sample(np.random.default_rng(2), fracture=True, device=_DEV, fracture_kinds=("transversal",),
                              placement_probs=(1, 0, 0), body="normal", twin_check=True, save_clean=True)
    assert s["traces"].dtype == np.float32 and s["traces"].shape[:2] == (1, 2)
    assert s["traces_clean"].shape == s["traces"].shape and s["fs"] == 20e6
    assert s["present"] == 1 and s["placement"] == "entre" and s["fracture_kind"] == "transversal"
    assert 3 <= s["fracture_u_mm"] <= 37 and s["label"] == s["visible"]
    assert s["offsets_mm"].tolist() == [[40.0, 43.0]]
    # La geometría real: la fractura entre el emisor y el primer receptor, en la dirección de la sonda
    g = s["geometry"]
    u_true = (g["fracture_x_mm"] - g["tx_x_mm"][0]) * g["direction"]
    assert u_true == pytest.approx(s["fracture_u_mm"], abs=0.5)
    assert s["twin_dtof_ns"].shape == (1,) and s["visible_measured"] in (0, 1)
    noise = s["traces"][0, :, :50] - s["traces_clean"][0, :, :50]  # antes de que llegue nada: sólo ruido
    assert 0.3e-2 < noise.std() < 3e-2  # 40 dB → σ = 0.01 en unidades de la referencia


def test_muestra_sin_fractura_no_delata_la_etiqueta():
    s = generate_axial_sample(np.random.default_rng(4), fracture=False, device=_DEV, body="obeso")
    assert s["present"] == 0 and s["label"] == 0 and s["placement"] == "" and np.isnan(s["fracture_u_mm"])
    assert np.isfinite(s["fracture_u_mm_virtual"])  # la sonda se colocó respecto a una fractura virtual
    assert s["body_type"] == "obeso"


def test_imitador_y_su_gemelo():
    s = generate_axial_sample(np.random.default_rng(5), fracture=False, device=_DEV, body="normal", mimic_fraction=1.0,
                              mimic_kinds=("callo_remodelado",), twin_check=True)
    assert s["mimic_kind"] == "callo_remodelado" and s["twin_target"] == "imitador"
    assert s["visible_measured"] == 0 and s["mimic_measured"] in (0, 1) and s["label"] == 0
    assert s["hard_negative"] == s["mimic_in_path"] or s["physis_in_path"]


def test_dataset_axial_indice_y_reanudacion(tmp_path):
    out = generate_axial_dataset(tmp_path, 2, seed=1, verbose=False, device_kw=_CHEAP, fracture_prob=0.5)
    idx = json.loads((out / "index.json").read_text())
    assert idx["modality"] == "axial" and len(idx["samples"]) == 2
    rec = idx["samples"][0]
    assert rec["file"] == "axial_00000.npz" and rec["split"] in ("train", "val", "test")
    with np.load(out / "axial_00001.npz") as d:
        assert d["traces"].ndim == 3 and str(d["modality"]) == "axial"
        assert d["fas_tof_us"].shape == d["offsets_mm"].shape
    mtime = (out / "axial_00000.npz").stat().st_mtime_ns
    generate_axial_dataset(tmp_path, 2, seed=1, verbose=False, device_kw=_CHEAP, fracture_prob=0.5)
    assert (out / "axial_00000.npz").stat().st_mtime_ns == mtime  # reanudación: no se rehace


def test_hash_de_configuracion_axial_sin_cambios(tmp_path):
    # Calculado con el código anterior a los protocolos con referencia: por defecto, el mismo hash (y la reanudación)
    out = generate_axial_dataset(tmp_path / "a", 0, seed=3, verbose=False)
    assert json.loads((out / "index.json").read_text())["config_hash"] == "06d586b5a404"
    out = generate_axial_dataset(tmp_path / "b", 0, seed=3, verbose=False, reference=ReferenceProtocol())
    idx = json.loads((out / "index.json").read_text())
    assert idx["config_hash"] != "06d586b5a404" and idx["reference"]["scan_refs"] == 2


def test_protocolo_con_referencias():
    kw = dict(fracture=True, device=_DEV, fracture_kinds=("transversal",), placement_probs=(1, 0, 0), body="normal")
    a = generate_axial_sample(np.random.default_rng(3), **kw)
    b = generate_axial_sample(np.random.default_rng(3), **kw, reference={"scan_refs": 1, "contralateral": True})
    # La medida principal no cambia: las referencias usan su propio azar
    assert np.array_equal(a["traces"], b["traces"]) and a["visible"] == b["visible"]
    assert "ref_traces" not in a
    assert b["ref_traces"].shape == (2,) + a["traces"].shape and b["ref_kind"] == "barrido,contralateral"
    assert b["ref_fas_tof_us"].shape == (2, 1, 2) and b["ref_stack_tof_us"].shape == (2, 1)
    # Barrido: la sonda se mueve su longitud más el hueco (la fractura nunca queda debajo); contralateral: ~mm
    probe_mm = 43.0
    assert abs(b["ref_move_mm"][0]) == pytest.approx(probe_mm + 20.0, abs=0.5)
    assert abs(b["ref_move_mm"][1]) < 10.0
    f = b["reference"]["factors"]
    assert all(0.7 <= f[i][k] <= 1.3 for i in range(2) for k in ("skin", "fat", "cortex", "mineralization"))
    assert np.isfinite(b["ref_stack_tof_us"]).all()
