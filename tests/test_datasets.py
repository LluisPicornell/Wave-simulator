import json

import numpy as np
import pytest

from wavesim.datasets import generate_dataset, generate_sample


@pytest.mark.parametrize("modality", ["ct", "mri"])
def test_sample_has_aligned_mask(modality):
    s = generate_sample(np.random.default_rng(0), modality, fracture=True)
    assert s["label"] == 1
    assert s["image"].shape == s["mask"].shape
    assert s["mask"].any()
    assert np.isfinite(s["image"]).all()


def test_dataset_is_written_and_indexed(tmp_path):
    out = generate_dataset(tmp_path, 4, "mri", seed=3, verbose=False)
    idx = json.loads((out / "index.json").read_text())
    assert len(idx["samples"]) == 4
    d = np.load(out / idx["samples"][0]["file"])
    assert {"image", "mask", "label"} <= set(d.files)


def test_thigh_dataset_contains_bone_and_fracture():
    # Antes, con 22 mm fijos de profundidad, el muslo (hueso a 40-50 mm) nunca tenía fractura
    s = generate_sample(np.random.default_rng(1), "mri", "muslo", fracture=True)
    assert s["label"] == 1 and s["mask"].any()


def test_mri_mask_lines_up_with_the_crack():
    from wavesim.datasets.generate import make_phantom

    rng = np.random.default_rng(7)
    ph = make_phantom(np.random.default_rng(7), "tibia", True, 0.05e-3, 24e-3, "auto")
    s = generate_sample(rng, "mri", "tibia", fracture=True)
    # misma semilla → mismo fantoma; los píxeles marcados deben caer sobre la grieta (± 1 vóxel)
    j, i = np.nonzero(s["mask"])
    crack_x = ph.grid.x[np.nonzero(ph.fracture_mask)[1]] * 1e3
    crack_z = ph.grid.z[np.nonzero(ph.fracture_mask)[0]] * 1e3
    voxel = s["x_mm"][1] - s["x_mm"][0]
    assert abs(s["x_mm"][i].mean() - crack_x.mean()) < voxel
    assert abs(s["z_mm"][j].mean() - crack_z.mean()) < voxel


def test_ultrasound_mask_uses_apparent_depth():
    from wavesim.analysis import resample_mask_apparent_depth
    from wavesim.core.grid import Grid2D
    from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom

    g = Grid2D.from_size(4e-3, 20e-3, 0.05e-3, x0=-2e-3)
    ph = Phantom(g, np.full(g.shape, TISSUE_INDEX["water"], np.int16))  # agua: c = 1500 m/s
    mask = np.zeros(g.shape, bool)
    j_true = g.index_of(0, 12e-3)[0]
    mask[j_true, :] = True
    z_img = np.arange(0, 20e-3, 0.025e-3)
    out = resample_mask_apparent_depth(ph, mask, g.x, z_img, z_probe=1e-3, c0=1540.0)
    z_app = z_img[np.nonzero(out[:, 0])[0]].mean()
    expected = 1e-3 + 1540.0 / 1500.0 * (g.z[j_true] - 1e-3)
    assert z_app == pytest.approx(expected, abs=0.05e-3)


def test_datasets_use_realistic_phantoms_by_default(tmp_path):
    out = generate_dataset(tmp_path, 2, "mri", seed=5, verbose=False)
    idx = json.loads((out / "index.json").read_text())
    assert idx["realism"] == "realista"
    assert idx["samples"][0]["meta"]["microstructure"]["cortical_porosity"] > 0
    basic = generate_dataset(tmp_path / "b", 1, "mri", seed=5, verbose=False, realism=None)
    assert json.loads((basic / "index.json").read_text())["realism"] is None


# --------------------------------------------------------------------------
# Visibilidad, ecógrafo aleatorio, paralelismo, reanudación y formato
# --------------------------------------------------------------------------
def _records(out):
    return json.loads((out / "index.json").read_text())["samples"]


def test_visibility_criterion_by_kind():
    from wavesim.datasets import fracture_visible
    from wavesim.phantoms import CORTICAL_FRACTURE_KINDS, random_fracture

    rng = np.random.default_rng(0)
    for kind in CORTICAL_FRACTURE_KINDS:
        assert fracture_visible(random_fracture(rng, kind), "ultrasound")
    for kind in ("intracortical", "cortical_lejana", "contusion_osea"):
        assert not any(fracture_visible(random_fracture(rng, kind), "ultrasound") for _ in range(20))
    # estrés: sólo la variante perióstica (reacción en la superficie) la ve la ecografía
    est = [random_fracture(rng, "estres") for _ in range(40)]
    assert {fracture_visible(f, "ultrasound") for f in est} == {True, False}
    assert all(fracture_visible(f, "ultrasound") == (f.periosteal_reaction > 0) for f in est)
    assert not fracture_visible(None)
    # TAC y RM: visible = presente
    assert fracture_visible(random_fracture(rng, "intracortical"), "ct")


def test_scanner_postprocess_defaults_equal_bmode_db():
    from wavesim.datasets import ScannerParams
    from wavesim.datasets.scanner import postprocess_bmode
    from wavesim.ultrasound.beamforming import BModeImage

    env = np.abs(np.random.default_rng(0).standard_normal((30, 20))) ** 2
    ref = BModeImage(env, np.arange(20.0), np.arange(30.0)).db
    assert np.allclose(postprocess_bmode(env, ScannerParams()), ref)
    sp = ScannerParams(speckle_sigma_px=1.0, edge_gain=0.5, gain_db=6.0, dynamic_range_db=40.0, gamma=1.3)
    out = postprocess_bmode(env, sp)
    assert out.max() <= 0 and out.min() >= -40.0 and not np.allclose(out, ref)


def test_sample_scanner_is_reproducible_and_in_range():
    from wavesim.datasets import sample_scanner

    a, b = sample_scanner(np.random.default_rng(3)), sample_scanner(np.random.default_rng(3))
    assert a == b and 2.5e6 <= a.f0 <= 5e6 and a.dx == pytest.approx(1450.0 / a.f0 / 8)
    assert len({sample_scanner(np.random.default_rng(k)).f0 for k in range(5)}) == 5


def test_splits_are_deterministic_by_patient():
    from wavesim.datasets import patient_split

    a = [patient_split(7, p) for p in range(200)]
    assert a == [patient_split(7, p) for p in range(200)]
    frac = {s: a.count(s) / 200 for s in ("train", "val", "test")}
    assert 0.7 < frac["train"] < 0.9 and frac["val"] > 0.03 and frac["test"] > 0.03
    assert a != [patient_split(8, p) for p in range(200)]


def test_dataset_format_patients_and_resume(tmp_path):
    from wavesim.datasets import rebuild_index

    out = generate_dataset(tmp_path, 4, "mri", seed=11, verbose=False, images_per_patient=2)
    recs = _records(out)
    assert [r["patient_id"] for r in recs] == [0, 0, 1, 1] and recs[0]["split"] == recs[1]["split"]
    d = np.load(out / recs[0]["file"])
    assert {"image", "mask", "mask_present", "label", "present", "visible", "x_mm", "z_mm", "pixel_mm", "gap_mm",
            "displacement_mm", "angle_deg", "length_mm", "bbox_px", "bbox_mm", "fracture_kind", "body_type", "seed",
            "sample_index", "patient_id", "split", "meta_json"} <= set(d.files)
    assert d["image"].shape == d["mask"].shape and int(d["seed"]) == 11
    for r in recs:
        d = np.load(out / r["file"])
        assert int(d["label"]) == r["label"] == int(d["present"]) == int(d["visible"])
        if r["label"]:
            c0, r0, c1, r1 = d["bbox_px"]
            assert d["mask"][r0:r1 + 1, c0:c1 + 1].any() and d["mask"].sum() == d["mask"][r0:r1 + 1, c0:c1 + 1].sum()
            assert d["bbox_mm"][0] < d["bbox_mm"][2] and float(d["length_mm"]) > 0
        else:
            assert list(d["bbox_px"]) == [-1] * 4 and np.isnan(d["length_mm"])
    # Reanudar: lo existente y válido no se toca; lo corrupto o sin registro se rehace
    f0, f1, f2 = (out / r["file"] for r in recs[:3])
    m0 = f0.stat().st_mtime_ns
    f1.write_bytes(b"corrupto")
    f2.with_suffix(".json").unlink()
    (out / "index.json").unlink()
    generate_dataset(tmp_path, 4, "mri", seed=11, verbose=False, images_per_patient=2)
    assert f0.stat().st_mtime_ns == m0
    assert np.load(f1)["image"].ndim == 2 and f2.with_suffix(".json").exists() and len(_records(out)) == 4
    # Una configuración distinta no reutiliza muestras viejas
    generate_dataset(tmp_path, 1, "mri", seed=12, verbose=False)
    assert int(np.load(f0)["seed"]) == 12
    # El índice se reconstruye desde los registros por muestra
    (out / "index.json").unlink()
    assert len(rebuild_index(out)["samples"]) == 4


def test_results_do_not_depend_on_workers(tmp_path):
    a = generate_dataset(tmp_path / "a", 3, "mri", seed=21, verbose=False, workers=1)
    b = generate_dataset(tmp_path / "b", 3, "mri", seed=21, verbose=False, workers=2)
    for ra, rb in zip(_records(a), _records(b), strict=True):
        assert ra == rb
        da, db = np.load(a / ra["file"]), np.load(b / rb["file"])
        assert np.array_equal(da["image"], db["image"]) and np.array_equal(da["mask"], db["mask"])
    # ... ni del número de muestras pedidas
    c = generate_dataset(tmp_path / "c", 2, "mri", seed=21, verbose=False)
    assert np.array_equal(np.load(c / "mri_00001.npz")["image"], np.load(a / "mri_00001.npz")["image"])


def test_ultrasound_randomize_saves_scanner_and_raw(tmp_path):
    kw = {"width": 16e-3, "f_range": (1.5e6, 1.5e6)}
    out = generate_dataset(tmp_path, 2, "ultrasound", seed=2, verbose=False, randomize=True, save_raw=True,
                           fracture_prob=1.0, label_mode="present", **kw)
    for r in _records(out):
        sp = r["scanner"]
        assert sp["f0"] == pytest.approx(1.5e6) and sp["noise_margin_db"] > 0 and len(sp["angles"]) >= 1
        d = np.load(out / r["file"])
        assert d["rf"].shape[0] == len(sp["angles"]) and d["iq"].shape == d["image"].shape
        assert np.iscomplexobj(d["iq"]) and float(d["rf_dt"]) > 0 and d["element_x_mm"].size == d["rf"].shape[1]
        assert -sp["dynamic_range_db"] - 1e-3 <= d["image"].min() and d["image"].max() <= 1e-3
        assert d["pixel_mm"][0] == pytest.approx(sp["pixel"] * 1e3, rel=0.02)
        assert json.loads(str(d["meta_json"]))["scanner"]["f0"] == sp["f0"]
    # las dos muestras sortean ecógrafos distintos
    s = [r["scanner"] for r in _records(out)]
    assert s[0]["gain_db"] != s[1]["gain_db"]
    # La IQ y su parte de ruido rehacen la imagen de otro ecógrafo con la misma adquisición: la misma que da el
    # generador con esos rangos y la misma semilla (sin repetir la FDTD; ``benchmarks/sim_vs_real.py``)
    from wavesim.datasets import REAL_LIKE_RANGES, ScannerParams, reprocess_bmode

    # (sin la composición incoherente: una imagen coherente no se puede volver a componer de forma incoherente)
    coherent = {k: v for k, v in REAL_LIKE_RANGES.items() if k != "incoherent_prob"}
    alt = generate_dataset(tmp_path / "alt", 2, "ultrasound", seed=2, verbose=False, randomize=True,
                           scanner_ranges=coherent, fracture_prob=1.0, label_mode="present", **kw)
    for r, ra in zip(_records(out), _records(alt)):
        d, da = np.load(out / r["file"]), np.load(alt / ra["file"])
        new = dict(ra["scanner"])
        new.pop("dx"), new.pop("pixel"), new.pop("channel_snr_db")
        new = ScannerParams(**{**new, "angles": tuple(new["angles"])})
        depth = (d["z_mm"] - d["z_mm"][0]) * 1e-3 + 0.5e-3
        img = reprocess_bmode(d["iq"], d["iq_noise"], depth, r["scanner"], new)
        assert np.allclose(img, da["image"], atol=0.05)
        assert not np.allclose(d["image"], da["image"], atol=0.05)


def test_ultrasound_label_modes_and_only_visible():
    from wavesim.phantoms import INTERNAL_FRACTURE_KINDS

    kw = {"width": 16e-3, "f0": 1.5e6, "fracture_kinds": ("intracortical", "cortical_lejana")}
    s = generate_sample(np.random.default_rng(4), "ultrasound", fracture=True, **kw)
    assert s["present"] == 1 and s["visible"] == 0 and s["label"] == 0 and not s["mask"].any()
    assert s["mask_present"].any() and s["fracture_kind"] in INTERNAL_FRACTURE_KINDS
    p = generate_sample(np.random.default_rng(4), "ultrasound", fracture=True, label_mode="present", **kw)
    assert p["label"] == 1 and p["mask"].any() and np.array_equal(p["image"], s["image"])
    with pytest.raises(ValueError):  # sólo visibles y sólo tipos internos: no hay nada que sortear
        generate_sample(np.random.default_rng(4), "ultrasound", fracture=True, only_visible=True, **kw)
    v = generate_sample(np.random.default_rng(5), "ultrasound", fracture=True, only_visible=True, width=16e-3,
                        f0=1.5e6)
    assert v["visible"] == 1 and v["label"] == 1 and v["mask"].any()


def test_scanner_ranges_override_only_their_field():
    from dataclasses import replace

    from wavesim.datasets import sample_scanner

    for seed in range(5):
        base = sample_scanner(np.random.default_rng(seed))
        alt = sample_scanner(np.random.default_rng(seed), ranges={"gain_db": (-20.0, -10.0)})
        assert -20.0 <= alt.gain_db <= -10.0
        assert replace(alt, gain_db=base.gain_db) == base  # mismo flujo aleatorio: el resto no cambia
    with pytest.raises(ValueError):
        sample_scanner(np.random.default_rng(0), ranges={"ganancia": (0.0, 1.0)})
    # Probabilidades del suavizado de speckle y del realce de bordes: el mismo flujo aleatorio
    for seed in range(5):
        base = sample_scanner(np.random.default_rng(seed))
        on = sample_scanner(np.random.default_rng(seed), ranges={"speckle_prob": (1.0, 1.0), "edge_prob": (0.0, 0.0)})
        assert on.speckle_sigma_px > 0 and on.edge_gain == 0.0
        assert replace(on, speckle_sigma_px=base.speckle_sigma_px, edge_gain=base.edge_gain) == base
    from wavesim.datasets import REAL_LIKE_RANGES

    sp = sample_scanner(np.random.default_rng(0), ranges=REAL_LIKE_RANGES)
    assert -20.0 <= sp.gain_db <= -6.0 and -6.0 <= sp.noise_margin_db <= 6.0 and 1.0 <= sp.speckle_sigma_px <= 2.0
    assert 60.0 <= sp.dynamic_range_db <= 64.0 and sp.compound == "incoherent" and 0.0 <= sp.tgc_db_per_cm <= 0.9
    from wavesim.datasets import UNSMOOTHED_REAL_RANGES

    sp = sample_scanner(np.random.default_rng(0), ranges=UNSMOOTHED_REAL_RANGES)
    assert sp.compound == "coherent" and 60.0 <= sp.dynamic_range_db <= 64.0
    assert -6.0 <= sp.gain_db <= 6.0 and 1.0 <= sp.gamma <= 1.3
    with pytest.raises(ValueError):
        generate_sample(np.random.default_rng(0), "ultrasound", scanner_ranges={"gain_db": (0.0, 1.0)})


def test_reanudar_muestras_de_un_formato_anterior(tmp_path):
    """Una muestra escrita antes de los campos nuevos (mismo hash) se completa o se rehace al reanudar."""
    out = generate_dataset(tmp_path, 2, "mri", seed=5, verbose=False)
    recs = _records(out)
    f0, f1 = (out / r["file"] for r in recs)
    ref = {k: np.load(f0)[k] for k in ("image", "mask")}
    late = ("age", "physis_in_view", "view", "mimic_kind", "mimic_in_view", "healing", "hard_negative")
    for f in (f0, f1):  # simula el formato antiguo: sin los campos nuevos en el .npz ni en el registro
        with np.load(f) as d:
            arrays = {k: d[k] for k in d.files if k not in (*late, "mask_mimic")}
        np.savez_compressed(f, **arrays)
        rec = json.loads(f.with_suffix(".json").read_text())
        f.with_suffix(".json").write_text(json.dumps({k: v for k, v in rec.items() if k not in late}))
    generate_dataset(tmp_path, 2, "mri", seed=5, verbose=False)
    new = _records(out)
    for r, f in zip(new, (f0, f1), strict=True):
        assert all(k in r for k in late) and r["view"] == "longitudinal" and r["mimic_kind"] == ""
        assert np.isnan(r["age"]) and r["hard_negative"] == 0 and r["physis_in_view"] == 0
        with np.load(f) as d:
            assert {*late, "mask_mimic"} <= set(d.files) and not d["mask_mimic"].any()
            assert d["mask_mimic"].shape == d["image"].shape and str(d["view"]) == "longitudinal"
    assert np.array_equal(np.load(f0)["image"], ref["image"])  # completada, no rehecha
    # Con niños no se puede deducir la edad: se rehace (y sale igual que una generación nueva)
    from wavesim.datasets.generate import _late_defaults

    cfg = {"preset": "tibia", "body": None, "child_fraction": 0.5}
    rec = {k: v for k, v in recs[0].items() if k not in late}
    assert _late_defaults(rec, cfg) is None
    assert _late_defaults({**rec, "age": 7.0, "physis_in_view": 1}, cfg) == {
        "view": "longitudinal", "mimic_kind": "", "mimic_in_view": 0, "healing": 0,
        "hard_negative": int(rec["label"] == 0)}
    assert _late_defaults(rec, {**cfg, "child_fraction": 0.0, "mimic_fraction": 0.5}) is None


def test_composicion_incoherente(tmp_path):
    """Composición espacial incoherente: mismo flujo aleatorio, IQ por ángulo guardada y reprocesable."""
    from dataclasses import replace

    from wavesim.datasets import ScannerParams, reprocess_bmode, sample_scanner
    from wavesim.datasets.scanner import compound_envelope

    for seed in range(6):
        base = sample_scanner(np.random.default_rng(seed))
        inc = sample_scanner(np.random.default_rng(seed), ranges={"incoherent_prob": (1.0, 1.0)})
        assert base.compound == "coherent" and inc.compound == "incoherent" and len(inc.angles) >= 3
        if len(base.angles) > 1:  # una sola onda no se compone: se pasa a tres; el resto, igual
            assert replace(inc, compound="coherent") == base
    kw = {"width": 16e-3, "f_range": (1.5e6, 1.5e6)}
    rng_kw = dict(seed=3, verbose=False, randomize=True, save_raw=True, fracture_prob=0.0)
    out = generate_dataset(tmp_path, 1, "ultrasound", scanner_ranges={"incoherent_prob": (1.0, 1.0)}, **rng_kw, **kw)
    coh = generate_dataset(tmp_path / "coh", 1, "ultrasound", **rng_kw, **kw)
    r, rc = _records(out)[0], _records(coh)[0]
    d, dc = np.load(out / r["file"]), np.load(coh / rc["file"])
    assert r["scanner"]["compound"] == "incoherent" and rc["scanner"]["compound"] == "coherent"
    n = len(r["scanner"]["angles"])
    assert d["iq_angles"].shape == (n, *d["image"].shape) == d["iq_noise_angles"].shape
    assert np.allclose(d["iq_angles"].sum(axis=0), d["iq"], atol=1e-4 * np.abs(d["iq"]).max())
    # El mismo eco y el mismo ruido sorteado que la imagen coherente; sólo cambia la composición
    if len(rc["scanner"]["angles"]) == n:
        assert np.allclose(d["iq"] - d["iq_noise"], dc["iq"] - dc["iq_noise"], atol=1e-4 * np.abs(dc["iq"]).max())
    sp = dict(r["scanner"])
    for k in ("dx", "pixel", "channel_snr_db"):
        sp.pop(k)
    sp = ScannerParams(**{**sp, "angles": tuple(sp["angles"])})
    depth = (d["z_mm"] - d["z_mm"][0]) * 1e-3 + 0.5e-3
    assert np.allclose(reprocess_bmode(d["iq_angles"], d["iq_noise_angles"], depth, sp, sp), d["image"], atol=1e-3)
    with pytest.raises(ValueError):  # la imagen coherente no se puede componer de forma incoherente
        reprocess_bmode(d["iq"], d["iq_noise"], depth, sp, sp)
    # Promediar envolventes de speckle decorrelado lo suaviza: menos dispersión relativa que un solo ángulo
    a = np.random.default_rng(0).normal(size=(5, 64, 64)) + 1j * np.random.default_rng(1).normal(size=(5, 64, 64))
    e1, e5 = np.abs(a[0]), compound_envelope(a)
    assert e5.std() / e5.mean() < 0.6 * e1.std() / e1.mean()
