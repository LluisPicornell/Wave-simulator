"""Negativos difíciles (imitadores de fractura) y vistas transversales del generador de datasets."""

import json
from dataclasses import replace

import numpy as np
import pytest

from wavesim.phantoms import (MIMIC_KINDS, TISSUE_INDEX, Fracture, Mimic, longitudinal_limb, random_mimic)

DX = 0.06e-3
KW = dict(width=24e-3, depth=12e-3, dx=DX, seed=3)
#: Hash de configuración de ``generate_dataset(..., "mri", seed=3)`` con el código anterior a los imitadores.
HASH_MRI_SEED3 = "d5ad1b7ae968"
#: Huella de ``cross_section_limb("pierna", RingFracture(angle_deg=20), dx=0.25 mm, seed=1, realista)`` con el
#: código anterior a los imitadores y fracturas pediátricas transversales.
HASH_CROSS_PIERNA = "f25bea9b9a6f"


def _tissues(labels, cells):
    keys = list(TISSUE_INDEX)
    return {keys[i] for i in np.unique(labels[cells])}


@pytest.mark.parametrize("realism", [None, "realista"])
@pytest.mark.parametrize("kind", MIMIC_KINDS)
def test_imitador_local_con_mascara_y_sin_tocar_lo_demas(kind, realism):
    m = random_mimic(np.random.default_rng(1), kind, position=3e-3)
    if kind == "callo_en_consolidacion":
        m = replace(m, residual_line=True)
    a = longitudinal_limb("tibia", None, mimics=[m], realism=realism, **KW)
    b = longitudinal_limb("tibia", None, realism=realism, **KW)
    mask = a.masks["mimic"]
    assert mask.any() and not a.has_fracture
    cols = np.nonzero(mask.any(axis=0))[0]
    x = a.grid.x
    assert abs(0.5 * (x[cols[0]] + x[cols[-1]]) - 3e-3) < 0.5 * m.half_extent() + 1e-3
    # Lo que cambia queda junto al imitador (el tendón de la inserción llega a 12 mm)
    changed = np.nonzero((a.labels != b.labels).any(axis=0))[0]
    reach = m.half_extent() + (12e-3 if kind == "insercion" else 1e-3)
    assert np.all(np.abs(x[changed] - 3e-3) <= reach)
    expected = {"foramen_nutricio": {"blood"}, "callo_remodelado": {"cortical_bone"},
                "callo_en_consolidacion": {"trabecular_bone", "epiphyseal_cartilage"}, "insercion": {"fascia"}}[kind]
    assert expected <= _tissues(a.labels, a.labels != b.labels)
    assert a.meta["mimics"][0]["kind"] == kind and "mimics" not in b.meta and "mimic" not in b.masks


def test_imitador_no_cambia_la_fractura():
    fr = Fracture(position=-5e-3, gap=0.4e-3, min_gap_cells=1.0)
    m = Mimic("foramen_nutricio", 5e-3, width=0.8e-3, angle_deg=50.0)
    a = longitudinal_limb("tibia", fr, mimics=[m], realism="realista", **KW)
    b = longitudinal_limb("tibia", fr, realism="realista", **KW)
    np.testing.assert_array_equal(a.fracture_mask, b.fracture_mask)
    left = a.grid.x < 5e-3 - m.half_extent() - 0.5e-3
    np.testing.assert_array_equal(a.labels[:, left], b.labels[:, left])
    assert not (a.masks["mimic"] & a.fracture_mask).any()


def test_imitador_desconocido_falla():
    with pytest.raises(ValueError):
        Mimic("bulto")


# --------------------------------------------------------------------------
# Generador de datasets: imitadores
# --------------------------------------------------------------------------
def test_draw_mimic_lejos_de_la_fractura_y_de_la_fisis():
    from wavesim.datasets.generate import _MIMIC_CLEARANCE, draw_mimic
    from wavesim.phantoms import random_fracture, random_limb_spec, random_pediatric_spec

    rng = np.random.default_rng(0)
    spec = random_limb_spec(rng, "tibia")
    for _ in range(30):
        fr = random_fracture(rng, "transversal", x_range=7e-3)
        m = draw_mimic(rng, spec, fr, MIMIC_KINDS, 8e-3, 7e-3)
        assert abs(m.position - fr.position) >= m.half_extent(spec.cortex) + _MIMIC_CLEARANCE - 1e-9
        assert abs(m.position) <= 8e-3 + m.half_extent(spec.cortex, core=True)  # algo de su máscara cae en la imagen
    child = random_pediatric_spec(np.random.default_rng(1), "radio_distal_pediatrico", age_range=(6.0, 10.0))
    p = child.physis
    for _ in range(20):
        m = draw_mimic(rng, child, None, ("foramen_nutricio",), 8e-3, 5e-3)
        assert (m.position - p.position) * p.side <= -m.half_extent(child.cortex) - _MIMIC_CLEARANCE + 1e-9
    # fit_view (el del dataset): callo escalado con la talla del niño y con al menos la mitad en la imagen
    from wavesim.phantoms.pediatric import size_factor

    young = random_pediatric_spec(np.random.default_rng(2), "radio_distal_pediatrico", age_range=(3.0, 5.0))
    k = size_factor(young.age, young.sex)
    shown = []
    for _ in range(40):
        m = draw_mimic(rng, young, None, ("callo_en_consolidacion",), 8e-3, 5e-3, fit_view=True)
        assert m.length <= 25e-3 * k + 1e-12 and m.height <= 4e-3 * k + 1e-12
        assert (m.position - young.physis.position) * young.physis.side <= -m.half_extent() - _MIMIC_CLEARANCE + 1e-9
        c = m.half_extent(core=True)
        shown.append((min(m.position + c, 8e-3) - max(m.position - c, -8e-3)) / (2 * c))
    assert np.mean(shown) > 0.5 and min(shown) > 0.3


def test_dataset_con_imitadores_no_cambia_anatomia_ni_fractura(tmp_path):
    from wavesim.datasets import generate_dataset

    a = generate_dataset(tmp_path / "a", 3, "mri", seed=3, verbose=False)
    b = generate_dataset(tmp_path / "b", 3, "mri", seed=3, verbose=False, mimic_fraction=1.0,
                         mimic_kinds=("callo_en_consolidacion",))
    ia, ib = (json.loads((d / "index.json").read_text()) for d in (a, b))
    assert ia["config_hash"] != ib["config_hash"] and ib["mimic_fraction"] == 1.0 and "mimic_fraction" not in ia
    for ra, rb in zip(ia["samples"], ib["samples"]):
        assert ra["fracture_kind"] == rb["fracture_kind"] and ra["present"] == rb["present"]
        assert ra["meta"]["spec"] == rb["meta"]["spec"] and ra["meta"]["fracture"] == rb["meta"]["fracture"]
        assert ra["mimic_kind"] == "" and rb["mimic_kind"] == "callo_en_consolidacion"
        assert ra["hard_negative"] == 0 and ra["healing"] == 0
        with np.load(b / rb["file"]) as d:
            assert d["mask_mimic"].shape == d["image"].shape and str(d["view"]) == "longitudinal"
            assert bool(d["mask_mimic"].any()) == bool(rb["mimic_in_view"])
            assert not (d["mask_mimic"].astype(bool) & d["mask_present"].astype(bool)).any()
            if rb["mimic_in_view"]:
                assert rb["healing"] == 1 and rb["hard_negative"] == int(rb["label"] == 0)


def test_hash_de_configuracion_por_defecto_sin_cambios(tmp_path):
    # Valor de antes de añadir imitadores y vista transversal (mismo dataset generado con el código anterior)
    from wavesim.datasets import generate_dataset

    out = generate_dataset(tmp_path, 1, "mri", seed=3, verbose=False)
    assert json.loads((out / "index.json").read_text())["config_hash"] == HASH_MRI_SEED3


# --------------------------------------------------------------------------
# Vista transversal
# --------------------------------------------------------------------------
@pytest.mark.parametrize("preset", ["tibia", "antebrazo", "radio_distal_pediatrico"])
def test_fantoma_transversal_con_la_anatomia_del_paciente(preset):
    from wavesim.datasets.generate import auto_depth, random_spec
    from wavesim.datasets.transverse import transverse_phantom

    spec = random_spec(np.random.default_rng(2), preset)
    dx = 0.1e-3
    ph = transverse_phantom(spec, None, 20e-3, auto_depth(spec), dx, 4, realism=None)
    assert ph.meta["view"] == "transverse" and ph.grid.x[0] == pytest.approx(-10e-3)
    col = ph.labels[:, ph.grid.nx // 2]
    keys = list(TISSUE_INDEX)
    first_skin = int(np.argmax(col != TISSUE_INDEX["water"]))
    first_bone = int(np.argmax(col == TISSUE_INDEX["cortical_bone"]))
    assert keys[col[first_skin]] == "skin"
    assert first_skin * dx == pytest.approx(spec.standoff, abs=2 * dx)
    assert (first_bone - first_skin) * dx == pytest.approx(spec.skin + spec.fat + spec.muscle, abs=0.4e-3)
    assert ph.meta["bone_top_depth"] == pytest.approx(first_bone * dx, abs=0.4e-3)
    if spec.age is not None:
        assert ph.mineralization == spec.mineralization < 1.0


def test_criterio_de_visibilidad_transversal():
    from wavesim.datasets import fracture_visible
    from wavesim.phantoms import RingFracture

    assert fracture_visible(RingFracture(angle_deg=20.0))
    assert fracture_visible(RingFracture(angle_deg=-45.0))
    assert not fracture_visible(RingFracture(angle_deg=60.0))
    assert not fracture_visible(RingFracture(angle_deg=180.0))
    assert not fracture_visible(RingFracture(kind="intracortical", span=(0.2, 0.8), gap=0.1e-3))
    assert not fracture_visible(RingFracture(kind="contusion_osea", gap=0.0, microcracks=5))
    assert fracture_visible(RingFracture(kind="estres", span=(0.0, 0.3), gap=0.1e-3, periosteal_reaction=1e-3))
    assert not fracture_visible(RingFracture(kind="estres", span=(0.6, 1.0), gap=0.1e-3, endosteal_reaction=1e-3))


def test_dataset_transversal_tac(tmp_path):
    from wavesim.datasets import generate_dataset

    out = generate_dataset(tmp_path, 2, "ct", preset="antebrazo", seed=1, verbose=False, transverse_fraction=1.0,
                           fracture_prob=1.0)
    idx = json.loads((out / "index.json").read_text())
    assert idx["transverse_fraction"] == 1.0
    for r in idx["samples"]:
        assert r["view"] == "transverse" and r["present"] == 1 and r["meta"]["view"] == "transverse"
        assert r["fracture_kind"] in ("longitudinal/espiroidea", "intracortical", "contusion_osea", "estres")
        with np.load(out / r["file"]) as d:
            assert d["mask_present"].any() and str(d["view"]) == "transverse"


def test_muestra_transversal_de_ecografia():
    from wavesim.datasets.generate import generate_sample

    s = generate_sample(np.random.default_rng(4), "ultrasound", "antebrazo", fracture=True, view="transverse",
                        width=16e-3, fracture_kinds=("longitudinal/espiroidea",), only_visible=True)
    assert s["view"] == "transverse" and s["label"] == 1 and s["mask"].any()
    assert s["image"].shape == s["mask"].shape and np.isnan(s["displacement_mm"])
    cols = np.nonzero(s["mask"].any(axis=0))[0]
    assert s["x_mm"][cols].min() > -8 and s["x_mm"][cols].max() < 8


@pytest.mark.parametrize("kind", MIMIC_KINDS)
def test_imitador_transversal_local_con_mascara(kind):
    from wavesim.datasets.generate import auto_depth
    from wavesim.datasets.transverse import draw_ring_mimic, transverse_phantom
    from wavesim.phantoms import random_limb_spec

    spec = random_limb_spec(np.random.default_rng(3), "tibia", body="normal")
    m = draw_ring_mimic(np.random.default_rng(4), spec, None, (kind,))
    if kind == "callo_en_consolidacion":
        m = replace(m, residual_line=True)
    assert abs(m.angle_deg) <= 35.0
    args = (spec, None, 24e-3, auto_depth(spec), 0.1e-3, 5)
    a = transverse_phantom(*args, mimics=(m,))
    b = transverse_phantom(*args)
    assert "mimic" not in b.masks and b.meta.get("mimics") is None
    mask = a.masks["mimic"]
    changed = a.labels != b.labels
    assert mask.any() and (changed & mask).any() and a.meta["mimics"][0]["kind"] == kind
    # Todo lo que cambia está junto al imitador (en su arco, a pocos mm del hueso)
    zz, xx = np.nonzero(changed)
    zm, xm = np.nonzero(mask)
    assert abs(np.median(a.grid.x[xx]) - np.median(a.grid.x[xm])) < 6e-3
    tissues = _tissues(a.labels, mask)
    expected = {"foramen_nutricio": {"blood"}, "callo_remodelado": {"cortical_bone"},
                "callo_en_consolidacion": {"trabecular_bone", "epiphyseal_cartilage"},
                "insercion": {"cortical_bone"}}[kind]
    assert tissues & expected


@pytest.mark.parametrize("kind", ["rodete", "tallo_verde", "nino_que_empieza_a_andar", "hematoma_subperiostico"])
def test_fractura_pediatrica_transversal(kind):
    from wavesim.datasets import fracture_visible
    from wavesim.datasets.generate import auto_depth
    from wavesim.datasets.transverse import draw_ring_fracture, transverse_kinds, transverse_phantom
    from wavesim.phantoms import random_pediatric_spec

    assert kind in transverse_kinds(None, child=True) and kind not in transverse_kinds(None)
    assert "salter_harris_2" not in transverse_kinds(("salter_harris_2", kind))
    spec = random_pediatric_spec(np.random.default_rng(6), "radio_distal_pediatrico", age_range=(4.0, 10.0))
    fr = draw_ring_fracture(np.random.default_rng(7), (kind,))
    if kind == "tallo_verde":
        fr = replace(fr, angle_deg=10.0)
    args = (spec, None, 24e-3, auto_depth(spec), 0.1e-3, 5)
    a = transverse_phantom(spec, fr, *args[2:])
    b = transverse_phantom(*args)
    assert a.has_fracture and (a.labels != b.labels).any()
    if kind == "rodete":
        assert fr.buckle > 0 and fr.gap == 0 and not a.masks["hematoma"].any()
        assert fracture_visible(fr) == (abs(fr.angle_deg) <= 50 and fr.buckle >= 0.5e-3)
    if kind == "hematoma_subperiostico":
        assert (a.labels[a.masks["hematoma"]] == TISSUE_INDEX["hematoma"]).all()
        assert a.masks["hematoma"].sum() > 20 * a.masks["fracture"].sum()
    if kind == "tallo_verde":
        assert fracture_visible(fr) and not fracture_visible(replace(fr, angle_deg=190.0))


def test_transversal_adulto_sin_cambios():
    """Sin imitadores ni fracturas pediátricas la sección es la de antes (huella de las etiquetas)."""
    import hashlib

    from wavesim.phantoms import RingFracture, cross_section_limb

    ph = cross_section_limb("pierna", RingFracture(angle_deg=20.0), dx=0.25e-3, seed=1, realism="realista")
    h = hashlib.sha1(ph.labels.tobytes() + np.nan_to_num(ph.porosity, nan=-1).tobytes()).hexdigest()[:12]
    assert h == HASH_CROSS_PIERNA
