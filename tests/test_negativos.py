"""Negativos difíciles (imitadores de fractura) y vistas transversales del generador de datasets."""

from dataclasses import replace

import numpy as np
import pytest

from wavesim.phantoms import (MIMIC_KINDS, TISSUE_INDEX, Fracture, Mimic, longitudinal_limb, random_mimic)

DX = 0.06e-3
KW = dict(width=24e-3, depth=12e-3, dx=DX, seed=3)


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
                "callo_en_consolidacion": {"trabecular_bone", "cartilage"}, "insercion": {"tendon"}}[kind]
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
