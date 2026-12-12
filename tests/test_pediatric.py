"""Fantomas pediátricos: el adulto no cambia, geometría por edad, fisis, máscaras de las fracturas infantiles."""

from dataclasses import replace

import numpy as np
import pytest

from wavesim.datasets import fracture_visible
from wavesim.datasets.generate import generate_sample, physis_in_view
from wavesim.materials import porous
from wavesim.phantoms import (
    PEDIATRIC_FRACTURE_KINDS, PRESETS, Fracture, longitudinal_limb, pediatric_spec, random_pediatric_fracture,
    random_pediatric_spec,
)
from wavesim.phantoms import pediatric as ped
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.ultrasound.medium import elastic_medium

AGES = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)


def _child(age=7.0, preset="radio_distal_pediatrico", **kw):
    return pediatric_spec(preset, age, "F", **kw)


def _phantom(spec, fr=None, realism=None, dx=0.1e-3):
    return longitudinal_limb(spec, fr, width=30e-3, depth=24e-3, dx=dx, seed=2, realism=realism)


# --------------------------------------------------------------------------
# El adulto no cambia
# --------------------------------------------------------------------------
def test_mineralizacion_uno_deja_el_medio_efectivo_identico():
    assert porous.mineralization_factors(1.0) == (1.0, 1.0)
    phi = np.linspace(0, 1, 33)
    for tissue in porous.POROUS_TISSUES:
        a = porous.acoustic_effective(tissue, phi, 3e6)
        b = porous.acoustic_effective(tissue, phi, 3e6, mineralization=1.0)
        for f in ("rho", "c_p", "c_s", "alpha_p", "alpha_s"):
            np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


@pytest.mark.parametrize("realism", [None, "realista"])
def test_adulto_bit_a_bit(realism):
    """Un adulto (sin fisis, mineralización 1, sin periostio explícito) da el mismo fantoma y el mismo medio."""
    spec = PRESETS["tibia_metafisis"]
    assert spec.physis is None and spec.mineralization == 1.0 and spec.periosteum == 0.0
    fr = Fracture(kind="oblicua", angle_deg=30.0)
    ph = longitudinal_limb(spec, fr, width=16e-3, depth=20e-3, dx=0.1e-3, seed=4, realism=realism)
    explicit = replace(spec, physis=None, mineralization=1.0, periosteum=0.0, porosity_scale=1.0)
    ph2 = longitudinal_limb(explicit, fr, width=16e-3, depth=20e-3, dx=0.1e-3, seed=4, realism=realism)
    np.testing.assert_array_equal(ph.labels, ph2.labels)
    assert ph.mineralization == 1.0
    assert not np.isin(ph.labels, [TISSUE_INDEX["physis"], TISSUE_INDEX["epiphyseal_cartilage"]]).any()
    assert "age" not in ph.meta
    m1 = elastic_medium(ph, 3e6)
    m2 = elastic_medium(Phantom(ph.grid, ph.labels, ph.masks, ph.heterogeneity, ph.meta, ph.porosity, ph.pore_fill,
                                1.0), 3e6)
    for f in ("rho", "cp", "cs", "tau_p", "tau_s"):
        np.testing.assert_array_equal(getattr(m1, f), getattr(m2, f))


def test_matriz_infantil_mas_lenta_y_ligera():
    adult = porous.acoustic_effective("cortical_bone", [0.05], 3e6)
    child = porous.acoustic_effective("cortical_bone", [0.05], 3e6, mineralization=ped.mineralization(6.0))
    assert child.c_p[0] < 0.95 * adult.c_p[0] and child.rho[0] < adult.rho[0]
    # en el modo básico (sin mapa de porosidad) la cortical del niño también toma la matriz infantil
    ph = _phantom(_child(6.0))
    med = elastic_medium(ph, 3e6)
    cort = ph.labels == TISSUE_INDEX["cortical_bone"]
    assert med.cp[cort].max() < 0.95 * 3500.0
    assert np.all(med.cs[cort] > 0)


# --------------------------------------------------------------------------
# Geometría por edad
# --------------------------------------------------------------------------
def test_geometria_monotona_con_la_edad():
    specs = [_child(a) for a in AGES]
    outer = [s.cortex + s.medulla + s.cortex for s in specs]
    for seq in (outer, [s.cortex for s in specs], [s.muscle for s in specs], [s.fat for s in specs],
                [s.physis.epiphysis_length for s in specs], [s.physis.nucleus for s in specs],
                [s.mineralization for s in specs]):
        assert np.all(np.diff(seq) >= 0)
    for seq in ([s.periosteum for s in specs], [s.physis.thickness for s in specs],
                [s.porosity_scale for s in specs]):
        assert np.all(np.diff(seq) <= 0)
    assert specs[0].physis.nucleus == 0.0 and specs[-1].physis.nucleus > 0.5  # lactante: epífisis sin núcleo
    assert 0.5e-3 <= specs[-1].periosteum < specs[0].periosteum <= 2e-3
    # la fisis se cierra: radio distal ~15 años en niñas y ~17 en niños
    assert pediatric_spec("radio_distal_pediatrico", 15.5, "F").physis is None
    assert pediatric_spec("radio_distal_pediatrico", 15.5, "M").physis is not None


def test_fisis_epifisis_y_nucleo_en_el_fantoma():
    t = TISSUE_INDEX
    for realism in (None, "realista"):
        ph = _phantom(_child(7.0), realism=realism)
        assert ph.mineralization == pytest.approx(ped.mineralization(7.0))
        phys = ph.labels == t["physis"]
        assert phys.any() and (ph.labels == t["epiphyseal_cartilage"]).any()
        cols = np.nonzero(phys.any(axis=0))[0]
        xs = ph.grid.x[cols]
        assert abs(xs.mean() - ph.meta["physis_x"]) < 1e-3 and np.ptp(xs) < 3.5e-3  # banda de 1-3 mm ondulada
        # núcleo de osificación: hueso dentro de la epífisis, más allá de la fisis
        epi_side = ph.grid.x[None, :] > ph.meta["physis_x"] + 1e-3
        assert (np.isin(ph.labels, [t["cortical_bone"], t["trabecular_bone"]]) & epi_side).any()
        assert (ph.labels == t["periosteum"]).any()
    infant = _phantom(_child(0.5))
    epi_side = infant.grid.x[None, :] > infant.meta["physis_x"] + 1e-3
    assert not (np.isin(infant.labels, [t["cortical_bone"], t["trabecular_bone"]]) & epi_side).any()


# --------------------------------------------------------------------------
# Fracturas pediátricas
# --------------------------------------------------------------------------
@pytest.mark.parametrize("kind", PEDIATRIC_FRACTURE_KINDS)
def test_mascara_de_cada_tipo_no_vacia_y_en_su_sitio(kind):
    t = TISSUE_INDEX
    toddler = kind == "nino_que_empieza_a_andar"
    spec = _child(2.0, "tibia_distal_pediatrica") if toddler else _child(7.0)
    fr = replace(random_pediatric_fracture(np.random.default_rng(5), kind, physis=spec.physis, x_range=8e-3),
                 min_gap_cells=1.0)
    ph = _phantom(spec, fr)
    healthy = _phantom(spec)
    m = ph.fracture_mask
    assert m.any() and not healthy.has_fracture
    xs = ph.grid.x[np.nonzero(m)[1]]
    reach = fr.sh_extent + 3e-3 if fr.salter_harris else max(fr.buckle_length, 0.3 * fr.bow_length, 4e-3)
    assert abs(xs.mean() - fr.position) < reach
    # la máscara está en el hueso o en la fisis (rellena de hematoma donde se abre)
    bone_like = np.isin(ph.labels, [t[k] for k in ("cortical_bone", "trabecular_bone", "marrow", "physis",
                                                    "epiphyseal_cartilage", "hematoma")])
    assert bone_like[m].mean() > 0.95
    if fr.salter_harris:
        assert np.abs(xs - spec.physis.position).min() < 1e-3  # la separación pasa por la fisis
    if fr.subperiosteal > 0:
        hem = ph.masks["hematoma"]
        assert hem.any()
        # por encima del hueso (periostio elevado): en el gemelo sano esas celdas son partes blandas
        soft = np.isin(healthy.labels[hem], [t[k] for k in ("muscle", "fat", "fascia", "periosteum")])
        assert soft.mean() > 0.5


def test_rodete_y_deformacion_plastica_sin_grieta():
    spec = _child(7.0)
    for kind in ("rodete", "deformacion_plastica"):
        fr = random_pediatric_fracture(np.random.default_rng(1), kind, physis=spec.physis)
        ph = _phantom(spec, fr)
        assert fr.gap == 0 and not (ph.labels == TISSUE_INDEX["hematoma"]).any()
        assert np.all(ph.labels[ph.fracture_mask] == TISSUE_INDEX["cortical_bone"])
    # el rodete sube la superficie del hueso sobre su gemelo sano
    fr = replace(random_pediatric_fracture(np.random.default_rng(1), "rodete", physis=spec.physis), buckle=1.5e-3)
    a, b = _phantom(spec, fr), _phantom(spec)
    col = int(np.argmin(np.abs(a.grid.x - fr.position)))
    bone = [TISSUE_INDEX[k] for k in ("cortical_bone",)]
    top = [np.argmax(np.isin(p.labels[:, col], bone)) for p in (a, b)]
    assert (top[1] - top[0]) * a.grid.dx == pytest.approx(1.5e-3, abs=0.3e-3)


def test_salter_harris_sin_fisis_falla():
    with pytest.raises(ValueError):
        random_pediatric_fracture(np.random.default_rng(0), "salter_harris_2")
    adult = PRESETS["antebrazo"]
    with pytest.raises(ValueError):
        longitudinal_limb(adult, Fracture(kind="salter_harris_1", salter_harris=1), width=10e-3, dx=0.2e-3)


def test_criterio_de_visibilidad_pediatrico():
    rng = np.random.default_rng(0)
    spec = _child(8.0)

    def vis(kind, **kw):
        return fracture_visible(replace(random_pediatric_fracture(rng, kind, physis=spec.physis), **kw))

    assert vis("rodete") and vis("salter_harris_2") and vis("hematoma_subperiostico", subperiosteal=2e-3)
    assert not vis("hematoma_subperiostico", subperiosteal=0.8e-3)  # umbral medido: 1 mm
    assert vis("nino_que_empieza_a_andar", gap=0.2e-3) and not vis("nino_que_empieza_a_andar", gap=0.1e-3,
                                                                    subperiosteal=0.0)
    assert not vis("salter_harris_5", subperiosteal=0.0)
    assert not vis("deformacion_plastica", bow=2.5e-3)
    assert not vis("salter_harris_1", physis_widening=0.1e-3, epiphysis_shift=0.0, subperiosteal=0.0)
    assert vis("tallo_verde", bow=1e-3, span=(0.0, 1.2))
    assert not vis("tallo_verde", bow=-1e-3, span=(2.0, 3.0), subperiosteal=0.0)
    assert fracture_visible(random_pediatric_fracture(rng, "salter_harris_5", physis=spec.physis), "ct")


def test_muestra_pediatrica_del_generador():
    s = generate_sample(np.random.default_rng(3), "ct", fracture=False, body="nino", width=16e-3,
                        age_range=(5.0, 9.0), n_angles=60)
    assert 5.0 <= s["age"] <= 9.0 and s["label"] == 0
    assert s["meta"]["physis_x"] is not None and s["physis_in_view"] == 1  # la fisis normal, en un negativo
    adult = generate_sample(np.random.default_rng(3), "ct", fracture=False, width=16e-3, n_angles=60)
    assert np.isnan(adult["age"]) and adult["physis_in_view"] == 0
    rng = np.random.default_rng(1)
    spec = random_pediatric_spec(rng, "tibia_proximal_pediatrica", age_range=(3.0, 4.0))
    ph = _phantom(spec)
    assert physis_in_view(ph, ph.grid.x, ph.grid.z)
