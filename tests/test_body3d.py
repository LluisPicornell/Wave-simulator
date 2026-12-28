"""Cuerpo entero en 3D (``phantoms.body3d``)."""

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.core.morphology import distance_inside
from wavesim.datasets.bodyparts3d import save_atlas
from wavesim.materials import TISSUES
from wavesim.phantoms import TISSUE_INDEX
from wavesim.phantoms.body3d import (LONG_BONES, REGIONS, BodyFracture, body_phantom, coronal_slice, limb_cells,
                                     load_atlas, resample_labels)
from wavesim.phantoms.organs import ORGAN_INDEX, ORGANS

#: Hombre de referencia de la ICRP (publicación 89, sin la sangre de los órganos): masa en kg y margen que se acepta
#: aquí. Los órganos de una persona concreta se apartan con facilidad un 30 %; las paredes del tubo digestivo y el
#: páncreas de BodyParts3D son pequeños.
REFERENCE = {"skin": (3.3, 0.2), "fat": (18.2, 0.2), "muscle": (29.0, 0.15), "liver": (1.8, 0.2), "lung": (1.2, 0.5),
             "spleen": (0.15, 0.3), "kidney": (0.31, 0.4), "heart": (0.33, 0.4), "stomach": (0.15, 0.2),
             "thyroid": (0.02, 0.2), "adrenal": (0.014, 0.3), "prostate": (0.017, 0.3)}


@pytest.fixture(scope="module")
def body():
    return body_phantom()


def test_every_organ_has_a_tissue_and_is_in_the_atlas(body):
    assert {o.tissue for o in ORGANS} <= set(TISSUES)
    assert len(ORGAN_INDEX) == len(ORGANS)
    assert set(body.present_organs()) == {o.key for o in ORGANS if o.in_atlas} - {"outside"}


def test_height_and_mass_are_those_of_an_adult(body):
    x = body.grid.x[np.nonzero(body.organs.any(axis=(0, 1)))[0]]
    assert 1.70 < np.ptp(x) < 1.75
    assert sum(body.organ_masses().values()) == pytest.approx(73.0, rel=0.05)


@pytest.mark.parametrize("organ", REFERENCE)
def test_organ_mass_against_the_reference_man(body, organ):
    mass, margin = REFERENCE[organ]
    assert body.organ_masses()[organ] == pytest.approx(mass, rel=margin)


def test_limb_muscle_starts_under_the_skin_and_its_fat(body):
    """A 8-10 mm de la superficie (2 de piel y 6 de grasa, lo medido en hombres) ya manda el músculo."""
    inside = ~body.organ_mask("outside")
    limbs, depth = limb_cells(body.grid, inside), distance_inside(inside, 8)
    for name, (low, high) in {"antebrazo": (0.95, 1.10), "brazo": (1.18, 1.30), "muslo": (0.50, 0.75),
                              "pierna": (0.20, 0.38)}.items():
        part = limbs & (body.grid.x > low) & (body.grid.x < high)
        muscle = [np.mean(body.organs[part & (depth == n)] == ORGAN_INDEX["muscle"]) for n in (2, 5)]
        assert muscle[0] < 0.2 and muscle[1] > 0.5, name


def test_brain_mass(body):
    m = body.organ_masses()
    assert sum(m[k] for k in ("gray_matter", "white_matter", "cerebellum", "brainstem")) == pytest.approx(1.45, rel=0.1)


def test_anatomy_is_where_it_should_be(body):
    g = body.grid

    def center(*organs):
        k, j, i = np.nonzero(body.organ_mask(*organs))
        return g.x[i].mean(), g.y[j].mean(), g.z[k].mean()

    assert center("liver")[1] < -0.02 < 0.02 < center("spleen")[1]  # hígado a la derecha, bazo a la izquierda
    assert center("heart", "heart_blood")[1] > 0.0
    assert center("brainstem")[0] > center("thyroid")[0] > center("heart")[0] > center("urine")[0]
    assert center("eye")[2] < center("cerebellum")[2]  # los ojos delante
    # la piel envuelve al cuerpo: aparte de los ojos, que están abiertos, ningún otro órgano toca el aire de fuera
    outside = body.organs == ORGAN_INDEX["outside"]
    inner = ~outside & ~body.organ_mask("skin", "eye")
    for axis in range(3):
        a, b = (np.moveaxis(m, axis, 0) for m in (outside, inner))
        assert not (a[1:] & b[:-1]).any() and not (a[:-1] & b[1:]).any()


def test_spinal_cord_runs_inside_the_canal(body):
    cord = body.organ_mask("spinal_cord")
    length = np.count_nonzero(cord.any(axis=(0, 1))) * body.grid.dx
    assert 0.40 < length < 0.55  # 45 cm en el adulto
    ring = np.zeros_like(cord)
    ring[:, 1:-1] = cord[:, 2:] | cord[:, :-2]
    around = body.organs[ring & ~cord]
    assert np.isin(around, [ORGAN_INDEX[k] for k in ("csf", "brainstem")]).mean() > 0.6


@pytest.mark.parametrize("region", [r for r in REGIONS if r != "cuerpo"])
def test_regions_and_sides(region):
    left = body_phantom(region)
    assert left.organ_mask("skin").any() and left.organ_mask("cortical_bone").any()
    if REGIONS[region].paired:
        right = body_phantom(region, side="derecha")
        assert left.grid.y.mean() == pytest.approx(-right.grid.y.mean(), abs=0.01)
        assert right.organ_volumes()["muscle"] == pytest.approx(left.organ_volumes()["muscle"], rel=0.1)


def test_arm_comes_without_the_trunk():
    arm = body_phantom("antebrazo")
    assert set(arm.present_organs()) <= {"skin", "fat", "muscle", "cortical_bone", "spongiosa", "marrow", "artery",
                                         "vein", "ligament", "nerve"}


def test_finer_cells_keep_the_volumes_and_the_labels():
    coarse, fine = body_phantom("mano"), body_phantom("mano", dx=1e-3)
    assert fine.grid.dx == 1e-3
    assert set(np.unique(fine.organs)) <= set(np.unique(coarse.organs))
    for organ in ("muscle", "fat", "spongiosa"):
        assert fine.organ_volumes()[organ] == pytest.approx(coarse.organ_volumes()[organ], rel=0.12)


def test_resampling_a_plane_keeps_it_in_place():
    g = Grid3D(20, 8, 8, 2e-3)
    labels = np.zeros(g.shape, np.uint8)
    labels[:, :, 10:] = 3
    new = Grid3D(80, 8, 8, 0.5e-3, -0.75e-3)  # los mismos bordes que ``g``, como hace ``body_phantom``
    out = resample_labels(labels, g, new)
    assert np.array_equal(out[0, 0] == 3, new.x > 0.5 * (g.x[9] + g.x[10]))


def test_refining_turns_stairs_into_a_slope():
    """Piel, grasa y músculo con una pendiente de 1:6: en celdas de 2 mm son peldaños de 12 mm de largo."""
    g = Grid3D(60, 10, 40, 2e-3)
    skin_at = 10e-3 + g.x / 6
    below = g.z[:, None, None] - np.broadcast_to(skin_at, (10, 60))
    labels = np.select([below < 0, below < 2e-3, below < 14e-3], [ORGAN_INDEX[k] for k in ("outside", "skin", "fat")],
                       ORGAN_INDEX["muscle"]).astype(np.uint8)
    new = Grid3D(320, 1, 320, 0.25e-3, 20e-3, 9e-3, 0.0)  # lejos de los extremos
    out = resample_labels(labels, g, new)[:, 0]
    slope = 10e-3 + new.x / 6

    def errors(organ):
        first = new.z[0] + new.dx * ((out == ORGAN_INDEX[organ]).argmax(axis=0) - 0.5)
        return first - slope

    skin, fat, muscle = (errors(k) for k in ("skin", "fat", "muscle"))
    assert max(skin.std(), fat.std()) < 0.25e-3 and muscle.std() < 0.45e-3  # la escalera sin suavizar: 0.58 mm
    assert (fat - skin).mean() == pytest.approx(2e-3, abs=0.2e-3)
    assert (muscle - fat).mean() == pytest.approx(12e-3, abs=0.1e-3)


def test_refining_keeps_vessels_and_thin_walls():
    """Lo que mide una o dos celdas no se puede suavizar sin borrarlo: un vaso en el músculo y la pared de la vejiga."""
    g = Grid3D(40, 40, 40, 2e-3)
    y, z, x = g.y[:, None] - 0.039, g.z[:, None, None] - 0.039, g.x - 0.039
    labels = np.full(g.shape, ORGAN_INDEX["muscle"], np.uint8)
    ball = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    labels[ball < 16e-3], labels[ball < 13e-3] = ORGAN_INDEX["bladder"], ORGAN_INDEX["urine"]
    labels[4:6, 4:6] = ORGAN_INDEX["artery"]
    new = Grid3D(160, 160, 160, 0.5e-3, -0.75e-3, -0.75e-3, -0.75e-3)
    before, after = (np.bincount(a.ravel(), minlength=64) * h.dx ** 3
                     for a, h in ((labels, g), (resample_labels(labels, g, new), new)))
    for organ, change in (("bladder", 0.05), ("urine", 0.02), ("artery", 0.15)):
        assert after[ORGAN_INDEX[organ]] == pytest.approx(before[ORGAN_INDEX[organ]], rel=change), organ


@pytest.mark.parametrize("bone", LONG_BONES)
def test_fractures_cut_the_bone(bone):
    region = {"femur": "muslo", "humero": "brazo", "radio": "antebrazo", "cubito": "antebrazo", "clavicula": "hombro"}
    fr = BodyFracture(bone, 0.5, 4e-3, 20.0, "derecha")
    ph = body_phantom(region.get(bone, "pierna"), side="derecha", fracture=fr)
    cut = ph.fracture_mask
    assert cut.any() and ph.meta["label"] == 1
    assert (ph.labels[cut] == TISSUE_INDEX["hematoma"]).all()
    center, normal = fr.plane()
    k, j, i = np.nonzero(cut)
    points = np.stack([ph.grid.x[i], ph.grid.y[j], ph.grid.z[k]], axis=1) - center
    assert np.abs(points @ normal).max() <= 2e-3 + 1e-9
    assert np.linalg.norm(points, axis=1).max() < 0.04


def test_slices_are_2d_phantoms():
    ph = body_phantom("muslo")
    axial = ph.slice_x(0.68)
    assert axial.meta["view"] == "cross_section" and "cortical_bone" in axial.present_tissues()
    assert coronal_slice(ph, 0.153).labels.shape == (ph.grid.ny, ph.grid.nx)


def test_gel_instead_of_air():
    assert "air" not in body_phantom("pierna", background="water").present_tissues()


def test_errors():
    with pytest.raises(ValueError, match="región desconocida"):
        body_phantom("cola")
    with pytest.raises(ValueError, match="lado desconocido"):
        body_phantom("mano", side="izquierdo")
    with pytest.raises(ValueError, match="fuera de la región"):
        body_phantom("mano", fracture=BodyFracture("femur"))
    with pytest.raises(ValueError, match="hueso desconocido"):
        BodyFracture("costilla")
    with pytest.raises(KeyError, match="órgano desconocido"):
        body_phantom("mano").organ_mask("branquias")


def test_custom_atlas_round_trip(tmp_path):
    g = Grid3D(12, 10, 8, 1e-3, 0.1, -0.005, 0.0)
    organs = np.random.default_rng(1).integers(0, len(ORGANS), g.shape).astype(np.uint8)
    save_atlas(tmp_path / "a.npz", g, organs)
    grid, back = load_atlas(tmp_path / "a.npz")
    assert np.array_equal(back, organs) and np.allclose(grid.x, g.x) and grid.shape == g.shape
