"""Complexiones del cuerpo entero: talla y grasa bajo la piel."""

import numpy as np
import pytest

from wavesim.lang.session import Session
from wavesim.phantoms.body3d import body_phantom, region_organs
from wavesim.phantoms.build import ATLAS_HEIGHT, Build, reshape_fat, stretch
from wavesim.phantoms.organs import ORGAN_INDEX


def stature(phantom) -> float:
    """Lo que mide de pies a cabeza, en metros."""
    there = np.nonzero((phantom.organs != 0).any(axis=(0, 1)))[0]
    return float((there[-1] - there[0] + 1) * phantom.grid.dx)


@pytest.fixture(scope="module")
def chest():
    return body_phantom("torax", dx=0.006)


def test_la_talla_estira_el_cuerpo_entero_y_la_masa_va_con_el_volumen(chest):
    """«height» y «width» son el mismo cuerpo a otro tamaño: la masa va como height·width²."""
    base = sum(chest.organ_masses().values())
    for height, width in ((0.93, 1.0), (1.0, 1.08), (1.1, 1.05)):
        other = body_phantom("torax", dx=0.006, build=Build(height, width))
        assert sum(other.organ_masses().values()) == pytest.approx(base * height * width ** 2, rel=0.03)
        assert stature(other) == pytest.approx(stature(chest) * height, rel=0.02)
    whole = body_phantom("cuerpo", dx=0.01, build=Build(height=1600 / 1000 / ATLAS_HEIGHT))
    assert stature(whole) == pytest.approx(1.60, abs=0.02)


def test_la_grasa_se_pone_bajo_la_piel_y_no_toca_el_musculo_ni_el_hueso(chest):
    """La grasa crece o mengua con lo pedido; lo de debajo se queda como estaba."""
    masses = {mm: body_phantom("torax", dx=0.006, build=Build(fat=mm / 1000)).organ_masses()
              for mm in (-8, -4, 4, 12)}
    base = chest.organ_masses()
    fat = [masses[mm]["fat"] for mm in (-8, -4, 4, 12)]
    assert fat[0] < fat[1] < base["fat"] < fat[2] < fat[3]
    for mm, m in masses.items():
        # la malla crece al engordar, y la cortical, que es de una o dos celdas, cae entonces en otro sitio: su masa
        # medida se mueve un 3 % aunque el hueso sea el mismo
        for organ, margin in (("muscle", 0.02), ("lung", 0.02), ("heart", 0.02), ("cortical_bone", 0.05)):
            assert m[organ] == pytest.approx(base[organ], rel=margin), f"{organ} cambia con grasa {mm} mm"
        # la piel sigue siendo una capa fina: cambia con la superficie, no con la grasa
        assert m["skin"] == pytest.approx(base["skin"], rel=0.25)


def test_ninguna_complexion_deja_al_aire_lo_que_va_por_dentro():
    """En la malla del atlas, el músculo, el hueso y las vísceras nunca dan al aire: están bajo la piel o la grasa."""
    grid, organs = region_organs("brazo", "izquierda")
    for build in (None, Build(fat=-0.006), Build(fat=0.010), Build(0.93, 0.96), Build(1.08, 1.04, 0.004)):
        part, g = organs, grid
        if build is not None and (build.height != 1.0 or build.width != 1.0):
            part, g = stretch(part, g, build, ORGAN_INDEX)
        if build is not None and build.fat:
            part, g = reshape_fat(part, g, build.fat, ORGAN_INDEX)
        air = part == ORGAN_INDEX["outside"]
        touching = np.zeros(part.shape, dtype=bool)
        for axis in range(3):
            front, back = [slice(None)] * 3, [slice(None)] * 3
            front[axis], back[axis] = slice(1, None), slice(None, -1)
            touching[tuple(front)] |= air[tuple(back)]
            touching[tuple(back)] |= air[tuple(front)]
        deep = ~air & (part != ORGAN_INDEX["skin"]) & (part != ORGAN_INDEX["fat"])
        assert not (deep & touching).any(), f"con {build} queda tejido al aire"
        assert g.size == part.size


def test_complexiones_imposibles():
    for bad in (dict(height=0.4), dict(width=2.5), dict(fat=0.2), dict(height=3.0)):
        with pytest.raises(ValueError):
            Build(**bad)
    assert Build().plain and not Build(fat=0.001).plain
    assert Build(height=0.93).stature() == pytest.approx(0.93 * ATLAS_HEIGHT)


def test_la_complexion_del_lenguaje_llega_al_cuerpo():
    """«estatura», «anchura» y «grasa» en «cuerpo_3d» hacen lo mismo que «Build»."""
    session = Session()
    session.run("""
cuerpo_3d atlas { region: torax, resolucion: 8 mm }
cuerpo_3d gordo { region: torax, resolucion: 8 mm, grasa: 14 mm }
cuerpo_3d bajo { region: torax, resolucion: 8 mm, estatura: 1600 mm, anchura: 94 % }
""")
    atlas, fatter, shorter = (session.names[k].volume for k in ("atlas", "gordo", "bajo"))
    assert fatter.organ_masses()["fat"] > 1.5 * atlas.organ_masses()["fat"]
    assert fatter.organ_masses()["muscle"] == pytest.approx(atlas.organ_masses()["muscle"], rel=0.02)
    assert sum(shorter.organ_masses().values()) < 0.9 * sum(atlas.organ_masses().values())
    assert atlas.meta.get("build") is None and shorter.meta["build"]["width"] == pytest.approx(0.94)
