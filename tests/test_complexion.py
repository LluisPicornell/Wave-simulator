"""Complexiones del cuerpo entero: talla y grasa bajo la piel."""

import numpy as np
import pytest

from wavesim.core.morphology import grow
from wavesim.lang.session import Session
from wavesim.phantoms.body3d import body_phantom, region_organs
from wavesim.phantoms.build import ATLAS_HEIGHT, Build, add_breasts, reshape_fat, reshape_parts, stretch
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


@pytest.fixture(scope="module")
def whole():
    return body_phantom("cuerpo", dx=0.008)


@pytest.fixture(scope="module")
def fine_chest():
    return body_phantom("torax", dx=0.002)


def parts(phantom) -> tuple[float, float, float, float]:
    """Entrepierna, alto y ancho de la cabeza y ancho del tórax, en metros."""
    g, body = phantom.grid, phantom.organs != ORGAN_INDEX["outside"]
    there = np.nonzero(body.any(axis=(0, 1)))[0]
    foot, crown = float(g.x[there[0]]), float(g.x[there[-1]])
    middle = int(round((0.0 - g.y0) / g.dx))
    crotch = float(g.x[np.nonzero(body[:, middle, :].any(axis=0))[0][0]])
    high = body[:, :, g.x > crown - 0.11 * (crown - foot)]  # la parte de arriba de la cabeza
    wide = np.nonzero(high.any(axis=(0, 2)))[0]
    head = float(g.y[wide[-1]] - g.y[wide[0]])
    chest = phantom.organs == ORGAN_INDEX["lung"]
    side = np.nonzero(chest.any(axis=(0, 2)))[0]
    return crotch - foot, crown - crotch, head, float(g.y[side[-1]] - g.y[side[0]])


def test_las_piernas_y_la_cabeza_cambian_lo_suyo_y_dejan_el_tronco(whole):
    """«legs» mueve la entrepierna y «head», la cabeza; el tórax y el tronco se quedan como estaban."""
    leg, trunk, head, chest = parts(whole)
    for factor in (0.80, 1.15):
        other = parts(body_phantom("cuerpo", dx=0.008, build=Build(legs=factor)))
        assert other[0] == pytest.approx(leg * factor, rel=0.03)
        assert other[1] == pytest.approx(trunk, rel=0.02)
        assert other[2] == pytest.approx(head, rel=0.05) and other[3] == pytest.approx(chest, rel=0.02)
    for factor in (0.80, 1.25):
        other = parts(body_phantom("cuerpo", dx=0.008, build=Build(head=factor)))
        assert other[2] == pytest.approx(head * factor, rel=0.06)
        assert other[0] == pytest.approx(leg, rel=0.02) and other[3] == pytest.approx(chest, rel=0.02)


def test_la_estatura_que_se_pide_sale_entera_con_otras_proporciones():
    """Las proporciones reparten, y «height» sigue siendo la talla: un niño de 1.10 m mide 1.10 m."""
    child = body_phantom("cuerpo", dx=0.008, build=Build(height=1.10 / ATLAS_HEIGHT, width=0.65,
                                                         legs=0.80, head=1.18))
    assert stature(child) == pytest.approx(1.10, abs=0.02)
    leg, trunk, head, _ = parts(child)
    assert leg / (leg + trunk) < 0.42  # las piernas, menos parte de la estatura que en el adulto (45 %)
    assert head / (leg + trunk) > parts(body_phantom("cuerpo", dx=0.008))[2] / ATLAS_HEIGHT


def test_las_mamas_pesan_lo_que_se_pide_y_no_tocan_lo_de_dentro(fine_chest):
    """Lo que se añade son los kilos pedidos, mitad grasa y mitad glándula, y el tórax no cambia.

    En la celda del atlas, que es donde se ajusta el tamaño; con celdas más gruesas el bulto se redondea hacia fuera
    y la masa sale hasta un 10 % mayor.
    """
    base = fine_chest.organ_masses()
    for kilos in (0.5, 1.5):
        other = body_phantom("torax", dx=0.002, build=Build(breasts=kilos)).organ_masses()
        added = sum(other.values()) - sum(base.values())
        assert added == pytest.approx(kilos, rel=0.06)
        assert other["breast"] == pytest.approx(0.5 * added, rel=0.15)
        for organ in ("lung", "muscle", "cortical_bone", "heart"):
            assert other[organ] == pytest.approx(base[organ], rel=0.001)
    one = body_phantom("torax", dx=0.002, build=Build(breasts=1.0))
    sides = np.nonzero((one.organs == ORGAN_INDEX["breast"]).any(axis=(0, 2)))[0]
    assert one.grid.y[sides[0]] < 0.0 < one.grid.y[sides[-1]]  # una a cada lado


def test_las_proporciones_y_las_mamas_no_dejan_nada_al_aire():
    """En la malla del atlas, ni las proporciones ni las mamas dejan el músculo, el hueso o las vísceras al aire."""
    whole, chest = region_organs("cuerpo", "izquierda"), region_organs("torax", "izquierda")
    for build, (grid, organs) in ((Build(legs=0.85), whole), (Build(head=1.2), whole), (Build(breasts=1.0), chest)):
        if build.breasts:
            part, _ = add_breasts(organs, grid, build.breasts, ORGAN_INDEX)
        else:
            part, _ = reshape_parts(organs, grid, build, ORGAN_INDEX)
        air = part == ORGAN_INDEX["outside"]
        deep = ~air & (part != ORGAN_INDEX["skin"]) & (part != ORGAN_INDEX["fat"])
        assert not (deep & grow(air, 1)).any(), f"con {build} queda tejido al aire"


def test_proporciones_imposibles():
    for bad in (dict(legs=0.4), dict(head=2.5), dict(breasts=-1.0), dict(breasts=6.0)):
        with pytest.raises(ValueError):
            Build(**bad)
    with pytest.raises(ValueError, match="pulmón"):
        body_phantom("brazo", dx=0.008, build=Build(breasts=0.5))
    with pytest.raises(ValueError, match="entrepierna"):
        body_phantom("antebrazo", dx=0.008, build=Build(legs=0.9))


def test_las_proporciones_del_lenguaje_llegan_al_cuerpo():
    """«piernas», «cabeza» y «mamas» en «cuerpo_3d» hacen lo mismo que «Build», y sólo donde caben."""
    session = Session()
    session.run("""
cuerpo_3d atlas { region: torax, resolucion: 8 mm }
cuerpo_3d mujer { region: torax, resolucion: 8 mm, mamas: 900 g }
""")
    plain, woman = (session.names[k].volume for k in ("atlas", "mujer"))
    assert sum(woman.organ_masses().values()) - sum(plain.organ_masses().values()) == pytest.approx(0.9, rel=0.1)
    assert woman.meta["build"]["breasts"] == pytest.approx(0.9)
    for bad, says in (("cuerpo_3d x { region: brazo, mamas: 800 g }", "«mamas»"),
                      ("cuerpo_3d x { region: torax, piernas: 80 % }", "«piernas»"),
                      ("cuerpo_3d x { region: cabeza, cabeza: 120 % }", "«cabeza»")):
        errors = Session().check(bad + "\nmostrar x.tamano\n").errors
        assert any(says in e.message for e in errors), (bad, errors)
