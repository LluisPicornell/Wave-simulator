"""Complexiones del cuerpo entero: talla, grasa, proporciones y personas de referencia."""

from functools import lru_cache

import numpy as np
import pytest

from wavesim.core.morphology import grow
from wavesim.lang.session import Session
from wavesim.phantoms.body3d import body_phantom, limb_cells, load_atlas, region_organs
from wavesim.phantoms.build import (ATLAS_HEIGHT, ORGAN_GROUPS, Build, add_breasts, person_build, reshape_fat,
                                    reshape_parts, stretch)
from wavesim.phantoms.icrp89 import person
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
    for bad in (dict(height=0.2), dict(width=2.5), dict(fat=0.2), dict(height=3.0)):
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
    for bad in (dict(legs=0.2), dict(head=2.5), dict(breasts=-1.0), dict(breasts=6.0)):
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


def test_la_persona_de_referencia_sale_de_la_tabla_y_entre_edades_se_interpola():
    man, woman = person(), person(sex="mujer")
    assert (man.height, man.mass, woman.height, woman.mass) == pytest.approx((1.76, 73.0, 1.63, 60.0))
    assert person(7.5).height == pytest.approx(0.5 * (1.09 + 1.38))
    assert person(80.0).organs == man.organs
    assert "testis" in man.organs and not {"uterus", "ovary", "breast"} & set(man.organs)
    assert {"uterus", "ovary", "breast"} <= set(woman.organs) and "testis" not in woman.organs
    for bad in (dict(sex="otro"), dict(age=-1.0)):
        with pytest.raises(ValueError):
            person(**bad)


def built(age: float, sex: str) -> Build:
    grid, atlas = load_atlas()
    return person_build(person(age, sex), atlas, grid)


@pytest.fixture(scope="module")
def reference():
    """Cuerpo entero de una persona de referencia; cada uno se hace una sola vez."""
    return lru_cache(maxsize=None)(lambda age, sex: body_phantom("cuerpo", build=built(age, sex)))


@pytest.mark.parametrize("age, sex", [(0.0, "hombre"), (5.0, "mujer"), (20.0, "mujer"), (20.0, "hombre")])
def test_el_cuerpo_de_referencia_mide_pesa_y_tiene_los_organos_de_la_tabla(reference, age, sex):
    who, body = person(age, sex), reference(age, sex)
    assert stature(body) == pytest.approx(who.height, abs=0.01)
    masses = body.organ_masses()
    assert sum(masses.values()) == pytest.approx(who.mass, rel=0.02)
    for key, kilos in who.organs.items():
        if key == "breast":
            continue  # la etiqueta «breast» es sólo la glándula; el total se comprueba con las mamas
        got = sum(masses.get(k, 0.0) for k in ORGAN_GROUPS.get(key, (key,)))
        # el encéfalo del recién nacido no cabe entero en su cabeza: se queda sin líquido donde crecer
        assert got == pytest.approx(kilos, rel=0.08 if (key, age) == ("brain", 0.0) else 0.03), key
    air = body.organs == ORGAN_INDEX["outside"]
    deep = ~air & (body.organs != ORGAN_INDEX["skin"]) & (body.organs != ORGAN_INDEX["fat"])
    assert not (deep & grow(air, 1)).any(), "queda tejido al aire"


def test_la_mujer_no_tiene_genitales_de_hombre_y_si_utero_ovarios_y_mamas(reference):
    body = reference(20.0, "mujer")
    there = set(body.present_organs())
    assert {"uterus", "ovary", "breast"} <= there and not {"penis", "testis", "prostate"} & there
    uterus, bladder = (np.argwhere(body.organ_mask(k)).mean(axis=0) for k in ("uterus", "bladder"))  # (z, y, x)
    assert abs(body.grid.y[int(round(uterus[1]))]) < 0.01  # en la línea media
    assert uterus[0] > bladder[0]  # detrás de la vejiga


def test_las_regiones_de_un_nino_son_las_suyas():
    """La cabeza de un niño es más pequeña que la de un adulto y lleva su encéfalo entero."""
    adult = body_phantom("cabeza", dx=0.004)
    child = body_phantom("cabeza", dx=0.004, build=built(5.0, "hombre"))
    assert child.grid.nx < 0.95 * adult.grid.nx and child.grid.ny < adult.grid.ny
    brain = sum(child.organ_masses().get(k, 0.0) for k in ORGAN_GROUPS["brain"])
    assert brain == pytest.approx(person(5.0).organs["brain"], rel=0.05)


def test_la_edad_y_el_sexo_del_lenguaje_llegan_al_cuerpo():
    session = Session()
    session.run("""
cuerpo_3d nina { edad: 5, sexo: mujer, resolucion: 8 mm }
cuerpo_3d alta { sexo: mujer, estatura: 1750 mm, resolucion: 8 mm }
cuerpo_3d roto {
  edad: 5, region: pierna
  fractura_3d { hueso: tibia, hueco: 6 mm }
}
mostrar alta.utero
""")
    nina, alta, roto = (session.names[k] for k in ("nina", "alta", "roto"))
    assert stature(nina.volume) == pytest.approx(1.09, abs=0.02)
    assert stature(alta.volume) == pytest.approx(1.75, abs=0.02)
    assert nina.volume.meta["build"]["female"] and "penis" not in nina.volume.present_organs()
    assert roto.volume.masks["fracture"].sum() > 20  # la fractura va al hueso del niño, no a donde el del adulto
    for bad, says in (("cuerpo_3d x { edad: 130 }", "«edad»"), ("cuerpo_3d x { sexo: otro }", "«sexo»")):
        errors = Session().check(bad + "\nmostrar x.tamano\n").errors
        assert any(says in e.message for e in errors), (bad, errors)


def test_los_cortes_y_los_puntos_de_un_organo_siguen_al_cuerpo_con_su_complexion():
    """Un corte o un «cuerpo.higado» salen del cuerpo ya deformado, no del atlas."""
    session = Session()
    session.run("""
cuerpo_3d alto { region: cabeza, estatura: 2200 mm }
cuerpo_3d normal { region: cabeza }
seccion corte { cuerpo: alto, plano: sagital }
seccion referencia { cuerpo: normal, plano: sagital }
""")
    tall, plain = (session.names[k] for k in ("alto", "normal"))
    assert session.names["corte"].depth == pytest.approx(session.names["referencia"].depth, rel=0.05)
    assert session.names["corte"].width > 1.15 * session.names["referencia"].width
    point = [v.value for v in tall.get("cerebelo")]
    where = [int(round((v - a[0]) / tall.native.dx)) for v, a in
             zip(point, (tall.native.x, tall.native.y, tall.native.z))]
    assert tall.organs[tuple(where[::-1])] == ORGAN_INDEX["cerebellum"]
    assert point[0] > plain.get("cerebelo")[0].value  # está más arriba, como la cabeza


def test_los_brazos_y_las_piernas_de_un_nino_se_separan_del_tronco_por_su_sitio():
    """La entrepierna y la anchura que se usan para los límites de brazos y piernas son las suyas."""
    session = Session()
    session.run("cuerpo_3d nino { edad: 5, resolucion: 6 mm }")
    child = session.names["nino"]
    marks = child.limb_marks()
    assert 0.40 < marks["crotch"] < 0.55 and marks["wide"] == pytest.approx(0.63, abs=0.03)
    ph = child.volume
    solid = ~ph.mask("air")
    limbs = limb_cells(ph.grid, solid, **marks)
    share = {k: float(limbs[ph.organ_mask(k)].mean()) for k in ("liver", "lung", "bladder")}
    assert max(share.values()) < 0.02, share  # las vísceras son del tronco
    hands = np.abs(ph.grid.y) > 0.15  # lo de más afuera son los brazos
    assert limbs[:, hands, :][solid[:, hands, :]].mean() > 0.95


@pytest.mark.parametrize("extra", ("estatura: 1500 mm", "estatura: 1900 mm", "edad: 5"))
def test_la_fractura_sigue_al_hueso_cuando_el_cuerpo_cambia_de_talla(extra):
    """Una fractura al 40 % de la tibia cae a la misma parte de la pierna, mida lo que mida."""
    session = Session()
    session.run(f"""
cuerpo_3d atlas {{ region: pierna, fractura_3d {{ hueso: tibia, posicion: 40 %, hueco: 6 mm }} }}
cuerpo_3d otro {{ region: pierna, {extra}, fractura_3d {{ hueso: tibia, posicion: 40 %, hueco: 6 mm }} }}
""")

    def along(name: str) -> float:
        """Altura de la fractura en parte del largo de la pierna."""
        ph = session.names[name].volume
        leg = ph.grid.x[np.nonzero((ph.organs != 0).any(axis=(0, 1)))[0]]
        crack = ph.grid.x[np.nonzero(ph.masks["fracture"].any(axis=(0, 1)))[0]]
        return float((crack.mean() - leg[0]) / (leg[-1] - leg[0]))

    assert along("otro") == pytest.approx(along("atlas"), abs=0.02)
