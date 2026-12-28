"""El cuerpo en tres dimensiones, sus cortes y la dosis, desde el lenguaje de escenas."""

import base64
from importlib.util import find_spec

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.lang import SceneError, Session, simulations
from wavesim.lang.values import Family, Image, Volume
from wavesim.lang.views import save_views
from wavesim.lang.volumes import ORGAN_NAMES
from wavesim.particles import NUCLIDES, spread_out_peak
from wavesim.phantoms.organs import ORGAN_INDEX
from wavesim.phantoms.phantom import TISSUE_INDEX

ARM = "cuerpo_3d brazo { region: antebrazo, resolucion: 4 mm }\n"
BELLY = ("cuerpo_3d vientre { region: abdomen, resolucion: 5 mm\n"
         "  esfera tumor { centro: [1080, -60, 120] mm, radio: 20 mm, material: glandula } }\n")


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    s = Session(tmp_path_factory.mktemp("cuerpo3d"))
    s.events = []
    s.emit = lambda kind, data: s.events.append((kind, data))
    return s


def value(session, code: str) -> float:
    """Valor en SI de una expresión."""
    session.run_line(f"sea medido = {code}")
    v = session.names["medido"]
    return getattr(v, "value", v)


def center_of(mask: np.ndarray, x: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    j, i = np.nonzero(mask)
    return float(x[i].mean()), float(z[j].mean())


# --------------------------------------------------------------------------
# Cuerpo
# --------------------------------------------------------------------------
def test_body_draws_what_it_is_told(session):
    session.run(BELLY)
    body = session.names["vientre"]
    ph, g = body.volume, body.volume.grid
    lump = ph.masks["tumor"]
    assert lump.sum() * g.dx**3 == pytest.approx(4 / 3 * np.pi * 0.02**3, rel=0.05)
    k, j, i = (int(round(v.mean())) for v in np.nonzero(lump))
    assert (g.x[i], g.y[j], g.z[k]) == pytest.approx((1.080, -0.060, 0.120), abs=g.dx)
    assert np.all(ph.labels[lump] == TISSUE_INDEX["gland"])
    assert body.region_names()[0] == "tumor" and "higado" in body.region_names()
    assert "corazon" not in body.region_names()


def test_un_cilindro_hueco_es_un_tubo(session):
    session.run("cuerpo_3d tripa { region: abdomen, resolucion: 4 mm\n"
                "  cilindro diana { desde: [1060, 0, 170] mm, hasta: [1100, 0, 170] mm, radio: 24 mm, hueco: 12 mm,\n"
                "                    material: glandula } }")
    ph = session.names["tripa"].volume
    ring, cell = ph.masks["diana"], ph.grid.dx
    assert ring.sum() * cell ** 3 == pytest.approx(np.pi * (0.024 ** 2 - 0.012 ** 2) * 0.040, rel=0.1)
    k, j, _ = np.nonzero(ring)
    away = np.hypot(ph.grid.y[j], ph.grid.z[k] - 0.170)
    assert away.min() >= 0.012 and away.max() <= 0.024
    with pytest.raises(SceneError, match="más estrecho"):
        session.run("cuerpo_3d t { region: abdomen, cilindro { desde: [1060, 0, 170] mm, hasta: [1100, 0, 170] mm,\n"
                    "  radio: 10 mm, hueco: 10 mm, material: glandula } }")


def test_cylinder_fracture_and_intact_body(session):
    session.run("""
    cuerpo_3d rota { region: pierna, resolucion: 3 mm
      fractura_3d { hueso: tibia, hueco: 6 mm }
      cilindro clavo { desde: [230, 80, 170] mm, hasta: [330, 80, 170] mm, radio: 6 mm, material: agua } }
    """)
    body = session.names["rota"]
    crack = body.volume.fracture_mask
    assert crack.any() and np.all(body.volume.labels[crack & ~body.volume.masks["clavo"]] == TISSUE_INDEX["hematoma"])
    assert body.center[0] == pytest.approx(body.volume.grid.x[np.nonzero(crack)[2]].mean(), abs=4e-3)
    whole = body.prop_intacto()
    assert not whole.volume.fracture_mask.any() and "clavo" in whole.volume.masks
    rod = body.volume.masks["clavo"].sum() * body.dx**3
    assert rod == pytest.approx(np.pi * 0.006**2 * 0.1, rel=0.15)


def test_drawing_of_a_body(session):
    session.run(BELLY)
    (view,) = session.names["vientre"].views()
    p = view.payload()
    assert p["kind"] == "volumen" and p["shape"] == list(session.names["vientre"].volume.grid.shape)
    assert [m["label"] for m in p["masks"]] == ["tumor"] and p["values"] is None
    names = {t["name"] for t in p["tissues"]["legend"]}
    assert "hígado" in names and "sustancia gris" not in names
    assert {t["name"]: t["layer"] for t in p["tissues"]["legend"]}["hígado"] == "organo"
    assert p["sides"]["x"] == ["pies", "cabeza"] and p["beams"] == []
    # la lesión llega con ocho celdas por byte, la primera en el bit más bajo
    bits = np.unpackbits(np.frombuffer(base64.b64decode(p["masks"][0]["bits"]), np.uint8), bitorder="little")
    mask = session.names["vientre"].volume.masks["tumor"]
    assert np.array_equal(bits[:mask.size].reshape(mask.shape), mask)


def test_drawing_of_the_beams(session, tmp_path):
    """El montaje enseña por dónde entra cada haz: su borde a la altura del centro y los rayos que lo limitan."""
    session.run(BELLY + "dosis plan { cuerpo: vientre\n haz { campo: [60, 40] mm }\n haz { angulo: 90 grados } }")
    view = session.names["plan"].setup_view()
    p = view.payload()
    first, second = (b["lines"] for b in p["beams"])
    assert p["at"] == pytest.approx([1080, -60, 120]) and len(first) == 5 and len(second) == 5
    border = np.array(first[0])
    assert border[:, 2] == pytest.approx(120) and np.ptp(border[:, 0]) == pytest.approx(60)
    assert np.ptp(border[:, 1]) == pytest.approx(40) and np.array_equal(border[0], border[-1])
    enter, leave = np.array(first[1])
    z = 1e3 * session.names["vientre"].volume.grid.z
    assert enter[2] < z[0] < z[-1] < leave[2]  # de delante a detrás, y de lado a lado del cuerpo
    assert abs(leave[0] - 1080) > abs(enter[0] - 1080)  # y abriéndose
    assert np.ptp(np.array(second[0])[:, 1]) == pytest.approx(0, abs=0.1)  # a 90 grados, el campo mira de lado
    save_views([view], tmp_path / "montaje.png")
    assert (tmp_path / "montaje.png").stat().st_size > 10_000


def test_drawing_of_the_seeds(session):
    session.run(BELLY + "dosis d { cuerpo: vientre\n"
                "  fuente { nucleido: I125, actividad: 1 MBq, posiciones: [[1080, -60, 120], [1090, -60, 120]] mm } }")
    p = session.names["d"].setup_view().payload()
    assert p["beams"][0]["label"] == "semillas" and p["beams"][0]["lines"] == [[(1080, -60, 120)], [(1090, -60, 120)]]


@pytest.mark.parametrize("code, message", [
    ("cuerpo_3d c { region: abdomen, lado: derecha }", "no tiene lados"),
    ("cuerpo_3d c { region: mano, esfera e { centro: [1080, 0, 100] mm, radio: 5 mm, material: agua } }", "fuera"),
    ("cuerpo_3d c { region: abdomen, fractura_3d { hueso: tibia } }", "queda fuera de la región"),
    ("cuerpo_3d c { region: pierna, fractura_3d { hueso: tibia, hueco: 0.5 mm } }", "más estrecha que una celda"),
    ("cuerpo_3d c { resolucion: 0.3 mm }", "millones de celdas"),
    ("cuerpo_3d c { region: mano, esfera e { centro: [1, 2] mm, radio: 5 mm, material: agua } }", "tres"),
])
def test_impossible_bodies(session, code, message):
    with pytest.raises(SceneError, match=message):
        session.run(code)


# --------------------------------------------------------------------------
# Cortes
# --------------------------------------------------------------------------
@pytest.mark.parametrize("look, across, down", [
    ("plano: transversal, en: 1080 mm", lambda x, y, z: y, lambda x, y, z: z),
    ("plano: transversal, en: 1080 mm, desde: detras", lambda x, y, z: -y, lambda x, y, z: -z),
    ("plano: transversal, en: 1080 mm, desde: izquierda", lambda x, y, z: z, lambda x, y, z: -y),
    ("plano: transversal, en: 1080 mm, desde: derecha", lambda x, y, z: -z, lambda x, y, z: y),
    ("plano: sagital, en: -60 mm", lambda x, y, z: x, lambda x, y, z: z),
    ("plano: sagital, en: -60 mm, desde: detras", lambda x, y, z: -x, lambda x, y, z: -z),
    ("plano: coronal, en: 120 mm", lambda x, y, z: x, lambda x, y, z: y),
    ("plano: coronal, en: 120 mm, desde: izquierda", lambda x, y, z: -x, lambda x, y, z: -y),
])
def test_sections_look_from_the_right_side(session, look, across, down):
    """Cada corte es el plano del volumen que toca, con sus ejes bien puestos."""
    session.run(BELLY + f"seccion s {{ cuerpo: vientre, {look} }}")
    s, body = session.names["s"], session.names["vientre"]
    dx = 4e-3
    ph = s.phantom(dx, outside="air")
    # las coordenadas de la escena, llevadas al cuerpo, tienen que dar el mismo tejido que el volumen
    solid = ph.labels != TISSUE_INDEX["air"]
    assert center_of(ph.masks["tumor"], ph.grid.x, ph.grid.z) == pytest.approx(
        (across(1.080, -0.060, 0.120) - s.middle, down(1.080, -0.060, 0.120) - s.top), abs=dx)
    assert ph.grid.z[np.nonzero(solid.any(axis=1))[0][0]] == pytest.approx(0.0, abs=dx)
    x, z = np.meshgrid(ph.grid.x, ph.grid.z)
    horizontal, vertical = x + s.middle, z + s.top
    point = [np.full(x.shape, s.at)] * 3
    (h, sh), (v, sv) = s.look.across, s.look.down
    point[h], point[v] = sh * horizontal, sv * vertical
    g, labels = body.native, body.on_grid(body.native)[0].labels
    i, j, k = (np.rint((p - o) / g.dx).astype(int) for p, o in zip(point, (g.x0, g.y0, g.z0)))
    ok = (i >= 0) & (i < g.nx) & (j >= 0) & (j < g.ny) & (k >= 0) & (k < g.nz)
    same = ph.labels[ok] == labels[k[ok], j[ok], i[ok]]
    assert same.mean() > 0.93  # difieren los bordes, por caer en otra celda


def test_window_of_a_section(session):
    session.run(BELLY + "seccion s { cuerpo: vientre, en: 1080 mm, centro: -60 mm, ancho: 60 mm, profundidad: 80 mm\n"
                        "  circulo quiste { centro: [0, 30] mm, radio: 4 mm, material: agua } }")
    s = session.names["s"]
    ph = s.phantom(1e-3)
    assert ph.grid.nx * 1e-3 == pytest.approx(0.06) and ph.grid.z[-1] == pytest.approx(0.0795, abs=1e-3)
    assert center_of(ph.masks["quiste"], ph.grid.x, ph.grid.z) == pytest.approx((0.0, 0.03), abs=1e-3)
    assert not (ph.labels == TISSUE_INDEX["air"]).any()  # con sonda, por fuera hay gel
    assert set(np.unique(ph.labels)) <= {TISSUE_INDEX[k] for k in s.tissue_keys()}


@pytest.mark.parametrize("code, message", [
    ("seccion s { cuerpo: vientre, en: 300 mm }", "fuera del cuerpo"),
    ("seccion s { cuerpo: vientre, plano: sagital, desde: izquierda }", "no se puede mirar"),
    ("seccion s { cuerpo: vientre, centro: 900 mm, ancho: 50 mm }", "no hay cuerpo"),
    ("seccion s { cuerpo: vientre }\nsea h = s.hueso", "no es una capa"),
])
def test_impossible_sections(session, code, message):
    with pytest.raises(SceneError, match=message):
        session.run(BELLY + code)


@pytest.mark.parametrize("code, shown", [
    ("ecografia s { cuerpo: c, frecuencia: 0.6 MHz, sonda { elementos: 16 } }", "imagen"),
    ("onda s { cuerpo: c, emisor { posicion: [0, 1] mm, frecuencia: 0.3 MHz }, receptor { posicion: [0, 30] mm } }",
     "senales"),
    ("tac s { cuerpo: c, proyecciones: 40 }", "imagen"), ("radiografia s { cuerpo: c }", "perfil"),
    ("resonancia s { cuerpo: c, voxel: 2 mm }", "imagen"),
    ("impedancia s { cuerpo: c, resolucion: 2 mm }", "tensiones"),
    ("luz s { cuerpo: c, resolucion: 1 mm }", "fluencia"),
])
def test_flat_simulations_take_a_section(session, code, shown):
    session.run(ARM + "seccion c { cuerpo: brazo, ancho: 60 mm, profundidad: 50 mm }\n" + code + f"\nsea r = s.{shown}")
    r = session.names["r"]
    r = next(iter(r.values())) if isinstance(r, Family) else r[0] if isinstance(r, list) else r
    assert np.isfinite(r.data if isinstance(r, Image) else r.y).any()


# --------------------------------------------------------------------------
# Rayos X sobre el cuerpo
# --------------------------------------------------------------------------
def test_radiograph_stands_upright_and_tomography_sees_the_lesion(session):
    session.run("""
    cuerpo_3d pecho { region: abdomen, resolucion: 6 mm
      esfera bola { centro: [1150, 70, 120] mm, radio: 18 mm, material: hueso_cortical } }
    radiografia_3d placa { cuerpo: pecho, fotones: 1e9 }
    tac_3d t { cuerpo: pecho, proyecciones: 90, fotones: 1e7 }
    cuerpo_3d vacio { region: abdomen, resolucion: 6 mm }
    radiografia_3d sin_bola { cuerpo: vacio, fotones: 1e9 }
    """)
    with_ball, without = (session.names[n].prop_imagen() for n in ("placa", "sin_bola"))
    change = with_ball.data - without.data
    j, i = np.unravel_index(np.argmax(change), change.shape)
    middle = session.names["pecho"].center[0]
    assert with_ball.x[i] == pytest.approx(0.070, abs=0.012)  # a la izquierda del paciente
    assert with_ball.z[j] == pytest.approx(middle - 1.150, abs=0.012)  # más hacia la cabeza, más arriba
    # el volumen: hueso donde está la bola y músculo o vísceras a su alrededor
    assert value(session, "media_en(t.volumen, [1150, 70, 120] mm, 10 mm)") > 900
    assert abs(value(session, "valor(t, [1080, 0, 190] mm)")) < 400
    vol = session.names["t"].prop_volumen()
    assert isinstance(vol, Volume) and vol.data.dtype == np.int16


@pytest.mark.skipif(not find_spec("numba"), reason="sin Numba tarda minutos")
def test_plate_ends_where_the_body_is_cut(session):
    """Por el cuello la malla corta el cuerpo y la placa acaba ahí; por encima de la cabeza sólo hay aire."""
    session.run("cuerpo_3d craneo { region: cabeza, resolucion: 6 mm }\nradiografia_3d placa { cuerpo: craneo }")
    image, grid = session.names["placa"].prop_imagen(), session.names["craneo"].volume.grid
    half = grid.nx * grid.dx / 2
    assert half - 2 * grid.dx < image.z.max() <= half  # z crece hacia los pies
    assert image.z.min() < -half - 2 * grid.dx


@pytest.mark.skipif(not find_spec("numba"), reason="sin Numba tarda minutos")
def test_scatter_fogs_the_plate_and_the_grid_clears_it(session):
    session.run("""
    cuerpo_3d vientre { region: abdomen, resolucion: 8 mm }
    radiografia_3d ideal { cuerpo: vientre, fotones: 1e9 }
    radiografia_3d velada = ideal con { dispersa: verdadero }
    radiografia_3d con_rejilla = velada con { rejilla: 10 }
    """)
    ideal, fogged, grid = (session.names[n] for n in ("ideal", "velada", "con_rejilla"))
    j, i = (n // 2 for n in ideal.prop_imagen().data.shape)
    center = np.s_[j - 5:j + 5, i - 5:i + 5]
    a, b, c = (p.prop_imagen().data[center].mean() for p in (ideal, fogged, grid))
    assert b < a - 0.4 and a - 0.35 < c < a  # más luz de la que toca: la atenuación parece menor
    assert fogged.estimate().seconds > ideal.estimate().seconds
    assert "para la dispersa" in fogged.estimate().detail


@pytest.mark.skipif(not find_spec("numba"), reason="sin Numba tarda minutos")
def test_scatter_correction_in_a_tomography(session, monkeypatch):
    monkeypatch.setattr(simulations, "_SCAN_PHOTONS", 5e5)  # menos precisión de la que se da, para tardar menos
    session.run("""
    cuerpo_3d vientre { region: abdomen, resolucion: 10 mm }
    tac_3d limpio { cuerpo: vientre, proyecciones: 36, fotones: 1e8 }
    tac_3d velado = limpio con { dispersa: verdadero }
    tac_3d corregido = velado con { corregir_dispersa: verdadero }
    """)
    clean, fogged, fixed = (session.names[n].prop_transversal().data for n in ("limpio", "velado", "corregido"))
    inside = np.s_[clean.shape[0] // 2 - 3:clean.shape[0] // 2 + 3, clean.shape[1] // 2 - 5:clean.shape[1] // 2 + 5]
    assert np.abs(fixed - clean)[inside].mean() < 0.4 * np.abs(fogged - clean)[inside].mean()


@pytest.mark.parametrize("code, param", [
    ("radiografia_3d r { cuerpo: brazo, rejilla: 10 }", "rejilla"),
    ("tac_3d t { cuerpo: brazo, rejilla: 10 }", "rejilla"),
    ("tac_3d t { cuerpo: brazo, corregir_dispersa: verdadero }", "corregir_dispersa"),
])
def test_scatter_options_need_scatter(session, code, param):
    with pytest.raises(SceneError, match="dispersa") as error:
        session.run(ARM + code)
    assert error.value.param == param


def test_big_results_are_thinned(session):
    from wavesim.lang.simulations import _halved

    assert _halved(np.empty((100, 100, 100), np.int8)) == 1
    assert _halved(np.empty((300, 300, 300), np.int8)) == 2


def test_card_is_asked_for_politely(session, monkeypatch):
    from wavesim.lang import simulations

    def missing():
        raise RuntimeError("no hay ninguna tarjeta")

    monkeypatch.setattr(simulations, "gpu", missing)
    with pytest.raises(SceneError, match="no hay ninguna tarjeta"):
        session.run(ARM + "radiografia_3d r { cuerpo: brazo, calculo: grafica }")


# --------------------------------------------------------------------------
# Dosis
# --------------------------------------------------------------------------
def test_treatment_with_prescribed_dose(session):
    session.run(BELLY + """
    dosis plan { cuerpo: vientre, particulas: 3e5, prescrita: 2 Gy
      haz { energia: 6 MeV, campo: 60 mm }
      haz { energia: 6 MeV, campo: 60 mm, angulo: 90 grados } }
    """)
    plan = session.names["plan"]
    assert plan.get("tumor").value == pytest.approx(2.0, rel=0.05)
    assert 0 < plan.get("higado").value < 0.4 * plan.get("tumor").value
    assert value(session, "media_en(plan.volumen, [1080, -60, 120] mm, 8 mm)") == pytest.approx(2.0, rel=0.06)
    lump = next(c for c in plan.prop_histograma() if c.name == "tumor")
    assert lump.y[0] == 100.0 and lump.y[-1] == 0.0 and np.all(np.diff(lump.y) <= 0)
    # la media es el área bajo el histograma
    area = float(np.sum(0.5 * (lump.y[1:] + lump.y[:-1]) * np.diff(lump.x))) / 100.0
    assert area == pytest.approx(plan.get("tumor").value, rel=0.02)
    table = plan.prop_organos().views()[0]
    assert table.data[0][0] == "tumor" and "aire" not in [r[0] for r in table.data]
    assert set(v.kind for v in plan.views()) == {"volumen", "grafica", "tabla"}


def test_relative_dose_and_depth_curve(session):
    session.run(BELLY + "dosis d { cuerpo: vientre, particulas: 1e5\n"
                        "  haz { particula: protones, energia: 120 MeV, campo: 60 mm, centro: [1080, -60, 120] mm } }")
    d = session.names["d"]
    assert value(session, "d.maxima") == pytest.approx(100.0, rel=0.05)
    curve = d.prop_profundidad()
    peak = curve.x[np.argmax(curve.y)]
    assert 0.09 < peak < 0.13  # unos 10.7 cm en agua; aquí hay además grasa y aire
    assert curve.y[curve.x > peak + 0.02].max() < 2.0  # detrás del pico no queda casi nada


def test_electrons_aim_at_the_skin(session):
    session.run(ARM + "dosis e { cuerpo: brazo, particulas: 3e4\n"
                      "  haz { particula: electrones, energia: 9 MeV, campo: 40 mm } }")
    d = session.names["e"]
    beam = d._source(session.names["brazo"].volume).beams[0]
    g = session.names["brazo"].volume.grid
    k, j, i = g.index_of(*beam.target)
    solid = session.names["brazo"].volume.labels != TISSUE_INDEX["air"]
    assert solid[k, j, i] and not solid[max(k - 2, 0), j, i]


def test_iodine_by_the_book(session):
    """Dosis en el tiroides con la fórmula de Marinelli: actividad acumulada por energía local y entre la masa."""
    session.run("cuerpo_3d cuello { region: cuello, resolucion: 3 mm }\n"
                "dosis yodo { cuerpo: cuello, particulas: 4e4\n"
                "  fuente { nucleido: I131, organos: tiroides, actividad: 400 MBq, captacion: 30 %, "
                "eliminacion: 1500 h } }")
    ph = session.names["cuello"].volume
    mass = ph.organ_masses()["thyroid"]
    half = 1 / (1 / (8.0252 * 86400) + 1 / (1500 * 3600))
    local = 0.19 * 1.602e-13  # MeV de los electrones por desintegración, que no salen de la glándula
    expected = 0.3 * 400e6 * half / np.log(2) * local / mass
    got = session.names["yodo"].get("tiroides").value
    assert expected < got < 1.15 * expected  # lo que falta lo ponen los fotones


def test_a_source_fills_the_body_if_not_told_where(session):
    session.run(ARM + "dosis d { cuerpo: brazo, particulas: 3e4, fuente { nucleido: Y90 } }")
    d = session.names["d"]
    # el itrio sólo da electrones: cada tejido grande absorbe lo que se emite en él, y la dosis sale pareja
    assert d.get("musculo").value == pytest.approx(d.get("media").value, rel=0.15)


def test_seeds_and_time(session):
    seeds = ("dosis {n} {{ cuerpo: brazo, particulas: 2e4\n"
             "  fuente {{ nucleido: Ir192, posiciones: [{p}] mm, actividad: 1 GBq, tiempo: {t} h }} }}\n")
    session.run(ARM)
    x, y, z = (1e3 * v for v in session.names["brazo"].center)
    at = f"{x:.0f}, {y:.0f}, {z:.0f}"
    session.run(ARM + seeds.format(n="una", p=at, t=1) + seeds.format(n="dos", p=at, t=2))
    assert value(session, "dos.media / una.media") == pytest.approx(2.0, rel=2e-3)


@pytest.mark.parametrize("inside, message", [
    ("", "haces o una fuente"),
    ("haz { energia: 7 MeV, espectro: acelerador }", "no hay acelerador"),
    ("haz { particula: protones, energia: 100 MeV, espectro: tubo }", "da fotones"),
    ("haz { meseta: 20 mm }", "es para los protones"),
    ("haz { campo: [1, 2, 3] mm }", "uno o dos"),
    ("haz { centro: [1080, 900, 0] mm }", "no pasa por"),
    ("punto: [1080, 0, 100] mm, haz { }", "prescrita"),
    ("prescrita: 2 Gy, particulas_reales: 1e9, haz { }", "o la dosis prescrita o"),
    ("prescrita: 2 Gy, fuente { nucleido: I131, organos: higado }", "manda su «actividad»"),
    ("fuente { nucleido: I131, organos: higado, posiciones: [1080, 0, 100] mm }", "no las dos cosas"),
    ("fuente { nucleido: I131, organos: corazon }", "no está en esta región"),
    ("mostrar_organos: zanahoria, haz { }", "no es ningún órgano"),
])
def test_impossible_treatments(session, inside, message):
    with pytest.raises(SceneError, match=message):
        session.run(BELLY + f"dosis d {{ cuerpo: vientre, particulas: 1e3, {inside} }}")


def test_every_nuclide_can_be_written(session):
    for name in NUCLIDES:
        plain = name.replace("-", "")
        assert session.check(BELLY + f"dosis d {{ cuerpo: vientre, fuente {{ nucleido: {plain} }} }}").ok


def test_spread_out_peak_is_flat_in_water():
    from wavesim.particles import Beam, simulate_dose
    from wavesim.phantoms.limb3d import Phantom3D

    dx = 2.5e-3
    grid = Grid3D(80, 48, 48, dx)
    water = Phantom3D(grid, np.full(grid.shape, TISSUE_INDEX["water"], np.uint8), {}, {})
    spectrum = spread_out_peak(150.0, 0.05)
    assert spectrum.weight.argmax() == spectrum.energy.argmax()  # la capa más honda es la que más pesa
    middle = (0.1, float(grid.y.mean()), float(grid.z.mean()))
    dose = simulate_dose(water, Beam(spectrum, middle, (1.0, 0.0, 0.0), "proton", (0.1, 0.1), None), 6e4).dose
    depth = dose[16:32, 16:32].mean(axis=(0, 1))
    flat = depth[(grid.x > 0.112) & (grid.x < 0.150)]
    assert flat.std() / flat.mean() < 0.025
    assert depth[grid.x < 0.02].mean() < 0.85 * flat.mean()


# --------------------------------------------------------------------------
# Medidas sobre volúmenes
# --------------------------------------------------------------------------
def test_measures_on_volumes(session):
    grid = Grid3D(5, 4, 3, 1e-3)
    data = np.zeros(grid.shape)
    data[2, 1, 3] = 60.0
    session.reset()
    session._scope.names["caja"] = Volume(data, grid)
    assert value(session, "maximo(caja)") == 60.0 and value(session, "media(caja)") == 1.0
    assert value(session, "valor(caja, [3, 1, 2] mm)") == 60.0
    assert value(session, "media_en(caja, [3, 1, 2] mm, 1.1 mm)") == pytest.approx(60 / 6)
    session.run_line("sea p = posicion_maximo(caja)")
    assert [v.value for v in session.names["p"]] == pytest.approx([3e-3, 1e-3, 2e-3])
    for code, message in (("valor(caja, [3, 1] mm)", "x, y, z"), ("valor(caja, [90, 1, 2] mm)", "fuera del volumen")):
        with pytest.raises(SceneError, match=message):
            session.run_line(f"sea q = {code}")
    session.run(ARM)
    with pytest.raises(SceneError):
        session.run_line("sea q = valor(brazo, [1, 2, 3] mm)")


def test_an_organ_gives_a_point_to_aim_at(session):
    session.run(BELLY)
    body = session.names["vientre"]
    g, organs = body.native, body.organs
    for name in ("higado", "rinon", "bazo"):  # el centro de los dos riñones cae entre ellos
        point = [v.value for v in body.get(name)]
        k, j, i = g.index_of(*point)
        around = organs[k - 2:k + 3, j - 2:j + 3, i - 2:i + 3]
        assert np.all(around == ORGAN_INDEX[ORGAN_NAMES[name]]), name
    assert [v.value for v in body.get("tumor")] == pytest.approx([1.080, -0.060, 0.120])
    with pytest.raises(SceneError, match="no está en esta región"):
        body.get("corazon")
    session.run_line("dosis plan { cuerpo: vientre, haz { centro: vientre.higado } }")
    assert session.names["plan"].beam_list


def test_las_laminas_del_colimador_se_dibujan_y_recortan_el_campo(session):
    """«laminas» ajusta el campo a la lesión y el montaje enseña la escalera que dejan."""
    session.run(BELLY + "dosis recorte { cuerpo: vientre, particulas: 1e3\n"
                        "  haz { energia: 6 MeV, campo: [80, 80] mm, laminas: 10 mm, margen: 5 mm } }")
    lines = session.names["recorte"].setup_view().payload()["beams"][0]["lines"]
    border, hole = np.array(lines[0]), np.array(lines[1])
    assert np.ptp(border[:, 0]) == pytest.approx(80)  # las mordazas siguen abriendo el campo entero
    assert np.ptp(hole[:, 0]) == pytest.approx(50, abs=10)  # el tumor mide 40 y el margen abre 5 a cada lado
    assert np.ptp(hole[:, 1]) == pytest.approx(50, abs=10)
    assert len(hole) > 8 and np.array_equal(hole[0], hole[-1])  # una escalera cerrada, de dos puntos por lámina


def test_la_cuna_inclina_la_dosis_hacia_su_lado_fino(session):
    """El metal de «cuna» va al lado que crece del eje, así que la dosis sube hacia el otro."""
    sides = []
    for name, metal in (("hacia_los_pies", "30 mm"), ("hacia_la_cabeza", "-30 mm")):
        session.run(BELLY + f"dosis {name} {{ cuerpo: vientre, particulas: 3e4\n"
                            f"  haz {{ energia: 6 MeV, campo: [80, 80] mm, cuna: {metal} }} }}")
        dose = session.names[name].data["dose"]
        phantom = session.names[name].volume
        body = phantom.labels != TISSUE_INDEX["air"]
        x = phantom.grid.x[None, None, :] * np.ones_like(dose)
        middle = 1.080  # el centro del campo, que es el del tumor
        lit = body & (dose > 0)
        sides.append([dose[lit & (x < middle - 0.02)].mean(), dose[lit & (x > middle + 0.02)].mean()])
    assert sides[0][0] > 1.4 * sides[0][1]  # con el metal hacia la cabeza, la dosis queda hacia los pies
    assert sides[1][1] > 1.4 * sides[1][0]  # y al revés con el signo cambiado


@pytest.mark.parametrize("inside, message", [
    ("haz { particula: electrones, energia: 9 MeV, cuna: 10 mm }", "filtra fotones"),
    ("haz { campo: 0 mm, cuna: 10 mm }", "necesita un campo"),
    ("haz { campo: 60 mm, laminas: 10 mm }", "campo rectangular"),
    ("haz { conformar: higado }", "es de las láminas"),
    ("haz { margen: 10 mm }", "es de las láminas"),
    ("haz { laminas: 10 mm, conformar: zanahoria }", "no es ningún órgano"),
    ("haz { proteger: rinon }", "es de las láminas"),
    ("haz { campo: [60, 60] mm, laminas: 10 mm, deja_pasar: 20 % }", "cuánto llega a lo protegido"),
    ("haz { campo: [60, 60] mm, laminas: 10 mm, proteger: zanahoria }", "no es ningún órgano"),
])
def test_cunas_y_laminas_imposibles_en_el_lenguaje(session, inside, message):
    with pytest.raises(SceneError, match=message):
        session.run(BELLY + f"dosis d {{ cuerpo: vientre, particulas: 1e3, {inside} }}")


def test_proteger_un_organo_le_quita_haz_repartiendolo_en_segmentos(session):
    """El riñón de detrás del tumor se lleva menos; el montaje enseña los contornos de los segmentos."""
    session.run(BELLY)
    plan = ("dosis {name} {{ cuerpo: vientre, particulas: 3e4, prescrita: 2 Gy\n"
            "  para giro en [0, 90] grados {{ haz {{ energia: 10 MeV, angulo: giro, campo: [60, 60] mm, "
            "laminas: 5 mm{extra} }} }} }}")
    session.run_line(plan.format(name="entero", extra=""))
    session.run_line(plan.format(name="protegido", extra=", proteger: rinon, deja_pasar: 10 %"))
    whole, safe = (session.names[n] for n in ("entero", "protegido"))
    assert safe.data["regions"]["kidney"][0] < 0.8 * whole.data["regions"]["kidney"][0]
    outlines_of = [len(sim.setup_view().payload()["beams"][0]["lines"]) for sim in (whole, safe)]
    assert outlines_of[1] > outlines_of[0]
    # sin pisar la abertura, el haz se queda como estaba y se dice
    session.events.clear()
    session.run_line(plan.format(name="lejos", extra=", proteger: bazo"))
    assert any("no cae en la abertura" in data["text"] for kind, data in session.events if kind == "aviso")
    session.events.clear()  # sin margen, la sombra del propio tumor tapa toda la abertura que se le ajusta
    session.run_line(plan.format(name="tapado", extra=", margen: 0 mm, proteger: tumor"))
    assert any("tapa toda la abertura" in data["text"] for kind, data in session.events if kind == "aviso")


def test_las_laminas_necesitan_un_blanco(session):
    """Sin lesión ni fractura hay que decir a qué se ajustan."""
    with pytest.raises(SceneError, match="no hay ninguna lesión ni fractura"):
        session.run("cuerpo_3d limpio { region: abdomen, resolucion: 8 mm }\n"
                    "dosis d { cuerpo: limpio, particulas: 1e3\n"
                    "  haz { energia: 6 MeV, campo: [60, 60] mm, laminas: 10 mm } }")


# --------------------------------------------------------------------------
# Planificación y dosis biológica
# --------------------------------------------------------------------------
_PLAN = ("dosis {name} {{ cuerpo: vientre, particulas: 1e5, sesiones: 30\n"
         "  para giro en [0, 90, 180, 270] grados {{ haz {{ energia: 10 MeV, angulo: giro, campo: [60, 60] mm }} }}\n"
         "  {goals} }}")


def test_los_objetivos_reparten_la_intensidad_y_salen_sus_tablas(session):
    """El blanco recibe de media lo pedido, el riñón de detrás cumple un tope que conformando no se cumple, y se ven
    los segmentos."""
    session.run(BELLY)
    session.run_line(_PLAN.format(name="plan", goals="objetivo { organo: tumor, dosis: 60 Gy }\n"
                                                     "  objetivo { organo: rinon, maxima: 15 Gy, media: 8 Gy }"))
    session.run_line("dosis conformado { cuerpo: vientre, particulas: 1e5\n"
                     "  para giro en [0, 90, 180, 270] grados {\n"
                     "    haz { energia: 10 MeV, angulo: giro, campo: [60, 60] mm, laminas: 10 mm, conformar: tumor }\n"
                     "  } }")
    plan, flat = (session.names[n] for n in ("plan", "conformado"))
    dose, regions = plan.data["dose"], plan.data["regions"]
    assert regions["tumor"][0] == pytest.approx(60.0, rel=1e-3)
    conformed = 60.0 * flat.data["regions"]["kidney"][0] / flat.data["regions"]["tumor"][0]
    assert regions["kidney"][0] < 8.0 < conformed  # media del riñón: la pedida, y la de conformar sin más
    session.run_line("sea objetivos = plan.objetivos")
    session.run_line("sea segmentos = plan.segmentos")
    rows = session.names["objetivos"].args["fila"]
    assert [(row[0], row[1]) for row in rows] == [("tumor", "60 Gy"), ("rinon", "máx. 15 Gy, media 8 Gy")]
    assert rows[0][2].value == pytest.approx(60.0, rel=1e-3)
    beams = session.names["segmentos"].args["fila"]
    assert {row[0] for row in beams} <= {f"a {a}°" for a in (0, 90, 180, 270)} and len(beams) >= 2
    assert all(row[1] >= 1 and row[2] > 0 for row in beams)
    # la dosis biológica: 60 Gy en 30 sesiones con α/β = 10 son 60; donde llega menos, la biológica es menor
    biological = plan._biological()
    lump = plan.volume.masks["tumor"]
    assert biological[lump] == pytest.approx(dose[lump] * (dose[lump] / 30 + 10.0) / 12.0, rel=1e-5)
    elsewhere = (plan.volume.labels == TISSUE_INDEX["fat"]) & ~lump & (dose > 0)
    # fuera del blanco α/β = 3
    assert biological[elsewhere] == pytest.approx(dose[elsewhere] * (dose[elsewhere] / 30 + 3.0) / 5.0, rel=1e-5)
    session.run_line("sea tabla_organos = plan.organos")
    assert session.names["tabla_organos"].args["columnas"][-1] == "media en EQD2"
    session.run_line("sea biologica = plan.eqd2")
    assert session.names["biologica"].data.max() > 0


@pytest.mark.parametrize("inside, message", [
    ("haz { }, objetivo { organo: tumor }", "di qué se le pide"),
    ("haz { }, objetivo { organo: tumor, dosis: 60 Gy, maxima: 10 Gy }", "un blanco lleva"),
    ("haz { }, objetivo { organo: rinon, maxima: 10 Gy }", "falta el blanco"),
    ("haz { }, objetivo { organo: zanahoria, dosis: 60 Gy }", "no es ningún órgano"),
    ("prescrita: 2 Gy, haz { }, objetivo { organo: tumor, dosis: 60 Gy }", "la ponen los objetivos"),
    ("haz { proteger: rinon, laminas: 5 mm }, objetivo { organo: tumor, dosis: 60 Gy }", "lo decide el optimizador"),
    ("haz { peso: 2 }, objetivo { organo: tumor, dosis: 60 Gy }", "lo decide el optimizador"),
    ("haz { campo: 60 mm }, objetivo { organo: tumor, dosis: 60 Gy }", "campo rectangular"),
    ("fuente { nucleido: F18 }, objetivo { organo: tumor, dosis: 60 Gy }", "aquí hay una fuente"),
    ("fuente { nucleido: F18 }, sesiones: 5", "las sesiones son de los haces"),
    ("haz { }, niveles: 5", "es del optimizador"),
    ("haz { }, alfa_beta: 3 Gy", "es para la dosis biológica"),
])
def test_planes_imposibles_en_el_lenguaje(session, inside, message):
    with pytest.raises(SceneError, match=message):
        session.run(BELLY + f"dosis d {{ cuerpo: vientre, particulas: 1e3, {inside} }}")


@pytest.mark.parametrize("inside, shown, message", [
    ("haz { }", "eqd2", "en cuántas sesiones"),
    ("sesiones: 5, haz { }", "eqd2", "necesita la dosis en gray"),
    ("sesiones: 5, prescrita: 2 Gy, haz { }, haz { particula: protones, energia: 100 MeV }", "eqd2",
     "protones y otros haces"),
    ("haz { }", "objetivos", "no lleva ningún"),
    ("haz { }", "segmentos", "no lleva ningún"),
])
def test_lo_que_una_dosis_sin_plan_no_puede_dar(session, inside, shown, message):
    with pytest.raises(SceneError, match=message):
        session.run(BELLY + f"dosis d {{ cuerpo: vientre, particulas: 1e3, {inside} }}\nsea x = d.{shown}")
