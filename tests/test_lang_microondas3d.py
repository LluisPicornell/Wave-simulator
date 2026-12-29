"""Microondas en el cuerpo en 3D, desde el lenguaje de escenas."""

import re

import numpy as np
import pytest

from wavesim.em.maxwell3d import HAS_NUMBA
from wavesim.lang import SceneError, Session
from wavesim.lang.values import Volume

needs_numba = pytest.mark.skipif(not HAS_NUMBA, reason="las microondas en 3D necesitan Numba")
HEAD = "cuerpo_3d cabeza { region: cabeza }\n"
PHONE = HEAD + """
microondas_3d movil {
  cuerpo: cabeza, frecuencia: 900 MHz, resolucion: 6 mm
  antena { punto: [1600, 0, 165] mm, angulo: 90 grados, distancia: 20 mm, potencia: 0.25 W }
}
"""


@pytest.fixture()
def session(tmp_path):
    return Session(tmp_path)


def _rows(session, line):
    return {r[0]: r[1:] for r in session.run_line(line).args["fila"]}


@needs_numba
def test_phone_by_the_ear(session):
    session.run(PHONE)
    s = session.names["movil"]
    d = s.data
    absorbed = d["heat"].sum(dtype=float) * d["grid"].dx ** 3
    assert absorbed == pytest.approx(d["absorbed"], rel=1e-5) and 0.4 < absorbed / 0.25 < 0.9
    # el máximo está en el lado de la antena, y la otra mitad de la cabeza apenas absorbe
    ten = s.get("sar_10g")
    assert isinstance(ten, Volume) and ten.patient and len(ten.beams) == 1
    left = d["grid"].y > 0
    assert 0.5 < ten.data.max() < 2.0 < d["sar"].max()
    assert ten.data[:, ~left].max() < 0.3 * ten.data[:, left].max()
    rows = _rows(session, "movil.exposicion")
    value, limit, part = rows["SAR máxima en 10 g, cabeza y tronco [W/kg]"]
    assert limit == 2.0 and part == pytest.approx(50 * value) and value == pytest.approx(ten.data.max())
    assert "SAR media del cuerpo [W/kg]" not in rows  # es sólo la cabeza
    tissues = _rows(session, "movil.tejidos")
    assert {"sustancia gris", "piel"} <= set(tissues) and "aire" not in tissues
    assert sum(v[0] for v in tissues.values()) == pytest.approx(100, abs=0.1)
    wave = s.get("onda")
    assert wave.vmin == -wave.vmax and wave.data.min() < 0 < wave.data.max()
    assert s.get("campo").vmax - s.get("campo").vmin == pytest.approx(40)
    # el doble de potencia, el doble de todo; y una hora de llamada calienta décimas
    session.run_line("microondas_3d doble = movil con { antena { potencia: 0.5 W } }")
    assert session.names["doble"].data["sar_10g"].max() == pytest.approx(2 * ten.data.max(), rel=1e-5)
    session.run_line("calentamiento llamada { origen: movil, duracion: 1800 s }")
    assert 0.05 < session.names["llamada"].get("aumento").data.max() < 0.5


@needs_numba
def test_a_standing_person_resonates_like_an_antenna(session):
    """A 70 MHz, con el campo a lo largo del cuerpo; de través absorbe diez veces menos."""
    session.run("cuerpo_3d persona { region: cuerpo }\n"
                "microondas_3d radio { cuerpo: persona, frecuencia: 70 MHz, intensidad: 1 W/m2, resolucion: 20 mm }\n"
                "microondas_3d otra = radio con { polarizacion: ancho }")
    along, across = (_rows(session, f"{n}.exposicion")["SAR media del cuerpo [W/kg]"] for n in ("radio", "otra"))
    assert along[0] == pytest.approx(0.0315, rel=0.1) and along[1] == 0.08
    assert across[0] < 0.15 * along[0]
    assert session.names["radio"].get("campo").beams[0].label == "hacia dónde va la onda"


@needs_numba
def test_segment_with_an_antenna_that_sticks_out(session):
    """La malla crece hasta donde llega la antena, y el segmento sigue en su sitio."""
    session.run("""
segmento_3d tramo { hueso: radio, longitud: 20 mm, hueco: 2 mm, resolucion: 1 mm }
microondas_3d hilo { cuerpo: tramo, frecuencia: 5 GHz, antena { distancia: 5 mm, longitud: 30 mm } }
""")
    s = session.names["hilo"]
    g, own = s.grid, session.names["tramo"].volume
    assert g.nx > own.grid.nx and g.nz > own.grid.nz
    shift = (own.grid.x0 - g.x0) / g.dx
    assert shift == pytest.approx(round(shift), abs=1e-6)
    d = s.data
    k, j, i = g.index_of(own.grid.x0, own.grid.y0, own.grid.z0)
    nz, ny, nx = own.labels.shape
    np.testing.assert_array_equal(d["labels"][k:k + nz, j:j + ny, i:i + nx], own.labels)
    assert d["masks"]["fracture"].sum() == own.fracture_mask.sum() > 0
    rows = _rows(session, "hilo.exposicion")
    assert "SAR máxima en 10 g, cabeza y tronco [W/kg]" not in rows


def test_automatic_cells_follow_the_shortest_wave(session):
    check = session.check(HEAD + "\n".join(f"microondas_3d onda_{f} {{ cuerpo: cabeza, frecuencia: {f} MHz }}"
                                           for f in (100, 900, 2400, 6000)))
    assert check.ok
    sizes = [float(re.search(r"celdas de ([\d.]+) mm", plan.detail)[1]) for plan in check.planned]
    assert sizes[0] == 8 and sizes == sorted(sizes, reverse=True) and sizes[-1] < 1


def test_antenna_stays_clear_of_the_body_by_itself(session):
    """A los 15 mm que bastan delante del tórax, el hilo tocaría la cara."""
    scene = "cuerpo_3d c {{ region: {} }}\nmicroondas_3d m {{ cuerpo: c, antena {{ {} }} }}"
    for region, fits in (("torax", True), ("cabeza", False)):
        alone = session.check(scene.format(region, ""))
        assert alone.ok and not alone.warnings
        assert session.check(scene.format(region, "distancia: 15 mm")).ok == fits


@pytest.mark.parametrize("inside, message", [
    ("polarizacion: fondo", "de través"),
    ("polarizacion: largo, antena { }", "sale de la antena"),
    ("intensidad: 5 W/m2, antena { }", "sale de la antena"),
    ("antena { punto: [1600, 900, 165] mm }", "no apunta al cuerpo"),
    ("antena { }, antena { }", "repetido"),
    ("antena { distancia: 2 mm }", "se mete en el cuerpo.*distancia: "),
    ("antena { vueltas: 3 }", "eso es de una espira"),
])
def test_what_does_not_make_sense(session, inside, message):
    with pytest.raises(SceneError, match=message):
        session.run(HEAD + f"microondas_3d m {{ cuerpo: cabeza, {inside} }}")


@needs_numba
def test_una_bobina_con_vueltas_de_mas_no_cabe(session):
    """Las vueltas sólo se pueden contar en la malla, así que el aviso llega al montar el cálculo."""
    with pytest.raises(SceneError, match="no caben tantas vueltas"):
        session.run("cuerpo_3d c { region: torax }\nmicroondas_3d m { cuerpo: c, resolucion: 10 mm, "
                    "antena { tipo: espira, longitud: 20 mm, vueltas: 8, paso: 4 mm } }")


@needs_numba
def test_la_espira_acopla_al_cuerpo_de_otra_manera(session):
    """Las dos antenas calientan el cuerpo que tienen cerca, con impedancias distintas y sin inventarse energía."""
    scene = ("cuerpo_3d c { region: torax }\nmicroondas_3d m { cuerpo: c, frecuencia: 900 MHz, resolucion: 8 mm,\n"
             "  antena { tipo: %s, longitud: 50 mm, distancia: 60 mm, potencia: 0.5 W } }")
    out, rows = {}, {}
    for kind in ("dipolo", "espira"):
        session.run(scene % kind)
        out[kind] = session.names["m"].data
        rows[kind] = _rows(session, "m.exposicion")
        session.names.pop("m")
    for kind in out:
        assert out[kind]["sar"].max() > 0 and 0 < out[kind]["absorbed"] < 0.5  # no más de lo que entrega
        assert re.search(r"[\d.]+j", str(rows[kind]["impedancia de la antena [ohm]"][0]))
    assert abs(out["espira"]["impedance"] - out["dipolo"]["impedance"]) > 50  # no son la misma antena


def test_el_parche_se_dibuja_con_su_masa_y_su_sonda(session):
    """Se ven las dos chapas, la de masa mayor que el parche, y el hilo que las une donde se pincha."""
    scene = ("cuerpo_3d c { region: torax }\nmicroondas_3d m { cuerpo: c, frecuencia: 2.4 GHz, "
             "antena { tipo: parche, eje: ancho, distancia: 30 mm } }")
    view = session.preview(scene, "m")
    (lines,) = [b.lines for b in view.beams if b.label == "antena"]
    patch, ground, probe = (np.array(part) for part in lines)
    assert [len(part) for part in lines] == [5, 5, 2]
    span = [np.ptp(part, axis=0) for part in (patch, ground)]
    assert np.all(span[1] >= span[0]) and np.any(span[1] > span[0])  # la masa sobresale
    assert np.count_nonzero(probe[1] - probe[0]) == 1  # la sonda va de un plano al otro, de través


def test_el_chasis_se_dibuja_como_una_caja_detras_de_la_antena(session):
    """Se ven las doce aristas, y la caja queda al otro lado de la antena que el cuerpo."""
    scene = ("cuerpo_3d c { region: cabeza }\nmicroondas_3d m { cuerpo: c, frecuencia: 0.9 GHz, "
             "antena { eje: ancho, distancia: 15 mm, chasis: [120, 60, 6] mm, detras: 10 mm } }")
    view = session.preview(scene, "m")
    (box,) = [b.lines for b in view.beams if b.label == "chasis"]
    (wire,) = [b.lines for b in view.beams if b.label == "antena"]
    assert len(box) == 12 and all(len(edge) == 2 for edge in box)
    middle = np.mean([np.mean(edge, axis=0) for edge in box], axis=0)
    at = np.mean(wire[0], axis=0)
    moved = middle - at
    far = int(np.argmax(np.abs(moved)))
    assert np.all(np.abs(np.delete(moved, far)) < 1.0), "el chasis sólo se aparta por el eje por el que radia"
    assert abs(moved[far]) == pytest.approx(10.0 + 3.0)  # «detras» más medio fondo
    aim = 1e3 * np.array(view.at) - at  # el punto de mira va en metros y las líneas en milímetros
    assert moved @ aim < 0, "el chasis va al lado contrario de hacia donde mira la antena"


def test_la_carcasa_avisa_cuando_la_malla_no_le_llega(session):
    """La pared más fina que una celda sale de una celda, y en un metal de verdad la corriente no entra ni eso."""
    scene = ("cuerpo_3d c {{ region: cabeza }}\nmicroondas_3d m {{ cuerpo: c, resolucion: 6 mm, "
             "antena {{ eje: ancho, distancia: 15 mm, chasis: [120, 60, 20] mm{} }} }}")
    plain = session.check(scene.format(", pared: 8 mm, permitividad: 3, conductividad: 0.05 S/m"))
    assert plain.ok and not [t for t, _ in plain.warnings if "chasis" in t], "la carcasa de plástico no tiene pegas"
    thin = session.check(scene.format(", pared: 2 mm"))
    assert thin.ok and any("pared del chasis" in text for text, _ in thin.warnings)
    metal = session.check(scene.format(", conductividad: 1e4 S/m"))
    assert metal.ok and any("metal perfecto" in text for text, _ in metal.warnings)


@needs_numba
def test_lo_que_se_queda_en_el_aparato(session):
    """Carcasa, batería y sustrato con pérdidas salen en la tabla con su parte; la pieza de metal, que no, se ve."""
    session.run(HEAD + """
microondas_3d movil {
  cuerpo: cabeza, frecuencia: 900 MHz, resolucion: 6 mm
  antena {
    punto: [1600, 0, 165] mm, angulo: 90 grados, distancia: 40 mm, potencia: 0.25 W
    tipo: parche, sustrato: 4.4, perdidas: 0.02, altura: 12 mm
    chasis: [144, 72, 24] mm, pared: 6 mm, permitividad: 2.8, conductividad: 0.05 S/m, giro: [0, 0, 15] grados
    pieza bateria { tamano: [60, 36, 12] mm, centro: [-30, 0, 0] mm, permitividad: 12, conductividad: 1.5 S/m }
    pieza { tamano: [36, 36, 0] mm, centro: [30, 0, 0] mm }
  }
}
""")
    rows = _rows(session, "movil.exposicion")
    names = [name for name in rows if name.startswith("potencia que se queda en")]
    assert names == [f"potencia que se queda en {what}" for what in ("la carcasa", "la pieza «bateria»",
                                                                     "el sustrato")]
    watts = [rows[name][0].value for name in names]
    assert all(w > 0 for w in watts) and sum(watts) + session.names["movil"].data["absorbed"] < 0.25
    drawn = {b.label: b.lines for b in session.names["movil"].get("sar").beams}
    assert set(drawn) == {"antena", "chasis", "piezas"}
    assert len({tuple(edge) for edge in drawn["piezas"]}) == 12 + 4  # las aristas de la batería y las de la chapa


@pytest.mark.parametrize("inside, message", [
    ("antena { detras: 5 mm }", "eso es del chasis"),
    ("antena { pared: 2 mm }", "eso es del chasis"),
    ("antena { conductividad: 1 S/m }", "eso es del chasis"),
    ("antena { chasis: [120, 60, 0] mm, permitividad: 3 }", "al menos una celda"),
    ("antena { chasis: [0, 0, 0] mm }", "alguno mayor que cero"),
    ("antena { tipo: parche, eje: fondo }", "de través a la dirección"),
    ("antena { ancho: 20 mm }", "eso es de un parche"),
    ("antena { tipo: parche, eje: ancho, vueltas: 2 }", "eso es de una espira"),
    ("antena { eje: ancho, cantos: 5 mm }", "eso es del chasis"),
    ("antena { eje: ancho, forma: cilindro }", "eso es del chasis"),
    ("antena { eje: ancho, chasis: [120, 60, 20] mm, cantos: 5 mm }", "cantos son del chasis redondeado"),
    ("antena { eje: ancho, chasis: [120, 60, 20] mm, forma: redondeada, cantos: 40 mm }", "cantos no caben"),
    ("antena { eje: ancho, chasis: [120, 60, 0] mm, forma: cilindro }", "al menos una celda"),
    ("antena { eje: ancho, giro: 20 grados }", "eso es del chasis"),
    ("antena { eje: ancho, ranura { tamano: [10, 10, 0] mm } }", "las ranuras se cortan en un chasis"),
    ("antena { eje: ancho, chasis: [120, 60, 20] mm, eje_giro: largo }", "falta cuánto"),
    ("antena { eje: ancho, chasis: [120, 60, 0] mm, giro: 20 grados, eje_giro: largo }", "girar en su plano"),
    ("antena { eje: ancho, chasis: [120, 60, 20] mm, ranura { tamano: [0, 0, 0] mm } }", "tres lados"),
    ("antena { eje: ancho, chasis: [120, 60, 20] mm, ranura { tamano: [10, 10, 0] mm, centro: [500, 0, 0] mm } }",
     "no corta el chasis"),
    ("antena { eje: ancho, pieza { tamano: [20, 20, 0] mm } }", "las piezas van con un chasis"),
    ("antena { eje: ancho, chasis: [120, 60, 40] mm, pieza { tamano: [0, 0, 0] mm } }", "tres lados"),
    ("antena { eje: ancho, chasis: [120, 60, 40] mm, pieza pila { tamano: [40, 20, 10] mm, permitividad: 3 } }",
     "«pila» es de material y necesita más de una celda"),
    ("antena { eje: ancho, chasis: [120, 60, 40] mm, giro: [30, 0, 0] grados, pieza { tamano: [40, 20, 0] mm } }",
     "la pieza 1 es una chapa"),
    ("antena { eje: ancho, chasis: [120, 60, 40] mm, giro: [10, 20] grados }", "un ángulo, o tres"),
    ("antena { eje: ancho, chasis: [120, 60, 40] mm, giro: [0, 0, 10] grados, eje_giro: fondo }", "con tres ángulos"),
    ("antena { eje: ancho, perdidas: 0.02 }", "eso es de un parche"),
    ("antena { tipo: parche, eje: ancho, perdidas: 0.02 }", "entre el parche y la masa hay aire"),
])
def test_lo_que_no_cuadra_en_el_parche(session, inside, message):
    with pytest.raises(SceneError, match=message):
        session.run("cuerpo_3d c { region: torax }\nmicroondas_3d m { cuerpo: c, resolucion: 10 mm, " + inside + " }")


def test_el_chasis_con_forma_se_dibuja_con_su_silueta(session):
    """La caja son doce aristas sueltas; lo redondeado y el cilindro, dos contornos y las aristas que los unen."""
    scene = ("cuerpo_3d c {{ region: cabeza }}\nmicroondas_3d m {{ cuerpo: c, frecuencia: 0.9 GHz, "
             "antena {{ eje: ancho, distancia: 15 mm, chasis: [120, 60, 20] mm, detras: 10 mm{} }} }}")
    shapes = {name: [b.lines for b in session.preview(scene.format(name and ", forma: " + name), "m").beams
                     if b.label == "chasis"][0]
              for name in ("", "redondeada", "cilindro")}
    assert len(shapes[""]) == 12 and all(len(edge) == 2 for edge in shapes[""])
    for name in ("redondeada", "cilindro"):
        lines = shapes[name]
        assert len(lines) == 6, "los dos contornos y las cuatro aristas que los unen"
        assert len(lines[0]) > 40 and np.allclose(lines[0][0], lines[0][-1]), "el contorno se cierra"
        box = np.array([edge for line in shapes[""] for edge in line])
        assert np.all(np.array(lines[0]).min(axis=0) >= box.min(axis=0) - 1e-6), "la silueta cabe en la caja"
        assert np.all(np.array(lines[0]).max(axis=0) <= box.max(axis=0) + 1e-6)
    wide = [np.ptp(np.array(shapes[name][0]), axis=0) for name in ("redondeada", "cilindro")]
    assert sorted(np.round(wide[0], 6))[0] == 0.0, "lo redondeado tiene su contorno en la cara, que es plana"
    assert sorted(np.round(wide[1], 6))[0] == 0.0 and max(wide[1]) < max(wide[0]), "y el cilindro, en su sección"


def test_el_chasis_girado_y_sus_ranuras_se_dibujan_donde_estan(session):
    """El giro mueve las aristas, «detras» sigue midiendo hasta lo más cercano y la ranura gira con su chasis."""
    scene = ("cuerpo_3d c {{ region: cabeza }}\nmicroondas_3d m {{ cuerpo: c, frecuencia: 0.9 GHz, "
             "antena {{ eje: ancho, distancia: 15 mm, chasis: [100, 60, 20] mm, detras: 10 mm{} }} }}")

    def drawn(extra):
        beams = {b.label: b.lines for b in session.preview(scene.format(extra), "m").beams}
        box = np.array([point for line in beams["chasis"] for point in line])
        return box, np.mean(beams["antena"][0], axis=0), beams["chasis"]

    plain, at, _ = drawn("")
    way = np.mean(plain, axis=0) - at
    normal = int(np.argmax(np.abs(way)))
    assert normal == 2 and np.ptp(plain, axis=0) == pytest.approx([100, 60, 20])
    flat, _, lines = drawn(", giro: 90 grados")  # sin «eje_giro», en su plano: el eje por el que radia la antena
    assert len(lines) == 12 and np.ptp(flat, axis=0) == pytest.approx([60, 100, 20])
    tipped, at, _ = drawn(", giro: 30 grados, eje_giro: largo")
    tall = 30 * np.sin(np.pi / 6) + 10 * np.cos(np.pi / 6)  # lo que abulta hacia la antena, ya inclinado
    assert np.ptp(tipped, axis=0)[normal] == pytest.approx(2 * tall, abs=0.05)  # el dibujo redondea a 0.01 mm
    assert np.min(np.abs(tipped[:, normal] - at[normal])) == pytest.approx(10.0, abs=0.05)
    slot = ", ranura { tamano: [40, 6, 0] mm, centro: [0, 15, 0] mm }"
    straight, turned = (drawn(slot + extra)[2] for extra in ("", ", giro: 90 grados"))
    assert len(straight) == 24, "las doce aristas del chasis y las doce de la ranura"
    holes = [np.array([p for line in lines[12:] for p in line]) for lines in (straight, turned)]
    middles = [hole.mean(axis=0) - np.array([p for line in lines[:12] for p in line]).mean(axis=0)
               for hole, lines in zip(holes, (straight, turned))]
    assert np.ptp(holes[0], axis=0) == pytest.approx([40, 6, 20]), "el cero atraviesa todo el fondo"
    assert np.ptp(holes[1], axis=0) == pytest.approx([6, 40, 20])
    assert middles[0] == pytest.approx([0, 15, 0], abs=1e-6) and middles[1] == pytest.approx([-15, 0, 0], abs=1e-6)


@needs_numba
def test_una_ranura_en_la_placa_deja_pasar_hacia_la_cabeza(session):
    """La placa de detrás aparta el campo; con una ventana en medio aparta menos."""
    scene = ("cuerpo_3d c {{ region: cabeza }}\nmicroondas_3d m {{ cuerpo: c, frecuencia: 0.9 GHz, resolucion: 8 mm, "
             "antena {{ punto: [1600, 0, 165] mm, angulo: 90 grados, distancia: 24 mm, potencia: 0.25 W{} }} }}")
    took = []
    plate = ", chasis: [120, 80, 8] mm, detras: 8 mm"
    for extra in ("", plate, plate + ", ranura { tamano: [90, 24, 0] mm }"):
        session.run(scene.format(extra))
        took.append(float(session.names["m"].data["absorbed"]))
    assert took[1] < 0.95 * took[0], "la placa aparta el campo de la cabeza"
    assert took[1] < took[2], "y con la ventana aparta menos"


@needs_numba
def test_la_forma_del_chasis_cambia_lo_que_absorbe_la_cabeza(session):
    """El chasis apantalla y a la vez carga la antena, así que su forma se nota; el hueco de dentro, no."""
    scene = ("cuerpo_3d c {{ region: cabeza }}\nmicroondas_3d m {{ cuerpo: c, frecuencia: 0.9 GHz, resolucion: 8 mm, "
             "antena {{ punto: [1600, 0, 165] mm, angulo: 90 grados, distancia: 24 mm, potencia: 0.25 W, "
             "chasis: [120, 60, 16] mm, detras: 8 mm{} }} }}")
    took = {}
    for name in ("", ", forma: redondeada, cantos: 28 mm", ", forma: cilindro",
                 ", forma: redondeada, cantos: 28 mm, pared: 8 mm"):
        session.run(scene.format(name))
        took[name] = float(session.names["m"].data["absorbed"])
    for name in (", forma: redondeada, cantos: 28 mm", ", forma: cilindro"):
        assert abs(took[name] / took[""] - 1) > 0.1, f"con «{name.strip(', ')}» la cabeza no se lleva lo mismo"
    assert took[", forma: redondeada, cantos: 28 mm, pared: 8 mm"] == pytest.approx(
        took[", forma: redondeada, cantos: 28 mm"], rel=1e-9), "por fuera, una carcasa de metal es como la maciza"


def test_la_bobina_de_varias_vueltas_se_dibuja_en_espiral(session):
    """Con «vueltas» el dibujo es la espiral que se calcula, con su puente de vuelta, no un cuadrado suelto."""
    scene = ("cuerpo_3d c { region: torax }\nmicroondas_3d m { cuerpo: c, antena { tipo: espira, longitud: 60 mm, "
             "vueltas: 3, paso: 6 mm, distancia: 60 mm } }")
    view = session.preview(scene, "m")
    (lines,) = [b.lines for b in view.beams if b.label == "antena"]
    assert len(lines) == 1 and len(lines[0]) == 18  # tres vueltas, el salto entre ellas y el puente
    assert np.allclose(lines[0][0], lines[0][-1])  # el hilo se cierra sobre sí mismo
    depth = sorted({round(float(p[0]), 6) for p in lines[0]})  # el puente va por el plano de al lado
    assert len(depth) == 2 and depth[1] - depth[0] == pytest.approx(6.0, abs=0.5)


def test_la_espira_se_dibuja_como_un_cuadrado(session):
    scene = ("cuerpo_3d c { region: torax }\nmicroondas_3d m { cuerpo: c, "
             "antena { tipo: espira, longitud: 60 mm, distancia: 60 mm } }")
    view = session.preview(scene, "m")
    (lines,) = [b.lines for b in view.beams if b.label == "antena"]
    assert len(lines) == 1 and len(lines[0]) == 5  # el cuadrado cerrado
    assert np.allclose(lines[0][0], lines[0][-1])


def test_a_segment_keeps_its_own_cells(session):
    with pytest.raises(SceneError, match="resolución del segmento"):
        session.run("segmento_3d tramo { hueso: tibia }\nmicroondas_3d m { cuerpo: tramo, resolucion: 2 mm }")


def test_setup_view_needs_no_calculation(session):
    scene = PHONE + "microondas_3d lejos { cuerpo: cabeza, angulo: 90 grados }"
    near, far = (session.preview(scene, name) for name in ("movil", "lejos"))
    assert [b.label for b in near.beams] == ["antena"]
    assert [b.label for b in far.beams] == ["hacia dónde va la onda", "campo eléctrico"]
