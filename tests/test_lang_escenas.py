"""Lenguaje de escenas: cuerpos, materiales y simulaciones."""

import re
from pathlib import Path

import numpy as np
import pytest

from wavesim.lang import SceneError, Session
from wavesim.lang.reference import gallery, help_text, libraries, markdown
from wavesim.lang.registry import COMPONENTS, FUNCTIONS
from wavesim.lang.units import to_unit
from wavesim.lang.values import Image
from wavesim.lang.views import MovieView, save_views
from wavesim.materials.mri import MRI
from wavesim.materials.tissues import TISSUES
from wavesim.particles._transport import HAS_NUMBA
from wavesim.phantoms.phantom import TISSUE_INDEX

#: Lo que dan por definido los ejemplos de la referencia.
CONTEXT = """
cuerpo pierna { ancho: 24 mm, fractura { tipo: desplazada } }
cuerpo pierna_transversal { anatomia: pierna }
cuerpo rota = pierna_transversal con { fractura { angulo: 0 grados } }
ecografia eco { cuerpo: pierna, frecuencia: 1 MHz }
ecografia eco_rota = eco
ecografia eco_sana = eco con { cuerpo: pierna.intacto }
tac corte { cuerpo: pierna_transversal }
segmento_3d tramo { hueco: 1 mm }
cuerpo_3d vientre { region: abdomen }
cuerpo_3d cuello { region: cuello }
cuerpo_3d cabeza { region: cabeza }
onda onda_sana { cuerpo: pierna.intacto, emisor { posicion: [0, 4] mm }, receptor { posicion: [0, 20] mm } }
onda ultrasonidos { cuerpo: pierna, emisor { posicion: [0, 1] mm, ancho: 20 mm, senal: continua } }
onda onda_rota { cuerpo: pierna, emisor { posicion: [0, 4] mm }, receptor { posicion: [0, 20] mm } }
"""
#: Cuerpo pequeño y resolución gruesa: las simulaciones de estos tests comprueban la conexión, no la física
SMALL = "cuerpo c { ancho: 14 mm, profundidad: 16 mm, fractura { tipo: desplazada } }\n"
CROSS = "cuerpo t { anatomia: pierna, resolucion: 0.8 mm, fractura { angulo: 0 grados, hueco: 2 mm } }\n"


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    s = Session(tmp_path_factory.mktemp("escenas"))
    s.events = []
    s.emit = lambda kind, data: s.events.append((kind, data))
    return s


def phantom(session, code: str, dx=0.25e-3, **kw):
    session.run(code)
    return session.names["c"].phantom(dx, **kw)


def fraction(ph, key: str) -> float:
    return float(np.mean(ph.labels == TISSUE_INDEX[key]))


# --------------------------------------------------------------------------
# Referencia y ejemplos
# --------------------------------------------------------------------------
@pytest.mark.parametrize("spec", [*COMPONENTS.values(), *FUNCTIONS.values()], ids=lambda s: s.name)
def test_reference_examples_are_valid(session, spec):
    check = session.check(CONTEXT + spec.example)
    assert check.ok, check.errors


def test_reference_file_is_up_to_date():
    path = Path(__file__).parents[1] / "docs" / "referencia.md"
    assert path.read_text(encoding="utf-8") == markdown(), "ejecuta «python -m wavesim.lang.reference»"


@pytest.mark.parametrize("item", gallery(), ids=lambda g: g["id"])
def test_gallery_scenes_are_valid(session, item):
    assert item["title"] and item["summary"]
    check = session.check(item["code"])
    assert check.ok, check.errors
    assert check.planned


@pytest.mark.parametrize("name, count", [("docs/lenguaje.md", 10), ("README.md", 1), ("README.es.md", 1)])
def test_scenes_of_the_documents_are_valid(session, name, count):
    text = (Path(__file__).parents[1] / name).read_text(encoding="utf-8")
    blocks = re.findall(r"```onda\n(.*?)```", text, re.S)
    assert len(blocks) >= count
    for block in blocks:
        check = session.check(block)
        assert check.ok, (block, check.errors)


def test_libraries_load(session):
    for name, materials in libraries().items():
        assert materials
        session.run(f'usar "{name}"\n' + "\n".join(f"{m}.impedancia" for m in materials))


def test_help():
    assert "frecuencia" in help_text("ecografia") and "Obligatorio" in help_text("ecografia")
    assert "maximo(" in help_text("maximo")
    assert "ecografia" in help_text() and "ecografia" in help_text("ecografa")
    assert "Repite" in help_text("para")


# --------------------------------------------------------------------------
# Cuerpos
# --------------------------------------------------------------------------
def test_body_fracture_and_derived_bodies(session):
    ph = phantom(session, "cuerpo c { ancho: 30 mm, fractura { tipo: transversal, hueco: 2 mm } }")
    assert ph.masks["fracture"].any()
    z = to_unit(session.names["c"].get("hueso"), "m")
    j, i = ph.grid.index_of(0.0, z + 1.5e-3)
    assert TISSUE_INDEX["hematoma"] == ph.labels[j, i]
    intact = session.names["c"].get("intacto").phantom(0.25e-3)
    assert "fracture" not in intact.masks or not intact.masks["fracture"].any()
    assert intact.labels[j, i] == TISSUE_INDEX["cortical_bone"]


def test_with_modifies_only_what_it_says(session):
    session.run("""
        cuerpo a { ancho: 20 mm, grasa: 6 mm, fractura { tipo: fisura, hueco: 0.4 mm } }
        cuerpo b = a con { ancho: 24 mm, fractura { semanas: 6 semanas } }
        cuerpo sin = a con { fractura: ninguna }
    """)
    a, b, without = (session.names[k] for k in ("a", "b", "sin"))
    assert b.args["grasa"] == 6 and b.args["ancho"] == 24 and a.args["ancho"] == 20
    assert b.fracture.args["tipo"] == "fisura" and b.fracture.args["hueco"] == 0.4
    assert a.fracture.args["semanas"] is None
    assert without.fracture is None


def test_with_also_modifies_what_goes_inside(session):
    """«fractura_3d», «transductor» o un emisor con nombre son componentes de dentro, no parámetros."""
    session.run("""
        cuerpo_3d a { region: pierna, fractura_3d { hueco: 3 mm, inclinacion: 30 grados } }
        cuerpo_3d b = a con { fractura_3d { hueco: 5 mm } }
    """)
    before, after = (session.names[k].fracture for k in ("a", "b"))
    assert (before.gap, after.gap) == pytest.approx((3e-3, 5e-3)) and after.tilt_deg == pytest.approx(30)
    session.run(SMALL + """
        onda a { cuerpo: c, duracion: 3 us
                 emisor uno { posicion: [0, 1] mm, ancho: 6 mm }, emisor dos { posicion: [3, 1] mm, ancho: 5 mm } }
        onda b = a con { emisor uno { frecuencia: 2 MHz } }
    """)
    one, two = sorted(session.names["b"].args.of_type("emisor"), key=lambda e: e.name != "uno")
    assert (one.name, one.args["ancho"], one.args["frecuencia"]) == ("uno", 6, 2) and two.args["ancho"] == 5


@pytest.mark.parametrize("shape, area", [
    ("circulo { centro: [0, 10] mm, radio: 4 mm, material: agua }", np.pi * 16),
    ("elipse { centro: [0, 10] mm, semiejes: [6, 3] mm, giro: 30 grados, material: agua }", np.pi * 18),
    ("rectangulo { centro: [0, 10] mm, ancho: 8 mm, alto: 4 mm, giro: 45 grados, material: agua }", 32),
    ("poligono { puntos: [[-4, 5], [4, 5], [0, 13]] mm, material: agua }", 32),
    ("linea { desde: [-6, 4] mm, hasta: [6, 13] mm, grosor: 1 mm, material: agua }", 15 + np.pi / 4),
    ("anillo { centro: [0, 10] mm, radio: 6 mm, grosor: 2 mm, material: agua }", np.pi * 20),
    ("capa { desde: 5 mm, grosor: 4 mm, material: agua }", 80),
])
def test_shapes_have_the_right_area(session, shape, area):
    body = "cuerpo c { anatomia: vacio, relleno: grasa, ancho: 20 mm, profundidad: 20 mm\n" + shape + " }"
    assert 400 * fraction(phantom(session, body, 0.05e-3), "water") == pytest.approx(area, rel=0.02)


def test_shapes_replace_only_the_given_tissues_and_leave_a_contour(session):
    ph = phantom(session, """cuerpo c {
        ancho: 20 mm
        rectangulo placa { centro: [0, 8] mm, ancho: 10 mm, alto: 6 mm, material: agua, solo_en: [hueso_cortical] }
    }""")
    inside = ph.masks["placa"]
    assert inside.any() and np.all(ph.labels[inside] == TISSUE_INDEX["water"])
    before = session.names["c"].get("intacto")  # sin fractura es el mismo cuerpo
    assert before is session.names["c"]


def test_outside_changes_but_water_shapes_stay(session):
    code = "cuerpo c { ancho: 20 mm, circulo { centro: [0, 20] mm, radio: 2 mm, material: agua } }"
    ph = phantom(session, code, outside="air")
    j, i = ph.grid.index_of(0.0, 20e-3)
    assert ph.labels[0, 0] == TISSUE_INDEX["air"] and ph.labels[j, i] == TISSUE_INDEX["water"]


def test_custom_material_in_a_body(session):
    ph = phantom(session, """
        material gel { base: agua, velocidad: 1700 m/s, densidad: 1.2 g/cm3 }
        cuerpo c { anatomia: vacio, relleno: gel }
        comprobar gel.impedancia == 1700 m/s * 1200 kg/m3
    """)
    assert [TISSUES[k].name for k in ph.present_tissues()] == ["gel"]


def test_impossible_bodies_are_explained(session):
    for code, message in (
        ("cuerpo c { anatomia: tibia, corte: transversal }", "sólo está en corte longitudinal"),
        ("cuerpo c { anatomia: vacio, fractura { } }", "no tiene hueso"),
        ("cuerpo c { anatomia: pierna, fractura { escalon: 1 mm } }", "corte longitudinal"),
        ("material m { composicion: \"Xx 100\" }", "Xx"),
        ("cuerpo c { ancho: 500 mm, resolucion: 0.005 mm }\nluz { cuerpo: c }", "millones de celdas"),
    ):
        with pytest.raises(SceneError, match=message):
            session.run(code)


# --------------------------------------------------------------------------
# Simulaciones
# --------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("code, results", [
    (SMALL + "ecografia s { cuerpo: c, frecuencia: 1 MHz }", ["imagen", "amplitud", "pelicula", "presion_maxima"]),
    (CROSS + "ecografia s { cuerpo: t con { resolucion: auto }, frecuencia: 0.8 MHz, sonda { elementos: 16 } }",
     ["imagen"]),
    (SMALL + "ecografia s { cuerpo: c, frecuencia: 1 MHz, emision: sintetica, salto: 4, ruido: -40 dB }", ["imagen"]),
    ("cuerpo a { anatomia: antebrazo, resolucion: 0.3 mm }\necografia s { cuerpo: a, frecuencia: 1.5 MHz, "
     "profundidad: 12 mm, flujo: 0.2 m/s, emisiones: 4, sonda { elementos: 16 } }",
     ["imagen", "velocidad", "potencia_flujo", "espectro"]),
    (SMALL + """onda s { cuerpo: c, emisor { posicion: [0, 1] mm, ancho: 6 mm, angulo: 10 grados }
        receptor r { posicion: [0, 12] mm }, receptor { posicion: [2, 12] mm, mide: velocidad_z } }""",
     ["pelicula", "presion_maxima", "senales"]),
    (SMALL + "microondas s { cuerpo: c, frecuencia: 5 GHz, resolucion: 0.6 mm }", ["campo", "onda", "sar"]),
    (SMALL + "microondas s { cuerpo: c, frecuencia: 5 GHz, banda: [3, 8] GHz, puntos_espectro: 6, resolucion: "
     "0.6 mm }", ["campo", "onda", "sar", "espectro"]),
    (CROSS + "impedancia s { cuerpo: t, referencia: t.intacto }",
     ["corriente", "potencial", "tensiones", "cambio", "reconstruccion"]),
    (CROSS + "impedancia s { cuerpo: t, referencia: t.intacto, metodo: noser }", ["reconstruccion"]),
    (SMALL + "luz s { cuerpo: c }", ["fluencia"]),
    (SMALL + "luz s { cuerpo: c, metodo: montecarlo, fotones: 2000, fuente: [0, 6] mm }", ["fluencia"]),
    (SMALL + "radiografia s { cuerpo: c, tubo: tubo { energia: 60 keV } }", ["perfil", "atenuacion"]),
    (CROSS + "tac s { cuerpo: t, proyecciones: 60 }", ["imagen"]),
    (CROSS + "tac s { cuerpo: t, proyecciones: 40, haz: abanico, reconstruccion: iterativa, iteraciones: 2 }",
     ["imagen"]),
    (SMALL + "resonancia s { cuerpo: c, secuencia: STIR }", ["imagen"]),
    (SMALL + "resonancia s { cuerpo: c, secuencia: DWI, voxel: 1 mm }", ["imagen", "adc"]),
    ("segmento_3d t { hueso: radio, longitud: 6 mm, resolucion: 1 mm }\nradiografia_3d s { cuerpo: t }", ["imagen"]),
    ("segmento_3d t { hueso: radio, longitud: 6 mm, resolucion: 1 mm, hueco: 1 mm }\n"
     "tac_3d s { cuerpo: t, proyecciones: 40, media_vuelta: verdadero }",
     ["transversal", "longitudinal", "frontal"]),
    (SMALL + "resonancia s { cuerpo: c, voxel: 1 mm, motor: bloch, secuencia: GRE }", ["imagen"]),
    (SMALL + "resonancia s { cuerpo: c, voxel: 1 mm, motor: bloch, secuencia: UTE, disparos: 30 }", ["imagen"]),
    (SMALL + "resonancia s { cuerpo: c, voxel: 1 mm, motor: bloch, trayectoria: espiral }", ["imagen"]),
    (SMALL + "resonancia s { cuerpo: c, voxel: 1.5 mm, motor: bloch, secuencia: DWI, trayectoria: epi }", ["imagen"]),
    (SMALL + "penetracion s { cuerpo: c, puntos: 5 }", ["perdida"]),
], ids=lambda v: re.search(r"\n(\w+) s", v)[1] if isinstance(v, str) else "")
def test_simulations_give_their_results(session, code, results):
    assert session.check(code).ok
    session.run(code)
    sim = session.names["s"]
    assert sim.views()
    for name in results:
        value = sim.get(name)
        for item in value.values() if hasattr(value, "values") else [value]:
            for view in item.views():
                payload = view.payload()
                assert payload["kind"] and payload["title"]
                numbers = [a for a in view.arrays().values() if a.dtype.kind == "f"]
                assert numbers and all(np.isfinite(a).any() for a in numbers), name


def test_el_doppler_necesita_sangre_que_corra_y_una_tanda_de_ondas_planas(session):
    """Los parámetros del Doppler sin flujo, las emisiones que no valen y los vasos que no se ven."""
    arm = "cuerpo a { anatomia: antebrazo, resolucion: 0.4 mm }\n"
    scan = "ecografia s { cuerpo: a, frecuencia: 1 MHz, profundidad: 12 mm, sonda { elementos: 12 }"
    for code, message in (
        (arm + scan + ", prf: 8 kHz }", "aquí la sangre está quieta"),
        (arm + scan + ", flujo: 0.2 m/s, armonico: verdadero }", "escucha la frecuencia que emite"),
        (arm + scan + ", flujo: 0.2 m/s, emision: sintetica }", "una tanda por línea"),
        (arm + scan + ", flujo: 0.2 m/s, angulos: [-5, 5] grados }", "un solo ángulo"),
        (arm + scan + ", vectorial: verdadero }", "aquí la sangre está quieta"),
        (arm + scan + ", pulso: 1.2 Hz }", "aquí la sangre está quieta"),
        (arm + scan + ", flujo: 0.2 m/s, fase_latido: 10 % }", "aquí la sangre corre siempre igual"),
        (arm + scan + ", flujo: 0.2 m/s, vectorial: verdadero, angulos: [8, 8] grados }", "dos ángulos distintos"),
        (SMALL + "ecografia s { cuerpo: c, frecuencia: 1 MHz, flujo: 0.2 m/s }", "no hay ningún vaso"),
    ):
        with pytest.raises(SceneError, match=message):
            session.run(code)
    session.run(arm + scan + " }")  # sin flujo, el modo B de siempre
    with pytest.raises(SceneError, match="necesita sangre en movimiento"):
        session.names["s"].get("velocidad")


@pytest.mark.filterwarnings("ignore")
def test_el_doppler_vectorial_y_el_latido_en_el_lenguaje(session):
    arm = "cuerpo a { anatomia: antebrazo, resolucion: 0.4 mm }\n"
    code = arm + ("ecografia s { cuerpo: a, frecuencia: 1.5 MHz, profundidad: 12 mm, flujo: 0.3 m/s, emisiones: 4, "
                  "sonda { elementos: 16 }, vectorial: verdadero, pulso: 1.2 Hz, fase_latido: 12 % }")
    plain = session.check(code.replace(", vectorial: verdadero", ", angulos: [15] grados"))  # misma inclinación
    check = session.check(code)
    assert "8 emisión(es)" in check.planned[0].detail  # dos ángulos por cada emisión de la tanda
    assert check.planned[0].seconds == pytest.approx(2 * plain.planned[0].seconds, rel=1e-6)
    session.run(code)
    sim = session.names["s"]
    for name in ("velocidad", "velocidad_lateral", "velocidad_total", "direccion_flujo"):
        view = sim.get(name).views()[0]
        assert any(np.isfinite(a).any() for a in view.arrays().values() if a.dtype.kind == "f"), name
    lateral, axial = sim.data["lateral"], sim.data["velocity"]
    assert np.any(lateral != 0) and np.any(axial != 0)
    beat = sim.get("latido")  # la forma de onda: el pico es «flujo» y el suelo, el 30 % (resistencia 0.7)
    assert beat.y.max() == pytest.approx(0.3, rel=1e-2) and beat.y.min() == pytest.approx(0.09, rel=1e-2)
    with pytest.raises(SceneError, match="un solo ángulo"):
        sim.get("espectro")
    session.run(arm + "ecografia s { cuerpo: a, frecuencia: 1.5 MHz, profundidad: 12 mm, flujo: 0.3 m/s, "
                      "emisiones: 4, sonda { elementos: 16 } }")
    for name, message in (("velocidad_lateral", "vectorial"), ("latido", "no lleva latido")):
        with pytest.raises(SceneError, match=message):
            session.names["s"].get(name)


def test_la_tanda_doppler_cuesta_una_simulacion_por_emision(session):
    arm = "cuerpo a { anatomia: antebrazo, resolucion: 0.4 mm }\n"
    plain = session.check(arm + "ecografia s { cuerpo: a, frecuencia: 1 MHz, profundidad: 12 mm }")
    doppler = session.check(arm + "ecografia s { cuerpo: a, frecuencia: 1 MHz, profundidad: 12 mm, "
                                  "flujo: 0.2 m/s, emisiones: 6 }")
    assert "6 emisión(es)" in doppler.planned[0].detail
    assert doppler.planned[0].seconds == pytest.approx(6 * plain.planned[0].seconds, rel=1e-6)


def test_wave_travels_at_the_speed_of_sound(session):
    """Retardo entre dos receptores en agua: distancia entre la velocidad del agua."""
    session.run("""
        cuerpo c { anatomia: vacio, ancho: 20 mm, profundidad: 24 mm }
        onda s { cuerpo: c, moteado: falso
          emisor { posicion: [0, 1] mm, ancho: 18 mm, frecuencia: 1 MHz }
          receptor a { posicion: [0, 5] mm }, receptor b { posicion: [0, 17] mm } }
        sea v = 12 mm / retardo(s.senales["a"], s.senales["b"])
    """)
    expected = to_unit(session.run_line("agua.velocidad"), "m/s")
    assert to_unit(session.names["v"], "m/s") == pytest.approx(expected, rel=0.01)


def test_movie_leaves_out_the_absorbing_border(session):
    session.run(SMALL + "onda s { cuerpo: c, duracion: 5 us, emisor { posicion: [0, 1] mm } }")
    movie = session.names["s"].views()[0]
    assert isinstance(movie, MovieView)
    assert movie.frames.shape[1:] == movie.background.shape
    assert movie.extent_mm == pytest.approx((-7, 7, 0, 16), abs=0.6)


def test_movie_frame_can_be_saved_as_an_image(tmp_path):
    """La opacidad se calcula en float32 y no debe pasar de 1, ni por el redondeo: matplotlib la rechaza."""
    tops = np.linspace(0.1, 3, 400, dtype=np.float32)
    frames = np.broadcast_to(tops, (4, 6, 400)) * np.float32([1, -1])[None, [0, 1] * 3, None]
    view = MovieView("p", frames, np.arange(4) * 1e-6, (0, 40, 0, 6), np.zeros((6, 400)))
    assert np.abs(view._compressed()[0]).max() == 1
    save_views([view], tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 1000


def test_results_are_reused(session):
    code = SMALL + "luz s { cuerpo: c, longitud_onda: 810 nm }"
    session.run(code)
    session.events.clear()
    assert session.check(code).planned[0].cached
    session.run("# un comentario\n" + code.replace("luz s", "luz otra"))
    states = [d["state"] for kind, d in session.events if kind == "simulacion"]
    assert states == ["repetida"]


def test_check_does_not_simulate_and_estimates_cost(session):
    check = session.check(SMALL + """
        ecografia e { cuerpo: c, frecuencia: 7 MHz }
        sea p = posicion_maximo(e.amplitud)
        si maximo(e.amplitud) > 1 { luz a { cuerpo: c } } sino { luz b { cuerpo: c } }
        tabla { columnas: ["x"], fila: [p[1]] }
        ecografia seguida { cuerpo: c, foco: p[2], emision: focalizada }
    """)
    assert check.ok, check.errors
    assert [p.type for p in check.planned] == ["ecografia", "luz", "luz", "ecografia"]
    assert check.planned[0].seconds > 0.5 and check.planned[0].memory_mb > 1
    assert "anterior" in check.planned[-1].detail


def test_comparison_measures_the_lesion(session):
    session.run(CROSS + """
        resonancia sana { cuerpo: t.intacto, secuencia: STIR, voxel: 0.8 mm }
        resonancia rota = sana con { cuerpo: t }
        comparacion k { sana: sana, rota: rota }
        sea v = k.visibilidad
    """)
    assert to_unit(session.names["v"], "dB") > 10  # el hematoma brilla en STIR
    assert len(session.names["k"].views()) == 4
    with pytest.raises(SceneError, match="ninguna lesión"):
        session.run_line("comparacion { sana: rota, rota: sana }")


@pytest.mark.parametrize("name", ["a.png", "a.npz", "carpeta/a.svg"])
def test_save_image(session, name):
    session.run(SMALL + f'luz s {{ cuerpo: c }}\nguardar s.fluencia en "{name}"')
    assert (session.workdir / name).stat().st_size > 1000


def test_save_table_and_curve(session):
    session.run("""
        guardar tabla { columnas: ["a", "b"], fila: ["x", 2 mm] } en "t.csv"
        guardar curva([1, 2] MHz, [3, 4] dB) en "c.csv"
    """)
    assert "x" in (session.workdir / "t.csv").read_text(encoding="utf-8")
    assert len((session.workdir / "c.csv").read_text(encoding="utf-8").splitlines()) == 3


def test_analysis_functions(session):
    session.run("""
        sea x = repartir(0 us, 10 us, 401)
        sea fase = [2 * pi * t * (2 MHz) para t en x]
        sea c = curva(x, [sen(f) para f en fase])
        sea f0 = posicion_maximo(espectro(c))
        sea pico = curva([0, 1, 2, 3, 4] mm, [0, 0, 2, 0, 0])
    """)
    assert to_unit(session.names["f0"], "MHz") == pytest.approx(2, abs=0.05)
    assert to_unit(session.run_line("anchura(pico)"), "mm") == pytest.approx(1)
    assert to_unit(session.run_line("valor(pico, 1.5 mm)"), "") == pytest.approx(1)
    assert session.run_line("reflexion(musculo, musculo)") == 0
    assert to_unit(session.run_line("longitud_de_onda(agua, 1.5 MHz)"), "mm") == pytest.approx(1, rel=0.03)




@pytest.mark.parametrize("polarization", ["perpendicular", "plano"])
def test_a_band_gives_the_field_of_the_single_frequency_and_a_spectrum(session, polarization):
    """Un solo pulso da a la «frecuencia» lo mismo que la simulación de esa frecuencia sola (1.3 % de diferencia
    medida en el SAR, por el modelo de Debye y por cómo cada solver emite la onda)."""
    session.run(SMALL + f"microondas a {{ cuerpo: c, frecuencia: 5 GHz, resolucion: 0.6 mm, polarizacion: "
                f"{polarization} }}\nmicroondas b = a con {{ banda: [3, 8] GHz, puntos_espectro: 6 }}")
    single, band = session.names["a"].data, session.names["b"].data
    assert np.abs(band["sar"] - single["sar"]).max() < 0.03 * single["sar"].max()
    assert np.abs(band["amplitud"] - single["amplitud"]).max() < 0.02 * single["amplitud"].max()
    spectrum = session.names["b"].get("espectro")
    assert spectrum.x[0] == pytest.approx(3e9) and spectrum.x[-1] == pytest.approx(8e9)
    assert 5e9 in spectrum.x and spectrum.x.size == 7  # las seis de la banda y la de las imágenes
    assert spectrum.y.min() > 0
    with pytest.raises(SceneError, match="el espectro sale con «banda»"):
        session.names["a"].get("espectro")


@pytest.mark.parametrize("band, message", [
    ("[3]", "dos frecuencias"), ("[8, 3]", "dos frecuencias"), ("[3, 4]", "tiene que estar dentro de la «banda»"),
    ("[3, 200]", "hasta 100 GHz"),
])
def test_a_band_has_to_be_two_frequencies_around_the_frequency(session, band, message):
    with pytest.raises(SceneError, match=message):
        session.run(SMALL + f"microondas s {{ cuerpo: c, frecuencia: 5 GHz, banda: {band} GHz }}")


def test_the_in_plane_field_estimate_uses_the_numpy_speed():
    """Sin núcleo compilado, el modo en el plano tarda más que el perpendicular en la misma malla."""
    s = Session()
    seconds = [s.check(SMALL + f"microondas s {{ cuerpo: c, resolucion: 0.3 mm, polarizacion: {p} }}"
                       ).planned[0].seconds for p in ("perpendicular", "plano")]
    assert seconds[1] > 2 * seconds[0]


def test_the_scatter_estimator_of_a_tomography_is_chosen_and_checked(session):
    """«primer_orden» corrige la dispersa con otro modelo que el que la añade, y sólo tiene sentido al corregir."""
    base = CROSS + "tac s { cuerpo: t, proyecciones: 16, fotones: 1e6, "
    with pytest.raises(SceneError, match="sólo se usa al corregir") as error:
        session.run(base + "dispersa: verdadero, estimador_dispersa: primer_orden }")
    assert error.value.param == "estimador_dispersa"
    with pytest.raises(SceneError, match="dispersa"):
        session.run(base + "corregir_dispersa: verdadero, estimador_dispersa: primer_orden }")
    if not HAS_NUMBA:
        with pytest.raises(SceneError, match="Numba"):
            session.run(base + "dispersa: verdadero, corregir_dispersa: verdadero, estimador_dispersa: primer_orden }")
        return
    session.run(base + "dispersa: verdadero, largo: 40 mm, resolucion: 1.5 mm }\n"
                "tac corregido = s con { corregir_dispersa: verdadero, estimador_dispersa: primer_orden }")
    assert session.names["corregido"].prop_imagen().data.shape == session.names["s"].prop_imagen().data.shape


def test_copies_are_announced_with_their_name():
    events = []
    session = Session(emit=lambda kind, data: events.append((kind, data)))
    session.run(SMALL + "microondas a { cuerpo: c }\nmicroondas b = a con { frecuencia: 3 GHz }")
    assert [d["name"] for k, d in events if k == "simulacion" and d["state"] == "empieza"] == ["a", "b"]


@pytest.mark.parametrize("options, message", [
    ("trayectoria: radial", "simular los espines"), ("motor: bloch, disparos: 10", "un disparo por fila"),
    ("motor: bloch, trayectoria: espiral, ancho_banda: 200 Hz", "los gradientes del equipo"),
    ("motor: bloch, secuencia: UTE, trayectoria: cartesiana", "no cabe en una lectura cartesiana"),
    ("secuencia: DWI, motor: bloch, flujo: 0.2 m/s, velocidad_maxima: 1 m/s", "no caben en la misma lectura"),
    ("direccion_difusion: fibras", "es de la difusión"), ("modelo_difusion: completo", "es de la difusión"),
    ("motor: bloch, trayectoria: epi, disparos: 4", "en un solo disparo"),
    ("motor: bloch, trayectoria: epi, corregir_campo: verdadero", "desplaza en vez de emborronar"),
    ("motor: bloch, secuencia: UTE, trayectoria: epi", "no cabe en una lectura EPI"),
    ("motor: bloch, perfil_flujo: tapon", "la sangre está quieta"),
])
def test_resonance_options_that_do_not_go_together(session, options, message):
    with pytest.raises(SceneError, match=message) as error:
        session.run(SMALL + f"resonancia s {{ cuerpo: c, {options} }}")
    assert error.value.hint


def test_la_difusion_apaga_el_agua_y_mide_su_coeficiente(session):
    """La secuencia DWI trae su propio peso de difusión, y de ahí sale el mapa de ADC."""
    session.run("""cuerpo c { anatomia: vacio, relleno: musculo, ancho: 20 mm, profundidad: 20 mm
  circulo charco { centro: [0, 10] mm, radio: 5 mm, material: liquido_cefalorraquideo }
}
resonancia agua { cuerpo: c, secuencia: T2, voxel: 1 mm, senal_ruido: 0 }
resonancia dwi { cuerpo: c, secuencia: DWI, voxel: 1 mm, senal_ruido: 0 }
""")
    plain, weighted = (session.names[n].data["image"] for n in ("agua", "dwi"))
    middle = (slice(8, 12), slice(8, 12))  # dentro del charco de líquido, lejos del borde
    assert weighted[middle].max() < 0.1 * plain[middle].max(), "el agua libre se apaga del todo"
    adc = session.names["dwi"].data["adc"]
    assert np.median(adc[middle]) == pytest.approx(MRI["csf"].adc, rel=0.1)
    assert isinstance(session.names["dwi"].get("adc"), Image)
    with pytest.raises(SceneError, match="sale con «difusion»"):
        session.names["agua"].get("adc")


def test_la_perfusion_apaga_de_mas_a_los_organos_irrigados_con_b_pequeno(session):
    body = """cuerpo c { anatomia: vacio, relleno: musculo, ancho: 20 mm, profundidad: 20 mm
  circulo viscera { centro: [0, 10] mm, radio: 5 mm, material: higado }
}
"""
    scan = "{ cuerpo: c, secuencia: PD, difusion: 50 s/mm2, voxel: 1 mm, senal_ruido: 0"
    session.run(body + f"resonancia tejido {scan} }}\nresonancia sangre {scan}, modelo_difusion: completo }}")
    middle = (slice(8, 12), slice(8, 12))
    plain, whole = (np.median(session.names[n].data["adc"][middle]) for n in ("tejido", "sangre"))
    assert plain == pytest.approx(MRI["liver"].adc, rel=0.1) and whole > 3 * plain
    assert session.names["sangre"].get("adc").vmax > session.names["tejido"].get("adc").vmax


def test_a_lo_largo_de_las_fibras_el_musculo_difunde_mas(session):
    body = "cuerpo c { anatomia: vacio, relleno: musculo, ancho: 20 mm, profundidad: 20 mm }\n"
    scan = "{ cuerpo: c, secuencia: DWI, voxel: 1 mm, senal_ruido: 0, direccion_difusion:"
    session.run(body + f"resonancia largo {scan} fibras }}\nresonancia ancho {scan} transversal }}")
    muscle = MRI["muscle"]
    along, across = (np.median(session.names[n].data["adc"][8:12, 8:12]) for n in ("largo", "ancho"))
    assert along == pytest.approx(muscle.adc * muscle.along, rel=0.03)
    assert across == pytest.approx(muscle.adc * (3 - muscle.along) / 2, rel=0.03)


SEGMENT = ("segmento_3d t { hueso: tibia, longitud: 16 mm, resolucion: 0.8 mm, hueco: 1.6 mm, arco: 120 grados, "
           "giro: 90 grados }\n")


def test_partial_fracture_of_a_segment(session):
    """La fractura mira a y positiva: el corte frontal la enseña sólo en esa pared y el longitudinal no la toca."""
    session.run(SEGMENT + "tac_3d v { cuerpo: t, proyecciones: 90, fotones: 1e7 }\n"
                "tac_3d sano { cuerpo: t.intacto, proyecciones: 90, fotones: 1e7 }")
    v, healthy = session.names["v"], session.names["sano"]
    front = v.prop_frontal()
    drop = healthy.prop_frontal().data - front.data
    middle, right, left = np.abs(front.x) < 0.5e-3, np.abs(front.z - 9e-3) < 1e-3, np.abs(front.z + 9e-3) < 1e-3
    assert drop[np.ix_(right, middle)].mean() > 1000
    assert abs(drop[np.ix_(left, middle)].mean()) < 60
    assert np.abs(healthy.prop_longitudinal().data - v.prop_longitudinal().data).max() < 300
    assert front.axes == ("x", "lateral y") and front.outlines and not v.prop_longitudinal().outlines
    # El centro del hueso es z = 0, como en los cuerpos de corte transversal
    cut = v.prop_transversal()
    assert cut.data[np.argmin(np.abs(cut.z)), np.argmin(np.abs(cut.x))] < 500


def test_plate_direction(session):
    """De lado la fractura queda en el centro de la placa y de frente en un borde."""
    session.run(SEGMENT + "para g en [0, 90] {\n"
                "  radiografia_3d rota[g] { cuerpo: t, angulo: g * 1 grados, fotones: 1e9 }\n"
                "  radiografia_3d sana[g] { cuerpo: t.intacto, angulo: g * 1 grados, fotones: 1e9 }\n}")
    center = []
    for angle in (0, 90):
        broken, healthy = (session.names[k].get(angle).prop_imagen() for k in ("rota", "sana"))
        lost = (healthy.data - broken.data)[:, np.abs(broken.x) < 0.5e-3].mean(axis=1)
        center.append(abs(np.sum(lost * broken.z) / lost.sum()))
    assert center[0] > 6e-3 and center[1] < 1e-3


@pytest.mark.parametrize("code, message", [
    ("segmento_3d t { hueco: 0.1 mm }", "más estrecha que una celda"),
    ("segmento_3d t { hueco: 1 mm, posicion: 40 mm }", "fuera del segmento"),
    ("segmento_3d t { cortical: 14 mm }", "grosor cortical"),
    ("segmento_3d t { longitud: 300 mm, resolucion: 0.05 mm }", "millones de celdas"),
    ("segmento_3d t { }\ntac_3d v { cuerpo: t, corte: 20 mm }", "fuera del cuerpo"),
])
def test_impossible_segments(session, code, message):
    with pytest.raises(SceneError, match=message) as error:
        session.run(code)
    assert error.value.param


@pytest.mark.filterwarnings("ignore")
@pytest.mark.skipif(not HAS_NUMBA, reason="la importancia necesita Numba")
def test_la_luz_reparte_los_fotones_por_importancia_y_mide_lo_mismo(session):
    light = SMALL + "luz s { cuerpo: c, metodo: montecarlo, fotones: %d, semilla_ruido: %d, importancia: %s }"
    plain = []
    for seed in (1, 2):
        session.run(light % (20_000, seed, "ninguna"))
        plain.append(session.names["s"].get("transmision"))
    session.run(light % (6_000, 3, "abajo"))
    assert session.names["s"].get("transmision") == pytest.approx(np.mean(plain), rel=0.25)
    with pytest.raises(SceneError, match="sólo vale con «metodo: montecarlo»"):
        session.run(SMALL + "luz s { cuerpo: c, importancia: abajo }")
