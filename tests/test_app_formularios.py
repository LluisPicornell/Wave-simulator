"""Cambios en el código de una escena desde los formularios de la aplicación (``wavesim.app.edits``)."""

import pytest

from wavesim.app.edits import add, outline, remove, set_param
from wavesim.lang import SceneError, Session
from wavesim.lang.reference import gallery
from wavesim.lang.registry import COMPONENTS

SCENE = """# Una pierna rota
cuerpo pierna {
  anatomia: tibia   # el hueso
  ancho: 30 mm
  fractura { tipo: fisura, hueco: 0.4 mm }
}

# La sonda de siempre
ecografia eco { cuerpo: pierna, frecuencia: 3 MHz }
mostrar eco
"""


def start(text: str, name: str) -> int:
    def walk(nodes):
        for c in nodes:
            yield c
            yield from walk(c["children"])
    return next(c["start"] for c in walk(outline(text)) if name in (c["name"], c["type"]))


def test_outline_describes_the_scene():
    body, eco = outline(SCENE)
    assert (body["type"], body["name"], body["line"]) == ("cuerpo", "pierna", 2)
    assert body["params"] == {"anatomia": "tibia", "ancho": "30 mm"}
    assert body["children"][0]["params"] == {"tipo": "fisura", "hueco": "0.4 mm"}
    assert eco["params"]["frecuencia"] == "3 MHz" and SCENE[eco["start"]:eco["end"]].endswith("}")


def test_outline_looks_inside_loops_and_copies():
    text = """cuerpo a { }
para f in_ en [1] { }
""".replace("para f in_ en [1] { }", "para f en [1, 2] MHz { ecografia eco[f] { cuerpo: a, frecuencia: f } }\n"
            "cuerpo b = a con { ancho: 20 mm }")
    a, eco, b = outline(text)
    assert eco["name"] == "eco[f]" and b["base"] == "a" and b["type"] == "cuerpo" and b["params"] == {"ancho": "20 mm"}


@pytest.mark.parametrize("name, param, value, old, new", [
    ("pierna", "ancho", "24 mm", "  ancho: 30 mm\n", "  ancho: 24 mm\n"),
    ("pierna", "grasa", "9 mm", "  ancho: 30 mm\n", "  ancho: 30 mm\n  grasa: 9 mm\n"),
    ("pierna", "anatomía", "muslo", "anatomia: tibia   # el hueso", "anatomia: muslo   # el hueso"),
    ("pierna", "ancho", None, "  ancho: 30 mm\n", ""),
    ("fractura", "hueco", None, "tipo: fisura, hueco: 0.4 mm", "tipo: fisura"),
    ("fractura", "tipo", None, "tipo: fisura, hueco: 0.4 mm", "hueco: 0.4 mm"),
    ("fractura", "escalon", "1 mm", "hueco: 0.4 mm }", "hueco: 0.4 mm, escalon: 1 mm }"),
    ("eco", "emision", "focalizada", "frecuencia: 3 MHz }", "frecuencia: 3 MHz, emision: focalizada }"),
    ("eco", "resolucion", None, "", ""),
])
def test_only_the_edited_parameter_changes(name, param, value, old, new):
    assert set_param(SCENE, start(SCENE, name), param, value) == SCENE.replace(old, new)


@pytest.mark.parametrize("before, after", [
    ("cuerpo a { }", "cuerpo a { ancho: 3 mm }"),
    ("cuerpo a {\n}", "cuerpo a {\n  ancho: 3 mm\n}"),
    ("cuerpo a { fractura { } }", "cuerpo a { ancho: 3 mm, fractura { } }"),
    ("cuerpo a {\n  fractura { }\n}", "cuerpo a {\n  ancho: 3 mm\n  fractura { }\n}"),
    ("cuerpo a { anatomia: tibia\n  fractura { } }", "cuerpo a { anatomia: tibia\n  ancho: 3 mm\n  fractura { } }"),
    ("cuerpo a {\n  anatomia: tibia }", "cuerpo a {\n  anatomia: tibia\n  ancho: 3 mm\n}"),
])
def test_a_new_parameter_follows_the_format_of_the_component(before, after):
    assert set_param(before, 0, "ancho", "3 mm") == after


def test_a_form_never_breaks_the_scene():
    with pytest.raises(SceneError):
        set_param(SCENE, start(SCENE, "pierna"), "ancho", "30 mm }")
    with pytest.raises(SceneError, match="una sola línea"):
        set_param(SCENE, start(SCENE, "pierna"), "ancho", "30 mm\ngrasa: 2 mm")
    with pytest.raises(SceneError, match="ya no está"):
        set_param(SCENE, 3, "ancho", "30 mm")


def test_remove():
    text = remove(SCENE, start(SCENE, "fractura"))
    assert text == SCENE.replace("  fractura { tipo: fisura, hueco: 0.4 mm }\n", "")
    assert outline(remove(text, start(text, "pierna")))[0]["name"] == "eco"


def test_new_components_go_where_they_can_be_used():
    text, at = add(SCENE, "cuerpo")
    assert text[at:].startswith("cuerpo cuerpo_1 {\n}\n\n# La sonda de siempre\necografia")
    text, at = add(text, "tac")
    assert text.endswith("tac tac_1 {\n  cuerpo: cuerpo_1\n}\n") and text[at:].startswith("tac tac_1")
    text, at = add("", "calentamiento")  # trae la onda que lo calienta y el cuerpo de esa onda
    assert [i["name"] for i in outline(text)] == ["cuerpo_1", "onda_1", "calentamiento_1"]
    assert text[at:] == "calentamiento calentamiento_1 {\n  origen: onda_1\n}\n" and Session().check(text).ok
    text, at = add(SCENE, "circulo", start(SCENE, "pierna"))
    assert outline(text)[0]["children"][1]["type"] == "circulo" and text[at:].startswith("circulo {")
    assert "\n  circulo { centro" in text


def test_what_fits_only_once_is_not_added_twice():
    """Donde ya hay uno, lleva a él en vez de escribir otro que la escena rechazaría."""
    text, at = add(SCENE, "fractura", start(SCENE, "pierna"))
    assert text == SCENE and at == start(SCENE, "fractura")
    text, host = add(SCENE, "luz_3d")
    again, at = add(text, "lampara", host)
    assert again == text and text[at:].startswith("lampara")
    more, _ = add(text, "fotodetector", host)
    assert add(more, "fotodetector", host)[0].count("fotodetector") == 2  # de éstos puede haber varios


@pytest.mark.parametrize("kind", [c.name for c in COMPONENTS.values() if c.group in ("Anatomía", "Equipo",
                                                                                    "Simulaciones")])
def test_every_new_component_is_valid(kind):
    text, host = SCENE, "pierna" if kind == "fractura" else None
    for c in COMPONENTS.values():
        if kind in (k.type for k in c.children):  # va dentro de otro: se crea antes
            text, host = add(SCENE, c.name)[0], f"{c.name}_1"
            # Una dosis lleva haces o una fuente, y una impedancia, un cinturón o electrodos sueltos
            if kind in ("fuente", "electrodo"):
                text = remove(text, outline(text)[-1]["children"][0]["start"])
            if kind == "electrodo":  # y hacen falta dos
                text = text.replace(f"{host} {{", f"{host} {{\n  electrodo {{ angulo: 180 grados }}")
    text, _ = add(text, kind, start(text, host) if host else None)
    check = Session().check(text)
    assert check.ok, (text, check.errors)


def test_the_gallery_can_be_edited():
    for g in gallery():
        for item in outline(g["code"]):
            assert g["code"][item["start"]:].startswith(item["type"])
            remove(g["code"], item["start"])
