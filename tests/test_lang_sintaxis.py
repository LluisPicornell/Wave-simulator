"""Lenguaje de escenas: sintaxis, unidades y reglas de evaluación."""

import math

import pytest

from wavesim.lang import SceneError, Session, units
from wavesim.lang.parser import parse
from wavesim.lang.units import parse_unit, split, to_unit


@pytest.fixture
def session(tmp_path):
    s = Session(tmp_path)
    s.events = []
    s.emit = lambda kind, data: s.events.append((kind, data))
    return s


def texts(session):
    return [d["text"] for kind, d in session.events if kind == "texto"]


def error(session, code: str) -> SceneError:
    with pytest.raises(SceneError) as e:
        session.run(code)
    return e.value


@pytest.mark.parametrize("unit, factor", [
    ("mm", 1e-3), ("µm", 1e-6), ("MHz", 1e6), ("kg/m3", 1.0), ("g/cm3", 1e3), ("dB/cm/MHz", 1 / 1e-2 / 1e6),
    ("semanas", 604800.0), ("%", 0.01), ("grados", math.pi / 180), ("mA", 1e-3), ("ohm·m2", 1.0), ("cm^-1", 100.0),
])
def test_units(unit, factor):
    assert parse_unit(unit)[0] == pytest.approx(factor)


@pytest.mark.parametrize("code, value", [
    ("1 + 2 * 3 ^ 2", 19), ("-2 ^ 2", -4), ("(1 + 2) * 3", 9), ("7 / 2", 3.5), ("2 * 3 mm / (1 mm)", 6),
    ("raiz(9 mm2) / (1 mm)", 3), ("1540 m/s / (5 MHz) / (1 mm)", 0.308), ("50 % * 4", 2), ("0.5 cm == 5 mm", True),
    ("no (1 > 2) y verdadero", True), ("1 < 2 o 1 / 0 > 2", True), ("longitud([1, 2, 3])", 3), ("[4, 5, 6][2]", 5),
    ("suma([x ^ 2 para x en 1..4 si x != 2])", 26), ("\"a{1 + 1}b\"", "a2b"), ("maximo([1, 5, 3] mm) / (1 mm)", 5),
])
def test_expressions(session, code, value):
    assert session.run(code) == (pytest.approx(value) if type(value) in (int, float) else value)


@pytest.mark.parametrize("code, unit, values", [
    ("1..3", "", [1, 2, 3]), ("0..1 paso 0.25", "", [0, 0.25, 0.5, 0.75, 1]), ("(1..3) MHz", "MHz", [1, 2, 3]),
    ("1..3 mm", "mm", [1, 2, 3]), ("-10..10 paso 5 grados", "grados", [-10, -5, 0, 5, 10]),
    ("[0, 10..30 paso 10] mm", "mm", [0, 10, 20, 30]), ("3..1 paso -1", "", [3, 2, 1]), ("3..1", "", []),
    ("repartir(0 mm, 2 mm, 5)", "mm", [0, 0.5, 1, 1.5, 2]),
])
def test_ranges_apply_the_final_unit(session, code, unit, values):
    assert [to_unit(v, unit) for v in session.run(code)] == pytest.approx(values)


def test_accents_and_commas_are_optional(session):
    assert session.run("sea señal = 3\nsenal") == 3
    session.run("cuerpo a { anatomía: antebrazo, ancho: 20 mm }; cuerpo b {\n  anatomia: antebrazo\n  ancho: 2 cm\n}")
    assert session.names["a"].digest() == session.names["b"].digest()


def test_statements(session):
    session.run("""
        funcion area(r, factor = 1) { devolver pi * r ^ 2 * factor }
        sea total = 0
        para r en [1, 2] { total = total + redondear(area(r, factor = 10), 0.1) }
        si total > 100 { escribir "grande", total } sino si total > 10 { escribir "medio" } sino { escribir "poco" }
        comprobar total == 157.1
    """)
    assert texts(session) == ["grande 157.1"]


def test_function_scope_does_not_leak(session):
    session.run("sea x = 1\nfuncion f() { sea x = 5\n devolver x }\nsea y2 = f()")
    assert session.names["x"] == 1 and session.names["y2"] == 5


def test_families(session):
    session.run("para a en [1, 2] cm { cuerpo c[a] { ancho: a } }\nescribir c[10 mm].ancho, c")
    assert texts(session) == ["10 mm c[1 cm, 2 cm]"] or texts(session) == ["10 mm c[10 mm, 20 mm]"]
    assert "3 mm" in str(error(session, "cuerpo c[1 mm] { }\nc[3 mm]"))


@pytest.mark.parametrize("code, line, message", [
    ("sea a = 2 mm + 3 s", 1, "no se puede sumar una longitud con un tiempo"),
    ("cuerpo c {\n  ancho: 30\n}", 2, "falta la unidad"),
    ("cuerpo c {\n  ancho: 3 MHz\n}", 2, "se esperaba una longitud"),
    ("cuerpo c {\n  anhco: 3 mm\n}", 2, "no tiene el parámetro"),
    ("cuerpo c {\n  anatomia: codo\n}", 2, "no vale para"),
    ("cuerpo c { ancho: 1 mm }", 1, "no puede ser menor que 2 mm"),
    ("cuerpo c { ancho: 3 mm, ancho: 4 mm }", 1, "está repetido"),
    ("cuerpo c { }\necografia e { cuerpo: c, sonda { }, sonda { } }", 2, "«sonda» está repetido"),
    ("cuerpo c { }\necografia e { cuerpo: c, sonda { }, sonda: p }\nsonda p { }", 2, "está repetido"),
    ("cuerpo_3d c { region: pierna, fractura_3d { hueso: tibia }, fractura_3d { hueso: tibia } }", 1,
     "«fractura_3d» está repetido"),
    ("\nfractua { }", 2, "no existe el componente"),
    ("cuerpo c {\n  ancho: 3 mm", 1, "falta cerrar"),
    ("escribir x", 1, "no conozco"),
    ("x = 3", 1, "no existe todavía"),
    ("pi = 3", 1, "no existe todavía"),
    ("sea cuerpo = 3", 1, "ya es una instrucción"),
    ("onda o { }", 1, "palabra reservada"),
    ("funcion f(n) { devolver f(n) }\nf(1)", 1, "se llama a sí misma"),
    ("0..1 paso 0", 1, "el paso no puede ser cero"),
    ("1 / 0", 1, "cero"),
    ("si 3 { }", 1, "hacía falta una condición"),
    ("comprobar 1 > 2, \"no llega\"", 1, "no llega"),
    ("usar \"implante\"", 1, "no encuentro"),
    ("guardar 3 en \"a.png\"", 1, "no se puede guardar"),
    ("cuerpo c { }\nguardar c en \"c.docx\"", 2, "no sé guardar"),
    ("cuerpo c { }\nguardar c en \"../c.png\"", 2, "fuera de la carpeta"),
    ("cuerpo c { }\nguardar c en \"/tmp/c.png\"", 2, "fuera de la carpeta"),
    ("raiz(1, 2, 3)", 1, "argumentos equivocados"),
])
def test_errors_say_what_and_where(session, code, line, message):
    e = error(session, code)
    assert message in str(e)
    assert e.span.line == line


def test_suggestions(session):
    assert "fractura" in error(session, "cuerpo c { fractua { } }").hint
    assert "hueso" in error(session, "cuerpo c { }\nc.huso").hint


def test_check_reports_several_errors(session):
    check = session.check("cuerpo a { ancho: 3 }\nsea b = 1\nescribir c\nescribir a.hueso")
    assert [e.span.line for e in check.errors] == [1, 3]  # «a» queda pendiente: su uso no es otro error


def test_deep_nesting_is_an_error_not_a_crash():
    with pytest.raises(SceneError):
        parse("(" * 5000 + "1" + ")" * 5000)


def test_console_remembers_and_reset_forgets(session):
    session.run_line("sea a = 2 mm")
    assert split(session.run_line("a * 2"))[0] == pytest.approx(4e-3)
    session.reset()
    with pytest.raises(SceneError):
        session.run_line("a")


def test_loose_expression_is_shown(session):
    session.run("2 + 2\ncuerpo c { }\nc")
    assert texts(session) == ["4"]
    assert [d["view"].title for kind, d in session.events if kind == "vista"] == ["c"]


@pytest.mark.parametrize("dim, names", units._DISPLAY.items(), ids=lambda v: v[0] if isinstance(v[0], str) else "")
def test_display_units_can_be_written_back(dim, names):
    factors = [units.parse_unit(name) for name in names]
    assert all(d == dim for _, d in factors)
    assert [f for f, _ in factors] == sorted(f for f, _ in factors)


@pytest.mark.parametrize("value, text", [(1e6, "1e6"), (-2.5e7, "-2.5e7"), (3.14159e-6, "3.142e-6"), (12.5, "12.5"),
                                         (200000, "200000"), (0, "0")])
def test_numbers_are_written_plainly(value, text):
    assert units.format_number(value) == text
