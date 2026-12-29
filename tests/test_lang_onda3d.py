"""Ultrasonido focalizado en el cuerpo entero, desde el lenguaje de escenas."""

import re

import numpy as np
import pytest

from wavesim.lang import SceneError, Session
from wavesim.lang.values import Curves, Image, Movie, Volume
from wavesim.materials.acoustic import ACOUSTIC
from wavesim.phantoms.phantom import TISSUE_INDEX
from wavesim.ultrasound.focused import Transducer

SCENE = """
cuerpo_3d miembro { region: antebrazo }
onda_3d foco {
  cuerpo: miembro
  margen: 6 mm
  resolucion: 1.2 mm
  transductor { foco: [1005, 242, 150] mm, diametro: 20 mm, distancia: 34 mm, frecuencia: 150 kHz, presion: 50 kPa }
}
"""


def transducer(text: str) -> str:
    return ("cuerpo_3d miembro { region: antebrazo }\n"
            f"onda_3d foco {{ cuerpo: miembro, margen: 6 mm\n transductor {{ {text} }} }}\n")


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    s = Session(tmp_path_factory.mktemp("onda3d"))
    s.run(SCENE)
    return s


def value(session, code: str) -> float:
    session.run_line(f"sea medido = {code}")
    v = session.names["medido"]
    return getattr(v, "value", v)


def test_the_mesh_holds_the_transducer_the_focus_and_the_margin(session):
    wave = session.names["foco"]
    g, d = wave.grid, wave.data["grid"]
    assert g.dx == pytest.approx(1.2e-3)
    assert wave.transducer.vertex == pytest.approx((1.005, 0.242, 0.116))  # 0 grados es por delante
    where = wave.transducer.points(2e-3)[0]
    for k, axis in enumerate((d.x, d.y, d.z)):  # lo que se enseña, ya sin la capa absorbente
        assert axis[0] <= min(where[:, k].min(), wave.focus[k] - 6e-3) + d.dx
        assert axis[-1] >= max(where[:, k].max(), wave.focus[k] + 6e-3) - d.dx
    assert wave.data["pressure"].shape == d.shape == wave.data["labels"].shape


def test_results_have_the_right_shape_and_units(session):
    wave = session.names["foco"]
    pressure = wave.get("presion")
    assert isinstance(pressure, Volume) and pressure.patient and pressure.beams
    assert isinstance(wave.get("pelicula"), Movie) and isinstance(wave.get("corte"), Image)
    assert wave.get("pelicula").axes == wave.get("corte").axes == ("y", "z")
    axis = wave.get("eje")
    assert isinstance(axis, Curves) and [c.name for c in axis] == ["en el cuerpo", "en agua"]
    peak = value(session, "maximo(foco.presion)")
    assert 5e4 < peak < 1e6
    # la intensidad es p²/(2ρc) en cada celda, y donde más hay es de W/cm²
    tissue = wave.data["labels"] == TISSUE_INDEX["muscle"]
    m = ACOUSTIC["muscle"]
    np.testing.assert_allclose(wave.get("intensidad").data[tissue],
                               1e-4 * wave.data["pressure"][tissue] ** 2 / (2 * m.density * m.c_p), rtol=1e-5)
    names = [row[0] for row in wave.get("resumen").args["fila"]]
    assert "índice mecánico" in names and "presión más alta en hueso" in names
    assert len(wave.get("foco")) == 3
    # el índice mecánico es la presión en MPa entre la raíz de la frecuencia en MHz (150 kHz)
    index = wave.get("indice_mecanico")
    soft = wave._soft()
    assert isinstance(index, Volume) and index.patient
    assert index.data[soft].max() == pytest.approx(1e-6 * wave.data["pressure"][soft].max() / np.sqrt(0.15), rel=1e-5)
    assert dict(wave.get("resumen").args["fila"])["índice mecánico"] == pytest.approx(index.data[soft].max(), rel=1e-5)


def test_the_mechanical_index_over_the_limit_warns(tmp_path):
    said: list[str] = []
    s = Session(tmp_path, lambda kind, data: said.append(data["text"]) if kind == "aviso" else None)
    s.run(SCENE.replace("presion: 50 kPa", "presion: 4000 kPa"))
    assert any("índice mecánico llega a" in text and "1.9" in text for text in said)


def test_the_pressure_in_water_is_the_rayleigh_integral(session):
    wave = session.names["foco"]
    d = wave.data
    at = int(np.argmin(np.abs(d["axis"]["s"] - 0.034)))
    bowl = Transducer.focused_at((0, 0, 0.034), (0, 0, 1), 0.02, 0.034)
    assert d["water"][at] == pytest.approx(abs(bowl.in_water(0, 0, d["axis"]["s"][at], 1.5e5, 5e4)), rel=1e-3)


def test_the_setup_shows_the_transducer(session):
    (lines,) = session.names["foco"].setup_view().beams
    assert "150 kHz" in lines.label
    rim = np.array(lines.lines[0])
    assert np.ptp(rim[:, 0]) == pytest.approx(20.0, abs=0.1) and np.ptp(rim[:, 2]) < 1e-6


def test_heating_in_three_dimensions(session):
    session.run_line("calentamiento calor { origen: foco, duracion: 10 s, resolucion: 1.2 mm }")
    session.run_line("calentamiento medio { origen: foco, duracion: 10 s, resolucion: 1.2 mm, ciclo: 50 % }")
    full, half = (session.names[n] for n in ("calor", "medio"))
    rise = full.data["peak"] - 37.0
    assert rise.shape == full.data["grid"].shape and rise.max() > 0
    np.testing.assert_allclose(half.data["peak"] - 37.0, 0.5 * rise, atol=2e-3 * rise.max())
    volume = full.get("temperatura")
    assert isinstance(volume, Volume) and volume.patient
    assert value(session, "maximo(calor.aumento)") == pytest.approx(rise.max(), rel=1e-6)
    # el hueso absorbe mucho más que el músculo: ahí está el punto más caliente
    k, j, i = np.unravel_index(np.argmax(rise), rise.shape)
    near = full.data["labels"][max(k - 1, 0):k + 2, max(j - 1, 0):j + 2, max(i - 1, 0):i + 2]
    assert TISSUE_INDEX["cortical_bone"] in near


@pytest.mark.parametrize("text, message", [
    ("distancia: 12 mm, diametro: 15 mm", r"se mete en el cuerpo.*distancia: \d+ mm"),
    ("diametro: 90 mm, distancia: 40 mm", "no puede medir más de 80 mm"),
    ("foco: [200, 0, 100] mm", "el foco queda fuera de la región «antebrazo».*x va de"),
    ("direccion: [0, 0, 0]", "no todos cero"),
    ("corregir: verdadero", "hacen falta varios elementos"),
])
def test_what_cannot_be_done_is_explained(tmp_path, text, message):
    with pytest.raises(SceneError, match=message):
        Session(tmp_path).run(transducer(text))


def test_missing_transducer_and_wrong_heating_options(tmp_path):
    with pytest.raises(SceneError, match="necesita un transductor"):
        Session(tmp_path).run("cuerpo_3d m { region: mano }\nonda_3d f { cuerpo: m }")
    check = Session(tmp_path).check(SCENE + "calentamiento c { origen: foco, duracion: 1 s, repeticion: 5 Hz }")
    assert not check.ok and "repeticion" in str(check.as_dict()["errors"])


def test_warnings_and_estimate(tmp_path):
    coarse = SCENE.replace("1.2 mm", "3 mm").replace("1005, 242", "890, 248").replace("34 mm", "60 mm")
    check = Session(tmp_path).check(coarse)
    texts = " ".join(w["text"] for w in check.as_dict()["warnings"])
    assert "poco preciso" in texts and "se acaba en x = 880 mm" in texts
    (plan,) = Session(tmp_path).check(SCENE).planned
    assert plan.seconds > 0 and "150 kHz" in plan.detail


def test_the_transducer_goes_outside_the_body_by_itself(tmp_path):
    """Sin «distancia», un foco profundo aleja el transductor hasta sacarlo, y uno superficial lo deja a 64 mm."""
    s = Session(tmp_path)
    scene = """cuerpo_3d vientre {{ region: abdomen }}
onda_3d foco {{
  cuerpo: vientre
  transductor {{ foco: {0}, angulo: {1} grados{2} }}
}}"""
    check = s.check(scene.format("vientre.rinon", 0, ""))
    assert check.ok and not check.warnings
    fixed = s.check(scene.format("vientre.rinon", 0, ", distancia: 64 mm"))
    assert not fixed.ok
    needed = float(re.search(r"distancia: (\d+) mm", str(fixed.errors[0].hint)).group(1))
    assert needed > 80 and s.check(scene.format("vientre.rinon", 0, f", distancia: {needed} mm")).ok
    wide = s.check(scene.format("vientre.rinon", 180, ", diametro: 120 mm"))  # el cuenco nunca más abierto que f/1
    assert wide.ok


def test_bone_porosity_and_roughness_from_the_language(session, tmp_path):
    """Porosidad y rugosidad estadísticas del hueso: la escena corre, el campo cambia y lo imposible se explica."""
    options = "resolucion: 1.2 mm\n  porosidad_cortical: 4 %\n  rugosidad_hueso: 0.4 mm"
    varied = SCENE.replace("resolucion: 1.2 mm", options)
    s = Session(tmp_path)
    s.run(varied)
    plain, rough = session.names["foco"].data, s.names["foco"].data
    cortical = plain["labels"] == TISSUE_INDEX["cortical_bone"]
    assert cortical.any() and np.isfinite(rough["pressure"]).all()
    assert not np.array_equal(plain["pressure"], rough["pressure"])
    # es una variación, no otro experimento: la presión máxima en el hueso sigue en el orden de la de antes
    assert rough["pressure"][cortical].max() == pytest.approx(plain["pressure"][cortical].max(), rel=0.2)
    with pytest.raises(SceneError, match="media celda"):
        Session(tmp_path).run(SCENE.replace("resolucion: 1.2 mm", "resolucion: 1.2 mm\n  rugosidad_hueso: 1 mm"))
