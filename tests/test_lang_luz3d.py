"""Luz en el cuerpo en 3D, desde el lenguaje de escenas."""

import numpy as np
import pytest

from wavesim.lang import SceneError, Session
from wavesim.lang.values import Curve, Volume
from wavesim.particles._transport import HAS_NUMBA

pytestmark = pytest.mark.skipif(not HAS_NUMBA, reason="sin Numba, estos fotones tardan minutos")
#: El dedo corazón está doblado: esta dirección lo cruza de la uña a la yema, y no a lo largo
FINGER = "cuerpo_3d mano { region: mano }\n"
TIP = "punto: [750, 274, 73] mm, direccion: [-0.75, 0, 0.65]"


@pytest.fixture()
def session(tmp_path):
    return Session(tmp_path)


def _rows(session, line):
    return session.run_line(line).args["fila"]


def test_light_through_a_finger(session):
    session.run(FINGER + f"""
luz_3d dedo {{
  cuerpo: mano, longitud_onda: 800 nm, potencia: 100 mW, fotones: 200000, margen: 12 mm
  lampara {{ {TIP}, diametro: 3 mm }}
  fotodetector {{ direccion: [0.75, 0, -0.65], diametro: 6 mm }}
}}""")
    light = session.names["dedo"]
    d = light.data
    parts = {k: v for k, (v, _) in d["parts"].items()}
    assert sum(parts.values()) == pytest.approx(1.0, abs=1e-4)
    # lo absorbido por tejidos y el calor son la misma energía
    assert d["tissues"].sum() == pytest.approx(parts["absorbed"], rel=1e-4)
    assert d["heat"].sum() * d["grid"].dx ** 3 == pytest.approx(0.1 * parts["absorbed"], rel=1e-4)
    ((_, distance, power, error, path, time, where),) = _rows(session, "dedo.detectores")
    thick = distance.value
    assert 8e-3 < thick < 25e-3 and 1e-6 < power.value < 1e-2 and error < 10
    assert path.value > 2 * thick and time.value == pytest.approx(1.4 * path.value / 299792458.0, rel=0.05)
    assert "piel" in where
    fluence, heat, depth = (light.get(k) for k in ("fluencia", "absorcion", "profundidad"))
    assert isinstance(fluence, Volume) and fluence.patient and fluence.data.shape == d["labels"].shape
    assert len(fluence.beams) == 2 and heat.data.max() > 0
    assert isinstance(depth, Curve) and depth.y[0] > depth.y[-1] + 10
    assert [r[0] for r in _rows(session, "dedo.reparto")][:3] == ["se absorbe", "entra y vuelve a salir",
                                                                  "rebota en la piel"]


def test_a_wider_gap_means_deeper_and_dimmer_light(session):
    session.run("""
cuerpo_3d brazo { region: antebrazo }
luz_3d piel_a_piel {
  cuerpo: brazo, fotones: 300000, margen: 15 mm
  lampara { diametro: 3 mm }
  fotodetector { separacion: 8 mm }
  fotodetector { separacion: -16 mm, diametro: 8 mm }
}""")
    near, far = _rows(session, "piel_a_piel.detectores")
    assert near[1].value == pytest.approx(8e-3, abs=1.5e-3) and far[1].value == pytest.approx(16e-3, abs=1.5e-3)
    assert near[2].value / 16 > far[2].value / 64  # por unidad de superficie
    assert far[4].value > near[4].value


def test_a_fibre_and_a_led(session):
    session.run(FINGER + f"""
luz_3d fibra {{ cuerpo: mano, fotones: 20000, margen: 10 mm, lampara {{ {TIP}, forma: fibra }} }}
luz_3d led {{
  cuerpo: mano, fotones: 20000, margen: 10 mm
  lampara {{ {TIP}, apertura: 120 grados, distancia: 20 mm }}
}}
luz_3d laser = led con {{ lampara {{ {TIP}, apertura: 0 grados, distancia: 20 mm, perfil: gaussiano }} }}
""")
    fibre, led, laser = (session.names[n].data["parts"] for n in ("fibra", "led", "laser"))
    assert fibre["reflected"][0] == fibre["missed"][0] == 0.0
    assert led["missed"][0] > 0.3 > laser["missed"][0]


def test_light_warms_the_tissue(session):
    session.run(FINGER + f"""
luz_3d laser {{ cuerpo: mano, potencia: 0.2 W, fotones: 50000, margen: 8 mm, lampara {{ {TIP} }} }}
calentamiento calor {{ origen: laser, duracion: 5 s }}
""")
    heat = session.names["calor"]
    peak = heat.get("temperatura")
    assert isinstance(peak, Volume) and peak.data.shape == session.names["laser"].data["labels"].shape
    # lo más caliente está junto a la piel, y no pasa de lo que daría el calor sin repartirse
    rise = peak.data.max() - 37.0
    assert 0.5 < rise < session.names["laser"].data["heat"].max() * 5 / 2e6
    assert np.linalg.norm(np.array(heat.data["point"]) - session.names["laser"].data["entry"]) < 4e-3


def test_a_limb_segment_works_too(session):
    session.run("""
segmento_3d tibia { longitud: 40 mm, resolucion: 1 mm }
luz_3d claro { cuerpo: tibia, fotones: 20000, margen: 15 mm, lampara { diametro: 4 mm } }
""")
    d = session.names["claro"].data
    assert d["parts"]["absorbed"][0] > 0.3 and d["grid"].dx == pytest.approx(1e-3)


@pytest.mark.parametrize("inside, message", [
    ("", "necesita una lámpara"),
    ("lampara { forma: fibra }", "punta de la fibra"),
    ("lampara { punto: [745, 275, 65] mm, direccion: [0, 0, 0] }", "no todos cero"),
    ("lampara { punto: [745, 900, 65] mm }", "no pasa por el cuerpo"),
    ("lampara { }\nfotodetector { separacion: 3 mm, punto: [745, 275, 65] mm }", "sobran"),
    ("lampara { punto: [745, 295, 60] mm, forma: fibra }", "dentro de un tejido"),
    ("lampara { punto: [750, 274, 73] mm, forma: fibra }\nfotodetector { separacion: 5 mm }", "es una fibra"),
    ("lampara { punto: [750, 274, 73] mm }\nfotodetector { separacion: -300 mm }", "ya no hay piel"),
])
def test_errors(session, inside, message):
    with pytest.raises(SceneError, match=message):
        session.run(FINGER + f"luz_3d x {{ cuerpo: mano, fotones: 100, margen: 10 mm\n{inside}\n}}\nmostrar x")


def test_an_empty_detector_warns(session):
    said = []
    session.emit = lambda kind, data: said.append(data["text"]) if kind == "aviso" else None
    session.run(FINGER + f"""luz_3d poca {{
  cuerpo: mano, fotones: 100, margen: 10 mm, lampara {{ {TIP} }}, fotodetector {{ angulo: 180 grados, diametro: 1 mm }}
}}""")
    warned = " ".join(said)
    assert "muy pocos fotones" in warned and "menos de tres celdas" in warned
