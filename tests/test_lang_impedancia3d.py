"""Electrodos sobre el cuerpo en 3D, desde el lenguaje de escenas."""

import numpy as np
import pytest

from wavesim.em.quasistatic3d import HAS_NUMBA
from wavesim.lang import SceneError, Session
from wavesim.lang.values import Curve, Volume
from wavesim.lang.volumes import region_cells
from wavesim.phantoms.body3d import limb_cells
from wavesim.phantoms.organs import ORGAN_INDEX
from wavesim.phantoms.phantom import TISSUE_INDEX

needs_numba = pytest.mark.skipif(not HAS_NUMBA, reason="las corrientes en 3D necesitan Numba")
HEAD = "cuerpo_3d cabeza { region: cabeza }\n"
CHEST = "cuerpo_3d torax { region: torax }\n"


@pytest.fixture()
def session(tmp_path):
    return Session(tmp_path)


def _rows(session, line):
    return session.run_line(line).args["fila"]


@needs_numba
def test_field_in_the_brain_matches_intracranial_recordings(session):
    """1 mA de la frente a la nuca: 0.14 ± 0.02 V/m en el percentil 95 del cerebro (Huang et al., eLife 2017)."""
    session.run(HEAD + """
impedancia_3d corriente_continua {
  cuerpo: cabeza, frecuencia: 0.01 kHz, resolucion: 3 mm
  electrodo { punto: [1650, 0, 165] mm, diametro: 22 mm }
  electrodo { punto: [1650, 0, 165] mm, angulo: 180 grados, diametro: 22 mm }
}""")
    s = session.names["corriente_continua"]
    brain = s.get("cerebro")
    assert isinstance(brain, Volume) and brain.patient and len(brain.beams) == 2
    assert 0.1 < np.percentile(brain.data[brain.data > 0], 95) < 0.24
    d = s.data
    # la potencia que se queda en los tejidos es la que ponen los electrodos, salvo la del contacto
    power = d["heat"].sum() * d["grid"].dx ** 3
    given = 0.5 * 1e-3 * (d["u"][0] - d["u"][1]).real
    assert 0.6 * given < power < given
    names = [r[0] for r in _rows(session, "corriente_continua.tejidos")]
    assert {"sustancia gris", "piel", "hueso cortical"} <= set(names) and "aire" not in names
    ((_, r, x, z, phase),) = _rows(session, "corriente_continua.impedancia")
    assert r.value == pytest.approx(1e3 * (d["u"][0] - d["u"][1]).real) and z.value >= r.value
    potential = s.get("potencial")
    assert potential.vmin == -potential.vmax and potential.data.min() < 0 < potential.data.max()
    assert s.get("campo").data.max() > s.get("corriente").data.max() > 0
    assert len(s.views()) == 3


@needs_numba
def test_chest_tomography(session):
    session.run(CHEST + """
cuerpo_3d herido = torax con { esfera { centro: [1250, 80, 185] mm, radio: 32 mm, material: sangre } }
impedancia_3d tomografia {
  cuerpo: herido, referencia: torax, resolucion: 10 mm, margen: 60 mm
  cinturon { punto: [1250, 0, 130] mm, numero: 12, diametro: 20 mm }
}""")
    s = session.names["tomografia"]
    image, change = s.get("reconstruccion"), s.get("cambio")
    assert isinstance(change, Curve) and change.y.size == 12 * 9 and np.abs(change.y).max() > 0.02
    k, j, _ = np.unravel_index(np.argmax(image.data), image.data.shape)
    assert 0.05 < image.grid.y[j] < 0.12 and 0.13 < image.grid.z[k] < 0.23
    assert image.data.max() > -image.data.min() and image.vmin == -image.vmax
    # los brazos se han apartado
    below = image.tissues[:, np.abs(image.grid.y) > 0.19][..., image.grid.x < 1.28]
    assert (below == TISSUE_INDEX["air"]).all()
    assert isinstance(s.get("tensiones"), Curve)


@needs_numba
def test_heart_dipole_and_leads(session):
    session.run(CHEST + """
impedancia_3d corazon {
  cuerpo: torax, frecuencia: 0.05 kHz, resolucion: 6 mm
  electrodo { punto: [1390, -110, 120] mm }
  electrodo { punto: [1390, 110, 120] mm }
  electrodo { punto: [1160, 100, 120] mm }
  dipolo { punto: [1260, 30, 110] mm, momento: [-5, 4, 0] mA·mm }
}""")
    right, left, foot = (r[4].value for r in _rows(session, "corazon.tensiones"))
    assert 0.5e-3 < foot - right < 2e-3 and foot > left > right
    assert right + left + foot == pytest.approx(0, abs=1e-9)
    potential = session.names["corazon"].get("potencial")
    assert [b.label for b in potential.beams] == ["electrodos de medida", "dipolo"]


@needs_numba
def test_segment_with_four_electrodes_and_heating(session):
    session.run("""
segmento_3d pierna { resolucion: 2 mm, longitud: 90 mm }
impedancia_3d cuatro {
  cuerpo: pierna, corriente: 30 mA
  electrodo { punto: [-30, 0, 30] mm, diametro: 15 mm }
  electrodo { punto: [30, 0, 30] mm, diametro: 15 mm }
  electrodo { punto: [-8, 0, 30] mm, diametro: 8 mm }
  electrodo { punto: [8, 0, 30] mm, diametro: 8 mm }
}
calentamiento calor { origen: cuatro, duracion: 60 s, resolucion: 4 mm }""")
    current, inner = _rows(session, "cuatro.impedancia")
    assert 0 < inner[1].value < current[1].value
    warm = session.run_line("calor.aumento")
    assert isinstance(warm, Volume) and warm.data.max() > 0


@pytest.mark.parametrize("body, message", [
    ("electrodo { }", "al menos dos electrodos"),
    ("cinturon { }, electrodo { }", "no se mezclan"),
    ("electrodo { corriente: 1 mA }, electrodo { angulo: 180 grados, corriente: -2 mA }", "sumar cero"),
    ("corriente: 2 mA, electrodo { corriente: 1 mA }, electrodo { angulo: 180 grados, corriente: -1 mA }",
     "ya la dicen los electrodos"),
    ("referencia: cabeza, electrodo { }, electrodo { angulo: 180 grados }", "hace falta un «cinturon»"),
    ("cinturon { }, inyeccion: 40", "hay 16 electrodos"),
    ("cinturon { punto: [1650, 0, 165] mm, anillos: 4, separacion: 90 mm }", "se sale"),
    ("electrodo { punto: [1650, 200, 165] mm }, electrodo { }", "no llega al cuerpo"),
    ("corriente: 1 mA, electrodo { }, electrodo { angulo: 180 grados }, dipolo { punto: [1650, 30, 165] mm, "
     "momento: [0, 1, 0] mA·mm }", "sólo miden"),
])
def test_what_does_not_make_sense(session, body, message):
    with pytest.raises(SceneError, match=message):
        session.run(HEAD + f"impedancia_3d mal {{ cuerpo: cabeza, {body} }}")


@needs_numba
def test_results_that_need_something_else(session):
    session.run("""
segmento_3d pierna { resolucion: 2 mm, longitud: 80 mm }
impedancia_3d dos { cuerpo: pierna, electrodo { }, electrodo { angulo: 180 grados } }
impedancia_3d vueltas { cuerpo: pierna, cinturon { numero: 8 } }""")
    for line, message in (("dos.cambio", "con el que comparar"), ("dos.cerebro", "no hay cerebro"),
                          ("vueltas.impedancia", "dos electrodos sueltos")):
        with pytest.raises(SceneError, match=message):
            session.run_line(line)


def test_arms_are_told_from_the_trunk_up_to_the_armpit():
    grid, organs = region_cells("torax", "izquierda")
    solid = organs != ORGAN_INDEX["outside"]
    limbs = limb_cells(grid, solid)
    for x, apart in ((1.15, True), (1.25, True), (1.35, False)):  # separados, tocándose y ya en el hombro
        i = int(np.argmin(np.abs(grid.x - x)))
        assert limbs[:, :, i].any() == apart
        if apart:
            assert np.abs(grid.y[limbs[:, :, i].any(axis=0)]).min() > 0.15
            assert np.abs(grid.y[(solid & ~limbs)[:, :, i].any(axis=0)]).max() < 0.18
