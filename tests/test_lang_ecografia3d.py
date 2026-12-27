"""Ecografía en volumen, desde el lenguaje de escenas."""

import numpy as np
import pytest

from wavesim.lang import SceneError, Session
from wavesim.lang.values import Movie, Volume
from wavesim.phantoms.phantom import TISSUE_INDEX

TIBIA = "segmento_3d tramo { hueso: tibia, hueco: 4 mm, arco: 200 grados, longitud: 24 mm }\n"
NECK = "cuerpo_3d cuello { region: cuello }\n"


def _scan(body, probe="", options=""):
    return f"ecografia_3d eco {{\n  cuerpo: {body}\n  sonda_matricial {{ {probe} }}\n{options}\n}}"


@pytest.fixture()
def session(tmp_path):
    return Session(tmp_path)


def _checked(session, text):
    """La simulación preparada, sin calcularla."""
    result = session.check(text)
    assert result.ok, [str(e) for e in result.errors]
    return result.planned[-1]


def test_scan_of_a_broken_tibia(session):
    pytest.importorskip("numba")
    session.run(TIBIA + _scan("tramo", "frecuencia: 500 kHz, elementos: [10, 8], paso: 2 mm",
                              "  profundidad: 20 mm, resolucion: 0.35 mm"))
    s = session.names["eco"]
    d, whole = s.data, s.get("volumen")
    assert isinstance(whole, Volume) and whole.probe and whole.data.max() == 0 and whole.data.min() == -60
    image, middle = whole.grid, whole.grid.nx // 2
    # el hueso, lo que más devuelve, sale a su profundidad y se interrumpe donde está roto
    bone = np.nonzero(d["labels"][:, image.ny // 2, 2] == TISSUE_INDEX["cortical_bone"])[0][0]
    near = np.abs(image.z - image.z[bone]) < 1.5e-3
    line = np.where(near[:, None], d["envelope"][:, image.ny // 2], 0).max(axis=0)
    assert line[middle] < 0.8 * line[[1, -2]].min()
    assert d["masks"]["fracture"][:, image.ny // 2, middle].any()
    # los cortes son del volumen, y la primera emisión se ve propagarse
    assert np.array_equal(s.get("imagen").data, whole.data[:, image.ny // 2])
    assert np.array_equal(s.get("transversal").data, whole.data[:, :, middle])
    assert s.get("transversal").axes == ("y", "z")
    assert isinstance(s.get("pelicula"), Movie) and len(s.get("senales")) == 10
    (view,) = whole.views()
    payload = view.payload()
    assert payload["probe"] and payload["sides"]["z"] == ["sonda", "fondo"]
    assert np.array_equal(view.plane(whole.data, "plano A"), whole.data[:, image.ny // 2])
    assert np.array_equal(view.plane(whole.data, "plano B"), whole.data[:, :, middle])
    # los tejidos se enseñan en los ejes de la imagen
    assert np.array_equal(s.get("tejidos").tissues, d["labels"])


def _prepared(session, text):
    """El componente ya colocado, sin calcular nada."""
    seen = {}
    from wavesim.lang.echo3d import Echo3D

    original = Echo3D.prepare

    def keep(self):
        original(self)
        seen["eco"] = self

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Echo3D, "prepare", keep)
        _checked(session, text)
    return seen["eco"]


@pytest.mark.parametrize("options, way", [
    ("angulo: 90 grados", (0, -1, 0)), ("angulo: 30 grados, giro: 25 grados", None),
    ("direccion: [-1, 0, 0]", (-1, 0, 0))])
def test_probe_leans_on_the_skin(session, options, way):
    s = _prepared(session, "cuerpo_3d cabeza { region: cabeza }\n" + _scan(
        "cabeza", f"apunta: [1680, 0, 160] mm, frecuencia: 1 MHz, {options}", "  profundidad: 20 mm"))
    np.testing.assert_allclose(s.axes @ s.axes.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(s.axes) == pytest.approx(1.0)
    if way:
        np.testing.assert_allclose(s.axes[2], way, atol=1e-12)
    # delante de la sonda sólo hay gel, y la piel está justo debajo
    ph = s._phantom()
    k0 = s.grid.index_of(0, 0, 0)[0]
    j, i = (np.abs(a) < 0.5 * size for a, size in ((s.grid.y, s.array.size[1]), (s.grid.x, s.array.size[0])))
    under = ph.labels[:, j][:, :, i] != TISSUE_INDEX["water"]
    assert not under[:k0 + 1].any()
    assert under[k0:k0 + int(3e-3 / s.dx)].any()


def test_turning_the_probe_turns_the_image(session):
    """Girarla 90° cambia los dos lados entre sí: el mismo cuerpo, visto en otros ejes."""
    text = TIBIA + _scan("tramo", "frecuencia: 500 kHz, elementos: 8, giro: {}", "  profundidad: 18 mm")
    a = _prepared(session, text.replace("{}", "0"))
    b = _prepared(session, text.replace("{}", "90 grados"))
    first, second = a._phantom(), b._phantom()
    assert (first.labels == np.swapaxes(second.labels, 1, 2)[:, ::-1]).mean() > 0.995
    assert first.masks["fracture"].any()


def test_emissions_and_estimate(session):
    base = _checked(session, TIBIA + _scan("tramo", "frecuencia: 1 MHz"))
    several = _checked(session, TIBIA + _scan("tramo", "frecuencia: 1 MHz", "  angulos: [-8, 0, 8] grados"))
    assert "1 emisión" in base.detail and "5 emisión" in several.detail
    assert several.seconds > 5 * base.seconds
    s = _prepared(session, TIBIA + _scan("tramo", "frecuencia: 1 MHz", "  emision: divergente, campo: 60 grados"))
    source = s.emissions[0].source
    assert 0.5 * max(s.array.size) / source == pytest.approx(np.tan(np.radians(30)))
    assert s.array.pitch / s.dx == pytest.approx(round(s.array.pitch / s.dx))  # elementos de celdas enteras


def test_focused_and_synthetic_emissions(session):
    def scan(options, probe="frecuencia: 1 MHz, elementos: [12, 9]"):
        return _prepared(session, TIBIA + _scan("tramo", probe, f"  {options}"))

    beam = scan("emision: focalizada")
    assert beam.emissions[0].focus == pytest.approx((0.0, 0.0, min(beam.target, beam.depth)))
    beams = scan("emision: focalizada, foco: 9 mm, disparos: [3, 1]")
    assert [e.focus[0] for e in beams.emissions] == pytest.approx(np.array([-1, 0, 1]) * beams.array.size[0] / 3)
    assert np.array([e.focus[1:] for e in beams.emissions]) == pytest.approx(np.array([[0.0, 9e-3]] * 3))
    synthetic = scan("emision: sintetica")
    assert "16 emisión" in synthetic.estimate().detail
    x, y = np.meshgrid(synthetic.array.x, synthetic.array.y)
    for e in synthetic.emissions:  # cada onda sale del centro de los elementos que emiten
        on = e.active(x, y)
        assert 1 <= on.sum() <= 4 and (x[on].mean(), y[on].mean()) == pytest.approx(e.center)


def test_harmonic_image(session):
    """Emite a una frecuencia y escucha al doble: malla, sonda e imagen son las de la que se escucha."""
    block = "cuerpo_3d muslo { region: muslo }\n"
    text = _scan("muslo", "frecuencia: {}, elementos: 8", "  profundidad: 9 mm, resolucion: 0.35 mm{}")
    plain, harmonic = (_prepared(session, block + text.replace("{}", f, 1).replace("{}", more)) for f, more in (
        ("600 kHz", ""), ("300 kHz", ", armonico: verdadero, presion: 800 kPa")))
    assert harmonic.dx == plain.dx and harmonic.array.pitch == plain.array.pitch
    assert harmonic.array.pressure == 8e5
    assert "2 emisión" in harmonic.estimate().detail and harmonic.estimate().seconds > 2 * plain.estimate().seconds
    pytest.importorskip("numba")
    s = harmonic
    s.data = s.compute(None)
    whole = s.prop_volumen()
    assert "armónica" in whole.name and whole.data.max() == 0
    assert whole.grid.dx == pytest.approx(1540 / 600e3 / 4)


def test_harmonic_image_warns_of_shocks(session):
    result = session.check(NECK + _scan("cuello", "frecuencia: 1.5 MHz", "  armonico: verdadero, presion: 5 MPa"))
    assert result.ok and any("choque" in w[0] for w in result.warnings)


@pytest.mark.parametrize("scene, words", [
    (_scan("tramo", options="  presion: 500 kPa"), "imagen armónica"),
    ("ecografia_3d eco { cuerpo: tramo }", "necesita una sonda"),
    (_scan("tramo", "elementos: [8, 8, 8]"), "uno o dos números"),
    (_scan("tramo", "apunta: [0, 80, 0] mm"), "no apunta al cuerpo"),
    (_scan("tramo", options="  campo: 60 grados"), "divergente"),
    (_scan("tramo", options="  emision: divergente, angulos: [0, 5] grados"), "emisión plana"),
    (_scan("tramo", options="  foco: 10 mm"), "emisión focalizada"),
    (_scan("tramo", options="  emision: divergente, disparos: 3"), "focalizada y sintética"),
    (_scan("tramo", "frecuencia: 1 MHz, elementos: 6", "  emision: sintetica, disparos: 8"), "más disparos que"),
    (_scan("tramo", "frecuencia: 1 MHz, paso: 0.2 mm", "  resolucion: 0.3 mm"), "más estrecho que una celda"),
])
def test_mistakes_are_explained(session, scene, words):
    with pytest.raises(SceneError, match=words):
        session.run(TIBIA + scene)


def test_probe_does_not_get_into_the_body(session):
    """La región se corta, pero el cuerpo sigue: desde el corte no se puede mirar."""
    with pytest.raises(SceneError, match="se acaba la región"):
        session.run(NECK + _scan("cuello", "direccion: [-1, 0, 0]"))


def test_warns_when_it_cannot_reach(session):
    result = session.check("cuerpo_3d vientre { region: abdomen }\n" + _scan("vientre", "apunta: vientre.higado"))
    assert result.ok
    assert any("sube «profundidad»" in w[0] for w in result.warnings)
