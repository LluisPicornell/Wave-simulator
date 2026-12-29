"""Resonancia del cuerpo en 3D, desde el lenguaje de escenas."""

import numpy as np
import pytest

from wavesim.lang import SceneError, Session
from wavesim.lang.values import Image, Volume
from wavesim.materials.mri import MRI
from wavesim.mri import tissue_signal

LIMB = "cuerpo_3d miembro { region: antebrazo, resolucion: 3 mm }\n"


@pytest.fixture()
def session(tmp_path):
    return Session(tmp_path)


def test_slices_in_every_orientation(session):
    session.run(LIMB + """
resonancia_3d ejes { cuerpo: miembro, voxel: 3 mm, grosor: 9 mm, separacion: 3 mm, senal_ruido: 0, corte: 1000 mm }
resonancia_3d alto { cuerpo: miembro, orientacion: sagital, voxel: 3 mm, senal_ruido: 0 }
resonancia_3d ancho { cuerpo: miembro, orientacion: coronal, voxel: 3 mm, senal_ruido: 0 }
""")
    body = session.names["miembro"].volume
    for name, axes in (("ejes", ("y", "z")), ("alto", ("x", "z")), ("ancho", ("x", "y"))):
        image = session.names[name].get("imagen")
        assert isinstance(image, Image) and image.axes == axes
        # todo el campo de visión, con un número par de píxeles
        assert image.data.shape == tuple(getattr(body.grid, a).size // 2 * 2 for a in axes[::-1])
        # y se parece a los tejidos que hay ahí, en el mismo sitio y con los mismos ejes
        normal = ({"x", "y", "z"} - set(axes)).pop()
        flat = getattr(body, f"slice_{normal}")(session.names[name].data[normal][session.names[name].data["slice"]])
        truth = sum(flat.mask(t) * tissue_signal(t, "T1", 1.5) for t in flat.present_tissues())
        truth = truth[:image.data.shape[0], :image.data.shape[1]]
        assert np.corrcoef(truth.ravel(), image.data.ravel())[0, 1] > 0.85
    coronal = body.slice_z(float(session.names["ancho"].data["z"][10]))
    assert coronal.labels.shape == (body.grid.ny, body.grid.nx) and coronal.meta["view"] == "coronal"
    slices = session.names["ejes"]
    assert np.diff(slices.data["x"]) == pytest.approx(12e-3)
    assert abs(slices.data["x"][slices.data["slice"]] - 1.0) <= 6e-3
    volume = slices.get("volumen")
    assert isinstance(volume, Volume) and volume.patient
    assert volume.data.shape == volume.grid.shape and volume.grid.dx == pytest.approx(3e-3, rel=0.03)
    assert all(mask.shape == volume.data.shape for mask in volume.masks.values())


def test_the_bloch_engine_gives_the_field_and_moves_the_fat(session):
    session.run(LIMB + """
resonancia_3d espines { cuerpo: miembro, modo: volumen, voxel: 3 mm, motor: bloch, senal_ruido: 0, secuencia: GRE }
resonancia_3d rapida {
  cuerpo: miembro, modo: volumen, voxel: 3 mm, motor: bloch, senal_ruido: 0, secuencia: GRE
  ancho_banda: 1500 Hz, susceptibilidad: falso
}
resonancia_3d ecuacion { cuerpo: miembro, modo: volumen, voxel: 3 mm, senal_ruido: 0, secuencia: GRE }
""")
    spins, equation = session.names["espines"], session.names["ecuacion"]
    field = spins.get("campo")
    assert isinstance(field, Volume) and field.data.shape == session.names["miembro"].volume.grid.shape
    assert 1.0 < np.abs(field.data).max() < 10.0  # ppm: el aire y el cuerpo se llevan 9
    truth = equation.data["image"]

    def error(name):
        return np.linalg.norm(session.names[name].data["image"] - truth) / np.linalg.norm(truth)

    # leyendo deprisa la grasa se queda en su sitio y los dos motores dan casi lo mismo
    assert error("rapida") < 0.12 and error("espines") > 3 * error("rapida")
    assert spins.data["image"].sum() == pytest.approx(truth.sum(), rel=0.08)
    with pytest.raises(SceneError, match="motor: bloch"):
        equation.get("campo")


@pytest.mark.parametrize("options, message", [
    ("ancho_banda: 200 Hz", "simular los espines"), ("secuencia: UTE, motor: bloch", "elegir un corte"),
    ("interferencia: verdadero", "simular los espines"),
    ("modo: volumen, motor: bloch, interferencia: verdadero", "no tiene vecinos"),
    ("modo: volumen, motor: bloch, movimiento: vaiven", "sólo se calcula en cortes"),
    ("orientacion: coronal, motor: bloch, movimiento: respiracion", "cruza el corte"),
    ("motor: bloch, corregir_campo: verdadero", "nada que deshacer"),
    ("motor: bloch, velocidad_maxima: 1 m/s", "Añade «flujo»|sangre quieta"),
    ("modo: volumen, separacion: 2 mm", "no deja huecos"), ("corte: 5 mm", "fuera del cuerpo"),
    ("motor: bloch, ancho_banda: 20 Hz", "ancho de banda|eco|TE"),
])
def test_mistakes_are_explained(session, options, message):
    with pytest.raises(SceneError, match=message):
        session.run(LIMB + f"resonancia_3d r {{ cuerpo: miembro, {options} }}")


def test_ultrashort_echo_neighbours_and_flow(session):
    session.run(LIMB + """
resonancia_3d hueso { cuerpo: miembro, modo: volumen, secuencia: UTE, voxel: 3 mm, motor: bloch, senal_ruido: 0 }
resonancia_3d formula { cuerpo: miembro, modo: volumen, secuencia: UTE, voxel: 3 mm, senal_ruido: 0 }
resonancia_3d sola { cuerpo: miembro, voxel: 3 mm, motor: bloch, senal_ruido: 0 }
resonancia_3d juntas = sola con { interferencia: verdadero }
resonancia_3d vasos = sola con { secuencia: GRE, flujo: 20 cm/s, velocidad_maxima: 0.5 m/s, movimiento: respiracion }
""")
    alone, packed = (session.names[name].get("imagen") for name in ("sola", "juntas"))
    body = session.names["miembro"].volume
    muscle = body.slice_x(float(session.names["sola"].data["x"][session.names["sola"].data["slice"]])).mask("muscle")
    muscle = muscle[:alone.data.shape[0], :alone.data.shape[1]]
    assert 0.6 < packed.data[muscle].mean() / alone.data[muscle].mean() < 0.95
    # el eco ultracorto, contra la ecuación de señal de cada tejido
    spins, equation = (session.names[name].data["image"] for name in ("hueso", "formula"))
    assert spins.shape == equation.shape and np.corrcoef(spins.ravel(), equation.ravel())[0, 1] > 0.98
    velocity = session.names["vasos"].get("velocidad")
    assert isinstance(velocity, Image) and velocity.vmax == 0.5 and np.abs(velocity.data).max() > 0.1
    with pytest.raises(SceneError, match="velocidad_maxima"):
        session.names["sola"].get("velocidad")


def test_la_difusion_apaga_el_agua_y_devuelve_su_mapa(session):
    """Con «difusion», el líquido se apaga y «adc» sale con el coeficiente de cada tejido."""
    session.run(LIMB + """
resonancia_3d plano { cuerpo: miembro, secuencia: T2, voxel: 3 mm, senal_ruido: 0 }
resonancia_3d pesada { cuerpo: miembro, secuencia: T2, difusion: 1000 s/mm2, voxel: 3 mm, senal_ruido: 0 }
""")
    plain, weighted = (session.names[n].data["image"] for n in ("plano", "pesada"))
    assert weighted.max() < 0.5 * plain.max(), "con los gradientes de difusión queda menos señal"
    adc = session.names["pesada"].data["adc"]
    assert adc.shape == plain.shape and np.all(adc >= 0.0)
    seen = adc[adc > 0]
    # donde el T2 tiene señal hay sobre todo grasa y médula, que es lo que menos difunde, y algo de músculo
    assert MRI["fat"].adc <= np.median(seen) <= MRI["muscle"].adc
    assert np.percentile(seen, 98) < MRI["water"].adc, "y no hay agua libre en un antebrazo"
    cut = session.names["pesada"].get("adc")
    assert isinstance(cut, Image) and "ADC" in cut.label
    with pytest.raises(SceneError, match="sale con «difusion»"):
        session.names["plano"].get("adc")


def test_la_difusion_por_direcciones(session):
    """Con «direccion_difusion», el músculo difunde distinto a lo largo de sus fibras y a través de ellas."""
    session.run(LIMB + """
resonancia_3d largo { cuerpo: miembro, secuencia: DWI, direccion_difusion: fibras, voxel: 3 mm, senal_ruido: 0 }
resonancia_3d ancho { cuerpo: miembro, secuencia: DWI, direccion_difusion: transversal, voxel: 3 mm, senal_ruido: 0 }
""")
    along, across = (session.names[n].data["adc"] for n in ("largo", "ancho"))
    tissue = across > 0
    assert np.median(along[tissue]) > 1.15 * np.median(across[tissue]), "casi todo es músculo"
    errors = session.check(LIMB + "resonancia_3d r { cuerpo: miembro, direccion_difusion: fibras }").errors
    assert len(errors) == 1 and "es de la difusión" in errors[0].message

    check = session.check(LIMB + "resonancia_3d r { cuerpo: miembro, motor: bloch, voxel: 3 mm }")
    assert check.ok and check.planned[0].seconds > 0 and "cortes de 5 mm" in check.planned[0].detail
