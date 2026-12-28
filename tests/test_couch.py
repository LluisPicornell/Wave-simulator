"""La mesa del aparato: geometría, masa por superficie y lo que le quita al haz."""

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.materials.acoustic import ACOUSTIC
from wavesim.materials.xray import linear_attenuation
from wavesim.phantoms.couch import Couch, add_couch, materials
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX


def block(dx=0.005, n=40, tissue="muscle"):
    labels = np.full((n, n, n), TISSUE_INDEX["air"], np.uint8)
    labels[2:n - 8, 2:n - 2, 2:n - 2] = TISSUE_INDEX[tissue]
    return Phantom3D(Grid3D(n, n, n, dx), labels)


def couch_layers(phantom):
    """Grosor (m) y clave de cada capa de mesa en la columna central, de delante a atrás."""
    keys = {v: k for k, v in TISSUE_INDEX.items()}
    column = [keys[int(v)] for v in phantom.labels[:, phantom.grid.ny // 2, phantom.grid.nx // 2]]
    return [(phantom.grid.dx, k) for k in column if k.startswith(("fibra_de_carbono", "espuma_de_mesa"))]


def test_la_mesa_pesa_lo_mismo_con_cualquier_celda():
    """Las láminas miden milímetros: en una malla gruesa se ensanchan, pero la masa por superficie no cambia."""
    couch = Couch()
    assert couch.mass_per_area == pytest.approx(2 * 0.002 * 1600 + 0.04 * 32)
    for dx in (0.002, 0.004, 0.008):
        phantom = add_couch(block(dx=dx, n=int(round(0.2 / dx))), couch)
        mass = sum(t * ACOUSTIC[k].density for t, k in couch_layers(phantom))
        assert mass == pytest.approx(couch.mass_per_area, rel=1e-9)
        assert sum(1 for _, k in couch_layers(phantom) if k.startswith("fibra")) == 2


def test_la_mesa_quita_la_parte_que_dicen_las_medidas():
    """A 6 MV (energía media ~2 MeV) una mesa de 0.77 g/cm² de carbono se queda con el 3 %, como la medida."""
    couch = Couch()
    plate, foam = materials(couch)
    for energy, expected in ((2000.0, 0.034), (1250.0, 0.043), (60.0, 0.128)):
        gone = 1 - np.exp(-(2 * couch.plate * linear_attenuation(plate, energy)
                            + couch.foam * linear_attenuation(foam, energy)))
        assert gone == pytest.approx(expected, abs=0.002)


def test_la_mesa_va_detras_del_cuerpo_y_no_lo_toca():
    phantom = block()
    with_couch = add_couch(phantom, Couch(gap=0.01))
    assert with_couch.grid.nz > phantom.grid.nz
    body = phantom.labels != TISSUE_INDEX["air"]
    # el cuerpo sigue donde estaba, celda a celda
    np.testing.assert_array_equal(with_couch.labels[:phantom.grid.nz][body], phantom.labels[body])
    keys = {v: k for k, v in TISSUE_INDEX.items()}
    column = [keys[int(v)] for v in with_couch.labels[:, 20, 20]]
    back = max(i for i, k in enumerate(column) if k == "muscle")
    first = min(i for i, k in enumerate(column) if k.startswith("fibra"))
    assert first - back - 1 == 2  # el hueco de 10 mm, en celdas de 5


def test_la_mesa_necesita_un_cuerpo():
    empty = Phantom3D(Grid3D(8, 8, 8, 0.01), np.full((8, 8, 8), TISSUE_INDEX["air"], np.uint8))
    with pytest.raises(ValueError, match="no tiene cuerpo"):
        add_couch(empty)
    with pytest.raises(ValueError, match="sólo se pone a lo largo de z"):
        add_couch(block(), axis="y")
    with pytest.raises(ValueError, match="grosor positivo"):
        Couch(plate=0.0)
    with pytest.raises(ValueError, match="densidades"):
        Couch(foam_density=0.0)


def test_los_organos_y_las_marcas_crecen_con_la_malla(tmp_path):
    from wavesim.lang import Session

    session = Session(tmp_path)
    session.run("cuerpo_3d tronco { region: torax, resolucion: 10 mm }")
    body = session.names["tronco"].volume
    with_couch = add_couch(body)
    assert with_couch.organs.shape == with_couch.labels.shape
    assert with_couch.organ_volumes() == pytest.approx(body.organ_volumes())
    assert set(with_couch.masks) == set(body.masks)
    for name, mask in with_couch.masks.items():
        assert mask.shape == with_couch.labels.shape and mask.sum() == body.masks[name].sum()


def test_el_parametro_mesa_de_la_dosis_pone_la_mesa(tmp_path):
    """«mesa: verdadero» hace que la simulación vea el cuerpo con la mesa debajo; sin él, el cuerpo solo."""
    from wavesim.lang import Session

    session = Session(tmp_path)
    session.run("cuerpo_3d tronco { region: torax, resolucion: 10 mm }\n"
                "dosis sin_mesa { cuerpo: tronco, particulas: 1000, haz { energia: 6 MeV, angulo: 180 grados } }\n"
                "dosis con_mesa = sin_mesa con { mesa: verdadero }")
    bare, couched = (session.names[k].volume for k in ("sin_mesa", "con_mesa"))
    assert couched.grid.nz > bare.grid.nz
    assert couch_layers(bare) == [] and len(couch_layers(couched)) > 2
