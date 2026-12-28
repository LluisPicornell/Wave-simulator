"""Índice mecánico del ultrasonido (docs/validacion/ultrasonido_focalizado.md, «Seguridad»)."""

import numpy as np
import pytest

from wavesim.lang import Session
from wavesim.lang.values import Image
from wavesim.ultrasound.safety import MECHANICAL_LIMIT, mechanical_index

BLOCK = "cuerpo b { anatomia: vacio, ancho: 12 mm, profundidad: 12 mm, relleno: musculo }\n"


def wave(emitter: str, frequency: str = "1 MHz") -> str:
    return BLOCK + ("onda w { cuerpo: b, resolucion: 0.15 mm, moteado: falso, emisor { posicion: [0, 1] mm, "
                    f"ancho: 8 mm, frecuencia: {frequency}, {emitter} }} }}\n")


def test_el_indice_mecanico_es_la_presion_en_mpa_entre_la_raiz_de_la_frecuencia_en_mhz():
    assert mechanical_index(1.9e6, 1e6) == pytest.approx(MECHANICAL_LIMIT) and MECHANICAL_LIMIT == 1.9
    assert mechanical_index(1e6, 4e6) == pytest.approx(0.5)  # a más frecuencia, más presión hace falta para cavitar
    np.testing.assert_allclose(mechanical_index(np.array([0.0, 2e5, 1e6]), 0.25e6), [0.0, 0.4, 2.0])


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    return Session(tmp_path_factory.mktemp("seguridad"))


def run(session, code: str) -> list[str]:
    """Ejecuta la escena y devuelve los avisos que ha dado al calcular."""
    said: list[str] = []
    session.emit = lambda kind, data: said.append(data["text"]) if kind == "aviso" else None
    session.run(code)
    return said


def test_el_mapa_y_el_aviso_en_dos_dimensiones(session):
    low = run(session, wave("amplitud: 300 kPa, senal: continua"))
    assert not any("índice mecánico" in text for text in low)
    mi = session.names["w"].get("indice_mecanico")
    peak = session.names["w"].data["peak"]
    assert isinstance(mi, Image) and mi.data.shape == peak.shape
    np.testing.assert_allclose(mi.data, 1e-6 * peak)  # a 1 MHz la raíz es 1
    quiet = mi.data.max()

    high = run(session, wave("amplitud: 3000 kPa, senal: continua"))
    assert any("índice mecánico llega a" in text for text in high)
    loud = session.names["w"].get("indice_mecanico").data.max()
    assert loud > MECHANICAL_LIMIT > quiet and loud == pytest.approx(10 * quiet, rel=0.02)  # es lineal en la presión
    # con otra frecuencia manda la raíz: a 4 MHz el mismo mapa de presión da la mitad de índice
    run(session, wave("amplitud: 3000 kPa, senal: continua", "4 MHz"))
    d = session.names["w"].data
    np.testing.assert_allclose(session.names["w"].get("indice_mecanico").data, 0.5e-6 * d["peak"])
