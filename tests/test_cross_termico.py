"""Comparación cruzada del calentamiento con FiPy sin tener FiPy instalado.

Los perfiles de FiPy (Euler implícito con barridos, 1800 pasos) están en ``benchmarks/data/cross_termico/fipy.npz``
(``benchmarks/cross_termico.py --save``; método y tablas en ``docs/validacion/cruzada_termico.md``).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cross_termico", ROOT / "benchmarks" / "cross_termico.py")
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


@pytest.fixture(scope="module")
def ref():
    return np.load(ROOT / "benchmarks" / "data" / "cross_termico" / "fipy.npz")


@pytest.mark.parametrize("case", sorted(ct.POWERS))
def test_mismo_perfil_que_fipy(case, ref):
    """Los dos esquemas (explícito y implícito) dan la misma temperatura, también con el riego que responde."""
    ours, theirs, error = ct.compare(case, ref[case])
    assert error < 0.2  # medido 0.02-0.03 % del aumento
    assert ours == pytest.approx(theirs, abs=0.05)


def test_el_riego_que_responde_cambia_el_resultado(ref):
    """La comparación serviría de poco si los dos casos fueran iguales: con la misma potencia hay 1.7 °C."""
    assert ct.POWERS["fijo"] == ct.POWERS["variable"]
    assert ref["fijo"].max() - ref["variable"].max() > 1.0


def test_la_referencia_guardada_es_la_del_caso(ref):
    """Los perfiles guardados son los dos instantes de los 40 mm de músculo, no otra cosa."""
    for case in ct.POWERS:
        hot, cold = ref[case]
        assert hot.shape == cold.shape == (int(round(ct.LENGTH / ct.DX)),)
        assert hot.max() > cold.max() > ct.BODY_TEMPERATURE
        assert (np.argmax(hot) + 0.5) * ct.DX == pytest.approx(ct.CENTER, abs=ct.DX)
