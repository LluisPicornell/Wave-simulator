"""Contraste del solver elástico 3D con Devito usando sus trazas guardadas (sin instalarlo).

Los datos de ``benchmarks/data/cross_elastico3d/devito.npz`` los genera ``benchmarks/cross_elastico3d.py --guardar``
con Devito 4.8.23; aquí se recalcula sólo wavesim en los mismos montajes. Método, tablas completas y lectura de
las diferencias en ``docs/validacion/cruzada_elastico3d.md``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("cross_elastico3d", ROOT / "benchmarks" / "cross_elastico3d.py")
cx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cx)


def _run(key, build):
    """Trazas de wavesim (con y sin la corrección de interfaz) y las guardadas de Devito, orden 4 y 8."""
    saved = np.load(cx.DATA / "devito.npz")
    runs, _, recs, s, _ = cx.run_wavesim(build())
    assert float(saved[f"{key}|dt"]) == pytest.approx(s.dt, rel=1e-12)  # el mismo paso de tiempo
    for order in (4, 8):
        runs[f"Devito orden {order}"] = {label: saved[cx.stored_name(key, f"Devito orden {order}", label)].astype(float)
                                         for label in recs}
    return runs


@pytest.fixture(scope="module")
def solid():
    return _run("solido", cx.case_solid)


@pytest.fixture(scope="module")
def interface():
    return _run("interfaz", cx.case_interface)


def test_the_stored_traces_are_not_empty_and_the_two_orders_differ_by_the_stencil(solid, interface):
    for runs in (solid, interface):
        d = cx.differences(runs["Devito orden 4"], runs["Devito orden 8"], runs["Devito orden 8"])
        # 10-12 puntos por longitud de onda: el estencil de 4.º orden se separa del de 8.º entre 0.1 y 3 %
        assert 0.0 < min(d.values()) and 0.3 < max(d.values()) < 3.0, d


def test_a_point_force_in_a_homogeneous_solid_agrees_with_devito_to_a_tenth_of_a_percent(solid):
    d = cx.differences(solid["wavesim"], solid["Devito orden 4"], solid["Devito orden 8"])
    assert max(d.values()) < 0.2, d
    # sin interfaz la corrección no actúa: las dos variantes de wavesim son la misma
    same = cx.differences(solid["wavesim"], solid["wavesim sin corrección"], solid["Devito orden 8"])
    assert max(same.values()) < 1e-3


def test_without_the_interface_correction_wavesim_is_devitos_scheme_across_a_water_solid_interface(interface):
    d = cx.differences(interface["wavesim sin corrección"], interface["Devito orden 4"], interface["Devito orden 8"])
    assert max(d.values()) < 0.4, d  # medido: 0.18 % como máximo; 4.º orden con la misma malla y el mismo paso


def test_the_interface_correction_changes_the_solid_traces_by_one_or_two_percent(interface):
    d = cx.differences(interface["wavesim"], interface["Devito orden 4"], interface["Devito orden 8"])
    solid_spots = [v for k, v in d.items() if k.startswith("sólido")]
    # Devito no tiene la corrección: la diferencia con wavesim es lo que ésta cambia (medido: 1.3-2.0 %)
    assert min(solid_spots) > 0.8 and max(solid_spots) < 4.0, d
