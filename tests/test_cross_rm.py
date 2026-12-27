"""Resonancia frente a MRzeroCore y Sycomore, sin tenerlos instalados.

Las señales de los dos están en ``benchmarks/data/cross_rm`` (``benchmarks/cross_rm.py --save``; método y tablas en
``docs/validacion/cruzada_rm.md``).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cross_rm", ROOT / "benchmarks" / "cross_rm.py")
cr = importlib.util.module_from_spec(_spec)
sys.modules["cross_rm"] = cr  # lo necesitan sus dataclasses
_spec.loader.exec_module(cr)


@pytest.fixture(scope="module")
def disc():
    return cr.disc()


@pytest.mark.parametrize("name", cr.CASES)
def test_signal_matches_mrzero(disc, name):
    """La señal compleja entera, sin ajustar fase ni escala. Medido: 1e-6, lo que da su precisión simple."""
    reference = np.load(cr.DATA / "mrzero.npz")[name]
    signal = cr.wavesim_signal(disc, cr.CASES[name])
    assert signal.shape == reference.shape
    rms, worst = cr.error(signal, reference)
    assert rms < 5e-6 and worst < 5e-6


def test_comparison_notices_small_changes(disc):
    """Un 1 % en el T2' o 1 Hz de desvío se ven de sobra: la coincidencia no es casual."""
    reference, case = np.load(cr.DATA / "mrzero.npz")["GRE"], cr.CASES["GRE"]
    for change in ({"r2p": disc.r2p * 1.01}, {"dw": disc.dw + 2 * np.pi}):
        iso = cr.sp.Isochromats(**{k: getattr(disc, k) for k in ("x", "z", "m0", "t1", "t2", "r2p", "dw", "coil")}
                                | change)
        assert cr.error(cr.wavesim_signal(iso, case), reference)[0] > 1e-3


def test_shaped_pulse_matches_sycomore():
    """Perfil de un pulso selectivo de 3 ms con T2 = 50 ms. Lo que falta es la relajación durante el pulso."""
    rms, worst = cr.error(cr.wavesim_pulse(), np.load(cr.DATA / "sycomore.npy"))
    assert rms < 0.004 and worst < 0.008  # medido 0.0027 y 0.0061
