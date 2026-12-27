"""Transporte de partículas frente a Geant4: referencias guardadas de ``benchmarks/cross_particulas.py``."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from wavesim.particles import Precision

pytest.importorskip("numba")

_spec = importlib.util.spec_from_file_location(
    "cross_particulas", Path(__file__).parents[1] / "benchmarks" / "cross_particulas.py")
cross = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cross  # lo pide dataclass
_spec.loader.exec_module(cross)

#: Partículas y diferencia máxima admitida en cada lámina, en tanto por uno del máximo de la curva.
CASES = {"e1": (1e5, 0.03), "e10": (6e4, 0.03), "e15": (4e4, 0.03), "pos5": (6e4, 0.03), "g006": (1.5e6, 0.03),
         "g01": (1.5e6, 0.03), "g125": (6e5, 0.03), "g6": (6e5, 0.03)}


@pytest.mark.parametrize("name", CASES)
def test_depth_dose(name):
    histories, margin = CASES[name]
    theirs, (ours, _) = cross.reference(name)[0], cross.simulate(name, histories)
    a, b = cross.depth_dose(theirs), cross.depth_dose(ours)
    assert b.sum() == pytest.approx(a.sum(), rel=0.01)
    assert np.abs(b - a).max() < margin * a.max()


@pytest.mark.parametrize("name, histories", [("e1", 6e4), ("e10", 4e4), ("pos5", 4e4)])
def test_lateral_spread_of_electrons(name, histories):
    # las primeras láminas miden menos que un paso normal: el centro de un haz de grosor nulo pide pasos cortos
    short_steps = Precision(electron_cut=0.05, max_deflection=0.02, max_loss=0.02)
    theirs, (ours, _) = cross.reference(name)[0], cross.simulate(name, histories, short_steps)
    useful = cross.depth_dose(theirs) > 0.5 * cross.depth_dose(theirs).max()
    ratio = (cross.spread(name, ours) / cross.spread(name, theirs))[useful]
    assert ratio == pytest.approx(1.0, abs=0.04)


@pytest.mark.parametrize("name, histories", [("p70", 1e4), ("p150", 6e3), ("p150b", 6e3), ("p200", 1.6e4)])
def test_bragg_peak(name, histories):
    theirs, (ours, _) = cross.reference(name)[0], cross.simulate(name, histories, Precision(electron_cut=0.2))
    assert cross.distal(name, ours) == pytest.approx(cross.distal(name, theirs), abs=0.09)  # cm
    a, b = cross.depth_dose(theirs), cross.depth_dose(ours)
    # en bloques de láminas: con tan pocos protones, una sola tiene un 2 % de ruido
    a_block, b_block = (np.array([part.sum() for part in np.array_split(d[:int(0.6 * a.argmax())], 8)]) for d in (a, b))
    assert b_block == pytest.approx(a_block, rel=0.03)
    # faltan los neutrones y los fotones nucleares, que no se siguen
    assert 0.98 < b.sum() / a.sum() < 1.005
