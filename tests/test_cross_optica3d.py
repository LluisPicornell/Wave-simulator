"""Luz en 3D en un antebrazo frente a MCX, con las referencias de ``benchmarks/data/cross_optica3d``."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from wavesim.particles._transport import HAS_NUMBA

_spec = importlib.util.spec_from_file_location(
    "cross_optica3d", Path(__file__).resolve().parents[1] / "benchmarks" / "cross_optica3d.py")
cross = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cross)


@pytest.mark.skipif(not HAS_NUMBA, reason="sin Numba, estos fotones tardan minutos")
@pytest.mark.parametrize("name", list(cross.INDEX))
def test_forearm_against_mcx(name):
    ours, theirs = cross.run_wavesim(name, 200_000, 3), cross.reference(name)
    # el error de una fracción con N fotones no pasa de 0.5 / sqrt(N) = 0.0011
    np.testing.assert_allclose(ours["absorbed"], theirs["absorbed"][0], atol=3e-3)
    total, rms = cross.difference(ours["depth"], theirs["depth"][0])
    assert abs(total) < 1.0 and rms < 3.0
    for profile, noise in (("along", 12.0), ("across", 15.0)):
        total, rms = cross.difference(ours[profile], theirs[profile][0])
        assert abs(total) < 5.0 and rms < noise
