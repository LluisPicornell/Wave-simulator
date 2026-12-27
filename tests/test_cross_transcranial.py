"""El banco de pruebas transcraneal internacional, sin sus programas (``benchmarks/cross_transcranial.py``)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cross_transcranial", ROOT / "benchmarks" / "cross_transcranial.py")
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


def test_layers_lie_where_the_benchmark_says():
    ph = ct.phantom(6, 0.5e-3)
    n, axis = ph.grid.ny // 2, ph.grid.x
    faces = axis[:-1][np.diff(ph.labels[n, n]) != 0] + 0.25e-3
    np.testing.assert_allclose(faces, [26e-3, 30e-3, 31.5e-3, 35.5e-3, 36.5e-3], atol=1e-9)
    # en los medios curvos el hueso se aleja del transductor al apartarse del eje
    edge = axis[:-1][np.diff(ph.labels[n, n + 60]) != 0] + 0.25e-3
    assert edge[1] == pytest.approx(105e-3 - np.sqrt(75e-3**2 - 30e-3**2), abs=0.5e-3)


def test_field_through_the_layered_head_matches_kwave_and_optimus():
    """Pistón, piel, tres capas de hueso y cerebro. Las capas entran en la PML, así que basta un trozo de la malla."""
    field = ct.simulate(ct.phantom(4, 0.5e-3, length=46e-3, width=32e-3), 2)
    x, y = ct.X[5:46], ct.Y[25:46]
    mine = ct.on_plane(field, x, y)
    for program in ("kwave", "optimus"):
        other = ct.reference(4, 2, program)[5:46, 25:46]
        assert np.linalg.norm(mine - other) < 0.05 * np.linalg.norm(other)
