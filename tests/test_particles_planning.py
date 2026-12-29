"""Planificación: el reparto de la intensidad entre pinceles, los segmentos que la entregan y la dosis biológica."""

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.particles import (Beam, Goal, MultiBeam, conform, eqd2, gantry, linac_spectrum, optimize_beams,
                              simulate_dose)
from wavesim.particles._transport import HAS_NUMBA
from wavesim.particles.planning import _neighbours, _pencils, _sequence, _solve, _Term
from wavesim.phantoms import TISSUE_INDEX
from wavesim.phantoms.limb3d import Phantom3D


def test_los_segmentos_suman_exactamente_la_intensidad_en_escalones():
    """Cada pincel recibe su número de escalones, y las unidades de monitor son las mínimas para esa forma."""
    beam = Beam(1.0, (0.0, 0.0, 0.2), field=(0.02, 0.06), leaves=((-0.03, 0.03), (-0.03, 0.01)), leaf_width=0.01)
    pencils = _pencils(beam, 0.01)
    assert [leaf for leaf, *_ in pencils] == [0] * 6 + [1] * 4
    units = np.array([1, 3, 0, 2, 2, 1, 2, 2, 2, 2])
    segments = _sequence(2, pencils, 0.5 * units, 0.5, ((0.0, 0.0), (-0.01, -0.01)))
    total = np.zeros(len(pencils))
    for segment in segments:
        for n, (leaf, low, high) in enumerate(pencils):
            a, b = segment.leaves[leaf]
            total[n] += segment.weight if a <= low + 1e-9 and b >= high - 1e-9 else 0.0
    assert total == pytest.approx(0.5 * units)
    # la primera lámina sube 3 escalones y luego 2 más; la segunda, 2: hacen falta 5 escalones de unidades de monitor
    assert sum(s.weight for s in segments) == pytest.approx(0.5 * 5)
    assert len({s.leaves for s in segments}) == len(segments), "dos segmentos iguales se dan de una vez"
    assert _sequence(2, pencils, np.zeros(10), 0.5, ((0.0, 0.0), (0.0, 0.0))) == []
    assert (0, 1) in _neighbours(pencils) and (0, 6) in _neighbours(pencils) and (0, 7) not in _neighbours(pencils)


@pytest.mark.parametrize("kind, limit, weight, expected", [
    ("maximum", 4.0, 1.0, (10.0, 6.0)),  # (x - 10)/2 + (x - 4) = 0
    ("maximum", 4.0, 4.0, (10.0, 42.0 / 9.0)),
    ("maximum", 20.0, 9.0, (10.0, 10.0)),  # un tope que no se alcanza no cuesta nada
    ("mean", 0.0, 1e6, (10.0, 0.0)),
])
def test_el_reparto_llega_a_la_solucion_de_un_caso_con_cuentas(kind, limit, weight, expected):
    """Dos pinceles y un blanco de dos celdas de 10 Gy; el segundo pincel cruza además un órgano."""
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    terms = [_Term(slice(0, 2), np.array([1, 1]), "dose", 10.0, 1.0),
             _Term(slice(2, 3), np.array([3]), kind, limit, weight)]
    got = _solve(matrix, terms, np.empty((0, 2), int), 0.0, 10.0, iterations=20_000)
    assert got == pytest.approx(expected, abs=2e-2)
    smooth = _solve(matrix, terms, np.array([[0, 1]]), 100.0, 10.0)
    assert abs(smooth[0] - smooth[1]) < 0.05 * max(abs(expected[0] - expected[1]), 1e-9) + 1e-2


def test_objetivos_y_repartos_imposibles():
    cells = np.ones((2, 2, 2), bool)
    for bad in ({}, {"dose": 1.0, "maximum": 2.0}, {"dose": 0.0}, {"maximum": -1.0}, {"mean": 1.0, "weight": -1.0}):
        with pytest.raises(ValueError):
            Goal(cells, **bad)
    with pytest.raises(ValueError, match="ninguna celda"):
        Goal(np.zeros((2, 2, 2), bool), dose=1.0)
    ph = Phantom3D(Grid3D(2, 2, 2, 0.01, 0.0, 0.0, 0.0), np.full((2, 2, 2), TISSUE_INDEX["water"], np.uint8))
    beam = Beam(1.0, (0.0, 0.0, 0.0), field=(0.02, 0.02))
    with pytest.raises(ValueError, match="conformar"):
        optimize_beams(ph, [beam], [Goal(cells, dose=1.0)])
    shaped = Beam(1.0, (0.0, 0.0, 0.0), field=(0.02, 0.02), leaves=((-0.01, 0.01),), leaf_width=0.02)
    with pytest.raises(ValueError, match="al menos un blanco"):
        optimize_beams(ph, [shaped], [Goal(cells, maximum=1.0)])
    with pytest.raises(ValueError, match="escalones"):
        optimize_beams(ph, [shaped], [Goal(cells, dose=1.0)], levels=0)


def test_la_dosis_biologica_del_modelo_lineal_cuadratico():
    dose = np.array([0.0, 60.0, 40.0])
    assert eqd2(dose[1:2], 30, 10.0) == pytest.approx(60.0), "en sesiones de 2 Gy es la misma"
    assert eqd2(dose, 5, 3.0) == pytest.approx([0.0, 60.0 * 15.0 / 5.0, 40.0 * 11.0 / 5.0])
    assert eqd2(dose, 30, np.array([10.0, 2.0, 2.0])) == pytest.approx([0.0, 60.0, 40.0 * (40.0 / 30.0 + 2.0) / 4.0])
    with pytest.raises(ValueError, match="sesiones"):
        eqd2(dose, 0.5, 3.0)


@pytest.mark.skipif(not HAS_NUMBA, reason="la dosis de cada pincel sin Numba tarda demasiado")
def test_un_blanco_que_abraza_a_un_organo_le_quita_dosis():
    """Lo que la conformación no puede hacer: el órgano metido en la concavidad del blanco queda por debajo."""
    dx, n = 5e-3, 36
    grid = Grid3D(12, n, n, dx, -5.5 * dx, -0.5 * (n - 1) * dx, -0.5 * (n - 1) * dx)
    x, y, z = grid.x, grid.y[:, None], grid.z[:, None, None]
    radius = np.sqrt(y ** 2 + z ** 2) + 0 * x
    ph = Phantom3D(grid, np.where(radius < 0.080, TISSUE_INDEX["water"], TISSUE_INDEX["air"]).astype(np.uint8))
    short = np.abs(x) < 0.02
    organ = (radius < 0.012) & short
    target = (radius > 0.018) & (radius < 0.036) & (np.abs(np.arctan2(y, z) + 0 * x) < 2.0) & short
    points = np.stack([np.broadcast_to(a, grid.shape)[target] for a in (x, y, z)], axis=1)
    beams = [conform(Beam(linac_spectrum(6), (0.0, 0.0, 0.0), gantry(a), field=(0.1, 0.1)), points, 0.008)
             for a in (0, 72, 144, 216, 288)]

    def delivered(fields):
        result = simulate_dose(ph, MultiBeam(tuple(fields), tuple(b.flux() for b in fields)), 1e6, seed=5)
        dose = result.dose * (60.0 / result.dose[target].mean())
        return float(dose[organ].mean()), float(np.quantile(dose[target], 0.05))

    planned = optimize_beams(ph, beams, [Goal(target, dose=60.0), Goal(organ, maximum=15.0)], 1e6)
    assert all(b.segments and b.leaves is None for b in planned)
    (before, covered), (after, still) = delivered(beams), delivered(planned)
    assert before > 0.8 * 60.0, "conformando, el órgano se lleva casi toda la dosis del blanco"
    assert after < 0.45 * before
    assert still > 0.75 * 60.0 and still > 0.85 * covered
