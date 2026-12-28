"""Porosidad y rugosidad del hueso en los fantomas 3D (``phantoms.variability3d``)."""

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.phantoms.limb3d import CutCells, Phantom3D, leg_segment
from wavesim.phantoms.phantom import TISSUE_INDEX
from wavesim.phantoms.variability3d import correlated_field, roughen, with_bone_porosity
from wavesim.ultrasound.elastic3d import ElasticSolver3D, elastic_medium_3d

F0 = 5e5


@pytest.fixture(scope="module")
def tibia():
    return leg_segment("tibia", length=0.02, dx=0.4e-3)


def test_el_campo_correlacionado_tiene_media_cero_varianza_uno_y_manchas_del_tamano_pedido():
    dx = 0.5e-3
    for length in (1e-3, 4e-3):
        field = correlated_field((48, 48, 48), dx, length, np.random.default_rng(1))
        assert field.mean() == pytest.approx(0, abs=1e-9) and field.std() == pytest.approx(1)
        # autocorrelación a una longitud de distancia: exp(-1/2) = 0.61 (la muestra es finita: margen amplio)
        lag = int(round(length / dx))
        corr = np.mean(field[:, :, :-lag] * field[:, :, lag:])
        assert corr == pytest.approx(np.exp(-0.5), abs=0.15)
    other = correlated_field((16, 16, 16), dx, 2e-3, np.random.default_rng(2))
    again = correlated_field((16, 16, 16), dx, 2e-3, np.random.default_rng(2))
    np.testing.assert_array_equal(other, again)
    with pytest.raises(ValueError):
        correlated_field((8, 8, 8), dx, 0.0, np.random.default_rng(0))


def test_sin_variacion_el_medio_es_el_de_la_tabla(tibia):
    plain = elastic_medium_3d(tibia, F0)
    flat = elastic_medium_3d(with_bone_porosity(tibia), F0)
    bone = tibia.labels == TISSUE_INDEX["cortical_bone"]
    np.testing.assert_allclose(flat.rho[bone], plain.rho[bone])
    np.testing.assert_allclose(flat.cp[bone], plain.cp[bone], rtol=1e-4)
    np.testing.assert_allclose(flat.cs[bone], plain.cs[bone], rtol=1e-4)
    np.testing.assert_array_equal(flat.cp[~bone], plain.cp[~bone])  # lo que no es hueso no se toca


def test_mas_poros_es_menos_densidad_y_menos_velocidad(tibia):
    varied = with_bone_porosity(tibia, cortical=0.05, length=3e-3, seed=3)
    bone = tibia.labels == TISSUE_INDEX["cortical_bone"]
    assert np.isnan(varied.porosity[~bone]).all() and np.isfinite(varied.porosity[bone]).all()
    assert np.nanstd(varied.porosity[bone]) > 0.02 and varied.porosity[bone].min() >= 0
    medium = elastic_medium_3d(varied, F0, porous_edge=0)
    for name in ("rho", "cp", "cs"):
        assert np.corrcoef(varied.porosity[bone], getattr(medium, name)[bone])[0, 1] < -0.95, name
    # con la banda de borde por defecto, esas celdas llevan la porosidad media: la correlación baja
    banded = elastic_medium_3d(varied, F0)
    inside = bone.copy()
    inside[:14] = inside[-14:] = False
    inside[:, :14] = inside[:, -14:] = False
    inside[:, :, :14] = inside[:, :, -14:] = False
    assert inside.any()
    assert np.corrcoef(varied.porosity[inside], banded.rho[inside])[0, 1] < -0.95
    assert np.ptp(banded.rho[bone & ~inside]) < np.ptp(banded.rho[inside])


def test_la_misma_semilla_da_el_mismo_hueso_y_otra_da_otro(tibia):
    a, b, c = (with_bone_porosity(tibia, 0.04, 0.0, 3e-3, seed=s).porosity for s in (4, 4, 5))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c, equal_nan=True)


def test_los_errores_de_la_porosidad_son_claros(tibia):
    with pytest.raises(ValueError, match="ya tiene mapa"):
        with_bone_porosity(with_bone_porosity(tibia, 0.01), 0.01)
    with pytest.raises(ValueError, match="negativa"):
        with_bone_porosity(tibia, cortical=-0.01)


def test_la_porosidad_de_hueso_se_propaga_sin_inestabilidad(tibia):
    varied = with_bone_porosity(tibia, cortical=0.05, length=3e-3, seed=3)
    solver = ElasticSolver3D(varied, F0, npml=4)
    assert np.isfinite(solver.medium.cp).all() and solver.medium.cs.max() > 0
    # la capa absorbente (la de la tabla) no lleva poros resueltos: ahí la porosidad es la media
    edge = solver.medium.cp[:4, :, :]
    plain = elastic_medium_3d(tibia, F0).cp[:4, :, :]
    np.testing.assert_allclose(edge, plain, rtol=1e-4)


def _bone_ball(grid: Grid3D, radius: float, outside: str = "water", inside: str = "cortical_bone") -> Phantom3D:
    def labels_at(g: Grid3D) -> np.ndarray:
        r2 = g.x**2 + g.y[:, None]**2 + g.z[:, None, None]**2
        return np.where(r2 < radius**2, TISSUE_INDEX[inside], TISSUE_INDEX[outside]).astype(np.uint8)

    labels = labels_at(grid)
    return Phantom3D(grid, labels, cut=CutCells.find(grid, labels, labels_at))


def test_la_rugosidad_mueve_la_superficie_sin_perder_ni_crear_volumen_en_media():
    grid = Grid3D(40, 40, 40, 0.5e-3, -9.9e-3, -9.9e-3, -9.9e-3)
    ph = _bone_ball(grid, 7.3e-3, "muscle")
    rough = roughen(ph.cut, grid, rms=0.1e-3, length=2e-3, seed=1)
    np.testing.assert_allclose(rough.parts.sum(axis=1), 1.0)
    assert rough.parts.min() >= 0 and rough.parts.max() <= 1
    bone = list(ph.cut.labels).index(TISSUE_INDEX["cortical_bone"])
    before, after = ph.cut.parts[:, bone], rough.parts[:, bone]
    assert np.abs(after - before).max() > 0.05  # sí cambia
    # el desplazamiento tiene media 0: el hueso gana y pierde lo mismo. Una sola realización se desvía ~4 % (las manchas
    # de 2 mm dejan pocas celdas independientes), así que se mira la media de 24: su desviación es ~1 %
    seeds = [roughen(ph.cut, grid, rms=0.1e-3, length=2e-3, seed=s).parts[:, bone] for s in range(24)]
    assert np.mean([a.sum() for a in seeds]) == pytest.approx(before.sum(), rel=0.03)
    # y su desviación es la pedida (rms / dx = 0.2) en las celdas que no topan con 0 o 1
    free = (before > 0.3) & (before < 0.7)
    assert np.mean([np.std(a[free] - before[free]) for a in seeds]) == pytest.approx(0.2, rel=0.15)
    np.testing.assert_array_equal(rough.ahead, ph.cut.ahead)


def test_sin_rugosidad_las_celdas_quedan_igual_y_una_mayor_que_media_celda_se_rechaza():
    grid = Grid3D(24, 24, 24, 0.5e-3, -5.9e-3, -5.9e-3, -5.9e-3)
    ph = _bone_ball(grid, 4.3e-3, "muscle")
    np.testing.assert_array_equal(roughen(ph.cut, grid, 0.0).parts, ph.cut.parts)
    with pytest.raises(ValueError, match="media celda"):
        roughen(ph.cut, grid, 0.3e-3)
    with pytest.raises(ValueError, match="negativa"):
        roughen(ph.cut, grid, -1e-6)


def test_el_borde_entre_dos_huesos_no_se_toca():
    grid = Grid3D(24, 24, 24, 0.5e-3, -5.9e-3, -5.9e-3, -5.9e-3)
    ph = _bone_ball(grid, 4.3e-3, "trabecular_bone")
    np.testing.assert_array_equal(roughen(ph.cut, grid, 0.2e-3).parts, ph.cut.parts)


def test_la_rugosidad_cambia_la_onda_en_la_celda_cortada():
    """Con la mezcla de la tabla la celda cortada es otra: su velocidad sigue la parte de hueso."""
    grid = Grid3D(24, 24, 24, 0.5e-3, -5.9e-3, -5.9e-3, -5.9e-3)
    ph = _bone_ball(grid, 4.3e-3, "muscle")
    rough = Phantom3D(grid, ph.labels, cut=roughen(ph.cut, grid, 0.15e-3, 2e-3, seed=0))
    smooth, moved = (elastic_medium_3d(p, F0, continuous=True) for p in (ph, rough))
    cells = ph.cut.where
    assert np.abs(moved.rho.reshape(-1)[cells] - smooth.rho.reshape(-1)[cells]).max() > 10
    # la densidad mezclada sigue siendo la suma ponderada de la parte de cada tejido
    bone = list(rough.cut.labels).index(TISSUE_INDEX["cortical_bone"])
    assert np.corrcoef(rough.cut.parts[:, bone], moved.rho.reshape(-1)[cells])[0, 1] > 0.95
