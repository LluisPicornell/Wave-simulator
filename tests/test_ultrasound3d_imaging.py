"""Ultrasonido 3D: M-PML del solver 3D, sondas 3D (lente de elevación, matricial), FMC 3D y DAS 3D.

Mallas pequeñas y Numba si está disponible. Las cifras largas (PSF, espesor de
corte, reflexión de la capa, tibia) están en ``benchmarks/ultrasound3d_imaging.py``
y ``docs/validacion/imagen_ultrasonido3d.md``.
"""

import warnings

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.core.signals import gaussian_pulse
from wavesim.phantoms.limb3d import LegSegmentSpec, TransverseFracture3D, homogeneous_phantom, leg_segment
from wavesim.ultrasound.elastic3d import (CPML3D, MPML3D, ElasticMedium3D, ElasticSolver3D, Source3D,
                                          _layer_crosses_pml_3d)

pytestmark = pytest.mark.filterwarnings("ignore:Sólo")  # mallas diminutas: pocos puntos por longitud de onda


# ----------------------------------------------------------------------------
# M-PML
# ----------------------------------------------------------------------------
def _tube(bone_length=None, npml=5, dx=0.3e-3):
    spec = LegSegmentSpec(outer_radius=2.5e-3, cortex=1e-3, muscle=0.5e-3, fat=0.5e-3, skin=0.5e-3, standoff=1e-3)
    return leg_segment(spec, TransverseFracture3D(gap=0.6e-3, position=0.4e-3, arc_deg=200.0), length=7e-3, dx=dx,
                       margin=0.75e-3, bone_length=bone_length)


def test_mpml_se_activa_solo_si_una_capa_solida_cruza_la_cpml():
    npml = (5, 5, 5)
    s = ElasticSolver3D(_tube(), 1e6, npml=5, n_mechanisms=0)
    assert s.pml_ratio == 0.5 and all(isinstance(p, MPML3D) for p in s.pml.values())
    short = _tube(bone_length=7e-3 - 2 * 8 * 0.3e-3)
    s = ElasticSolver3D(short, 1e6, npml=5, n_mechanisms=0)
    assert s.pml_ratio == 0.0 and all(isinstance(p, CPML3D) for p in s.pml.values())
    shape = (20, 18, 16)
    solid = np.zeros(shape, bool)
    assert not _layer_crosses_pml_3d(solid, npml)
    assert not _layer_crosses_pml_3d(~solid, npml)  # sólido homogéneo
    half = solid.copy()
    half[10:] = True  # semiespacio que llega al fondo
    assert not _layer_crosses_pml_3d(half, npml)
    plate = solid.copy()
    plate[8:12] = True  # placa entre fluidos que cruza las capas laterales
    assert _layer_crosses_pml_3d(plate, npml)
    assert not _layer_crosses_pml_3d(plate, (5, 0, 0))  # sin capas laterales
    rod = solid.copy()
    rod[8:12, 7:11, :] = True  # barra a lo largo de x: cruza las capas de x
    assert _layer_crosses_pml_3d(rod, (0, 0, 5)) and not _layer_crosses_pml_3d(rod, (5, 5, 0))


def _plate(ratio, nt, ny=4, npml=20):
    """Placa de cortical de 1.5 mm en agua que cruza las capas en x (la de ``test_estabilidad``, extruida en y)."""
    dx, f0 = 0.15e-3, 300e3
    nz, nx, ja, jb = 70, 90, 30, 40
    shape = (nz, ny, nx)
    vals = [np.full(shape, v, np.float32) for v in (1000.0, 1500.0, 0.0)]
    for a, v in zip(vals, (1908.0, 3500.0, 1800.0)):
        a[ja:jb] = v
    z = np.zeros((0, *shape), np.float32)
    med = ElasticMedium3D(*vals, z, z.copy(), np.zeros(0), f0)
    g = Grid3D(nx, ny, nz, dx)
    s = ElasticSolver3D(homogeneous_phantom(g), f0, npml=(npml, 0, npml), medium=med, pml_ratio=ratio)
    col = np.arange(ja, jb)
    kk, jj = np.repeat(col, ny), np.tile(np.arange(ny), col.size)
    pulse = gaussian_pulse(s.time_axis(nt), f0, 1.2)[None, :]
    for kind in ("force_x", "force_z"):
        s.add_source(Source3D(kk, jj, np.full(kk.size, nx // 2), np.zeros(kk.size, int), pulse, kind))
    e = []
    for n in range(nt):
        s.step(n)
        if n % 250 == 0:
            e.append(float(np.sum(s.vx.astype(float) ** 2 + s.vz.astype(float) ** 2)))
    return s, np.array(e)


def test_placa_en_la_cpml_crece_con_la_clasica_y_no_con_la_mpml():
    """Con la CPML clásica la energía de la placa crece (×4 cada 250 pasos); con la M-PML automática decae."""
    s, e = _plate(None, 2500)
    assert s.pml_ratio == 0.5
    assert np.isfinite(e).all() and e[-1] < 1e-3 * e.max() and e[-1] <= 1.5 * e[len(e) // 2]
    s, e = _plate(0.0, 2500)
    assert s.pml_ratio == 0.0 and e[-1] > 30 * e[5:].min()


def test_mpml_numpy_y_numba_coinciden():
    pytest.importorskip("numba")
    ph = _tube(dx=0.35e-3)
    out = {}
    for backend in ("numpy", "numba"):
        s = ElasticSolver3D(ph, 1.2e6, npml=4, n_mechanisms=1, anisotropic_bone=True, backend=backend)
        assert s.pml_ratio == 0.5
        t = s.time_axis(200)
        k, j, i = ph.grid.index_of(-1.0e-3, 0.0, 1.0e-3)
        s.add_source(Source3D(np.array([k, k]), np.array([j, j + 2]), np.array([i, i]), np.zeros(2, int),
                              gaussian_pulse(t, 1.2e6)[None, :], "force_y"))
        s.run(200)
        out[backend] = s
    a, b = out["numpy"], out["numba"]
    for name in ("vx", "vy", "vz", "sxx", "syy", "szz", "sxy", "sxz", "syz"):
        x, y = getattr(a, name), getattr(b, name)
        assert np.abs(x - y).max() <= 1e-4 * np.abs(x).max(), name
    for name in ("sxx_x", "syy_y", "ezz", "exy_b"):  # las de cizalla son nulas fuera del sólido
        pa, pb = a.pml[name], b.pml[name]
        assert np.abs(pa.psi_rows).max() > 0
        assert np.abs(pa.psi_rows - pb.psi_rows).max() <= 1e-4 * np.abs(pa.psi_rows).max(), name


def test_sin_solido_en_la_cpml_la_capa_es_la_clasica():
    """Agua: la elección automática deja la CPML clásica y el resultado es el de ``pml_ratio=0`` bit a bit."""
    g = Grid3D(24, 22, 20, 0.1e-3)
    ph = homogeneous_phantom(g)
    res = []
    for ratio in (None, 0.0):
        s = ElasticSolver3D(ph, 1.5e6, npml=5, n_mechanisms=0, pml_ratio=ratio)
        t = s.time_axis(120)
        s.add_source(Source3D(np.array([10]), np.array([11]), np.array([12]), np.zeros(1, int),
                              gaussian_pulse(t, 1.5e6)[None, :]))
        s.run(120)
        res.append(s.pressure())
    assert np.array_equal(res[0], res[1])
