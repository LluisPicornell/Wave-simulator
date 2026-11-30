"""Ultrasonido 3D: M-PML del solver 3D, sondas 3D (lente de elevación, matricial), FMC 3D y DAS 3D.

Mallas pequeñas y Numba si está disponible. Las cifras largas (PSF, espesor de
corte, reflexión de la capa, tibia) están en ``benchmarks/ultrasound3d_imaging.py``
y ``docs/validacion/imagen_ultrasonido3d.md``.
"""


import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.core.signals import gaussian_pulse
from wavesim.phantoms.limb3d import LegSegmentSpec, TransverseFracture3D, homogeneous_phantom, leg_segment
from wavesim.ultrasound.beamforming3d import Transmit3D, das_3d
from wavesim.ultrasound.elastic3d import (CPML3D, MPML3D, ElasticMedium3D, ElasticSolver3D, Source3D,
                                          _layer_crosses_pml_3d)
from wavesim.ultrasound.fmc import synthesize_rf
from wavesim.ultrasound.fmc3d import acquire_fmc_3d, blank_direct_3d, sta_image_3d
from wavesim.ultrasound.quality import point_scatterer_medium_3d
from wavesim.ultrasound.scan3d import simulate_bmode_3d
from wavesim.ultrasound.transducer import LinearArray
from wavesim.ultrasound.transducer3d import LinearArray3D, MatrixArray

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


# ----------------------------------------------------------------------------
# Sondas 3D
# ----------------------------------------------------------------------------
C, F0 = 1500.0, 2e6
LAM = C / F0


def _water_grid(nx, ny, nz, dx=LAM / 8):
    return Grid3D(nx, ny, nz, dx, -(nx - 1) * dx / 2, -(ny - 1) * dx / 2, 0.0)


def test_lente_de_elevacion_retardos_y_recepcion():
    """Retardos geométricos de la lente: bordes antes, centro ``tx_offset`` después; en recepción se deshacen."""
    g = _water_grid(30, 41, 20)
    focus, h = 6e-3, 3e-3
    probe = LinearArray3D(LinearArray(n_elements=4, pitch=LAM / 2, z=1e-3, f0=F0), height=h, elevation_focus=focus,
                          c_lens=C)
    k, j, i, sub_el, sub_delay = probe._cells(g)
    y = g.y[np.unique(j)]
    assert np.all(np.abs(y) <= h / 2 + 1e-12) and y.size == 33  # 3 mm con celdas de λ/8
    ymax = np.abs(y).max()
    assert probe.tx_offset == pytest.approx((np.hypot(focus, ymax) - focus) / C, rel=1e-12)
    delays = sub_delay[: y.size]  # subcanales del elemento 0, en el orden de las filas
    assert delays.min() == pytest.approx(0.0, abs=1e-15) and delays.max() == pytest.approx(probe.tx_offset)
    # desde las filas, el foco está a la misma distancia temporal: retardo + recorrido = constante
    assert np.ptp(delays + np.hypot(focus, y) / C) < 1e-12
    # un eco que sale del foco y llega a cada fila con su recorrido se alinea al del centro al deshacer la lente
    dt = 2e-9
    t = np.arange(4000) * dt
    t0 = 1e-6
    arrival = t0 + np.hypot(focus, y) / C
    traces = np.concatenate([probe.pulse(t[None, :] - arrival[:, None]) for _ in range(4)])
    rf = probe.element_rf(traces, dt)
    ref = probe.pulse(t - t0 - focus / C)
    assert np.abs(rf - ref[None, :]).max() < 1e-3 * np.abs(ref).max()
    # sin lente no hay retardos y la altura None ocupa toda la malla en y
    flat = LinearArray3D(probe.array, height=None)
    assert flat.tx_offset == 0.0 and np.unique(flat._cells(g)[1]).size == g.ny and np.all(flat._cells(g)[4] == 0)


def test_sonda_matricial_celdas_retardos_y_normalizacion():
    g = _water_grid(40, 40, 20)
    probe = MatrixArray(nx_el=4, ny_el=3, pitch=LAM / 2, z=1e-3, f0=F0, amplitude=2.0)
    pos = probe.positions
    assert pos.shape == (12, 3) and np.allclose(pos[1] - pos[0], (LAM / 2, 0, 0)) and np.allclose(
        pos[4] - pos[0], (0, LAM / 2, 0))
    k, j, i, sub_el, _ = probe._cells(g)
    counts = np.bincount(probe._cell_channel)
    assert np.all(counts == counts[0]) and counts[0] == 16  # 0.85·λ/2 = 3.4 celdas: 4 centros por lado
    # elevación sola: retardo lineal en y con sin(e)/c; azimut 0 y elevación 0: todos a la vez
    d = probe.plane_wave_delays(0.0, 10.0, C)
    assert np.allclose(d, (pos[:, 1] - pos[:, 1].min()) * np.sin(np.radians(10)) / C)
    assert np.allclose(probe.plane_wave_delays(0.0, 0.0, C), 0.0)
    # con elevación 0 la de azimut es la de LinearArray
    lin = LinearArray(n_elements=4, pitch=LAM / 2, z=1e-3, f0=F0)
    assert np.allclose(probe.plane_wave_delays(-12.0, 0.0, C)[:4], lin.plane_wave_delays(-12.0, C))
    # misma normalización que el 2D: cada celda emite amplitude·pulso, y el receptor promedia por elemento
    t = np.arange(50) * 1e-8
    src = probe.transmit_source(g, t, np.zeros(12))
    assert np.allclose(src.signals[probe._cell_channel], probe.amplitude * probe.pulse(t)[None, :])
    rec = probe.receiver(g)
    assert rec.n_channels == 12 and np.array_equal(rec.channel, probe._cell_channel)


# ----------------------------------------------------------------------------
# FMC 3D y DAS 3D
# ----------------------------------------------------------------------------
NPML3 = 6
SCAT = (0.2e-3, -0.15e-3, 2.6e-3)


@pytest.fixture(scope="module")
def fmc_setup():
    g = _water_grid(36, 36, 40)
    ph = homogeneous_phantom(g)
    med = point_scatterer_medium_3d(g, F0, [SCAT], contrast=20.0)
    probe = MatrixArray(nx_el=3, ny_el=3, pitch=LAM / 2, z=(NPML3 + 3) * g.dx, f0=F0)
    fmc = acquire_fmc_3d(ph, probe, F0, npml=NPML3, medium=med, n_mechanisms=0)
    return g, ph, med, probe, fmc


def test_fmc_3d_sintetiza_una_onda_plana_por_linealidad(fmc_setup):
    """Σ_i S_i(t − τ_i) de la FMC 3D reproduce la onda plana (azimut y elevación) simulada directamente."""
    g, ph, med, probe, fmc = fmc_setup
    assert fmc.rf.shape[:2] == (9, 9)
    delays = probe.plane_wave_delays(10.0, -8.0, C)
    synth = synthesize_rf(fmc, delays)
    s = ElasticSolver3D(ph, F0, npml=NPML3, n_mechanisms=0, medium=med)
    nt = fmc.t.size
    t = s.time_axis(nt)
    s.add_source(probe.transmit_source(g, t, delays))
    s.add_receiver("rf", probe.receiver(g))
    direct = probe.element_rf(s.run(nt).traces["rf"], s.dt)
    err = np.linalg.norm(synth - direct) / np.linalg.norm(direct)
    assert err < 3e-4
    # reciprocidad S_ij = S_ji (fuente y receptor de presión en las mismas celdas)
    rf = blank_direct_3d(fmc, C)
    assert np.linalg.norm(rf - rf.transpose(1, 0, 2)) / np.linalg.norm(rf) < 1e-3


def test_das_3d_localiza_el_dispersor_en_volumen(fmc_setup):
    g, ph, med, probe, fmc = fmc_setup
    px = LAM / 8
    x = np.arange(-1.0e-3, 1.0e-3 + 1e-9, px)
    z = np.arange(probe.z + 1.0e-3, probe.z + 2.8e-3, px)
    Z, Y, X = np.meshgrid(z, x, x, indexing="ij")
    rf = blank_direct_3d(fmc, C)
    img, cf = sta_image_3d(rf, fmc, X, Y, Z, C, f_number=0.5, coherence=True)
    k, j, i = np.unravel_index(np.argmax(np.abs(img)), img.shape)
    assert abs(x[i] - SCAT[0]) <= px and abs(x[j] - SCAT[1]) <= px and abs(z[k] - SCAT[2]) <= px
    assert cf[k, j, i] > 0.5
    # el DAS de onda plana compuesto (sintetizado de la FMC) también lo localiza
    angles = ((0.0, 0.0), (8.0, 0.0), (0.0, 8.0))
    rfs, txs = [], []
    for az, el in angles:
        d = probe.plane_wave_delays(az, el, C)
        r = synthesize_rf(fmc, d)
        r[fmc.t[None, :] < d[:, None] + probe.pulse_peak_time + 0.6 * probe.pulse_length] = 0.0
        rfs.append(r)
        txs.append(Transmit3D("plane", az, el))
    img2, _ = das_3d(rfs, txs, fmc.t, probe, X, Y, Z, C, f_number=0.5)
    k, j, i = np.unravel_index(np.argmax(np.abs(img2)), img2.shape)
    assert abs(x[i] - SCAT[0]) <= px and abs(x[j] - SCAT[1]) <= px and abs(z[k] - SCAT[2]) <= px


def test_bmode_3d_extruido_reproduce_el_2d():
    """Medio extruido en y, sonda lineal sin lente que ocupa todo y, mismo dt: el plano B de ``simulate_bmode``."""
    from wavesim.core.grid import Grid2D
    from wavesim.phantoms.limb3d import extrude
    from wavesim.ultrasound import simulate_bmode
    from wavesim.ultrasound.elastic3d import extrude_medium
    from wavesim.ultrasound.quality import point_scatterer_medium, water_phantom

    npml = 10
    g = Grid2D.from_size(6e-3, 7e-3, C / F0 / 10, x0=-3e-3)
    ph = water_phantom(g)
    med = point_scatterer_medium(g, F0, [(0.3e-3, 4.5e-3)], contrast=3.0)
    arr = LinearArray(n_elements=10, pitch=C / F0 / 2, z=g.z0 + (npml + 3) * g.dx, x_center=0.0, f0=F0)
    s2 = simulate_bmode(ph, F0, arr, angles=(0.0, 7.0), c0=C, medium=med, n_mechanisms=0, npml=npml, cfl=0.6)
    ny = 4
    s3 = simulate_bmode_3d(extrude(ph, ny=ny), F0, LinearArray3D(arr, height=None), angles=(0.0, 7.0), c0=C,
                           medium=extrude_medium(med, ny), n_mechanisms=0, npml=(npml, 0, npml),
                           dt=s2.results[0].dt)
    assert s3.nt == s2.t.size and s3.pml_ratio == 0.0
    for a, b in zip(s2.rf, s3.rf):
        assert np.abs(a - b).max() <= 1e-5 * np.abs(a).max()
    a, b = s2.image.envelope, s3.image.envelope
    assert a.shape == b.shape and np.array_equal(s2.image.x, s3.image.x) and np.array_equal(s2.image.z, s3.image.z)
    assert np.abs(a - b).max() <= 1e-5 * a.max()
