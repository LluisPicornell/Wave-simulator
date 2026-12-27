"""Regresión de estabilidad a tiempos largos del solver elástico (``docs/validacion/estabilidad.md``).

Con la CPML clásica (``pml_ratio=0``) una placa de cortical que atraviesa la capa lateral crecía
exponencialmente (modos de Lamb retrógrados amplificados dentro de la capa); la tibia realista
osteoporótica, cuya cortical fina entra en la CPML lateral, también. Con la capa por defecto, que es la M-PML
donde hay hueso y la clásica en lo demás, la energía no crece y junto a la piel no se refleja más.
"""

import warnings
from importlib.util import find_spec

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.core.signals import gaussian_pulse
from wavesim.phantoms import Fracture, longitudinal_limb
from wavesim.phantoms.body3d import body_phantom
from wavesim.phantoms.limb3d import homogeneous_phantom
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.ultrasound import ElasticMedium, ElasticSolver, LinearArray, Receiver, Source
from wavesim.ultrasound.elastic3d import PML_RATIO_3D, ElasticMedium3D, ElasticSolver3D, Source3D

sin_numba = pytest.mark.skipif(find_spec("numba") is None, reason="Numba no está instalado")
BACKENDS = [pytest.param("numba", marks=sin_numba), "numpy"]


def _energia(s):
    """Energía cinética más una medida de la elástica (cuadrática en las tensiones)."""
    m = s.medium
    kin = 0.5 * np.sum(m.rho * (s.vx.astype(float) ** 2 + s.vz.astype(float) ** 2))
    mod = m.rho * m.cp**2
    el = 0.5 * np.sum((s.sxx.astype(float) ** 2 + s.szz.astype(float) ** 2 + s.sxz.astype(float) ** 2) / mod)
    return kin + el


def _historia(s, nt, cada):
    e = []
    for n in range(nt):
        s.step(n)
        if n % cada == 0:
            e.append(_energia(s))
    return np.array(e)


def _placa(backend, ratio=None):
    """Placa de cortical de 1.5 mm en agua que atraviesa las dos CPML laterales, excitada en el centro."""
    dx, f0, npml = 0.15e-3, 300e3, 20
    nz, nx, ja, jb = 70, 90, 30, 40
    vals = [np.full((nz, nx), v) for v in (1000.0, 1500.0, 0.0)]
    for a, v in zip(vals, (1908.0, 3500.0, 1800.0)):
        a[ja:jb] = v
    z = np.zeros((nz, nx))
    med = ElasticMedium(*vals, z, z.copy(), np.zeros(0), f0)
    g = Grid2D(nx, nz, dx)
    kw = {} if ratio is None else {"pml_ratio": ratio}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = ElasticSolver(Phantom(g, np.zeros(g.shape, np.int16)), f0, npml=npml, medium=med, backend=backend, **kw)
    nt = 12000
    col = np.arange(ja, jb)
    pulse = gaussian_pulse(s.time_axis(nt), f0, 1.2)[None, :]
    for kind in ("force_x", "force_z"):
        s.add_source(Source(col, np.full(col.size, nx // 2), np.zeros(col.size, int), pulse, kind))
    return s, nt


@pytest.mark.parametrize("backend", BACKENDS)
def test_placa_que_entra_en_la_cpml_lateral_no_crece(backend):
    s, nt = _placa(backend)
    e = _historia(s, nt, 500)
    assert np.isfinite(e).all()
    # tras el pulso la energía sólo puede bajar (en la CPML clásica crecía ~x40 cada 500 pasos)
    assert e[-1] < 1e-2 * e.max() and e[-1] <= 1.5 * e[len(e) // 2]


def test_placa_con_cpml_clasica_crece():
    """El montaje sí detecta la inestabilidad: con ``pml_ratio=0`` la energía se dispara."""
    s, _ = _placa("auto", ratio=0.0)
    e = _historia(s, 6000, 500)
    assert not np.isfinite(e[-1]) or e[-1] > 1e3 * e.max(initial=0, where=np.arange(e.size) < 4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tibia_realista_osteoporotica_sin_atenuacion_no_crece(backend):
    p = longitudinal_limb("tibia", Fracture(displacement=1e-3), width=8e-3, depth=14e-3, dx=1450 / 2e6 / 6,
                          body="anciano_osteoporotico", realism="realista")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = ElasticSolver(p, 2e6, n_mechanisms=0, backend=backend)
    nt = 12000
    arr = LinearArray(n_elements=12, pitch=0.35e-3, z=1.2e-3, f0=2e6)
    s.add_source(arr.transmit_source(p.grid, s.time_axis(nt), arr.plane_wave_delays(0, 1540)))
    e = _historia(s, nt, 1000)
    assert np.isfinite(e).all()
    assert e[-1] < 1e-3 * e.max() and e[-1] <= 1.5 * e[len(e) // 2]


@pytest.mark.parametrize("ratio, crece", [(0.0, True), (0.5, False)], ids=["CPML", "M-PML"])
def test_placa_que_entra_en_la_cpml_del_solver_3d(ratio, crece):
    """La placa de ``_placa`` extruida (4 celdas en y): crece con la CPML clásica y decae con la M-PML."""
    dx, f0, npml, shape = 0.15e-3, 300e3, 20, (70, 4, 90)
    vals = [np.full(shape, v) for v in (1000.0, 1500.0, 0.0)]
    for a, v in zip(vals, (1908.0, 3500.0, 1800.0)):
        a[30:40] = v
    none = np.zeros((0, *shape))
    g = Grid3D(shape[2], shape[1], shape[0], dx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = ElasticSolver3D(homogeneous_phantom(g), f0, npml=(npml, 0, npml), pml_ratio=ratio,
                            medium=ElasticMedium3D(*vals, none, none, np.zeros(0), f0))
    nt = 4000
    k, j = (a.ravel() for a in np.meshgrid(np.arange(30, 40), np.arange(4), indexing="ij"))
    pulse = gaussian_pulse(s.time_axis(nt), f0, 1.2)[None, :]
    for kind in ("force_x", "force_z"):
        s.add_source(Source3D(k, j, np.full(k.size, 45), np.zeros(k.size, int), pulse, kind))
    e = []
    for n in range(nt):
        s.step(n)
        if n % 500 == 499:
            e.append(float(np.sum(s.vx.astype(float) ** 2 + s.vz.astype(float) ** 2)))
    if crece:
        assert e[-1] > 100 * min(e)
    else:
        assert e[-1] <= 1.05 * min(e) and e[-1] < 1e-2 * max(e)


@sin_numba
@pytest.mark.parametrize("ratio, crece", [(0.0, True), (None, False)], ids=["CPML", "por defecto"])
def test_craneo_que_entra_en_la_cpml_del_solver_3d(ratio, crece):
    """Un hueso curvo y fino crece con la CPML clásica aunque atenúe: con hueso en la capa se usa sola la M-PML."""
    f0 = 250e3
    ph = body_phantom("cabeza", 2e-3 / 3, background="water", box=((1.677, 1.697), (0.0327, 0.0553), (0.177, 0.1996)))
    s = ElasticSolver3D(ph, f0, npml=10, period=1 / f0, pml_ratio=ratio, backend="numba")
    nt = 3000
    t = s.time_axis(nt)
    center = [np.array([n // 2]) for n in ph.grid.shape]
    s.add_source(Source3D(*center, np.zeros(1, int), (np.sin(2 * np.pi * f0 * t) * (t < 3 / f0))[None]))
    late = []
    for n in range(nt):
        s.step(n)
        if n % 500 == 499:
            late.append(max(float(np.abs(v).max()) for v in (s.vx, s.vy, s.vz)))
    if crece:
        assert late[-1] > 100 * min(late)
    else:
        assert late[-1] < 0.1 * late[0] and late[-1] < 2 * min(late)


def test_la_capa_no_refleja_mas_por_tener_hueso_cerca():
    """Una cortical cruza la capa: en el músculo, lo que cambia al alejar los bordes está 40 dB por debajo."""
    f0, dx = 1e6, 1.5e-4

    def oido(extra, **capa):
        nx, nz, a = 240 + 2 * extra, 130 + 2 * extra, extra + 70
        labels = np.full((nz, nx), TISSUE_INDEX["muscle"], np.uint8)
        labels[a:a + 20], labels[a + 20:] = TISSUE_INDEX["cortical_bone"], TISSUE_INDEX["marrow"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = ElasticSolver(Phantom(Grid2D(nx, nz, dx), labels), f0, npml=20, scattering=0.0, **capa)
        t = s.time_axis(int(25e-6 / s.dt))
        around = np.arange(-20, 20) + nx // 2
        row = np.full(40, extra + 25)
        s.add_source(Source(row, around, np.zeros(40, int), gaussian_pulse(t, f0)[None], "pressure"))
        s.add_receiver("p", Receiver(row[:1], around[:1] - 20, np.zeros(1, int), 1, "p"))
        return s.run(t.size, progress=False).traces["p"][0]

    lejos = oido(200)
    error = [np.abs(oido(0, **capa) - lejos).max() / np.abs(lejos).max() for capa in ({}, {"pml_ratio": 0.0})]
    assert error[0] < 10 ** (-40 / 20) and error[1] < error[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_sin_hueso_la_capa_3d_es_la_clasica(backend):
    """``pml_ratio`` sólo cambia lo que pasa en el hueso, y por defecto sólo cuenta si el hueso llega a la capa."""
    g, campos = Grid3D(26, 24, 28, 3e-4), []
    blando = homogeneous_phantom(g, "muscle")
    for ratio in (0.0, 0.3):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = ElasticSolver3D(blando, 5e5, npml=6, n_mechanisms=1, pml_ratio=ratio, backend=backend)
        medio = np.array([12])
        s.add_source(Source3D(medio, medio, medio, np.zeros(1, int), gaussian_pulse(s.time_axis(120), 5e5)[None]))
        for n in range(120):
            s.step(n)
        campos.append(np.stack([s.vx, s.vy, s.vz]))
    assert np.abs(campos[0]).max() > 0
    np.testing.assert_allclose(campos[1], campos[0], rtol=1e-4, atol=1e-6 * np.abs(campos[0]).max())
    dentro, cruza = (homogeneous_phantom(g, "muscle") for _ in range(2))
    dentro.labels[10:16, 10:16, 10:16] = TISSUE_INDEX["cortical_bone"]
    cruza.labels[10:16, 10:16] = TISSUE_INDEX["cortical_bone"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        usado = [ElasticSolver3D(ph, 5e5, npml=6, backend=backend).pml_ratio for ph in (blando, dentro, cruza)]
    assert usado == [0.0, 0.0, PML_RATIO_3D]
