"""Maxwell 2D con el campo en el plano (TE), de banda ancha con tejidos de Debye multipolo.

La losa multicapa se compara con la matriz de transferencia exacta (a incidencia normal el resultado no depende de la
polarización) y el antebrazo con el solver de banda estrecha; las fuentes puntual y de espira, con el mismo.
"""

import warnings

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.em import analytic
from wavesim.em.fdtd_te import MaxwellTESolver
from wavesim.em.fdtd_te_dispersive import BroadbandMaxwellTESolver
from wavesim.materials import dielectric, dispersive
from wavesim.phantoms import cross_section_limb
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom

from test_em_dispersive import NPML, _slab_phantoms

C0, ETA0 = dielectric.C0, 376.730313668
INNER = (slice(NPML + 5, -NPML - 5), slice(NPML + 5, -NPML - 5))
F0 = 2.45e9


def _monitor(phantom, j, i=2):
    mask = np.zeros(phantom.grid.shape, bool)
    mask[j, i] = True
    return mask


def test_losa_multicapa_banda_ancha_te_frente_a_matriz_de_transferencia():
    band, dx = (1e8, 3e9), 0.5e-3
    slab, ref, j_obs, layers = _slab_phantoms(dx)
    z_src = slab.grid.z0 + (NPML + 3) * dx
    freqs = np.geomspace(*band, 15)
    model = dispersive.tissue_debye_model(band)
    out = []
    for p in (slab, ref):
        s = BroadbandMaxwellTESolver(p, band, model=model)
        s.set_plane_wave_source(z=z_src)
        out.append(s.run(freqs, monitor=_monitor(p, j_obs)).ex[:, 0])
    ratio = (out[0] / out[1]) / analytic.insertion_transmission(layers, freqs)
    assert np.max(np.abs(20 * np.log10(np.abs(ratio)))) < 0.1  # medido: 0.03 dB
    assert np.max(np.abs(np.degrees(np.angle(ratio)))) < 1.5  # medido: 0.6°


def test_hy_esta_alineada_en_el_tiempo_con_ex():
    """En el aire, una onda plana tiene Hy = Ex / eta0; Ex está medio nodo más allá de Hy, y Hy se mide medio paso antes
    que E: el cociente tiene módulo 1 y la fase de ``k dx / 2`` (con medio paso de desajuste saldrían 0.6° de más)."""
    band, dx = (1e8, 3e9), 0.5e-3
    _, ref, j_obs, _ = _slab_phantoms(dx)
    freqs = np.array([1e8, 1e9, 3e9])
    s = BroadbandMaxwellTESolver(ref, band)
    s.set_plane_wave_source(z=ref.grid.z0 + (NPML + 3) * dx)
    r = s.run(freqs, monitor=_monitor(ref, j_obs))
    ratio = ETA0 * r.hy[:, 0] / r.ex[:, 0]
    np.testing.assert_allclose(np.abs(ratio), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.degrees(np.angle(ratio)), np.degrees(2 * np.pi * freqs / C0 * dx / 2), atol=0.01)


def test_sin_polos_coincide_con_banda_estrecha():
    """Con ``eps`` y ``sigma`` constantes el ADE es el FDTD de siempre: misma onda, DFT frente a régimen permanente."""
    dx, nz = 0.5e-3, 2 * NPML + 120
    lab = np.full(nz, TISSUE_INDEX["air"])
    lab[NPML + 30:] = TISSUE_INDEX["muscle"]
    p = Phantom(Grid2D(4, nz, dx, x0=-2 * dx, z0=0.0), np.repeat(lab.astype(np.int16)[:, None], 4, axis=1))
    air = p.labels == TISSUE_INDEX["air"]
    medium = dispersive.DebyeMedium(np.where(air, 1.0, 30.0), np.where(air, 0.0, 0.8), np.zeros((0,) + p.grid.shape),
                                    np.zeros(0))
    z_src = p.grid.z0 + (NPML + 3) * dx
    bb = BroadbandMaxwellTESolver(p, (5e8, 4e9), medium=medium)
    bb.set_plane_wave_source(z=z_src)
    r_bb = bb.run(freqs=[2e9])
    nb = MaxwellTESolver(p, 2e9, eps_map=medium.complex_permittivity(2e9))
    nb.set_plane_wave_source(z=z_src)
    r_nb = nb.run(n_periods_steady=8)
    shift = np.exp(-1j * np.pi * 2e9 * nb.dt)  # la banda estrecha toma el seno en t_{n+1}: adelanta w dt / 2
    col = slice(NPML + 5, nz - NPML - 5)
    np.testing.assert_allclose(r_bb.ex[0][col, 2], r_nb.ex[col, 2] * shift, atol=5e-3)


@pytest.fixture(scope="module")
def forearm():
    """Antebrazo realista en agua: banda estrecha a 2.45 GHz con la onda plana, y lo que hace falta para compararla."""
    p = cross_section_limb("antebrazo", dx=0.9e-3, seed=1, realism="realista", margin=30e-3)
    nb = MaxwellTESolver(p, F0)
    nb.set_plane_wave_source()
    eps_w = complex(dielectric.complex_permittivity("water", F0))
    # La banda estrecha normaliza con la impedancia real y toma el seno en t_{n+1}: emite sqrt(eps'/eps) y adelanta
    gain = np.sqrt(eps_w.real / eps_w) * np.exp(1j * np.pi * F0 * nb.dt)
    return p, nb.run(), gain


def test_antebrazo_banda_ancha_te_coincide_con_banda_estrecha(forearm):
    p, r_nb, gain = forearm
    bb = BroadbandMaxwellTESolver(p, (1.5e9, 3e9))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # la fuente está en el agua: no debe avisar
        bb.set_plane_wave_source()
        r = bb.run(freqs=[F0])
    for name in ("ex", "ez"):
        a, b = getattr(r, name)[0][INNER], getattr(r_nb, name)[INNER] / gain
        diff = np.abs(a - b) / np.abs(b).max()
        assert np.median(diff) < 0.002 and diff.max() < 0.02, name  # medido: 0.05 % y 1.0 %
    res = r.at(0)
    sar_nb = r_nb.sar[INNER] / abs(gain) ** 2
    assert np.abs(res.sar[INNER] - sar_nb).max() < 0.03 * sar_nb.max()  # medido: 1.0 %
    assert res.absorbed_power == pytest.approx(r_nb.absorbed_power / abs(gain) ** 2, rel=0.01)  # medido: 0.25 %


@pytest.mark.parametrize("kind", ["point", "loop"])
def test_fuentes_puntual_y_de_espira_coinciden_con_banda_estrecha(forearm, kind):
    p = forearm[0]
    solvers = (MaxwellTESolver(p, F0), BroadbandMaxwellTESolver(p, (1.5e9, 3e9)))
    z = p.grid.z0 + 30 * p.grid.dx
    for s in solvers:
        s.set_point_source(0.0, z) if kind == "point" else s.set_loop_source(0.0, z, 3e-3)
    r_nb, r = solvers[0].run(), solvers[1].run(freqs=[F0])
    shift = np.exp(-1j * np.pi * F0 * solvers[0].dt)  # sólo el adelanto de la fuente de banda estrecha
    for name in ("ex", "ez"):
        a, b = getattr(r, name)[0][INNER], getattr(r_nb, name)[INNER] * shift
        diff = np.abs(a - b) / np.abs(b).max()
        assert np.median(diff) < 0.001 and diff.max() < 0.02, name  # medido: 0.01 % y 0.8 %


@pytest.mark.parametrize("kind", ["plane", "point", "loop"])
def test_numba_y_numpy_dan_el_mismo_campo(forearm, kind):
    pytest.importorskip("numba")
    p = forearm[0]
    z = p.grid.z0 + 30 * p.grid.dx
    for make, run in ((lambda b: MaxwellTESolver(p, F0, backend=b), {}),
                      (lambda b: BroadbandMaxwellTESolver(p, (1.5e9, 3e9), backend=b), {"t_max": 3e-9})):
        out = []
        for backend in ("numpy", "numba"):
            s = make(backend)
            if kind == "point":
                s.set_point_source(0.0, z, axis="z")
            elif kind == "loop":
                s.set_loop_source(0.0, z, 3e-3)
            assert s.backend == backend
            out.append(s.run(**run))
        for name in ("ex", "ez", "hy"):
            a, b = (getattr(r, name) for r in out)
            assert np.abs(a - b).max() <= 1e-10 * np.abs(a).max(), name


def test_avisos_y_errores(forearm):
    cross = BroadbandMaxwellTESolver(forearm[0], (1.5e9, 3e9))
    cross.set_plane_wave_source(z=forearm[0].grid.z0 + 0.5 * forearm[0].grid.depth)  # por dentro del antebrazo
    with pytest.warns(UserWarning, match="cruza medios distintos"):
        cross.run(freqs=[F0], t_max=1e-10)
    band, dx = (1e8, 3e9), 0.5e-3
    _, ref, j_obs, _ = _slab_phantoms(dx)
    s = BroadbandMaxwellTESolver(ref, band)
    s.set_plane_wave_source(z=ref.grid.z0 + (NPML + 3) * dx)
    result = s.run(freqs=[1e9], monitor=_monitor(ref, j_obs), t_max=1e-10)
    with pytest.raises(ValueError, match="campo completo"):
        result.at(0)
    wrong = dispersive.DebyeMedium(np.ones((3, 3)), np.zeros((3, 3)), np.zeros((0, 3, 3)), np.zeros(0))
    with pytest.raises(ValueError, match="forma"):
        BroadbandMaxwellTESolver(ref, band, medium=wrong)
