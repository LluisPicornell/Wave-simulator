"""No linealidad acústica (B/A) del FDTD de ultrasonido e imagen armónica."""

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.core.signals import gaussian_pulse
from wavesim.materials.acoustic import ACOUSTIC, b_over_a, nonlinearity_coefficient
from wavesim.phantoms import Fracture, extrude, longitudinal_limb
from wavesim.phantoms.limb3d import homogeneous_phantom
from wavesim.ultrasound import ElasticSolver, Receiver, Source
from wavesim.ultrasound.elastic3d import ElasticSolver3D, Receiver3D, Source3D
from wavesim.ultrasound.nonlinear import (
    bessel_j,
    burgers_march,
    fubini_harmonics,
    harmonic_amplitudes,
    harmonic_bandpass,
    plane_wave_strip,
    pulse_inversion,
    shock_distance,
    tone_burst,
)

F0, P0 = 1e6, 3e6
WATER = ACOUSTIC["water"]


def test_tabla_b_sobre_a():
    assert b_over_a("water") == 5.0
    assert b_over_a("fat") > b_over_a("liver") > b_over_a("blood") > b_over_a("water")
    assert nonlinearity_coefficient("water") == pytest.approx(3.5)


def test_bessel_y_fubini():
    # valores de tablas (Abramowitz & Stegun, tabla 9.1)
    assert bessel_j(0, 1.0) == pytest.approx(0.7651976866, abs=1e-9)
    assert bessel_j(1, 1.0) == pytest.approx(0.4400505857, abs=1e-9)
    assert bessel_j(2, 3.0) == pytest.approx(0.4860912606, abs=1e-9)
    b = fubini_harmonics(np.array([1e-3, 0.5]), 3)
    assert b[1, 0] == pytest.approx(0.5e-3, rel=1e-3)  # B2 ≈ sigma/2 al principio
    assert b[0, 1] == pytest.approx(2 * bessel_j(1, 0.5) / 0.5)


def test_burgers_espectral_frente_a_fubini():
    """La referencia numérica propia reproduce Fubini con un seno puro sin pérdidas."""
    dt = 1.0 / (64 * F0)
    t = np.arange(64 * 8) * dt  # 8 periodos exactos: señal periódica
    p = P0 * np.sin(2 * np.pi * F0 * t)
    beta = nonlinearity_coefficient("water")
    xsh = shock_distance(P0, F0, WATER.density, WATER.c_p, beta)
    out = burgers_march(p, dt, 0.6 * xsh, WATER.density, WATER.c_p, beta, n_steps=300)
    a = harmonic_amplitudes(out, dt, F0, 3) / P0
    ref = fubini_harmonics(0.6, 3)
    np.testing.assert_allclose(a, ref, rtol=2e-3)


def _fubini_case(dx):
    beta = nonlinearity_coefficient("water")
    xsh = shock_distance(P0, F0, WATER.density, WATER.c_p, beta)
    run = plane_wave_strip("water", F0, P0, dx, [1e-3, 1e-3 + 0.5 * xsh], n_cycles=10)
    c = WATER.c_p
    amps = [harmonic_amplitudes(tr, run.dt, F0, 3, t_start=z / c + 3 / F0, n_periods=5)
            for tr, z in zip(run.traces, run.distances)]
    # amplitud de la fuente medida cerca de ella; sigma desde la fuente (la generación empieza allí)
    p1 = amps[0][0]
    sigma = run.distances[1] * beta * 2 * np.pi * F0 * p1 / (WATER.density * c**3)
    return amps[1] / p1, fubini_harmonics(sigma, 3)


def test_onda_plana_frente_a_fubini():
    """2.º armónico de una onda plana en agua a sigma = 0.5 frente a Fubini (30 puntos por longitud de onda)."""
    sim, ref = _fubini_case(WATER.c_p / F0 / 30)
    assert sim[1] == pytest.approx(ref[1], rel=0.01)  # medido: -0.25 %
    assert sim[2] == pytest.approx(ref[2], rel=0.05)  # medido: -2.4 %
    assert sim[0] == pytest.approx(ref[0], rel=0.005)


def _bone_case(backend, **kw):
    f0 = 1e6
    ph = longitudinal_limb("tibia", Fracture(displacement=1e-3), width=8e-3, depth=12e-3, dx=1450 / f0 / 8)
    s = ElasticSolver(ph, f0, npml=10, backend=backend, **kw)
    g = ph.grid
    i = np.arange(g.nx // 4, 3 * g.nx // 4)
    t = s.time_axis(250)
    s.add_source(Source(np.full(i.size, 14), i, np.zeros(i.size, int), 1e6 * gaussian_pulse(t, f0)[None, :]))
    s.add_receiver("p", Receiver(np.full(i.size, 20), i, np.zeros(i.size, int), 1, "p"))
    res = s.run(250, track_peak=False)
    return s, res.traces["p"][0]


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_beta_nula_identica_a_lineal(backend):
    """Con beta = 0 el camino no lineal da exactamente el lineal (el factor es 1 exacto)."""
    if backend == "numba":
        pytest.importorskip("numba")
    a, ta = _bone_case(backend)
    b, tb = _bone_case(backend, nonlinear=True, beta=0.0)
    for name in ("sxx", "szz", "sxz", "vx", "vz"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert np.array_equal(ta, tb)
    c, tc = _bone_case(backend, nonlinear=True)
    assert not np.array_equal(ta, tc)
    # el hueso sigue lineal: coeficiente nulo en las celdas sólidas
    assert np.all(c.nl_coef[c.medium.cs > 0] == 0) and np.all(c.nl_coef[c.medium.cs == 0] > 0)


def test_numba_igual_a_numpy_no_lineal():
    pytest.importorskip("numba")
    a, ta = _bone_case("numpy", nonlinear=True)
    b, tb = _bone_case("numba", nonlinear=True)
    for name in ("sxx", "szz", "sxz", "vx", "vz"):
        x, y = getattr(a, name), getattr(b, name)
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-4 * np.abs(x).max())


def test_inversion_de_pulso():
    """Lineal: la suma de las dos polaridades es cero exacto. No lineal: queda el 2.º armónico."""
    dx = WATER.c_p / F0 / 20
    kw = dict(n_cycles=6, npml=8)
    lin = [plane_wave_strip("water", F0, s * P0, dx, [20e-3], nonlinear=False, **kw) for s in (1, -1)]
    assert np.array_equal(pulse_inversion(lin[0].traces, lin[1].traces), np.zeros_like(lin[0].traces))
    nl = [plane_wave_strip("water", F0, s * P0, dx, [20e-3], nonlinear=True, **kw) for s in (1, -1)]
    pi = pulse_inversion(nl[0].traces[0], nl[1].traces[0])
    t0 = 20e-3 / WATER.c_p + 2 / F0
    a_pi = harmonic_amplitudes(pi, nl[0].dt, F0, 3, t_start=t0, n_periods=2)
    a_pos = harmonic_amplitudes(nl[0].traces[0], nl[0].dt, F0, 3, t_start=t0, n_periods=2)
    assert a_pi[0] < 5e-3 * a_pos[0]  # fundamental cancelada (salvo la envolvente del tren)
    assert a_pi[1] == pytest.approx(2 * a_pos[1], rel=0.02)  # 2.º armónico duplicado
    # filtro a 2 f0: conserva el 2.º armónico de la emisión positiva y quita la fundamental
    h = harmonic_bandpass(nl[0].traces[0], nl[0].dt, 2 * F0, 0.3)
    a_h = harmonic_amplitudes(h, nl[0].dt, F0, 2, t_start=t0, n_periods=2)
    assert a_h[0] < 0.01 * a_pos[0] and a_h[1] == pytest.approx(a_pos[1], rel=0.05)


def test_3d_igual_a_2d():
    """Onda plana no lineal: el 3D (franja sin CPML lateral) coincide con el 2D con el mismo dt."""
    dx = WATER.c_p / F0 / 15
    run = plane_wave_strip("water", F0, P0, dx, [15e-3], n_cycles=4, cfl=0.6)
    g = Grid3D(nx=4, ny=4, nz=run.solver.grid.nz, dx=dx)
    s3 = ElasticSolver3D(homogeneous_phantom(g), F0, npml=(10, 0, 0), attenuation=False, dt=run.dt, nonlinear=True,
                         backend="numpy")
    nt = run.t.size
    j_src = 10 + 4  # como plane_wave_strip (npml + 4)
    kk, jj, ii = (a.ravel() for a in np.meshgrid([j_src], np.arange(4), np.arange(4), indexing="ij"))
    sig = (P0 * tone_burst(s3.time_axis(nt), F0, 4))[None, :]
    s3.add_source(Source3D(kk, jj, ii, np.zeros(kk.size, int), sig, "pressure"))
    k_rec = j_src + int(round(run.distances[0] / dx))
    s3.add_receiver("p", Receiver3D(np.full(16, k_rec), jj, ii, np.zeros(16, int), 1, "p"))
    tr3 = s3.run(nt).traces["p"][0]
    tr2 = run.traces[0]
    assert np.abs(tr3 - tr2).max() < 2e-4 * np.abs(tr2).max()
    a = harmonic_amplitudes(tr2, run.dt, F0, 2, t_start=15e-3 / WATER.c_p + 1.5 / F0, n_periods=1)
    assert a[1] > 0.05 * a[0]  # hay no linealidad apreciable


def test_3d_numba_igual_a_numpy_no_lineal():
    pytest.importorskip("numba")
    ph = extrude(longitudinal_limb("tibia", Fracture(displacement=1e-3), width=8e-3, depth=10e-3, dx=1450 / F0 / 6),
                 ny=8)
    fields = []
    for backend in ("numpy", "numba"):
        s = ElasticSolver3D(ph, F0, npml=5, backend=backend, nonlinear=True)
        g = ph.grid
        kk, jj, ii = (a.ravel() for a in np.meshgrid([8], np.arange(g.ny), np.arange(g.nx), indexing="ij"))
        t = s.time_axis(80)
        s.add_source(Source3D(kk, jj, ii, np.zeros(kk.size, int), 1e6 * gaussian_pulse(t, F0)[None, :], "pressure"))
        s.run(80)
        fields.append((s.sxx.copy(), s.szz.copy(), s.vz.copy()))
    for x, y in zip(*fields):
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-4 * np.abs(x).max())


def test_simulate_scan_armonico():
    """THI en la exploración: en lineal la inversión de pulso da una imagen nula; con no linealidad, no."""
    from dataclasses import replace

    from wavesim.ultrasound import simulate_scan
    from wavesim.ultrasound.quality import point_scatterer_medium, water_phantom
    from wavesim.ultrasound.scan import default_array

    f0 = 2e6
    ph = water_phantom(Grid2D.from_size(6e-3, 6e-3, 1500 / (2 * f0) / 6))
    med = point_scatterer_medium(ph.grid, f0, [(4e-3, 5e-3)])
    arr = replace(default_array(ph, f0, npml=10), amplitude=1e6)
    kw = dict(array=arr, npml=10, medium=med)
    lin = simulate_scan(ph, f0, harmonic="pulse_inversion", **kw)
    assert np.all(lin.image.envelope == 0)
    nl = simulate_scan(ph, f0, harmonic="pulse_inversion", nonlinear=True, **kw)
    assert np.isfinite(nl.image.envelope).all() and nl.image.envelope.max() > 0
    with pytest.raises(ValueError):
        simulate_scan(ph, f0, harmonic="tercero", **kw)
