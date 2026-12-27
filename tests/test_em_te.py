"""Modo TE en 2D: campo eléctrico en el plano (``em.fdtd_te``) y su serie de Mie.

Tablas y método en ``docs/validacion/maxwell.md``.
"""

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.em import analytic
from wavesim.em.fdtd_te import ETA0, MaxwellTESolver, simulate_em_plane_wave_te
from wavesim.em.fdtd_tm import MaxwellTMSolver
from wavesim.materials import dielectric
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom

C0, NPML = dielectric.C0, 20
SLAB = [("skin", 2e-3), ("fat", 5e-3), ("muscle", 15e-3), ("cortical_bone", 6e-3)]


def _column(dx, labels_z, z0=0.0):
    g = Grid2D(4, len(labels_z), dx, x0=-2 * dx, z0=z0)
    return Phantom(g, np.repeat(np.asarray(labels_z, np.int16)[:, None], 4, axis=1))


def _slab_phantoms(dx):
    gap, cells = 20, [int(round(d / dx)) for _, d in SLAB]
    lab = [TISSUE_INDEX["air"]] * (NPML + gap)
    for (k, _), n in zip(SLAB, cells):
        lab += [TISSUE_INDEX[k]] * n
    j_obs = len(lab) + gap // 2
    lab += [TISSUE_INDEX["air"]] * (gap + NPML + 10)
    return (_column(dx, lab), _column(dx, [TISSUE_INDEX["air"]] * len(lab)), j_obs,
            [(k, n * dx) for (k, _), n in zip(SLAB, cells)])


def _free_space(dx, n, f):
    g = Grid2D(n, n, dx, x0=-0.5 * n * dx, z0=-0.5 * n * dx)
    return g, Phantom(g, np.full(g.shape, TISSUE_INDEX["air"], np.int16))


def _box_power(r, g, half):
    """Potencia que sale de un cuadrado de lado ``2 * half`` (W por metro de profundidad)."""
    c, m = g.index_of(0.0, 0.0), int(round(half / g.dx))
    ex, ez = r.center
    sz, sx = 0.5 * np.real(ex * np.conj(r.hy)), -0.5 * np.real(ez * np.conj(r.hy))
    j0, i0, j1, i1 = c[0] - m, c[1] - m, c[0] + m, c[1] + m
    out = -sz[j0, i0:i1].sum() + sz[j1, i0:i1].sum() - sx[j0:j1, i0].sum() + sx[j0:j1, i1].sum()
    return out * g.dx


# --------------------------------------------------------------------------
# La serie de Mie del cilindro con H paralelo al eje
# --------------------------------------------------------------------------
def test_la_serie_te_sin_cilindro_es_la_onda_plana():
    """Con el mismo medio dentro y fuera queda la onda incidente: Hy, Ex = eta Hy y Ez = 0."""
    f, radius = 915e6, 0.02
    xx, zz = np.meshgrid(np.linspace(-0.05, 0.05, 7), np.linspace(-0.05, 0.05, 7))
    hy, ex, ez = analytic.mie_cylinder_te(xx, zz, radius, 1.0, f)
    want = np.exp(-1j * 2 * np.pi * f / C0 * zz)
    assert np.abs(hy - want).max() < 1e-3
    assert np.abs(ex - ETA0 * want).max() < 1e-3 * ETA0
    assert np.abs(ez).max() < 1e-9 * ETA0


def test_la_serie_te_no_salta_en_la_superficie():
    """Hy y E_phi son continuos: el salto baja con la distancia a la que se miran, no se queda."""
    f, radius, eps = 915e6, 0.02, 55 - 20j
    ang = np.linspace(0, 2 * np.pi, 37)[:-1]
    jumps = []
    for gap in (1e-6, 1e-7):
        sides = [analytic.mie_cylinder_te(r * np.sin(ang), r * np.cos(ang), radius, eps, f)
                 for r in (radius * (1 - gap), radius * (1 + gap))]
        phi = [s[1] * np.cos(ang) - s[2] * np.sin(ang) for s in sides]
        jumps.append(max(np.abs(sides[0][0] - sides[1][0]).max() / np.abs(sides[0][0]).max(),
                         np.abs(phi[0] - phi[1]).max() / np.abs(phi[0]).max()))
    assert jumps[0] < 1e-4 and jumps[1] < 0.2 * jumps[0]


# --------------------------------------------------------------------------
# El solver
# --------------------------------------------------------------------------
def test_la_onda_plana_te_cruza_el_vacio_intacta():
    dx, f = 0.5e-3, 915e6
    air = _column(dx, [TISSUE_INDEX["air"]] * 200)
    r = simulate_em_plane_wave_te(air, f)
    mid = r.ex[NPML + 20:-NPML - 20, 2]
    assert np.abs(mid).min() > 0.995 and np.abs(mid).max() < 1.006
    turn = np.angle(r.ex[100, 2] / r.ex[99, 2])
    assert turn == pytest.approx(-2 * np.pi * f / C0 * dx, rel=0.01)
    assert np.abs(r.ez[NPML + 20:-NPML - 20, 2]).max() < 1e-3  # la onda no tiene campo a lo largo de z


@pytest.mark.parametrize("f0", [128e6, 915e6, 2.45e9])
def test_losa_multicapa_en_te_frente_a_la_matriz_de_transferencia(f0):
    """Con el campo en el plano e incidencia normal vale la misma analítica que en TM."""
    dx = 0.5e-3
    slab, ref, j_obs, layers = _slab_phantoms(dx)
    out = []
    for p in (slab, ref):
        s = MaxwellTESolver(p, f0)
        s.set_plane_wave_source(z=p.grid.z0 + (NPML + 3) * dx)
        out.append(s.run().ex[j_obs, 2])
    t = out[0] / out[1] / complex(analytic.insertion_transmission(layers, f0))
    assert abs(20 * np.log10(abs(t))) < 0.5
    assert abs(np.degrees(np.angle(t))) < 3.0


def test_te_y_tm_coinciden_con_incidencia_normal():
    """Las dos polarizaciones son la misma física cuando el campo no cruza ninguna interfaz."""
    dx, f0 = 0.5e-3, 915e6
    slab, ref, j_obs, _ = _slab_phantoms(dx)
    z_src = slab.grid.z0 + (NPML + 3) * dx
    ratios = []
    for solver, read in ((MaxwellTESolver, lambda r: r.ex[j_obs, 2]), (MaxwellTMSolver, lambda r: r.phasor[j_obs, 2])):
        out = []
        for p in (slab, ref):
            s = solver(p, f0)
            s.set_plane_wave_source(z=z_src)
            out.append(read(s.run()))
        ratios.append(out[0] / out[1])
    assert abs(20 * np.log10(abs(ratios[0] / ratios[1]))) < 0.1
    assert abs(np.degrees(np.angle(ratios[0] / ratios[1]))) < 1.0


def test_cilindro_de_musculo_en_te_frente_a_mie():
    """Con el campo normal a una superficie curva el error de la escalera pesa más que en TM."""
    f, a, ppw, tissue = 915e6, 0.02, 20, "muscle"
    eps = complex(dielectric.complex_permittivity(tissue, f))
    dx = C0 / f / abs(np.sqrt(eps)) / ppw
    half = a + max(0.25 * C0 / f, 0.5 * a)
    n_half = int(np.ceil(half / dx))
    n = 2 * n_half + 1 + 2 * NPML
    g = Grid2D(n, n + 6, dx, x0=-(n_half + NPML) * dx, z0=-(n_half + NPML + 6) * dx)
    xx, zz = g.meshgrid()
    lab = np.where(np.hypot(xx, zz) <= a, TISSUE_INDEX[tissue], TISSUE_INDEX["air"]).astype(np.int16)
    z_src = g.z0 + (NPML + 2) * dx
    settle = 40 / f + 3.0 * 2 * g.depth * abs(np.sqrt(eps)) / C0
    s = MaxwellTESolver(Phantom(g, lab), f)
    s.set_plane_wave_source(z=z_src)
    ours = s.run(n_periods_steady=8, settle_time=settle).center
    ref = MaxwellTESolver(_column(dx, [TISSUE_INDEX["air"]] * g.nz, g.z0), f)
    ref.set_plane_wave_source(z=z_src)
    ours = ours / ref.run(n_periods_steady=8, settle_time=settle).center[0][g.index_of(0.0, 0.0)[0], 2]
    box = (np.abs(xx) <= half) & (np.abs(zz) <= half)
    _, mie_x, mie_z = analytic.mie_cylinder_te(xx[box], zz[box], a, eps, f)
    mie = np.stack([mie_x, mie_z]) / ETA0
    inside = np.hypot(xx, zz)[box] <= a
    err = [np.linalg.norm(ours[:, box][:, m] - mie[:, m]) / np.linalg.norm(mie[:, m]) for m in (inside, ~inside)]
    assert err[0] < 0.12 and err[1] < 0.08  # medido 9.3 % y 5.3 %


# --------------------------------------------------------------------------
# Fuentes que sólo existen con el campo en el plano
# --------------------------------------------------------------------------
def test_el_dipolo_tumbado_radia_como_un_dipolo():
    """Patrón cos(angulo desde su perpendicular), con un nulo en su propio eje, y potencia que se conserva."""
    f = 915e6
    lam = C0 / f
    dx = lam / 60
    n = int(round(2.6 * lam / dx)) + 40
    g, air = _free_space(dx, n, f)
    s = MaxwellTESolver(air, f)
    s.set_point_source(0.0, 0.0, axis="x")
    r = s.run(n_periods_steady=8)
    powers = [_box_power(r, g, h * lam) for h in (0.3, 0.6, 1.0)]
    assert np.std(powers) / np.mean(powers) < 0.02
    xx, zz = g.meshgrid()
    rho, phi = np.hypot(xx, zz), np.degrees(np.arctan2(xx, zz))
    ring = (rho > 1.1 * lam) & (rho < 1.2 * lam)
    amp = r.amplitude * np.sqrt(rho)  # en 2D la amplitud cae como 1/sqrt(rho)
    peak, oblique, null = (amp[ring & (np.abs(phi) > lo) & (np.abs(phi) < hi)].mean()
                           for lo, hi in ((0, 15), (40, 50), (85, 95)))
    assert oblique == pytest.approx(peak * np.cos(np.radians(45)), rel=0.05)
    assert null < 0.2 * peak


def test_la_espira_radia_igual_en_todas_las_direcciones_del_plano():
    """Su momento magnético sale del plano, así que dentro de él no tiene dirección preferida."""
    f = 915e6
    lam = C0 / f
    dx = lam / 60
    n = int(round(2.6 * lam / dx)) + 40
    g, air = _free_space(dx, n, f)
    s = MaxwellTESolver(air, f)
    s.set_loop_source(0.0, 0.0, 4e-3)
    r = s.run(n_periods_steady=8)
    powers = [_box_power(r, g, h * lam) for h in (0.3, 0.6, 1.0)]
    assert np.std(powers) / np.mean(powers) < 0.02
    xx, zz = g.meshgrid()
    rho, phi = np.hypot(xx, zz), np.degrees(np.arctan2(xx, zz))
    ring = (rho > 1.1 * lam) & (rho < 1.2 * lam)
    amp = r.amplitude * np.sqrt(rho)
    along = [amp[ring & (np.abs(phi) > lo) & (np.abs(phi) < hi)].mean() for lo, hi in ((0, 15), (40, 50), (85, 95))]
    assert np.std(along) / np.mean(along) < 0.02


def test_la_espira_calienta_el_tejido_que_la_rodea():
    """Toda la potencia que emite acaba en el músculo: la que sale de una caja grande es despreciable."""
    f, dx = 915e6, 1e-3
    n = 120
    g = Grid2D(n, n, dx, x0=-0.5 * n * dx, z0=-0.5 * n * dx)
    muscle = Phantom(g, np.full(g.shape, TISSUE_INDEX["muscle"], np.int16))
    s = MaxwellTESolver(muscle, f)
    s.set_loop_source(0.0, 0.0, 3e-3)
    r = s.run(n_periods_steady=8)
    near, far = _box_power(r, g, 0.01), _box_power(r, g, 0.045)
    assert near > 0 and far < 0.1 * near  # el tejido se lo queda por el camino
    assert r.absorbed_power > 0.5 * near
