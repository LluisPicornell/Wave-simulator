"""Validación de la no linealidad acústica (B/A) del FDTD de ultrasonido.

Uso (desde la raíz del repositorio; ~5-10 min en un núcleo):

    NUMBA_NUM_THREADS=1 python benchmarks/nonlinear_validation.py [--quick]

1. Onda plana en agua sin pérdidas (f0 = 1 MHz, p0 = 2 MPa, x_sh = 7.7 cm) a
   sigma = 0.25, 0.5, 0.75 y 0.9 frente a la solución de Fubini y frente a la
   referencia de Burgers propia que parte de la traza medida a 0.15 mm de la
   fuente; convergencia con dx (15 a 60 puntos por longitud de onda).
2. Onda plana en hígado con atenuación GSLS de 3 mecanismos (0.5 dB/(cm·MHz^1.1),
   beta = 4.8, x_sh = 7.3 cm, número de Gol'dberg ~2.4) frente a la
   referencia de Burgers con el k(f) exacto del mismo modelo GSLS.
3. Coste del término no lineal en un paso 2D (NumPy y Numba) y 3D.

Imprime las tablas en Markdown (las de ``docs/validacion/no_linealidad.md``).
"""

from __future__ import annotations

import sys
import time

import numpy as np

from wavesim.core.grid3d import Grid3D
from wavesim.materials.acoustic import ACOUSTIC, nonlinearity_coefficient
from wavesim.phantoms import Fracture, longitudinal_limb
from wavesim.phantoms.limb3d import homogeneous_phantom
from wavesim.ultrasound import ElasticSolver
from wavesim.ultrasound.elastic3d import ElasticSolver3D
from wavesim.ultrasound.nonlinear import (
    burgers_march,
    fubini_harmonics,
    harmonic_amplitudes,
    medium_wavenumber,
    plane_wave_strip,
    shock_distance,
)

F0, P0 = 1e6, 2e6
N_H = 4


def _reference(run, k, tissue, beta, linear=None):
    """Burgers desde la traza más cercana a la fuente hasta el receptor ``k``, alineada en tiempo."""
    m = ACOUSTIC[tissue]
    tr0 = run.traces[0]
    n = tr0.size
    L = run.distances[k] - run.distances[0]
    ref = burgers_march(np.concatenate([tr0, np.zeros(n)]), run.dt, L, m.density, m.c_p, beta, linear, n_steps=600)
    return np.roll(ref, int(round(L / m.c_p / run.dt)))[:n]


def _harm(sig, run, k, tissue):
    z = run.distances[k]
    return harmonic_amplitudes(sig, run.dt, F0, N_H, t_start=z / ACOUSTIC[tissue].c_p + 3 / F0, n_periods=6)


def water(ppws):
    m = ACOUSTIC["water"]
    beta = nonlinearity_coefficient("water")
    xsh = shock_distance(P0, F0, m.density, m.c_p, beta)
    sig_targets = np.array([0.25, 0.5, 0.75, 0.9])
    print(f"\n## Agua sin pérdidas: p0 = {P0 / 1e6:.0f} MPa, beta = {beta}, x_sh = {xsh * 100:.2f} cm\n")
    print("| ppw | sigma | B1 sim/Fub | B2 sim | B2 Fubini | B2 Burgers | err B2 vs Fub | B3 sim | B3 Fubini | "
          "err B3 | err B4 | t (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ppw in ppws:
        dx = m.c_p / F0 / ppw
        t0 = time.time()
        run = plane_wave_strip("water", F0, P0, dx, np.concatenate([[2e-3 * xsh], sig_targets * xsh]), n_cycles=12)
        el = time.time() - t0
        p1 = _harm(run.traces[0], run, 0, "water")[0]
        for k in range(1, run.distances.size):
            sigma = run.distances[k] * beta * 2 * np.pi * F0 * p1 / (m.density * m.c_p**3)
            sim = _harm(run.traces[k], run, k, "water") / p1
            fub = fubini_harmonics(sigma, N_H)
            bur = _harm(_reference(run, k, "water", beta), run, k, "water") / p1
            err = 100 * (sim / fub - 1)
            print(f"| {ppw} | {sigma:.3f} | {sim[0] / fub[0]:.4f} | {sim[1]:.4f} | {fub[1]:.4f} | {bur[1]:.4f} | "
                  f"{err[1]:+.2f} % | {sim[2]:.4f} | {fub[2]:.4f} | {err[2]:+.1f} % | {err[3]:+.1f} % | "
                  f"{el if k == 1 else 0:.1f} |")


def liver(ppws):
    tissue = "liver"
    m = ACOUSTIC[tissue]
    beta = nonlinearity_coefficient(tissue)
    xsh = shock_distance(P0, F0, m.density, m.c_p, beta)
    print(f"\n## Hígado con atenuación (GSLS, 3 mecanismos): beta = {beta}, x_sh = {xsh * 100:.2f} cm, "
          f"alpha(f0) x_sh = {m.alpha_np_per_m(F0) * xsh:.2f}\n")
    print("| ppw | z/x_sh | B1 sim/ref | B2 sim/ref | B3 sim/ref | B4 sim/ref | B2 ref (MPa) | B2 lineal (MPa) | "
          "t (s) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for ppw in ppws:
        dx = m.c_p / F0 / ppw
        t0 = time.time()
        run = plane_wave_strip(tissue, F0, P0, dx, np.array([2e-3, 0.5, 1.0]) * xsh, n_cycles=12,
                               attenuation=True, n_mechanisms=3)
        el = time.time() - t0
        kf = medium_wavenumber(run.solver)
        for k in (1, 2):
            sim = _harm(run.traces[k], run, k, tissue)
            ref = _harm(_reference(run, k, tissue, beta, kf), run, k, tissue)
            lin = _harm(_reference(run, k, tissue, 0.0, kf), run, k, tissue)
            r = sim / ref
            print(f"| {ppw} | {run.distances[k] / xsh:.2f} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.3f} | "
                  f"{ref[1] / 1e6:.4f} | {lin[1] / 1e6:.4f} | {el if k == 1 else 0:.1f} |")


def _time_steps(solver, n=40):
    solver.step(0)
    t0 = time.perf_counter()
    for k in range(n):
        solver.step(k)
    return (time.perf_counter() - t0) / n


def cost():
    print("\n## Coste por paso (ns/celda)\n")
    print("| caso | backend | celdas | lineal | no lineal | extra |")
    print("|---|---|---|---|---|---|")
    ph = longitudinal_limb("tibia", Fracture(displacement=1e-3), width=40e-3, depth=40e-3, dx=1450 / 3e6 / 10)
    cases = [("2D pierna", b, lambda nl, b=b: ElasticSolver(ph, 3e6, backend=b, nonlinear=nl))
             for b in ("numpy", "numba")]
    g3 = Grid3D(nx=96, ny=96, nz=96, dx=0.1e-3)
    ph3 = homogeneous_phantom(g3, "muscle")
    cases += [("3D músculo", b, lambda nl, b=b: ElasticSolver3D(ph3, 1e6, backend=b, nonlinear=nl))
              for b in ("numpy", "numba")]
    for name, b, make in cases:
        ts = [_time_steps(make(nl)) for nl in (False, True)]
        n = ph.grid.nx * ph.grid.nz if name.startswith("2D") else g3.nx * g3.ny * g3.nz
        print(f"| {name} | {b} | {n} | {1e9 * ts[0] / n:.1f} | {1e9 * ts[1] / n:.1f} | "
              f"{100 * (ts[1] / ts[0] - 1):+.0f} % |")


def main():
    quick = "--quick" in sys.argv
    water((15, 30) if quick else (15, 20, 30, 40, 60))
    liver((20,) if quick else (20, 40, 80))
    cost()


if __name__ == "__main__":
    main()
