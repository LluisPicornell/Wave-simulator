"""Validación de la no linealidad acústica (``ElasticSolver(nonlinear=True)``).

    PYTHONPATH=. python benchmarks/nonlinear_validation.py                     # casos A y B, ~1 min
    PYTHONPATH=. python benchmarks/nonlinear_validation.py --case kwave        # caso C, ~1 min, con datos guardados
    PYTHONPATH=. venv_kwave/bin/python benchmarks/nonlinear_validation.py --case kwave --save    # los rehace, ~7 min

Sólo ``--save`` necesita k-Wave (que no es una dependencia de wavesim; instalación en ``kwave_comparison.py``).

A) ``fubini``: onda plana continua sin pérdidas. Antes de la distancia de choque ``x_s = rho c³/(beta w p0)`` la
   solución exacta es la serie de Fubini, ``B_n = 2/(n s) J_n(n s)`` con ``s = x/x_s``.
B) ``losses``: 2.º armónico de una onda débil en un tejido con atenuación, frente a la solución cuasilineal.
C) ``kwave``: haz enfocado de 1 MPa a través de agua, grasa y músculo (B/A distinto en cada uno), frente a k-Wave.
   Los armónicos pares se separan con dos emisiones de signo contrario (inversión de pulso).

Resultados en ``docs/validacion/no_lineal.md``.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wavesim.core.grid import Grid2D  # noqa: E402
from wavesim.core.signals import analytic_signal, gaussian_pulse, ramped_sine  # noqa: E402
from wavesim.materials.acoustic import ACOUSTIC  # noqa: E402
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom  # noqa: E402
from wavesim.ultrasound import attenuation as att  # noqa: E402
from wavesim.ultrasound.elastic_fdtd import ElasticSolver, Receiver, Source  # noqa: E402
from wavesim.ultrasound.medium import ElasticMedium  # noqa: E402

DATA = ROOT / "benchmarks" / "data" / "no_lineal"
F0 = 1e6
NPML = 20


def bessel_j(n: int, x: float) -> float:
    """``J_n(x)`` por su integral (evita depender de SciPy)."""
    theta = np.linspace(0.0, np.pi, 4001)
    y = np.cos(n * theta - x * np.sin(theta))
    return float(np.sum(0.5 * (y[1:] + y[:-1])) * (theta[1] - theta[0]) / np.pi)


def fubini(n: int, s: float) -> float:
    """Amplitud del armónico ``n`` relativa a la emitida, a la fracción ``s`` < 1 de la distancia de choque."""
    return 2.0 / (n * s) * bessel_j(n, n * s)


def shock_distance(p0: float, f: float, rho: float, c: float, beta: float) -> float:
    return rho * c**3 / (beta * 2 * np.pi * f * p0)


def plane_wave_harmonics(distances, p0, ppw, rho=1000.0, c=1500.0, beta=3.5, alpha_db=None, y=1.0, backend="auto",
                         cycles=8, n_harmonics=4):
    """Amplitudes ``(distancia, armónico)`` relativas a ``p0`` de una onda plana continua, y las distancias reales.

    ``ppw``: celdas por longitud de onda de la fundamental. ``alpha_db``: atenuación a 1 MHz en dB/cm (ninguna si
    es ``None``), con el ajuste de 3 mecanismos que usa el solver por defecto en modo no lineal.
    """
    dx = c / F0 / ppw
    js = NPML + 6
    cells = np.round(np.asarray(distances) / dx).astype(int)
    grid = Grid2D(2 * NPML + 4, js + cells[-1] + NPML + 8, dx)
    one = np.ones(grid.shape)
    tau, weights = np.zeros(0), np.zeros((0, *grid.shape))
    if alpha_db is not None:
        tau, w = tissue_weights(alpha_db, y, c)
        weights = w[:, None, None] * one
    medium = ElasticMedium(rho * one, c * one, 0 * one, weights, 0 * weights, tau, F0, beta=beta * one)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # el armónico más alto puede ir justo de puntos: es lo que se mide
        solver = ElasticSolver(Phantom(grid, np.full(grid.shape, TISSUE_INDEX["water"], np.int16)), F0, npml=NPML,
                               medium=medium, backend=backend, nonlinear=True)
    t_end = cells[-1] * dx / c + (cycles + 4) / F0
    nt = int(t_end / solver.dt)
    t = solver.time_axis(nt)
    nx = grid.nx
    solver.add_source(Source(np.full(nx, js), np.arange(nx), np.zeros(nx, int), p0 * ramped_sine(t, F0)[None, :]))
    solver.add_receiver("r", Receiver(js + cells, np.full(cells.size, nx // 2), np.arange(cells.size), cells.size))
    traces = solver.run(nt, track_peak=False).traces["r"]
    window = (t >= t_end - 6 / F0) & (t < t_end - 1 / F0)
    phase = 2 * np.pi * F0 * t[window]
    # Los armónicos altos se incluyen en el ajuste para que no contaminen a los que se miden
    basis = np.column_stack([np.ones(phase.size)] + [f(n * phase) for n in range(1, n_harmonics + 4)
                                                     for f in (np.cos, np.sin)])
    coef = np.linalg.lstsq(basis, traces[:, window].T, rcond=None)[0]
    amplitude = np.hypot(coef[1::2], coef[2::2]).T / p0
    return amplitude[:, :n_harmonics], cells * dx


def tissue_weights(alpha_db, y, c):
    band = att.fit_band(F0, 3)
    tau = att.relaxation_times(F0, 3)
    alpha = alpha_db * (band / 1e6) ** y * 100.0 / (20 / np.log(10))
    return tau, att.mechanism_weights(alpha[None], np.array([c]), band, tau, F0)[0]


def quasilinear_second_harmonic(x, p0, rho, c, beta, alpha_db, y):
    """2.º armónico (relativo a ``p0``) de una onda débil: generación local, atenuación y desfase por dispersión."""
    tau, w = tissue_weights(alpha_db, y, c)
    speed, alpha = att.model_wave(c, w, tau, F0, np.array([F0, 2 * F0]))
    k1, k2 = alpha + 2j * np.pi * np.array([F0, 2 * F0]) / speed
    source = beta * 2 * np.pi * F0 * p0 / (2 * rho * c**3)
    return source * np.abs((np.exp(-2 * k1 * x) - np.exp(-k2 * x)) / (k2 - 2 * k1))


def case_fubini(ppws=(12, 16, 24, 32), p0=5e6):
    x_s = shock_distance(p0, F0, 1000.0, 1500.0, 3.5)
    fractions = np.array([0.2, 0.4, 0.6, 0.8])
    print(f"A) Fubini: agua, {p0 / 1e6:.0f} MPa, distancia de choque {x_s * 1e3:.1f} mm")
    for ppw in ppws:
        t0 = time.time()
        sim, x = plane_wave_harmonics(fractions * x_s, p0, ppw)
        exact = np.array([[fubini(n, s) for n in range(1, 5)] for s in x / x_s])
        err = 100 * (sim / exact - 1)
        print(f"  {ppw} celdas por λ ({ppw / 2:.0f} en el 2.º armónico), {time.time() - t0:.1f} s")
        for s, row, e in zip(x / x_s, sim, err):
            print(f"    x/x_s = {s:.2f}: " + "  ".join(f"B{n + 1} {v:.4f} ({d:+.1f} %)"
                                                      for n, (v, d) in enumerate(zip(row, e))))


def case_losses(ppws=(16, 24, 32), p0=2e5):
    print(f"B) 2.º armónico con atenuación, {p0 / 1e3:.0f} kPa")
    for key in ("muscle", "fat"):
        m = ACOUSTIC[key]
        x = np.array([10, 20, 40, 60]) * 1e-3
        for ppw in ppws:
            sim, xr = plane_wave_harmonics(x, p0, ppw, m.density, m.c_p, m.beta, m.alpha_p, m.y)
            exact = quasilinear_second_harmonic(xr, p0, m.density, m.c_p, m.beta, m.alpha_p, m.y)
            print(f"  {key}, {ppw} celdas por λ: " + "  ".join(
                f"{d * 1e3:.0f} mm {a * 100:.3f} % ({100 * (a / e - 1):+.1f} %)"
                for d, a, e in zip(xr, sim[:, 1], exact)))


# ----------------------------------------------------------------------------
# C) haz enfocado a través de capas, frente a k-Wave
# ----------------------------------------------------------------------------
#: Dominio (m), apertura, foco e interfaces agua|grasa y grasa|músculo
BEAM = dict(width=26e-3, depth=42e-3, z_src=2e-3, aperture=16e-3, focus=30e-3, z_fat=6e-3, z_muscle=16e-3, p0=1e6)
KEYS = ("water", "fat", "muscle")


def beam_setup(dx):
    b = BEAM
    nz, nx = int(round(b["depth"] / dx)), int(round(b["width"] / dx))
    z = (np.arange(nz) * dx)[:, None] * np.ones(nx)
    layer = (z >= b["z_fat"] - 1e-9).astype(int) + (z >= b["z_muscle"] - 1e-9)
    maps = {k: np.choose(layer, [getattr(ACOUSTIC[t], a) for t in KEYS]).astype(float)
            for k, a in (("rho", "density"), ("c", "c_p"), ("ba", "b_over_a"))}
    ic, half = nx // 2, int(round(b["aperture"] / 2 / dx))
    cols = np.arange(ic - half, ic + half + 1)
    js = int(round(b["z_src"] / dx))
    dist = np.hypot((cols - ic) * dx, b["focus"] - b["z_src"])
    # Receptores: en el eje, y a lo ancho en el foco
    rec = [(int(round(zr / dx)), ic) for zr in np.arange(6e-3, 40.1e-3, 2e-3)]
    rec += [(int(round(b["focus"] / dx)), ic + int(round(xr / dx))) for xr in np.arange(-6e-3, 6.1e-3, 0.5e-3)]
    return maps, js, cols, (dist.max() - dist) / 1500.0, rec, 42e-6


def beam_signals(t, delays, sign):
    return sign * BEAM["p0"] * np.stack([gaussian_pulse(t - d, F0, 0.6) for d in delays])


def beam_wavesim(dx, sign):
    maps, js, cols, delays, rec, t_end = beam_setup(dx)
    padded = {k: np.pad(v, NPML, mode="edge") for k, v in maps.items()}
    zero = np.zeros_like(padded["rho"])
    medium = ElasticMedium(padded["rho"], padded["c"], zero, np.zeros((0, *zero.shape)), np.zeros((0, *zero.shape)),
                           np.zeros(0), F0, beta=1 + padded["ba"] / 2)
    grid = Grid2D(zero.shape[1], zero.shape[0], dx)
    solver = ElasticSolver(Phantom(grid, np.full(grid.shape, TISSUE_INDEX["water"], np.int16)), F0, npml=NPML,
                           medium=medium, nonlinear=True)
    nt = int(np.ceil(t_end / solver.dt))
    t = solver.time_axis(nt)
    solver.add_source(Source(np.full(cols.size, js + NPML), cols + NPML, np.arange(cols.size),
                             beam_signals(t, delays, sign)))
    j, i = np.array(rec).T + NPML
    solver.add_receiver("r", Receiver(j, i, np.arange(len(rec)), len(rec)))
    res = solver.run(nt, track_peak=False)
    return t, res.traces["r"], res.elapsed_s


def beam_kwave(dx, sign):
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    maps, js, cols, delays, rec, t_end = beam_setup(dx)
    shape = maps["rho"].shape
    kgrid = kWaveGrid(Vector(list(shape)), Vector([dx, dx]))
    dt = 0.2 * dx / maps["c"].max()
    nt = int(np.ceil(t_end / dt))
    kgrid.setTime(nt, dt)
    t = np.arange(nt) * dt
    source, mask = kSource(), np.zeros(shape, bool)
    mask[js, cols] = True
    source.p_mask, source.p = mask, beam_signals(t, delays, sign)
    points = np.zeros(shape, bool)
    points[tuple(np.array(rec).T)] = True
    t0 = time.time()
    out = kspaceFirstOrder(kgrid, kWaveMedium(sound_speed=maps["c"], density=maps["rho"], BonA=maps["ba"]), source,
                           kSensor(mask=points), pml_size=NPML, pml_inside=False, backend="python", device="cpu",
                           quiet=True, smooth_p0=False)
    # Los sensores salen en orden de filas y sin repetir (el foco está en las dos líneas)
    where = {cell: k for k, cell in enumerate(sorted(set(rec)))}
    return t, np.asarray(out["p"])[[where[c] for c in rec]], time.time() - t0


def beam_components(t, plus, minus):
    """Picos de presión (+ y -) y envolvente máxima de la parte impar (fundamental) y par (2.º armónico), en Pa.

    De la parte par se quita la componente de baja frecuencia (la otra que genera ``p²``) con un filtro en 1-3 MHz.
    """
    spec = np.fft.rfft(0.5 * (plus + minus), axis=1)
    f = np.fft.rfftfreq(t.size, t[1] - t[0])
    window = np.clip((f - 0.8e6) / 0.4e6, 0, 1) * np.clip((3.4e6 - f) / 0.4e6, 0, 1)
    even = np.fft.irfft(spec * window, t.size, axis=1)
    return np.stack([plus.max(axis=1), -plus.min(axis=1),
                     np.abs(np.stack([analytic_signal(x) for x in 0.5 * (plus - minus)])).max(axis=1),
                     np.abs(np.stack([analytic_signal(x) for x in even])).max(axis=1)])


def case_kwave(save, dxs=(0.1e-3, 0.05e-3)):
    b = BEAM
    print(f"C) haz enfocado a {b['focus'] * 1e3:.0f} mm, {b['p0'] / 1e6:.0f} MPa, agua | grasa | músculo")
    rec = np.array(beam_setup(0.1e-3)[4])
    if save:
        ref = beam_run("k-Wave", beam_kwave, 0.1e-3)
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(DATA / "haz_kwave.npz", components=ref.astype(np.float32), cells=rec.astype(np.int16),
                            dx=0.1e-3)
    else:
        ref = np.load(DATA / "haz_kwave.npz")["components"]
    print_beam({f"dx = {d * 1e3:.2f} mm": beam_run(f"wavesim, dx = {d * 1e3:.2f} mm", beam_wavesim, d) for d in dxs},
               ref, rec * 0.1)


def beam_run(name, code, dx):
    t, plus, el1 = code(dx, 1.0)
    _, minus, el2 = code(dx, -1.0)
    print(f"  {name}: {el1 + el2:.0f} s", flush=True)
    return beam_components(t, plus, minus)


def print_beam(runs, ref, rec_mm):
    n_axis = 18
    names = ("pico +", "pico -", "fundamental", "2.º armónico")
    for name, comp in runs.items():
        print(f"  wavesim con {name} frente a k-Wave, en el eje [%]")
        for k, label in enumerate(names):
            err = 100 * (comp[k, :n_axis] / ref[k, :n_axis] - 1)
            print(f"    {label:13s} " + " ".join(f"{e:+5.1f}" for e in err))
        lateral = slice(n_axis, None)
        for k, label in enumerate(names):
            err = 100 * np.abs(comp[k, lateral] - ref[k, lateral]).max() / ref[k, lateral].max()
            print(f"    a lo ancho del foco, {label}: diferencia máxima {err:.1f} % del máximo")
    print("  k-Wave, 2.º armónico respecto a la fundamental en el eje [%]: "
          + " ".join(f"{z:.0f} mm {100 * a / f:.1f}" for z, f, a in zip(rec_mm[:n_axis, 0], ref[2], ref[3])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", choices=("fubini", "losses", "kwave"))
    ap.add_argument("--save", action="store_true", help="ejecuta k-Wave y guarda sus datos")
    args = ap.parse_args()
    if args.case in (None, "fubini"):
        case_fubini()
    if args.case in (None, "losses"):
        case_losses()
    if args.case == "kwave":
        case_kwave(args.save)


if __name__ == "__main__":
    main()
