"""Validación de la no linealidad acústica (``nonlinear=True`` en ``ElasticSolver`` y ``ElasticSolver3D``).

    PYTHONPATH=. python benchmarks/nonlinear_validation.py                     # casos A y B, ~1 min
    PYTHONPATH=. python benchmarks/nonlinear_validation.py --case kwave        # caso C, ~1 min, con datos guardados
    PYTHONPATH=. venv_kwave/bin/python benchmarks/nonlinear_validation.py --case kwave --save    # los rehace, ~7 min
    PYTHONPATH=. python benchmarks/nonlinear_validation.py --case 3d           # caso D, ~3 min; también con --save

Sólo ``--save`` y ``--case linear`` necesitan k-Wave
(que no es una dependencia de wavesim; instalación en ``kwave_comparison.py``).

A) ``fubini``: onda plana continua sin pérdidas. Antes de la distancia de choque ``x_s = rho c³/(beta w p0)`` la
   solución exacta es la serie de Fubini, ``B_n = 2/(n s) J_n(n s)`` con ``s = x/x_s``.
B) ``losses``: 2.º armónico de una onda débil en un tejido con atenuación, frente a la solución cuasilineal.
C) ``kwave``: haz enfocado de 1 MPa a través de agua, grasa y músculo (B/A distinto en cada uno), frente a k-Wave.
   Los armónicos pares se separan con dos emisiones de signo contrario (inversión de pulso).
D) ``3d``: lo mismo en volumen, con un emisor cuadrado, y la serie de Fubini a lo largo de los tres ejes.
E) ``linear``: el haz de C sin el término no lineal, con y sin la corrección de la dispersión; necesita
   k-Wave.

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
from wavesim.core.grid3d import Grid3D  # noqa: E402
from wavesim.core.signals import analytic_signal, gaussian_pulse, ramped_sine  # noqa: E402
from wavesim.materials.acoustic import ACOUSTIC  # noqa: E402
from wavesim.phantoms.limb3d import homogeneous_phantom  # noqa: E402
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom  # noqa: E402
from wavesim.ultrasound import attenuation as att  # noqa: E402
from wavesim.ultrasound.elastic3d import ElasticMedium3D, ElasticSolver3D, Receiver3D, Source3D  # noqa: E402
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
    return harmonic_amplitudes(t, traces, t_end, n_harmonics) / p0, cells * dx


def harmonic_amplitudes(t, traces, t_end, n_harmonics=4):
    """Amplitud de los primeros armónicos de cada señal en los últimos ciclos antes de ``t_end``."""
    window = (t >= t_end - 6 / F0) & (t < t_end - 1 / F0)
    phase = 2 * np.pi * F0 * t[window]
    # Los armónicos altos se incluyen en el ajuste para que no contaminen a los que se miden
    basis = np.column_stack([np.ones(phase.size)] + [f(n * phase) for n in range(1, n_harmonics + 4)
                                                     for f in (np.cos, np.sin)])
    coef = np.linalg.lstsq(basis, traces[:, window].T, rcond=None)[0]
    return np.hypot(coef[1::2], coef[2::2]).T[:, :n_harmonics]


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


def beam_wavesim(dx, sign, linear=False, maps=None, **solver_kw):
    """El haz con wavesim. ``linear``: sin el término no lineal; ``maps``: otro medio con la misma geometría;
    ``solver_kw``: opciones de ``ElasticSolver``."""
    base, js, cols, delays, rec, t_end = beam_setup(dx)
    maps = base if maps is None else maps
    padded = {k: np.pad(v, NPML, mode="edge") for k, v in maps.items()}
    zero = np.zeros_like(padded["rho"])
    medium = ElasticMedium(padded["rho"], padded["c"], zero, np.zeros((0, *zero.shape)), np.zeros((0, *zero.shape)),
                           np.zeros(0), F0, beta=None if linear else 1 + padded["ba"] / 2)
    grid = Grid2D(zero.shape[1], zero.shape[0], dx)
    solver = ElasticSolver(Phantom(grid, np.full(grid.shape, TISSUE_INDEX["water"], np.int16)), F0, npml=NPML,
                           medium=medium, nonlinear=not linear, **solver_kw)
    nt = int(np.ceil(t_end / solver.dt))
    t = solver.time_axis(nt)
    solver.add_source(Source(np.full(cols.size, js + NPML), cols + NPML, np.arange(cols.size),
                             beam_signals(t, delays, sign)))
    j, i = np.array(rec).T + NPML
    solver.add_receiver("r", Receiver(j, i, np.arange(len(rec)), len(rec)))
    res = solver.run(nt, track_peak=False)
    return t, res.traces["r"], res.elapsed_s


def beam_kwave(dx, sign, linear=False, maps=None):
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    base, js, cols, delays, rec, t_end = beam_setup(dx)
    maps = base if maps is None else maps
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
    extra = {} if linear else {"BonA": maps["ba"]}
    out = kspaceFirstOrder(kgrid, kWaveMedium(sound_speed=maps["c"], density=maps["rho"], **extra), source,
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


def case_linear(dx=0.1e-3):
    """E) el mismo haz sin el término no lineal, con y sin la corrección de la dispersión, frente a k-Wave."""
    maps = beam_setup(dx)[0]
    fast = {k: v.copy() for k, v in maps.items()}
    behind = int(round(34e-3 / dx))  # detrás del foco: una capa rápida fija el paso como lo hace la cortical
    fast["c"][behind:], fast["rho"][behind:] = 3500.0, 1900.0
    freqs = np.arange(10e3, 3e6, 10e3)

    def spectrum(t, x):
        return x @ np.exp(-2j * np.pi * np.outer(t, freqs)) * (t[1] - t[0])

    print("E) haz enfocado lineal: error de la forma de onda (norma L2 de los espectros) y de la amplitud máxima")
    for name, medium in (("agua | grasa | músculo", maps), ("lo mismo con una capa rápida detrás del foco", fast)):
        tk, ref, _ = beam_kwave(dx, 1.0, linear=True, maps=medium)
        ref_spec, ref_peak = spectrum(tk, ref), np.abs(ref).max(axis=1)
        print(f"  {name}")
        for label, kw in (("sin corregir", dict(dispersion_correction=False)), ("corrección temporal", dict(dispersion_correction=True)),
                          ("completa (1540 m/s)", dict(dispersion_correction=True, reference_speed=1540.0))):
            t, x, _ = beam_wavesim(dx, 1.0, linear=True, maps=medium, **kw)
            wave = np.linalg.norm(spectrum(t, x) - ref_spec) / np.linalg.norm(ref_spec)
            peak = np.abs(np.abs(x).max(axis=1) - ref_peak).max() / ref_peak.max()
            print(f"    {label:20s} forma {100 * wave:5.1f} %   amplitud {100 * peak:4.1f} %")


# ----------------------------------------------------------------------------
# D) en volumen
# ----------------------------------------------------------------------------
def plane_wave_harmonics_3d(axis, distances, p0, ppw, rho=1000.0, c=1500.0, beta=3.5, backend="auto", cycles=8):
    """Como ``plane_wave_harmonics``, en 3D y con la onda a lo largo del eje ``axis`` (0 = z, 1 = y, 2 = x)."""
    dx, first, wide = c / F0 / ppw, NPML + 6, 6
    cells = np.round(np.asarray(distances) / dx).astype(int)
    shape, npml = [wide] * 3, [0] * 3
    shape[axis], npml[axis] = first + cells[-1] + NPML + 8, NPML
    grid = Grid3D(*shape[::-1], dx)
    one, none = np.ones(shape, np.float32), np.zeros((0, *shape), np.float32)
    medium = ElasticMedium3D(rho * one, c * one, 0 * one, none, none, np.zeros(0), F0, beta=beta * one)
    solver = ElasticSolver3D(homogeneous_phantom(grid), F0, npml=tuple(npml), medium=medium, backend=backend,
                             nonlinear=True)
    t_end = cells[-1] * dx / c + (cycles + 4) / F0
    nt = int(t_end / solver.dt)
    t = solver.time_axis(nt)
    sheet = np.meshgrid(*[[first] if a == axis else np.arange(wide) for a in range(3)], indexing="ij")
    solver.add_source(Source3D(*(a.ravel() for a in sheet), np.zeros(wide**2, int), p0 * ramped_sine(t, F0)[None],
                               "pressure"))
    at = [first + cells if a == axis else np.full(cells.size, wide // 2) for a in range(3)]
    solver.add_receiver("r", Receiver3D(*at, np.arange(cells.size), cells.size))
    return harmonic_amplitudes(t, solver.run(nt).traces["r"], t_end) / p0, cells * dx


#: Emisor cuadrado enfocado en su eje; longitudes en celdas de k-Wave, de un octavo de onda
DX3 = 1500.0 / F0 / 8
BEAM3 = dict(shape=(118, 72, 72), z_src=4, half=24, focus=80, z_fat=20, z_muscle=52, p0=1e6, t_end=24e-6)


def beam3_scene(fine):
    """Mapas y nodos del caso D con ``fine`` celdas por cada una de k-Wave.

    El nodo ``n`` de k-Wave es el ``fine n`` de la malla fina, así que emisor, bordes y receptores caen en el mismo
    sitio. Las celdas de los bordes del emisor cuentan la mitad: con cualquier ``fine`` mide lo mismo.
    """
    b = BEAM3
    shape = tuple(fine * (n - 1) + 1 for n in b["shape"])
    z = np.arange(shape[0]) / fine
    layer = (z >= b["z_fat"] - 1e-9).astype(int) + (z >= b["z_muscle"] - 1e-9)
    maps = {k: np.broadcast_to(np.choose(layer, [getattr(ACOUSTIC[t], a) for t in KEYS])[:, None, None], shape)
            for k, a in (("rho", "density"), ("c", "c_p"), ("ba", "b_over_a"))}
    middle, half = fine * (b["shape"][1] // 2), fine * b["half"]
    along = np.arange(-half, half + 1)
    edge = np.where(np.abs(along) == half, 0.5, 1.0)
    j, i = np.meshgrid(along, along, indexing="ij")
    weight = np.outer(edge, edge).ravel()
    far = np.sqrt((j / fine) ** 2 + (i / fine) ** 2 + (b["focus"] - b["z_src"]) ** 2).ravel() * DX3
    rings, ring = np.unique(np.round(far, 9), return_inverse=True)  # el retardo sólo depende de la distancia al foco
    source = (np.full(j.size, fine * b["z_src"]), middle + j.ravel(), middle + i.ravel(), weight, ring)
    # Receptores: en el eje, y a lo ancho del foco por un lado y por la diagonal
    rec = [(n, 0, 0) for n in range(12, 113, 4)]
    rec += [(b["focus"], 0, n) for n in range(1, 21)] + [(b["focus"], n, n) for n in range(1, 15)]
    rec = fine * np.array(rec).T + np.array([0, middle, middle])[:, None]
    return maps, source, (rings.max() - rings) / 1500.0, rec


def beam3_wavesim(sign, fine=2):
    maps, (k, j, i, weight, ring), delays, rec = beam3_scene(fine)
    rho, c, ba = (np.pad(maps[k], NPML, mode="edge").astype(np.float32) for k in ("rho", "c", "ba"))
    none = np.zeros((0, *rho.shape), np.float32)
    medium = ElasticMedium3D(rho, c, np.zeros_like(rho), none, none, np.zeros(0), F0, beta=1 + ba / 2)
    solver = ElasticSolver3D(homogeneous_phantom(Grid3D(*rho.shape[::-1], DX3 / fine)), F0, npml=NPML, medium=medium,
                             nonlinear=True)
    nt = int(np.ceil(BEAM3["t_end"] / solver.dt))
    t = solver.time_axis(nt)
    solver.add_source(Source3D(k + NPML, j + NPML, i + NPML, ring, beam3_signals(t, delays, sign), "pressure", weight))
    solver.add_receiver("r", Receiver3D(*(rec + NPML), np.arange(rec.shape[1]), rec.shape[1]))
    res = solver.run(nt)
    return t, res.traces["r"], res.elapsed_s


def beam3_signals(t, delays, sign):
    return sign * BEAM3["p0"] * np.stack([gaussian_pulse(t - d, F0, 0.6) for d in delays])


def beam3_kwave(sign):
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    maps, (k, j, i, weight, ring), delays, rec = beam3_scene(1)
    rho, c, ba = (np.array(maps[key], float) for key in ("rho", "c", "ba"))
    grid = kWaveGrid(Vector(list(rho.shape)), Vector([DX3] * 3))
    dt = 0.15 * DX3 / c.max()
    nt = int(np.ceil(BEAM3["t_end"] / dt))
    grid.setTime(nt, dt)
    t = np.arange(nt) * dt
    source, points = kSource(), np.zeros(rho.shape, bool)
    source.p_mask = np.zeros(rho.shape, bool)
    source.p_mask[k, j, i] = True  # ``beam3_scene`` da las celdas en el orden del mapa, que es el de k-Wave
    source.p = weight[:, None] * beam3_signals(t, delays, sign)[ring]
    points[tuple(rec)] = True
    t0 = time.time()
    out = kspaceFirstOrder(grid, kWaveMedium(sound_speed=c, density=rho, BonA=ba), source, kSensor(mask=points),
                           pml_size=12, pml_inside=False, backend="python", device="cpu", quiet=True, smooth_p0=False,
                           dtype=np.float32)
    where = {cell: n for n, cell in enumerate(sorted(zip(*rec.tolist())))}
    return t, np.asarray(out["p"], float)[[where[cell] for cell in zip(*rec.tolist())]], time.time() - t0


def case_3d(save):
    x_s = shock_distance(5e6, F0, 1000.0, 1500.0, 3.5)
    print("D) Fubini en 3D: agua, 5 MPa, 24 celdas por λ")
    for axis, name in enumerate("zyx"):
        sim, x = plane_wave_harmonics_3d(axis, np.array([0.2, 0.4, 0.6, 0.8]) * x_s, 5e6, 24)
        err = 100 * (sim / [[fubini(n, s) for n in range(1, 5)] for s in x / x_s] - 1)
        print(f"  a lo largo de {name}, a 0.2, 0.4, 0.6 y 0.8 de la distancia de choque: "
              + "; ".join(" ".join(f"{e:+.1f}" for e in row) for row in err) + " % (armónicos 1 a 4)")
    if save:
        ref = beam3_run("k-Wave", beam3_kwave)
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(DATA / "haz3d_kwave.npz", components=ref.astype(np.float32))
    ref = np.load(DATA / "haz3d_kwave.npz")["components"]
    sim = beam3_run("wavesim", beam3_wavesim)
    n_axis = 26
    z = np.arange(12, 113, 4) * DX3 * 1e3
    print(f"  emisor de {2e3 * BEAM3['half'] * DX3:.0f} mm de lado enfocado a "
          f"{1e3 * (BEAM3['focus'] - BEAM3['z_src']) * DX3:.1f} mm; en el eje, de {z[0]:.0f} a {z[-1]:.0f} mm:")
    for k, label in enumerate(("pico +", "pico -", "fundamental", "2.º armónico")):
        err = 100 * (sim[k] / ref[k] - 1)[:n_axis]
        side = 100 * np.abs(sim[k] - ref[k])[n_axis:].max() / ref[k, n_axis:].max()
        print(f"    {label:13s} k-Wave hasta {ref[k].max() / 1e6:.2f} MPa; en el eje, de {err.min():+.1f} a "
              f"{err.max():+.1f} %; a lo ancho del foco, {side:.1f} % del máximo")
    ratio = ref[3, :n_axis] / ref[2, :n_axis]
    print(f"    2.º armónico respecto a la fundamental: hasta el {100 * ratio.max():.0f} %")


def beam3_run(name, code):
    t, plus, el1 = code(1.0)
    _, minus, el2 = code(-1.0)
    print(f"  {name}: {el1 + el2:.0f} s", flush=True)
    return beam_components(t, plus, minus)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", choices=("fubini", "losses", "kwave", "3d", "linear"))
    ap.add_argument("--save", action="store_true", help="ejecuta k-Wave y guarda sus datos")
    args = ap.parse_args()
    if args.case in (None, "fubini"):
        case_fubini()
    if args.case in (None, "losses"):
        case_losses()
    if args.case == "kwave":
        case_kwave(args.save)
    if args.case == "3d":
        case_3d(args.save)
    if args.case == "linear":
        case_linear()


if __name__ == "__main__":
    main()
