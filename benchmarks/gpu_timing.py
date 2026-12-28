"""Cuánto acelera la tarjeta gráfica: cada cálculo con OpenCL, en el procesador y en la tarjeta, con la diferencia.

Uso (hace falta ``pip install "wavesim[gpu]"`` y el controlador OpenCL de la tarjeta):

    python benchmarks/gpu_timing.py                  # todos los cálculos con tamaños medios, ~2 min
    python benchmarks/gpu_timing.py --size large     # mallas más grandes: donde una tarjeta de verdad gana
    python benchmarks/gpu_timing.py --only ecografia dosis
    WAVESIM_GPU=RTX python benchmarks/gpu_timing.py  # elige la tarjeta (ver ``wavesim.core.gpu.devices()``)

Imprime una tabla en Markdown. Los tiempos del procesador (Numba) usan todos los hilos; el de la tarjeta excluye
la primera llamada, que compila los núcleos. «Millones/s» son celdas·paso en ultrasonido, celdas·proyección en el
haz cónico e historias en la dosis (cuya diferencia es la de la dosis total): sirve para comparar tarjetas entre sí.
**No se ha ejecutado en una tarjeta de verdad**: con pocl, que corre OpenCL en el procesador, sólo sirve para comprobar
que el script funciona (``docs/validacion/gpu.md``).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from wavesim.core import gpu
from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.em import conebeam as cb
from wavesim.particles import Beam, simulate_dose
from wavesim.phantoms import TISSUE_INDEX, Phantom
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.ultrasound import ElasticSolver
from wavesim.ultrasound.elastic3d import ElasticSolver3D, Source3D
from wavesim.ultrasound.elastic_fdtd import Source

SIZES = {"small": 0.5, "medium": 1.0, "large": 2.0}


def timed(fn, repeat: int = 2):
    """El resultado y el mejor tiempo de ``repeat`` llamadas (la primera, ya compilada, se descarta)."""
    out = fn()
    best = np.inf
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return out, best


def tube(n, dx):
    """Tubo de cortical con médula en agua, a lo largo de x."""
    g = Grid3D(n, n, n, dx, 0.0, -0.5 * (n - 1) * dx, -0.5 * (n - 1) * dx)
    r = np.hypot(g.y[:, None], g.z[:, None, None])
    labels = np.full(g.shape, TISSUE_INDEX["water"], np.uint8)
    labels[np.broadcast_to(r <= 0.2 * n * dx, g.shape)] = TISSUE_INDEX["cortical_bone"]
    labels[np.broadcast_to(r <= 0.1 * n * dx, g.shape)] = TISSUE_INDEX["marrow"]
    return Phantom3D(g, labels, meta={"bone_axis": "x"})


def case_elastic3d(scale):
    n, nt = int(96 * scale ** (1 / 3)), 200
    phantom = tube(n, 0.3e-3)

    def run(backend):
        solver = ElasticSolver3D(phantom, 0.8e6, npml=8, backend=backend)
        t = solver.time_axis(nt)
        signal = np.sin(2 * np.pi * 0.8e6 * t) * np.exp(-(((t - 2e-6) / 8e-7) ** 2))
        k = phantom.grid.nz // 2
        solver.add_source(Source3D(np.array([k]), np.array([k]), np.array([8]), np.array([0]), signal[None]))
        solver.run(nt, track_peak=False)
        return solver.vx.copy()

    return f"ecografia 3D, {n}³ celdas, {nt} pasos", n**3 * nt, run


def case_elastic2d(scale):
    """Una emisión de una ecografía 2D (modo B), que se repite una vez por ángulo o línea."""
    nz, nx, nt = int(400 * scale**0.5), int(600 * scale**0.5), 800
    g = Grid2D(nx, nz, 0.1e-3, -0.5 * nx * 0.1e-3, 0.0)
    labels = np.full(g.shape, TISSUE_INDEX["muscle"], np.int16)
    labels[nz // 2:nz // 2 + 12] = TISSUE_INDEX["cortical_bone"]

    def run(backend):
        solver = ElasticSolver(Phantom(g, labels), 5e6, npml=20, backend=backend)
        t = solver.time_axis(nt)
        signal = np.sin(2 * np.pi * 5e6 * t) * np.exp(-(((t - 0.5e-6) / 2e-7) ** 2))
        solver.add_source(Source(np.full(32, 8), np.arange(32) + nx // 2 - 16, np.zeros(32, int), signal[None]))
        solver.run(nt, track_peak=False)
        return solver.vz.copy()

    return f"ecografia 2D (B-mode), {nx}×{nz} celdas, {nt} pasos", nx * nz * nt, run


def case_cone(scale):
    n = int(96 * scale ** (1 / 3))
    phantom = tube(n, 0.6e-3)
    geometry = cb.ConeGeometry.covering(phantom.grid, 0.2, 0.3, "x")
    maps = np.stack([phantom.labels, phantom.labels > 3]).astype(np.float32)
    angles = list(np.arange(0, 360, 4.0))

    def run(backend):
        projections = cb.cone_project(maps, phantom.grid, geometry, angles, "x", backend=backend)
        return cb.fdk(projections[0], angles, geometry, phantom.grid, "x", backend=backend)

    return f"TAC de haz cónico, {n}³ celdas, {len(angles)} proyecciones", n**3 * len(angles), run


def case_dose(scale):
    phantom = tube(int(40 * scale ** (1 / 3)), 1e-3)
    count = int(1e6 * scale)
    beam = Beam(1.0, (0.0135, 0.0, 0.0), field=0.01)

    def run(backend):  # la dosis total: punto a punto, el ruido estadístico de la tarjeta (float32) pesa más
        return np.array([simulate_dose(phantom, beam, count, backend=backend).dose.sum()])

    return f"dosis de fotones, {count:.1e} historias", count, run


CASES = {"ecografia3d": case_elastic3d, "ecografia2d": case_elastic2d, "cono": case_cone, "dosis": case_dose}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=SIZES, default="medium")
    ap.add_argument("--only", nargs="*", choices=CASES)
    args = ap.parse_args()
    if not gpu.available():
        raise SystemExit("No hay GPU con OpenCL: instala `pip install \"wavesim[gpu]\"` y el controlador de la "
                         "tarjeta.")
    device = gpu.gpu().device
    print(f"Dispositivo: {device.name} ({device.platform.name}), memoria {device.global_mem_size / 2**30:.1f} GiB\n")
    print("| cálculo | procesador | tarjeta | aceleración | millones/s en la tarjeta | diferencia máxima / máximo |")
    print("|---|---|---|---|---|---|")
    for name in args.only or CASES:
        label, work, run = CASES[name](SIZES[args.size])
        cpu, t_cpu = timed(lambda: run("auto"))
        card, t_gpu = timed(lambda: run("gpu"))
        diff = float(np.abs(np.asarray(card) - np.asarray(cpu)).max() / max(np.abs(cpu).max(), 1e-30))
        print(f"| {label} | {t_cpu:.2f} s | {t_gpu:.2f} s | ×{t_cpu / t_gpu:.1f} | {work / t_gpu / 1e6:.3g} | "
              f"{diff:.1e} |")


if __name__ == "__main__":
    main()
