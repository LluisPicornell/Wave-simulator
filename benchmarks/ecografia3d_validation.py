"""Ecografía en volumen frente a la teoría: la mancha de un punto, y el nivel y la ley de frecuencia del moteado.

Uso (desde la raíz; con 4 núcleos y Numba, ~7 min el punto y ~15 min el moteado):

    python benchmarks/ecografia3d_validation.py --parte punto
    python benchmarks/ecografia3d_validation.py --parte moteado [--semillas 6]

1. ``punto``: una celda más densa en agua, a 11 mm de una sonda de 32 x 24 elementos a 1.5 MHz. Dónde sale y cuánto mide
   a -6 dB de amplitud, frente a la imagen de un punto ideal: los mismos retardos sobre ecos calculados a mano, el pulso
   derivado dos veces (un punto pequeño dispersa con f²) y retrasado lo que tarda en ir y volver.
2. ``moteado``: coeficiente de retrodispersión de un líquido con la densidad de cada celda al azar, medido como en el
   laboratorio, por comparación con un objeto conocido (aquí un punto a la misma profundidad), frente al de Born
   (``backscatter_coefficient``), y estadística de la envolvente, que en un moteado desarrollado tiene una media de 1.91
   desviaciones. Después, con qué potencia de la frecuencia crece lo que oyen los canales cuando el líquido dispersa
   como un tejido: el cociente con los ecos de celdas independientes, que crecen con f⁴, entre 1 y 2 MHz.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wavesim.core.grid3d import Grid3D  # noqa: E402
from wavesim.core.signals import gaussian_pulse  # noqa: E402
from wavesim.phantoms.limb3d import homogeneous_phantom  # noqa: E402
from wavesim.ultrasound import matrix  # noqa: E402
from wavesim.ultrasound.elastic3d import elastic_medium_3d  # noqa: E402
from wavesim.ultrasound.matrix import (Emission, MatrixArray, beamform, image_grid, simulate_volume,  # noqa: E402
                                       speckle_density)
from wavesim.ultrasound.medium import SCATTER_EXPONENT, SCATTER_STRENGTH  # noqa: E402

F0, C0, NPML = 1.5e6, 1500.0, 16


def tank(array: MatrixArray, depth: float, per_wave: float, margin: float = 1.5e-3):
    """Cubeta de agua sin pérdidas delante de la sonda, y su medio."""
    dx = 1540.0 / F0 / per_wave
    nx, ny = (2 * int((0.5 * side + margin) / dx + NPML) for side in array.size)
    g = Grid3D(nx, ny, int(depth / dx) + 2 * NPML + 4, dx, -0.5 * (nx - 1) * dx, -0.5 * (ny - 1) * dx, -(NPML + 3) * dx)
    ph = homogeneous_phantom(g)
    return ph, elastic_medium_3d(ph, F0, 0, False)


def width(profile: np.ndarray, step: float) -> float:
    """Anchura (m) a la mitad del máximo, interpolando entre muestras."""
    top = int(np.argmax(profile))
    ends = []
    for way in (-1, 1):
        n = top
        while profile[n + way] > 0.5 * profile[top]:
            n += way
        ends.append(n - top + way * (profile[n] - 0.5 * profile[top]) / (profile[n] - profile[n + way]))
    return (ends[1] - ends[0]) * step


def ideal_echoes(array: MatrixArray, emission: Emission, at: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Ecos de un punto que dispersa con f² en todas las direcciones por igual.

    Una onda plana o divergente le llega entera; con foco, suma de lo que emite cada elemento.
    """
    x, y = np.meshgrid(array.x, array.y)
    back = np.sqrt((x - at[0]) ** 2 + (y - at[1]) ** 2 + at[2] ** 2)
    way = emission.path(*at) - emission.path(x, y, 0.0)[emission.active(x, y)].min() + back
    if emission.focus is None:
        pulse = gaussian_pulse(t - way[..., None] / C0, F0, array.bandwidth)
    else:
        there = emission.start(array) + back
        pulse = sum(gaussian_pulse(t - (d + back[..., None]) / C0, F0, array.bandwidth) / s
                    for d, s in zip(there.ravel(), back.ravel()))
    return np.gradient(np.gradient(pulse, axis=-1), axis=-1) / back[..., None]


def point() -> None:
    array = MatrixArray((32, 24), 0.5 * 1540.0 / F0, f0=F0)
    ph, medium = tank(array, 14e-3, 8)
    g = ph.grid
    k, j, i = g.index_of(1.0e-3, -0.7e-3, 11e-3)
    at = np.array([g.x[i], g.y[j], g.z[k]])
    rho = medium.rho.copy()
    rho[k, j, i] *= 2
    five = tuple(Emission(a) for a in ((0, 0), (-8, 0), (8, 0), (0, -8), (0, 8)))
    h = 0.05e-3
    lines = [Grid3D(161, 1, 1, h, at[0] - 80 * h, at[1], at[2]), Grid3D(1, 161, 1, h, at[0], at[1] - 80 * h, at[2]),
             Grid3D(1, 1, 81, h, at[0], at[1], at[2] - 40 * h)]
    steps = [(np.arange(4) - 1.5) * side / 4 for side in array.size]
    corners = tuple(Emission(source=0.5 * array.pitch, center=(u, v), aperture=array.pitch)
                    for u in steps[0] for v in steps[1])
    print("| Emisión | Formador | Error de posición (mm) | Anchura en x, y, z (mm) | De un punto ideal (mm) |")
    print("|---|---|---|---|---|")
    for name, emissions in (("plana", (Emission(),)), ("plana a 15°", (Emission((15.0, 0.0)),)),
                            ("cinco planas (0, ±8°)", five), ("divergente desde 12 mm", (Emission(source=12e-3),)),
                            ("con foco en el punto", (Emission(focus=tuple(at)),)),
                            ("con foco 3 mm más hondo", (Emission(focus=(at[0], at[1], at[2] + 3e-3)),)),
                            ("sintética, 4 × 4", corners)):
        # Se resta la imagen sin el punto: lo que queda de la onda emitida es más débil, pero no nulo
        scans = [simulate_volume(ph, array, emissions, image_grid(array, 12e-3, C0), C0, NPML, medium=m,
                                 tgc_db_per_cm=0.0) for m in (replace(medium, rho=rho), medium)]
        rf, t = [a - b for a, b in zip(scans[0].rf, scans[1].rf)], scans[0].t
        ideal = [ideal_echoes(array, e, at, t) for e in emissions]
        for method in ("das", "cf", "dmas") if name == "plana" else ("das",):
            seen, best = ([np.abs(beamform(r, t, array, emissions, line, C0, method=method, lead=lead)).ravel()
                           for line in lines] for r, lead in ((rf, 0.5 * g.dx), (ideal, 0.0)))
            off = [h * (int(np.argmax(p)) - p.size // 2) for p in seen]
            print(f"| {name} | {method} | {1e3 * np.abs(off).max():.2f} | "
                  f"{' / '.join(f'{1e3 * width(p, h):.2f}' for p in seen)} | "
                  f"{' / '.join(f'{1e3 * width(p, h):.2f}' for p in best)} |")


def speckle(seeds: int, strength: float = 0.025) -> None:
    array = MatrixArray((24, 24), 0.5 * 1540.0 / F0, f0=F0)
    SCATTER_STRENGTH["water"], SCATTER_EXPONENT["water"] = strength, 4.0  # agua con moteado de celdas independientes
    depths, change = (8e-3, 10e-3, 12e-3), 0.2
    print("| Celdas por onda | Medido / Born | Media / desviación de la envolvente |")
    print("|---|---|---|")
    for per_wave in (8, 11):
        ph, medium = tank(array, 17e-3, per_wave)
        g, image = ph.grid, image_grid(array, 14e-3, C0)
        k, cell, voxel = 2 * np.pi * F0 / C0, g.dx**3, image.dx**3

        def scan(m):
            return simulate_volume(ph, array, image=image, c0=C0, npml=NPML, medium=m, tgc_db_per_cm=0.0).iq

        empty, known = scan(medium), []
        for z in depths:  # lo que da un punto del que se sabe cuánto dispersa
            at = g.index_of(0, 0, z)
            rho = medium.rho.copy()
            rho[at] *= 1 + change
            contrast = 0.5 * (np.cos(k * g.dx) * change / (1 + change / 2) + change / (1 + change))
            spot = np.abs(scan(replace(medium, rho=rho)) - empty)[np.abs(image.z - g.z[at[0]]) < 4e-3]
            known.append((spot**2).sum() * voxel / (2 * contrast * k**2 * cell / (4 * np.pi)) ** 2)
        side, ratio, snr = np.abs(image.x) < 3.2e-3, [], []
        born = matrix.backscatter_coefficient("water", F0)
        for seed in range(seeds):
            noise = scan(speckle_density(ph, medium, 1.0, np.random.default_rng(seed))) - empty
            parts = [np.abs(noise[np.ix_(np.abs(image.z - z) < 1e-3, side, side)]) for z in depths]
            ratio.append(np.mean([(p**2).mean() / q / born for p, q in zip(parts, known)]))
            snr.append(np.mean([p.mean() / p.std() for p in parts]))
        print(f"| {per_wave} | {np.mean(ratio):.3f} ± {np.std(ratio) / np.sqrt(seeds):.3f} | {np.mean(snr):.2f} |")


def growth(seeds: int, strength: float = 0.025) -> None:
    array = MatrixArray((24, 24), 0.5 * 1540.0 / F0, f0=F0)
    ph, medium = tank(array, 17e-3, 8)
    SCATTER_STRENGTH["water"] = strength

    def channels(m):
        s = simulate_volume(ph, array, c0=C0, npml=NPML, medium=m, tgc_db_per_cm=0.0)
        return s.rf[0], s.t[1] - s.t[0]

    def power(exponent):
        SCATTER_EXPONENT["water"] = exponent
        total = 0.0
        for seed in range(seeds):
            rf = channels(speckle_density(ph, medium, 1.0, np.random.default_rng(seed)))[0] - empty
            total = total + (np.abs(np.fft.rfft(rf, axis=-1)) ** 2).sum(axis=(0, 1))
        return total

    empty, dt = channels(medium)
    f = np.fft.rfftfreq(empty.shape[-1], dt)
    band = (f > 1e6) & (f < 2e6)
    reference = power(4.0)
    print("| Exponente pedido | En los ecos |")
    print("|---|---|")
    for tissue in ("liver", "fat"):
        asked = SCATTER_EXPONENT[tissue]
        slope = np.polyfit(np.log(f[band]), np.log(power(asked) / reference)[band], 1)[0]
        print(f"| {asked} | {4.0 + slope:.2f} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parte", choices=("punto", "moteado"), required=True)
    ap.add_argument("--semillas", type=int, default=6)
    args = ap.parse_args()
    if args.parte == "punto":
        point()
    else:
        speckle(args.semillas)
        growth(max(args.semillas // 3, 1))


if __name__ == "__main__":
    main()
