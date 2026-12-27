"""Comparación cruzada del FDTD de Maxwell en 3D con gprMax: un dipolo delante de un maniquí plano.

Uso (desde la raíz; gprMax en un entorno aparte, como en ``cross_maxwell.py``):

    python -m venv venv_gprmax && venv_gprmax/bin/pip install gprMax==4.0.1
    python benchmarks/cross_maxwell3d.py --gprmax-python venv_gprmax/bin/python   # ~1 min
    python benchmarks/cross_maxwell3d.py                                          # con los datos de gprMax guardados

El montaje es el que usan las normas para comprobar un equipo de medir SAR: un dipolo de media onda paralelo a una
cubeta de paredes finas con un líquido que imita a los tejidos de la cabeza. Se compara ``|E|²`` en el líquido, a lo
largo de la perpendicular que sale del hueco del dipolo, por cada vatio que entrega la antena, y la impedancia de ésta.

Los dos códigos resuelven la misma malla de Yee: la permitividad de cada arista es la media de las cuatro celdas que la
tocan (``y``, *dielectric smoothing*, en gprMax), el hilo son aristas de metal perfecto y la fuente, 50 Ω en una arista.
Lo que cambia es todo lo demás: gprMax emite un pulso y saca la amplitud con una transformada de Fourier; wavesim, una
senoide hasta el régimen estacionario. Los datos de gprMax están en ``benchmarks/data/cross_maxwell3d/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cross_maxwell import GprMax, dft  # noqa: E402
from wavesim.core.grid3d import Grid3D  # noqa: E402
from wavesim.em.maxwell3d import C0, EPS0, Dipole, MaxwellSolver3D, tissue_permittivities  # noqa: E402
from wavesim.phantoms.limb3d import Phantom3D  # noqa: E402
from wavesim.phantoms.phantom import TISSUE_INDEX  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "cross_maxwell3d"
AIR, SHELL, LIQUID = (TISSUE_INDEX[k] for k in ("air", "cortical_bone", "muscle"))
SHELL_EPS = 3.7
#: MHz: permitividad y conductividad del líquido, longitud del dipolo, distancia al líquido y lado de las celdas (m)
CASES = {900: (41.5, 0.97, 0.149, 0.015, 0.005), 2450: (39.2, 1.80, 0.0515, 0.010, 0.002)}
PROBES = np.arange(1, 16, 2)  # celdas dentro del líquido


def setup(mhz: int) -> tuple[Phantom3D, Dipole, np.ndarray, int]:
    """Maniquí, antena, permitividades y número de celdas de aire y pared delante del líquido."""
    eps, sigma, length, gap, dx = CASES[mhz]
    f = 1e6 * mhz
    n = int(round(0.7 * C0 / f / dx)) // 2 * 2 + 1
    deep, wall = int(round(min(0.1, 0.45 * C0 / f) / dx)), max(int(round(0.002 / dx)), 1)
    wire = int(round(gap / dx))
    front = wire + 3
    labels = np.full((front + deep, n, n), AIR, np.uint8)
    labels[front - wall:], labels[front:] = SHELL, LIQUID
    p = tissue_permittivities(f)
    p[LIQUID], p[SHELL] = eps - 1j * sigma / (2 * np.pi * f * EPS0), SHELL_EPS
    g = Grid3D(n, n, front + deep, dx, 0.0, 0.0, 0.0)
    # el hilo va por una línea de vértices, a ``wire`` celdas del líquido
    center = (g.x[n // 2], g.y[n // 2] - dx / 2, (front - wire - 0.5) * dx)
    return Phantom3D(g, labels), Dipole(center, length, 0), p, front


def run_wavesim(mhz: int, tol: float = 5e-4) -> tuple[np.ndarray, complex]:
    """``|E|²`` por vatio en las sondas, y la impedancia de la antena."""
    ph, antenna, p, front = setup(mhz)
    r = MaxwellSolver3D(ph, 1e6 * mhz, permittivity=p).run(antenna, tol=tol)
    middle = ph.grid.nx // 2
    return np.abs(r.edges[0][front + PROBES, middle, middle]) ** 2 / r.input_power, r.impedance


def run_gprmax(gp: GprMax, mhz: int, pad: int = 18) -> tuple[np.ndarray, complex]:
    """Lo mismo con gprMax, en una malla del mismo tamaño (``pad``: aire y capa absorbente por cada lado)."""
    ph, antenna, _, front = setup(mhz)
    eps, sigma, length, gap, dx = CASES[mhz]
    f, (nz, ny, nx) = 1e6 * mhz, ph.grid.shape
    wall, arm = int(np.sum(ph.labels[:, 0, 0] == SHELL)), max(int(round(0.5 * (length / dx - 1.0))), 1)
    k, j, i = pad + front - int(round(gap / dx)), pad + ny // 2, pad + nx // 2

    def at(*cells: int) -> str:
        return " ".join(f"{c * dx:.9g}" for c in cells)

    def box(lo: int, hi: int, name: str) -> str:
        return f"#box: {at(pad, pad, pad + lo)} {at(pad + nx, pad + ny, pad + hi)} {name} y"

    fc = 0.7 * f  # el pulso, más grave: así la malla sirve también para sus agudos
    deck = [f"#domain: {at(nx + 2 * pad, ny + 2 * pad, nz + 2 * pad)}", f"#dx_dy_dz: {at(1, 1, 1)}",
            f"#time_window: {20 / f:.6g}", "#pml_cells: 10", "#omp_threads: 4",
            f"#material: {eps} {sigma} 1 0 liquido", f"#material: {SHELL_EPS} 0 1 0 pared",
            f"#waveform: gaussiandotnorm 1 {fc:.9g} pulso",
            box(front - wall, front, "pared"), box(front, nz, "liquido"),
            f"#edge: {at(i - arm, j, k)} {at(i, j, k)} pec", f"#edge: {at(i + 1, j, k)} {at(i + 1 + arm, j, k)} pec",
            f"#voltage_source: x {at(i, j, k)} 50 pulso"]
    # gprMax numera los receptores por orden: el primero, en el hueco
    deck += [f"#rx: {at(i, j, height)} r Ex" for height in (k, *(pad + front + PROBES))]
    d, _ = gp.run(f"plano{mhz}", "\n".join(deck) + "\n", threads=4)
    dt, t = float(d["dt"]), np.arange(d["rx1_Ex"].size) * float(d["dt"])
    # El pulso de gprMax: derivada de una gaussiana, normalizada a 1
    rate, delay = 2 * np.pi**2 * fc**2, 1 / fc
    pulse = -np.sqrt(2 * np.e * rate) * (t - delay) * np.exp(-rate * (t - delay) ** 2)
    volts, source = -dft(d["rx1_Ex"], dt, f)[0] * dx, dft(pulse, dt, f)[0]
    current = (source - volts) / 50.0
    power = 0.5 * (volts * np.conj(current)).real
    field = np.array([dft(d[f"rx{2 + n}_Ex"], dt, f)[0] for n in range(PROBES.size)])
    return np.abs(field) ** 2 / power, volts / current


def reference(mhz: int) -> tuple[np.ndarray, complex]:
    with np.load(DATA / "gprmax.npz") as d:
        return d[f"field_{mhz}"], complex(d[f"impedance_{mhz}"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gprmax-python", help="intérprete del entorno de gprMax: vuelve a generar sus datos")
    args = ap.parse_args()
    if args.gprmax_python:
        gp, out = GprMax(args.gprmax_python), {}
        for mhz in CASES:
            out[f"field_{mhz}"], out[f"impedance_{mhz}"] = run_gprmax(gp, mhz)
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(DATA / "gprmax.npz", **out)
    for mhz, (*_, dx) in CASES.items():
        (theirs, z1), (mine, z2) = reference(mhz), run_wavesim(mhz)
        print(f"\n### {mhz} MHz, celdas de {1e3 * dx:g} mm\n\n| profundidad (mm) | gprMax (V²/m² por W) | wavesim | "
              "diferencia |\n|---|---|---|---|")
        for q, a, b in zip(PROBES, theirs, mine):
            print(f"| {1e3 * dx * q:g} | {a:.0f} | {b:.0f} | {100 * (b / a - 1):+.2f} % |")
        print(f"\nimpedancia: gprMax {z1:.1f} Ω, wavesim {z2:.1f} Ω")


if __name__ == "__main__":
    main()
