"""Validación del chasis de Maxwell en 3D: carcasa hueca, material con pérdidas y antena envuelta.

Uso (desde la raíz del repositorio; necesita Numba):

    python benchmarks/chassis3d_validation.py                  # todo (~2 min en 4 núcleos)
    python benchmarks/chassis3d_validation.py --case carcasa   # hueca frente a maciza (~25 s)
    python benchmarks/chassis3d_validation.py --case capas     # lámina con pérdidas (~1 min)
    python benchmarks/chassis3d_validation.py --case envuelta  # dipolo dentro de una carcasa (~40 s)
    python benchmarks/chassis3d_validation.py --case forma     # cantos redondeados y cilindro (~2 min)

Las tablas de la sección «La carcasa» de ``docs/validacion/microondas3d.md`` salen de aquí.

1. ``carcasa``: un dipolo de media onda a 1 GHz con una caja de metal detrás, maciza y con paredes de 10, 20 y 40 mm.
   Dentro de un conductor perfecto no hay campo, así que por fuera las cuatro tienen que dar lo mismo.
2. ``capas``: onda plana contra una lámina de material con pérdidas de tres profundidades de piel de grueso. El campo
   dentro se compara con la solución exacta de la incidencia normal sobre una capa entre aire y aire.
3. ``envuelta``: el mismo dipolo metido en una carcasa de plástico hueca, al aire, con pérdidas y sin hueco.
4. ``forma``: lo que ocupa un chasis redondeado y uno cilíndrico frente a la cuenta exacta, y lo que le cambian a la
   antena que tienen delante.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wavesim.core.grid3d import Grid3D  # noqa: E402
from wavesim.em.maxwell3d import (C0, EPS0, MU0, Chassis, Dipole, MaxwellSolver3D,  # noqa: E402
                                  PlaneWave, _chassis_cells)
from wavesim.phantoms.limb3d import Phantom3D  # noqa: E402
from wavesim.phantoms.phantom import TISSUE_INDEX  # noqa: E402

F = 1e9
AIR = TISSUE_INDEX["air"]


def _air(nx: int, nz: int, dx: float) -> Phantom3D:
    """Un trozo de aire de ``nx`` por ``nx`` por ``nz`` celdas, centrado en el origen."""
    g = Grid3D(nx, nx, nz, dx, -0.5 * nx * dx, -0.5 * nx * dx, -0.5 * nz * dx)
    return Phantom3D(g, np.full(g.shape, AIR, np.uint8))


def layer_field(deep: np.ndarray, thick: float, eps_r: float, sigma: float, f: float) -> np.ndarray:
    """|E| dentro de una capa de ``thick`` entre aire y aire, con 1 V/m incidente y ``deep`` desde la cara."""
    omega = 2 * np.pi * f
    eps_c = eps_r - 1j * sigma / (omega * EPS0)
    eta0, eta1 = np.sqrt(MU0 / EPS0), np.sqrt(MU0 / (EPS0 * eps_c))
    gamma = 1j * omega * np.sqrt(MU0 * EPS0 * eps_c)
    back = (eta0 - eta1) / (eta0 + eta1) * np.exp(-2 * gamma * thick)  # lo que vuelve de la cara de salida
    front = eta1 * (eta0 + eta1 * np.tanh(gamma * thick)) / (eta1 + eta0 * np.tanh(gamma * thick))
    enters = (1.0 + (front - eta0) / (front + eta0)) / (1.0 + back)
    return np.abs(enters * (np.exp(-gamma * deep) + back * np.exp(gamma * deep)))


def _inside(eps_r: float, sigma: float, f: float) -> tuple[float, float]:
    """``(profundidad de piel, longitud de onda)`` dentro del material, en metros."""
    omega = 2 * np.pi * f
    loss = sigma / (omega * eps_r * EPS0)
    scale = omega * np.sqrt(MU0 * eps_r * EPS0 / 2)
    return 1.0 / (scale * np.sqrt(np.sqrt(1 + loss**2) - 1)), 2 * np.pi / (scale * np.sqrt(np.sqrt(1 + loss**2) + 1))


def case_carcasa() -> None:
    """Caja de metal detrás del dipolo: maciza y con paredes de varios grosores."""
    print("\n## La carcasa hueca de metal, por fuera")
    wave = C0 / F
    dx = 0.01
    n = int(round(2.7 * wave / dx))
    ph = _air(n, n, dx)
    box = (1.5 * wave, 1.5 * wave, 0.6 * wave)
    at = (0.0, 0.0, -0.125 * wave - 0.5 * 0.6 * wave)  # la cara de delante, a un octavo de onda del dipolo
    print("\n| Pared | Resistencia | Reactancia | Potencia de entrada |")
    print("|---|---|---|---|")
    for wall in (None, 0.01, 0.02, 0.04):
        out = MaxwellSolver3D(ph, F).run(Dipole((0.0, 0.0, 0.0), 0.5 * wave, axis=0), tol=2e-3, max_periods=60,
                                        chassis=Chassis(at, box, wall=wall))
        name = "maciza" if wall is None else f"{wall * 1e3:.0f} mm"
        print(f"| {name} | {out.impedance.real:.1f} Ω | {out.impedance.imag:+.1f} Ω | "
              f"{1e3 * out.input_power:.3f} mW |")
    print(f"\nDipolo de {0.5 * wave * 1e3:.0f} mm a 1 GHz, celdas de {dx * 1e3:.0f} mm, caja de "
          f"{box[0] * 1e3:.0f} x {box[1] * 1e3:.0f} x {box[2] * 1e3:.0f} mm a un octavo de onda.")


def case_capas(quick: bool = False) -> None:
    """Lámina de material con pérdidas frente a la solución exacta de tres capas."""
    print("\n## El material con pérdidas, frente a las tres capas")
    wave = C0 / F
    for eps_r, sigma in ((4.0, 0.5), (10.0, 1.0)):
        for dx in ((0.006,) if quick else (0.006, 0.004)):
            skin, short = _inside(eps_r, sigma, F)
            thick = dx * round(3.0 * skin / dx)
            nx, nz = int(round(1.8 * wave / dx)), int(round((thick + 1.6 * wave) / dx))
            ph = _air(nx, nz, dx)
            box = Chassis((0.0, 0.0, 0.0), (1.5 * wave, 1.5 * wave, thick), permittivity=eps_r, conductivity=sigma)
            solver = MaxwellSolver3D(ph, F)
            t0 = time.perf_counter()
            out = solver.run(PlaneWave((0, 0, 1), (1, 0, 0)), tol=1e-3, max_periods=60, chassis=box)
            middle = (out.edges.shape[2] // 2, out.edges.shape[3] // 2)
            line = np.abs(out.edges[0][:, middle[0], middle[1]])
            # La cara de entrada, de los coeficientes: el redondeo de la caja la deja a un lado o a otro
            coef = solver.b[0][solver.pad:solver.pad + ph.grid.shape[0] + 1, solver.pad + middle[0],
                               solver.pad + middle[1]]
            face = int(np.nonzero(~np.isclose(coef * EPS0 / solver.dt * dx, 1.0, atol=1e-3))[0][0])
            deep = dx * (np.arange(line.size) - face)
            print(f"\nPermitividad {eps_r:.0f}, {sigma:.1f} S/m: onda de {1e3 * short:.0f} mm dentro, piel de "
                  f"{1e3 * skin:.0f} mm, lámina de {1e3 * thick:.0f} mm; celdas de {1e3 * dx:.0f} mm "
                  f"({time.perf_counter() - t0:.0f} s)")
            print("\n| Profundidad | Teoría | Medido | Diferencia |")
            print("|---|---|---|---|")
            step = max(int(round(0.25 * skin / dx)), 1)
            for k in range(face + step, face + int(thick / dx), step):
                want = float(layer_field(np.array([deep[k]]), thick, eps_r, sigma, F)[0])
                print(f"| {1e3 * deep[k]:.0f} mm ({deep[k] / skin:.2f} pieles) | {want:.3f} V/m | {line[k]:.3f} V/m | "
                      f"{100 * (line[k] / want - 1):+.0f} % |")


def case_envuelta() -> None:
    """El dipolo dentro de una carcasa de plástico."""
    print("\n## La antena dentro de la carcasa")
    wave = C0 / F
    dx = 0.005
    n = int(round(1.6 * wave / dx))
    ph = _air(n, n, dx)
    shell = (0.62 * wave, 0.2 * wave, 0.2 * wave)
    cases = (("al aire", None),
             ("carcasa de plástico", Chassis((0.0, 0.0, 0.0), shell, wall=dx, permittivity=3.0)),
             ("carcasa con pérdidas", Chassis((0.0, 0.0, 0.0), shell, wall=dx, permittivity=3.0, conductivity=0.2)),
             ("tapa delante", Chassis((0.0, 0.0, -0.1 * wave - dx), (shell[0], shell[1], 2 * dx),
                                      permittivity=3.0)))
    print("\n| Caso | Resistencia | Reactancia | Potencia de entrada |")
    print("|---|---|---|---|")
    for name, box in cases:
        out = MaxwellSolver3D(ph, F).run(Dipole((0.0, 0.0, 0.0), 0.5 * wave, axis=0), tol=2e-3, max_periods=80,
                                        chassis=box)
        print(f"| {name} | {out.impedance.real:.1f} Ω | {out.impedance.imag:+.1f} Ω | "
              f"{1e3 * out.input_power:.3f} mW |")
    print(f"\nDipolo de {0.5 * wave * 1e3:.0f} mm a 1 GHz dentro de una caja de {shell[0] * 1e3:.0f} x "
          f"{shell[1] * 1e3:.0f} x {shell[2] * 1e3:.0f} mm con pared de {dx * 1e3:.0f} mm, celdas de "
          f"{dx * 1e3:.0f} mm.")


def case_forma() -> None:
    """Chasis con forma: lo que ocupa frente a la cuenta exacta, y lo que cambia en la antena."""
    print("\n## El chasis con forma")
    side = (0.1, 0.05, 0.03)
    corner = 0.012
    print("\n| Celda | Redondeado medido | Redondeado exacto | Cilindro medido | Cilindro exacto |")
    print("|---|---|---|---|---|")
    for dx in (0.008, 0.004, 0.002, 0.001):
        counts = tuple(int(round(s / dx)) for s in side)
        real = tuple(n * dx for n in counts)  # los lados que caben en celdas enteras
        rounded = _chassis_cells(counts, "rounded", corner / dx, 0).sum() * dx**3
        cylinder = _chassis_cells(counts, "cylinder", 0.0, 0).sum() * dx**3
        want_round = (real[0] * real[1] - (4.0 - np.pi) * corner**2) * real[2]
        want_cyl = 0.25 * np.pi * real[1] * real[2] * real[0]
        print(f"| {1e3 * dx:.0f} mm | {1e6 * rounded:.2f} cm³ ({100 * (rounded / want_round - 1):+.1f} %) | "
              f"{1e6 * want_round:.2f} cm³ | {1e6 * cylinder:.2f} cm³ "
              f"({100 * (cylinder / want_cyl - 1):+.1f} %) | {1e6 * want_cyl:.2f} cm³ |")
    print(f"\nCaja de {1e3 * side[0]:.0f} x {1e3 * side[1]:.0f} x {1e3 * side[2]:.0f} mm con cantos de "
          f"{1e3 * corner:.0f} mm.")

    wave = C0 / F
    dx = 0.005
    n = int(round(1.8 * wave / dx))
    ph = _air(n, n, dx)
    box = (0.5 * wave, 0.25 * wave, 0.08 * wave)
    deep = -0.1 * wave - 0.5 * box[2]
    at = (0.0, 0.0, deep)
    arm = 0.5 * box[1] - 0.02  # el dipolo, a lo largo del borde del chasis, como la antena de un móvil
    shapes = (("caja", "box", 0.0, None), ("cantos de 10 mm", "rounded", 0.01, None),
              ("cantos de 20 mm", "rounded", 0.02, None), ("cantos de 36 mm", "rounded", 0.036, None),
              ("cilindro", "cylinder", 0.0, None), ("cantos de 20 mm, hueco", "rounded", 0.02, 0.02))
    print("\n| Chasis | Resistencia | Reactancia | Potencia de entrada | Sombra |")
    print("|---|---|---|---|---|")
    for name, shape, corner, wall in shapes:
        solver = MaxwellSolver3D(ph, F)
        out = solver.run(Dipole((0.0, arm, 0.0), 0.5 * wave, axis=0), tol=2e-3, max_periods=60,
                         chassis=Chassis(at, box, wall=wall, shape=shape, corner=corner))
        plane = int(round((deep - 0.5 * box[2] - 0.25 * wave - ph.grid.z0) / dx))  # a un cuarto de onda por detrás
        shade = float(np.sqrt(np.mean(np.abs(out.edges[:, plane]) ** 2)))
        print(f"| {name} | {out.impedance.real:.1f} Ω | {out.impedance.imag:+.1f} Ω | "
              f"{1e3 * out.input_power:.3f} mW | {1e3 * shade:.2f} mV/m |")
    print(f"\nDipolo de {0.5 * wave * 1e3:.0f} mm a 1 GHz pegado al borde, celdas de {dx * 1e3:.0f} mm, chasis de "
          f"{box[0] * 1e3:.0f} x {box[1] * 1e3:.0f} x {box[2] * 1e3:.0f} mm a un décimo de onda. La sombra es el "
          f"campo medio en el plano que queda un cuarto de onda por detrás, con 1 V en la fuente.")


CASES = {"carcasa": case_carcasa, "capas": case_capas, "envuelta": case_envuelta,
         "forma": case_forma}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", choices=list(CASES) + ["all"], default="all")
    ap.add_argument("--quick", action="store_true", help="las capas, sólo con la malla gruesa")
    args = ap.parse_args()
    for name, run in CASES.items():
        if args.case in (name, "all"):
            run(args.quick) if name == "capas" else run()


if __name__ == "__main__":
    main()
