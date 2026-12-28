"""Cuña y colimador multiláminas en un cubo de agua, medidos como se miden en un acelerador.

Uso: python benchmarks/cuna_laminas.py [celda en mm] [partículas]        # por defecto 5 mm y 8 millones

El ángulo sale de dos rectas ajustadas a la dosis, así que lo mueve el ruido del Monte Carlo: con ocho millones de
fotones, el campo sin cuña, que no está inclinado, sale entre -1 y +1 grado.

De la cuña salen las dos magnitudes con las que se la pide en la clínica: el **ángulo de cuña**, la inclinación de las
líneas de isodosis a 10 cm de profundidad, y el **factor de cuña**, lo que baja la dosis en el eje respecto al mismo haz
sin ella. Una cuña clínica va de 15 a 60 grados con factores de 0.75 a 0.35 (Khan, *The Physics of Radiation Therapy*).

De las láminas salen la penumbra del borde (la anchura del 80 al 20 % de la dosis, de 6 a 9 mm a esa profundidad en un
acelerador real) y lo que pasa por donde están cerradas.
"""

import sys

import numpy as np

from wavesim.core.grid3d import Grid3D
from wavesim.particles import Beam, conform, linac_spectrum, simulate_dose
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX

SIDE = 0.3  #: lado del cubo de agua (m)
DEEP = 0.1  #: profundidad del isocentro, donde se miden el ángulo y el factor (m)
FIELD = (0.1, 0.1)  #: campo en el isocentro (m)
HISTORIES = 8e6
TILT = 35.0  #: cuánto se gira el blanco de las láminas dentro del campo (grados)


def water(dx: float) -> Phantom3D:
    """Cubo de agua con el isocentro en su centro y la cara de entrada en z = 0."""
    n = int(round(SIDE / dx))
    grid = Grid3D(n, n, n, dx, -0.5 * (n - 1) * dx, -0.5 * (n - 1) * dx, 0.5 * dx)  # el eje, por el centro de celdas
    return Phantom3D(grid, np.full((n, n, n), TISSUE_INDEX["water"], np.uint8))


def beam(phantom: Phantom3D, field=FIELD, **extra) -> Beam:
    return Beam(linac_spectrum(6), (0.0, 0.0, DEEP), (0.0, 0.0, 1.0), field=field, distance=1.0, **extra)


def profile(dose: np.ndarray, grid: Grid3D, axis: int, wide: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Dosis a la profundidad del isocentro a lo largo de un eje del campo (0 = x), con las filas vecinas promediadas.

    Promediar la franja central de ``wide`` veces el campo baja el ruido sin tocar el perfil, que ahí es llano.
    """
    k = int(round((DEEP - grid.z0) / grid.dx))
    plane = dose[k] if axis == 0 else dose[k].T  # [a lo ancho][a lo largo del perfil]
    where, across = (grid.x, grid.y) if axis == 0 else (grid.y, grid.x)
    return where, plane[np.abs(across) <= wide * FIELD[1 - axis]].mean(axis=0)


def wedge_angle(dose: np.ndarray, grid: Grid3D, axis: int = 0) -> float:
    """Inclinación de las isodosis en el centro del campo, en grados.

    La isodosis que pasa por un punto tiene pendiente ``dz/dx = (dD/dx) / (-dD/dz)``; el ángulo es su arcotangente. Los
    dos gradientes salen de una recta ajustada, uno al centro del perfil y otro a seis centímetros de profundidad: una
    diferencia entre celdas vecinas la taparía el ruido del Monte Carlo.
    """
    where, line = profile(dose, grid, axis)
    inner = np.abs(where) <= 0.4 * FIELD[axis]
    wide = np.polyfit(where[inner], line[inner], 1)[0]
    near = np.abs(grid.z - DEEP) <= 0.03
    middle = (np.abs(grid.x) <= 0.3 * FIELD[0]) & (np.abs(grid.y) <= 0.3 * FIELD[1])[:, None]
    deep = np.polyfit(grid.z[near], dose[near][:, middle].mean(axis=1), 1)[0]
    return float(np.degrees(np.arctan2(wide, -deep)))


def penumbra(where: np.ndarray, line: np.ndarray) -> float:
    """Anchura del 80 al 20 % del borde del campo (mm), con el 100 % en el eje."""
    half = line[len(line) // 2:] / line[len(line) // 2]
    edge = where[len(line) // 2:]
    return float(1e3 * (np.interp(-0.2, -half, edge) - np.interp(-0.8, -half, edge)))


def main(dx: float, histories: float) -> None:
    phantom = water(dx)
    grid = phantom.grid
    print(f"cubo de agua de {100 * SIDE:.0f} cm con celdas de {1e3 * dx:.0f} mm, 6 MV, campo de "
          f"{100 * FIELD[0]:.0f} x {100 * FIELD[1]:.0f} cm, isocentro a {100 * DEEP:.0f} cm\n")
    plain = simulate_dose(phantom, beam(phantom), histories, seed=1)
    axis = int(round((DEEP - grid.z0) / grid.dx))

    def on_axis(dose: np.ndarray) -> float:
        """Dosis en el eje a la profundidad del isocentro, con las celdas vecinas promediadas."""
        close = (np.abs(grid.x) <= 0.1 * FIELD[0]) & (np.abs(grid.y) <= 0.1 * FIELD[1])[:, None]
        return float(dose[axis][close].mean())

    middle = on_axis(plain.dose)
    print("cuña        ángulo   factor   dosis en el eje [Gy/partícula]")
    print(f"{'sin ella':<12}{wedge_angle(plain.dose, grid):6.1f}   {1.0:6.3f}   {middle:.3e}")
    for metal in ("copper", "tungsten"):
        for thick in (0.005, 0.01, 0.02, 0.04):
            out = simulate_dose(phantom, beam(phantom, wedge=thick, wedge_material=metal), histories, seed=1)
            here = on_axis(out.dose)
            print(f"{f'{1e3 * thick:.0f} mm {metal}':<12}{wedge_angle(out.dose, grid):6.1f}   {here / middle:6.3f}   "
                  f"{here:.3e}", flush=True)

    print(f"\nláminas de 10 mm sobre un blanco de 30 x 80 x 30 mm girado {TILT:.0f} grados, con 5 mm de margen")
    x, y, z = np.meshgrid(grid.x, grid.y, grid.z, indexing="ij")
    target = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    turn = np.radians(TILT)
    along = (target[:, 0] * np.cos(turn) + target[:, 1] * np.sin(turn)) / 0.04  # el eje largo, girado en el campo
    wide = (target[:, 1] * np.cos(turn) - target[:, 0] * np.sin(turn)) / 0.015
    block = along**2 + wide**2 + ((target[:, 2] - DEEP) / 0.015) ** 2 <= 1.0
    inside = block.reshape(grid.nx, grid.ny, grid.nz).transpose(2, 1, 0)
    shaped = conform(beam(phantom), target[block], 0.01, margin=0.005)
    out = simulate_dose(phantom, shaped, histories, seed=1)
    blurred = simulate_dose(phantom, conform(beam(phantom, spot=0.002), target[block], 0.01, margin=0.005),
                            histories, seed=1)
    for name, dose in (("sin mancha focal", out.dose), ("con 2 mm de mancha focal", blurred.dose)):
        where, line = profile(dose, grid, 1, wide=0.1)
        print(f"  penumbra {name}: {penumbra(where, line):.1f} mm, y a más de 25 mm del borde del campo queda el "
              f"{100 * line[np.abs(where) > 0.055].mean() / line[len(line) // 2]:.1f} % de la dosis del eje")
    # Comparar dosis por partícula entre dos campos no diría nada: en el menor, cada partícula pesa más. Lo que importa
    # es lo que se lleva el resto para la misma dosis en el blanco, que es para lo que están las láminas.
    box = simulate_dose(phantom, beam(phantom, field=(0.075, 0.075)), histories, seed=1)
    where, line = profile(box.dose, grid, 1, wide=0.1)
    print(f"  penumbra del rectángulo de 75 x 75 mm, con el borde recto: {penumbra(where, line):.1f} mm")
    for name, dose in (("láminas", out.dose), ("rectángulo de 75 x 75 mm en el que cabe", box.dose)):
        in_target = dose[inside].mean()
        print(f"  {name}: la celda más fría del blanco se lleva el {100 * dose[inside].min() / in_target:.0f} % de su "
              f"dosis media, y el resto del cubo, el {100 * dose[~inside].mean() / in_target:.1f} % de ella")


if __name__ == "__main__":
    main(1e-3 * float(sys.argv[1]) if len(sys.argv) > 1 else 0.005,
         float(sys.argv[2]) if len(sys.argv) > 2 else HISTORIES)
