"""Lo que la mesa del aparato le quita al haz, frente a lo que se mide en la clínica.

Uso (desde la raíz del repositorio):

    python benchmarks/couch_validation.py            # ~3 min con 4 hilos
    python benchmarks/couch_validation.py --quick    # ~20 s, con más ruido

Un bloque de agua de 18 cm con la mesa debajo y un haz que entra por detrás, a través de ella. Se compara la
dosis en el eje con y sin mesa: en profundidad baja (la mesa absorbe) y en la cara de entrada sube, porque la
mesa hace de bolus y manda electrones hacia la piel. Lo medido en la literatura para 6 MV es entre el 2 y el
4 % según el ángulo y el campo (Munjal 2006, J Med Phys 31:67; Sheykhoo 2017, Rep Pract Oncol Radiother
22:19; revisión del grupo TG-176 de la AAPM, Olch 2014, Med Phys 41:061501).
"""

from __future__ import annotations

import argparse

import numpy as np

import wavesim.particles as pt
from wavesim.core.grid3d import Grid3D
from wavesim.particles.sources import linac_spectrum
from wavesim.phantoms.couch import Couch, add_couch
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX

DX, N = 0.005, 44
CASES = {"6 MV": linac_spectrum(6), "15 MV": linac_spectrum(15), "cobalto, 1.25 MeV": 1.25}


def block() -> Phantom3D:
    """Bloque de agua de 18 cm de grueso en el centro de la malla."""
    labels = np.full((N, N, N), TISSUE_INDEX["air"], np.uint8)
    labels[4:40, 2:42, 2:42] = TISSUE_INDEX["water"]
    return Phantom3D(Grid3D(N, N, N, DX), labels)


def axis_dose(phantom: Phantom3D, energy, particles: int, seed: int = 5) -> np.ndarray:
    """Dosis en el eje del haz (Gy por partícula), de la cara de atrás hacia delante."""
    target = (float(phantom.grid.x.mean()), float(phantom.grid.y.mean()), float(phantom.grid.z[22]))
    beam = pt.Beam(energy, target, direction=(0.0, 0.0, -1.0), field=(0.08, 0.08), distance=1.0)
    result = pt.simulate_dose(phantom, pt.MultiBeam([beam]), particles, seed=seed)
    return result.dose[:, N // 2, N // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="menos partículas")
    args = parser.parse_args()
    particles = 1_000_000 if args.quick else 12_000_000
    bare, couch = block(), add_couch(block(), Couch())
    print(f"Mesa de {1e3 * Couch().thickness:.0f} mm y {0.1 * Couch().mass_per_area:.3f} g/cm², "
          f"{particles:.0e} partículas por caso\n")
    print("| haz | lo que quita en profundidad | dosis en la cara de entrada |\n|---|---|---|")
    for label, energy in CASES.items():
        a = axis_dose(bare, energy, particles)
        b = axis_dose(couch, energy, particles)
        deep = slice(8, 34)  # lejos de la superficie y del borde de salida
        ratio = b[deep] / a[deep]
        error = ratio.std() / np.sqrt(ratio.size)
        surface = slice(36, 40)
        print(f"| {label} | {100 * (1 - ratio.mean()):.2f} ± {100 * error:.2f} % | "
              f"{100 * (b[surface].sum() / a[surface].sum()):.0f} % de la que había |")


if __name__ == "__main__":
    main()
