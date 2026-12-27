"""Figura de la dosis en el cuerpo: fotones, protones y yodo, y el pico de Bragg (``docs/img/dosis.png``).

Uso: python benchmarks/particles_figures.py [salida.png]            # ~1 min con 4 hilos
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cross_particulas import CASES, depth_dose, reference, simulate, thickness  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from wavesim.particles import Beam, MultiBeam, OrganSource, decays, gantry, linac_spectrum, simulate_dose  # noqa: E402
from wavesim.particles.atoms import composition  # noqa: E402
from wavesim.phantoms.body3d import body_phantom  # noqa: E402

DOSE = LinearSegmentedColormap.from_list(
    "dosis", [(1.0, 0.75, 0.45, 0.0), (0.92, 0.41, 0.2, 0.75), (0.45, 0.08, 0.02, 0.95)])


def center(phantom, organ: str) -> tuple[float, float, float]:
    g = phantom.grid
    k, j, i = (int(round(a.mean())) for a in np.nonzero(phantom.organ_mask(organ)))
    return float(g.x[i]), float(g.y[j]), float(g.z[k])


def show(ax, phantom, dose, top: float, x: float, title: str, unit: str) -> None:
    """Corte transversal: densidad en gris y dosis encima."""
    g = phantom.grid
    i = g.index_of(x, 0.0, 0.0)[2]
    extent = [100 * g.y[0], 100 * g.y[-1], 100 * g.z[-1], 100 * g.z[0]]
    density = phantom.property_map(lambda tissue: composition(tissue)[1])[:, :, i]
    ax.imshow(density, cmap="gray", vmin=0, vmax=1.9, extent=extent)
    image = ax.imshow(dose[:, :, i], cmap=DOSE, vmin=0, vmax=top, extent=extent, interpolation="bilinear")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    bar = plt.colorbar(image, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03)
    bar.set_label(unit, fontsize=8)
    bar.ax.tick_params(labelsize=8)


def main(out: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=130)
    pelvis = body_phantom("pelvis", dx=3e-3)
    target = center(pelvis, "prostate")
    box = MultiBeam(tuple(Beam(linac_spectrum(10), target, gantry(a), field=(0.06, 0.06)) for a in (0, 90, 180, 270)))
    photons = simulate_dose(pelvis, box, 1.2e7).prescribed(2.0, target, 0.01)
    show(axes[0, 0], pelvis, photons.in_tissue(), 2.0, target[0], "Próstata: 4 haces de 10 MV", "Gy")

    abdomen = body_phantom("abdomen", dx=3e-3)
    target = center(abdomen, "liver")
    proton = Beam(110.0, target, gantry(0), "proton", field=0.04, distance=2.0, spread=0.008)
    protons = simulate_dose(abdomen, proton, 3e5).prescribed(2.0, target, 0.01)
    show(axes[0, 1], abdomen, protons.in_tissue(), 3.0, target[0], "Hígado: protones de 110 MeV", "Gy")

    neck = body_phantom("cuello", dx=2e-3)
    iodine = simulate_dose(neck, OrganSource("I-131", ("thyroid",)), 4e6)
    given = 1e3 * iodine.scaled(decays("I-131", 1e6, uptake=0.25, biological_half_life=80 * 86400)).in_tissue()
    show(axes[1, 0], neck, np.log10(np.maximum(given, 1e-1)) + 1.0, 4.0, center(neck, "thyroid")[0],
         "Tiroides: 1 MBq de I-131, captación 25 %", "mGy")
    bar = fig.axes[-1]
    bar.set_xticks(range(5), ["0.1", "1", "10", "100", "1000"])

    ax = axes[1, 1]
    for name, color, where in (("p70", "#2a78d6", (4.4, 0.98)), ("p150", "#1baf7a", (16.2, 0.98)),
                               ("p200", "#eda100", (26.4, 0.98))):
        theirs, ours = depth_dose(reference(name)[0]), depth_dose(simulate(name)[0])
        z = (np.arange(theirs.size) + 0.5) * thickness(CASES[name])
        ax.plot(z, ours / theirs.max(), color=color, lw=2)
        ax.plot(z[::3], theirs[::3] / theirs.max(), "o", ms=3.5, mfc="white", mec=color, mew=1)
        ax.annotate(f"{CASES[name].energy:.0f} MeV", where, fontsize=9, color="#52514e")
    ax.plot([], [], color="#52514e", lw=2, label="wavesim")
    ax.plot([], [], "o", ms=3.5, mfc="white", mec="#52514e", label="Geant4")
    ax.legend(frameon=False, fontsize=9, loc=(0.3, 0.6))
    ax.set(xlabel="profundidad en agua (cm)", ylabel="dosis (relativa al máximo)", ylim=(0, 1.12), xlim=(0, 30))
    ax.set_title("Pico de Bragg de los protones", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/img/dosis.png")
