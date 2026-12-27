"""Figura del cuerpo entero: cortes, radiografía y TAC de una rodilla (``docs/img/cuerpo_entero.png``).

Uso: python benchmarks/body3d_figures.py [salida.png]
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from wavesim.em.conebeam import ConeGeometry, cbct_scan, radiograph  # noqa: E402
from wavesim.em.xray import CLINICAL_TUBE, tube_spectrum  # noqa: E402
from wavesim.materials.tissues import TISSUES  # noqa: E402
from wavesim.phantoms.body3d import body_phantom  # noqa: E402


def main(out: str) -> None:
    body, knee = body_phantom(), body_phantom("rodilla")
    colors = ListedColormap(["#ffffff" if k == "air" else t.color for k, t in TISSUES.items()])
    show = dict(cmap=colors, vmin=-0.5, vmax=len(TISSUES) - 0.5, interpolation="nearest")
    g = body.grid
    small = body_phantom(dx=4e-3)
    plate = radiograph(small, 0.0, tube_spectrum(120.0, 2.5, **CLINICAL_TUBE), photons=None,
                       geometry=ConeGeometry.covering(small.grid, 3.0, 3.3)).line_integrals[0]
    scan = cbct_scan(knee, 180).hu

    fig = plt.figure(figsize=(13, 8), dpi=130)
    grid = fig.add_gridspec(2, 5, width_ratios=[1.0, 1.0, 1.25, 1.25, 1.0])
    k = g.index_of(0.0, 0.0, 0.17)[0]
    panels = [
        (grid[:, 0], body.labels[k].T[::-1], "Corte coronal", show),
        (grid[:, 1], plate[::-1], "Radiografía a 120 kVp", dict(cmap="gray")),
        (grid[0, 2], body.labels[:, :, g.index_of(1.30, 0, 0)[2]], "Tórax", show),
        (grid[0, 3], body.labels[:, :, g.index_of(1.12, 0, 0)[2]], "Abdomen", show),
        (grid[1, 2], body_phantom("cabeza").slice_x(1.64).labels, "Cabeza", show),
        (grid[1, 3], body.labels[:, :, g.index_of(0.92, 0, 0)[2]], "Pelvis", show),
        (grid[0, 4], scan[:, scan.shape[1] // 2].T[::-1], "TAC de rodilla", dict(cmap="gray", vmin=-300, vmax=1200)),
        (grid[1, 4], scan[:, :, scan.shape[2] // 2 + 6], "", dict(cmap="gray", vmin=-300, vmax=1200)),
    ]
    for cell, image, title, options in panels:
        ax = fig.add_subplot(cell)
        ax.imshow(np.asarray(image), **options)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/img/cuerpo_entero.png")
