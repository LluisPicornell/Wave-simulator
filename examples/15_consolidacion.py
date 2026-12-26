"""Consolidación de una fractura de antebrazo: ecografía y TAC a 1, 4, 8 y 16 semanas.

La misma anatomía y la misma grieta en cada etapa (``with_healing``): hematoma, callo blando y callo que se
osifica desde los extremos hacia la grieta. La ecografía lleva ruido electrónico y el TAC es de abanico con la
trayectoria corta (*short scan*).

Uso:  python examples/15_consolidacion.py   → outputs/15_consolidacion.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from wavesim.em.fanbeam import FanGeometry
from wavesim.em.xray import ct_scan
from wavesim.phantoms import Fracture, longitudinal_limb, with_healing
from wavesim.ultrasound import simulate_bmode
from wavesim.viz import plot_image, plot_phantom, save

OUT = Path(__file__).resolve().parent.parent / "outputs"
F0 = 2.5e6
STAGES = {1: "hematoma", 4: "callo blando", 8: "callo en osificación", 16: "callo óseo"}
fracture = Fracture(gap=1.0e-3)

fig, axs = plt.subplots(3, len(STAGES), figsize=(4.6 * len(STAGES), 12))
for k, (weeks, stage) in enumerate(STAGES.items()):
    last = k == len(STAGES) - 1
    kw = dict(preset="antebrazo", fracture=with_healing(fracture, weeks), width=30e-3, seed=1)
    p = longitudinal_limb(**kw, depth=24e-3, dx=1000 / F0 / 6.2)  # >6 puntos por onda S en el callo óseo
    plot_phantom(p, axs[0, k], f"Semana {weeks}: {stage}", legend=last)
    img = simulate_bmode(p, F0, angles=(-8.0, 0.0, 8.0), noise_db=-60.0).image
    plot_image(img.db, img.extent_mm(), axs[1, k], f"Modo B, {F0 / 1e6:g} MHz", vmin=-50, vmax=0)

    body = longitudinal_limb(**kw, dx=0.2e-3).replace_tissue("water", "air")
    geometry = FanGeometry.covering(body.grid, 0.57, 1.04)
    ct = ct_scan(body, 400, photons=1e6, geometry=geometry, short_scan=True)
    plot_image(ct.hu, body.grid.extent_mm(), axs[2, k], "TAC 120 kVp", vmin=-200, vmax=1200,
               label="HU" if last else "")
    axs[2, k].set_ylim(32, 0)
    gap = float(np.median(ct.hu[body.fracture_mask]))
    callus = body.masks.get("callus", body.masks["hematoma"]) & ~body.fracture_mask
    print(f"semana {weeks:2d}: hueco {gap:.0f} HU, hematoma o callo externo {np.median(ct.hu[callus]):.0f} HU")
fig.tight_layout()
print("Guardado:", save(fig, OUT / "15_consolidacion.png", dpi=80))
