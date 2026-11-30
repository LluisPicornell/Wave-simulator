"""Un mismo paciente 3D estudiado con todas las modalidades 3D de wavesim.

Uso:  PYTHONPATH=. python examples/16_multimodal_3d.py   → outputs/16_multimodal_3d.png
                                                           + docs/img/multimodal_3d.png (copia reducida)

Pierna con una fractura oblicua desplazada de la tibia (``limb_3d``, semilla fija: la misma anatomía a cualquier
``dx``) y, sobre ella, ecografía 3D, radiografía y TAC de haz cónico, Maxwell 3D (SAR), óptica de difusión,
resonancia magnética 3D y EIT 3D. Cada modalidad usa la malla más gruesa que su física permite (la ecografía
necesita ~λ/6 y es la más cara), así que los tamaños son de demostración, no de validación: las cifras medidas
están en ``docs/validacion/*3d.md``. Tiempo y memoria totales: se imprimen al final.
"""

import resource
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from wavesim.core.grid3d import Grid3D
from wavesim.em.eit3d import (QuasiStatic3DSolver, reconstruct_difference_3d, ring_electrodes_3d,
                              sensitivity_matrix_3d, simulate_eit_3d)
from wavesim.em.fdtd3d import Maxwell3DSolver
from wavesim.em.optics3d import solve_diffusion3d
from wavesim.em.xray3d import ct_scan3d, radiograph
from wavesim.mri.mri3d import mri_scan3d
from wavesim.phantoms import LIMB3D_PRESETS, Fracture3D, limb_3d, limb_grid
from wavesim.ultrasound.scan3d import default_probe_3d, simulate_bmode_3d
from wavesim.viz import plot_phantom

RAIZ = Path(__file__).resolve().parent.parent
SEED = 4  # misma anatomía en todas las mallas
FRACTURA = Fracture3D(kind="desplazada", position=0.0, angle_deg=25.0, displacement=2e-3, gap=0.6e-3)
Y0 = 0.0  # plano longitudinal que pasa por el eje de la tibia
tiempos: dict[str, float] = {}


def paciente(dx: float, length: float, fractura=FRACTURA):
    """El mismo paciente a otra resolución (``seed`` fija la anatomía)."""
    return limb_3d("pierna", fractura, length=length, dx=dx, seed=SEED)


def cronometrar(nombre: str, t0: float) -> None:
    tiempos[nombre] = time.perf_counter() - t0
    print(f"{nombre:<12s} {tiempos[nombre]:6.1f} s", flush=True)


def corte_y(vol: np.ndarray, g, y: float = Y0) -> np.ndarray:
    return vol[:, int(np.argmin(np.abs(g.y - y))), :]


# --- fantoma de referencia (dx = 1 mm) --------------------------------------------------------------------
ph = paciente(1e-3, 60e-3)
g = ph.grid
xf = ph.meta["fracture_center"][0]
ext_x = (g.x[0] * 1e3, g.x[-1] * 1e3)
print(f"fantoma: {g.shape} = {g.size / 1e6:.2f} M celdas a dx = 1 mm")
fig, ax = plt.subplots(2, 4, figsize=(20, 9.5))
ax = ax.ravel()
plot_phantom(ph.slice_y(Y0), ax[0], "fantoma 3D, corte y = 0", legend=False)

# --- ecografía: plano B de una onda plana, 0.3 MHz, dx = 0.8 mm -------------------------------------------
t0 = time.perf_counter()
f_us = 0.3e6
ph_us = paciente(0.8e-3, 40e-3)
sonda = default_probe_3d(ph_us, f_us, "linear", 10)
us = simulate_bmode_3d(ph_us, f_us, sonda, image="bplane", npml=10, n_mechanisms=1)
cronometrar("ecografía", t0)
print(f"  {ph_us.grid.size / 1e6:.1f} M celdas, {us.nt} pasos, solver {us.memory_bytes / 2**20:.0f} MiB")
im = us.image
ax[1].imshow(im.db, cmap="gray", vmin=-50, vmax=0, aspect="equal",
             extent=(im.x[0] * 1e3, im.x[-1] * 1e3, im.z[-1] * 1e3, im.z[0] * 1e3))
ax[1].set(title="ecografía 3D (plano B, 0.3 MHz)", xlabel="x [mm]", ylabel="z [mm]")

# --- radiografía y TAC de haz cónico ----------------------------------------------------------------------
t0 = time.perf_counter()
rx = radiograph(ph, "ap", photons=1e5, rng=np.random.default_rng(0))
cronometrar("radiografía", t0)
geo = rx.geometry
ax[2].imshow(rx.line_integrals[0], cmap="gray_r", aspect="equal")
ax[2].set(title="radiografía AP (60 kVp)", xlabel="columna del panel", ylabel="fila (eje del hueso)")

t0 = time.perf_counter()
ph_ct = paciente(1.5e-3, 60e-3)
ct = ct_scan3d(ph_ct, n_angles=180, rng=np.random.default_rng(1))
cronometrar("TAC", t0)
gc = ph_ct.grid
k_ct = int(np.argmin(np.abs(gc.x - xf)))
ax[3].imshow(ct.hu[:, :, k_ct], cmap="gray", vmin=-200, vmax=1500, aspect="equal",
             extent=(gc.y[0] * 1e3, gc.y[-1] * 1e3, gc.z[-1] * 1e3, gc.z[0] * 1e3))
ax[3].set(title="TAC (FDK, 120 kVp): corte en la fractura [UH]", xlabel="y [mm]", ylabel="z [mm]")

# --- Maxwell 3D: SAR con una onda plana de 1 GHz ----------------------------------------------------------
t0 = time.perf_counter()
DX_EM, NPML_EM = 1.5e-3, 8
g0 = limb_grid(LIMB3D_PRESETS["pierna"], 60e-3, DX_EM)
pad = NPML_EM + 4  # agua extra arriba y abajo: las caras de la caja TF/SF deben caer en un medio homogéneo
grid_em = Grid3D(g0.nx, g0.ny, g0.nz + 2 * pad, g0.dx, g0.x0, g0.y0, g0.z0 - pad * g0.dx)
ph_em = limb_3d("pierna", FRACTURA, length=60e-3, dx=DX_EM, grid=grid_em, seed=SEED)
em = Maxwell3DSolver(ph_em, 1e9, npml=NPML_EM)
em.set_plane_wave("parallel", z_ref=ph_em.meta["skin_depth"])
res = em.run()
cronometrar("Maxwell", t0)
ge_em = ph_em.grid
sar_db = 10 * np.log10(np.maximum(corte_y(res.sar, ge_em), 1e-30) / res.sar.max())
ax[4].imshow(sar_db, cmap="inferno", vmin=-50, vmax=0, aspect="equal",
             extent=(ge_em.x[0] * 1e3, ge_em.x[-1] * 1e3, ge_em.z[-1] * 1e3, ge_em.z[0] * 1e3))
ax[4].set(title="Maxwell 3D, 1 GHz: SAR [dB] (y = 0)", xlabel="x [mm]", ylabel="z [mm]")

# --- óptica de difusión a 800 nm --------------------------------------------------------------------------
t0 = time.perf_counter()
op = solve_diffusion3d(ph, 800.0, source="top")
cronometrar("óptica", t0)
flu = np.maximum(corte_y(op.fluence, g), 1e-12)
ax[5].imshow(np.log10(flu / flu.max()), cmap="magma", vmin=-4, vmax=0, aspect="equal",
             extent=(*ext_x, g.z[-1] * 1e3, g.z[0] * 1e3))
ax[5].set(title="difusión 3D, 800 nm: fluencia log10 (y = 0)", xlabel="x [mm]", ylabel="z [mm]")

# --- resonancia magnética T2 ------------------------------------------------------------------------------
t0 = time.perf_counter()
rm = mri_scan3d(ph, "T2", 1.5, voxel=1.5e-3, snr=40.0, rng=np.random.default_rng(2))
cronometrar("RM", t0)
jy = int(np.argmin(np.abs(rm.y - Y0)))
ax[6].imshow(rm.magnitude[:, jy, :], cmap="gray", aspect="equal",
             extent=(rm.x[0] * 1e3, rm.x[-1] * 1e3, rm.z[-1] * 1e3, rm.z[0] * 1e3))
ax[6].set(title="RM 3D, T2 1.5 T (corte y = 0)", xlabel="x [mm]", ylabel="z [mm]")

# --- EIT 3D: diferencia entre la pierna fracturada y la sana ----------------------------------------------
t0 = time.perf_counter()
F_EIT, Z_C = 50e3, 0.02
sano = paciente(3e-3, 60e-3, None)
roto = paciente(3e-3, 60e-3)
el = ring_electrodes_3d(sano, 16, 10e-3, 12e-3, x_center=xf)
r0 = simulate_eit_3d(QuasiStatic3DSolver(sano, F_EIT), el, 1e-3, Z_C)
r1 = simulate_eit_3d(QuasiStatic3DSolver(roto, F_EIT), el, 1e-3, Z_C)
sens = sensitivity_matrix_3d(r0, 3)
d = sens.upsample(sens.to_volume(reconstruct_difference_3d(sens, r1.voltages - r0.voltages, 1e-2)), sano.grid.shape)
cronometrar("EIT", t0)
ge = sano.grid
ax[7].imshow(corte_y(d, ge), cmap="RdBu_r", vmin=-np.abs(d).max(), vmax=np.abs(d).max(), aspect="equal",
             extent=(ge.x[0] * 1e3, ge.x[-1] * 1e3, ge.z[-1] * 1e3, ge.z[0] * 1e3))
ax[7].set(title="EIT 3D 50 kHz: cambio de admitividad (y = 0)", xlabel="x [mm]", ylabel="z [mm]")

for a in (ax[0], ax[1], ax[4], ax[5], ax[6], ax[7]):  # cortes sagitales: sólo la zona del hueso y la piel
    a.set_ylim(60, 0)
for a in ax[1:]:
    a.axvline(xf * 1e3, color="c", lw=0.6, ls=":") if a.get_xlabel().startswith("x") else None
fig.suptitle("Mismo paciente 3D (pierna, fractura oblicua desplazada en x = 0), todas las modalidades", fontsize=14)
fig.tight_layout()
(RAIZ / "outputs").mkdir(exist_ok=True)
fig.savefig(RAIZ / "outputs" / "16_multimodal_3d.png", dpi=110)
fig.savefig(RAIZ / "docs" / "img" / "multimodal_3d.png", dpi=60)
pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f"total {sum(tiempos.values()):.0f} s, pico de memoria {pico:.0f} MiB")
