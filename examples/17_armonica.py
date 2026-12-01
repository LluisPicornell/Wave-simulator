"""Imagen armónica de tejido (THI) frente a la fundamental en una tibia con fractura.

La sonda emite a f0 = 2.5 MHz con ~1 MPa (onda plana a 0°) y la propagación es no
lineal (``nonlinear=True``, B/A de cada tejido). De las mismas simulaciones se
forman tres imágenes:

- fundamental: los ecos tal cual (modo B convencional);
- filtro 2 f0: los ecos filtrados alrededor del 2.º armónico;
- inversión de pulso: suma de los ecos de dos emisiones de polaridad opuesta,
  filtrada también a 2 f0.

Se mide la resolución lateral y los lóbulos laterales de un dispersor puntual
en agua, el nivel medio de la capa grasa (hipoecoica: además de su speckle débil
recoge clutter de lóbulos y reverberaciones) respecto al eco de la cortical
(máximo de cada imagen; la tibia anterior no tiene músculo encima) y el cambio
medio en la zona de la fractura respecto a la tibia sana. Las cifras se dan tal
como salen: la THI puede no mejorar alguna.

Uso:  python examples/17_armonica.py   → outputs/17_armonica.png (~10-20 min, 8 simulaciones)
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from wavesim.analysis import dilate, fracture_visibility, resample_mask
from wavesim.phantoms import Fracture, longitudinal_limb
from wavesim.ultrasound import simulate_scan
from wavesim.ultrasound.beamforming import bmode
from wavesim.ultrasound.nonlinear import harmonic_bandpass
from wavesim.ultrasound.quality import point_scatterer_medium, psf_fwhm, water_phantom
from wavesim.ultrasound.scan import default_array
from wavesim.viz import plot_image, save

OUT = Path(__file__).resolve().parent.parent / "outputs"
F0 = 2.5e6
AMPLITUDE = 1.0e6  # Pa en la cara de la sonda
DX = 1450 / (2 * F0) / 8  # 8 puntos por longitud de onda del 2.º armónico en la grasa
C0 = 1540.0
MODES = ("fundamental", "filtro 2f0", "inversión de pulso")


def scans(phantom, medium=None):
    """Ecos de las dos polaridades (no lineal) y las tres imágenes."""
    arr = replace(default_array(phantom, F0), amplitude=AMPLITUDE)
    kw = dict(array=arr, nonlinear=True, pixel=C0 / (2 * F0) / 4, medium=medium, scattering=1.0)
    pos = simulate_scan(phantom, F0, "plane", **kw)
    neg = simulate_scan(phantom, F0, "plane", **{**kw, "array": replace(arr, amplitude=-AMPLITUDE)})
    dt = pos.t[1] - pos.t[0]
    rfs = {
        "fundamental": pos.rf[0],
        "filtro 2f0": harmonic_bandpass(pos.rf[0], dt, 2 * F0),
        "inversión de pulso": harmonic_bandpass(pos.rf[0] + neg.rf[0], dt, 2 * F0),
    }
    img = pos.image
    tgc = 0.5 * F0 / 1e6
    images = {k: bmode([rf], [0.0], pos.t, arr.element_x, arr.z, img.x, img.z, c0=C0, t_peak=arr.pulse_peak_time,
                       tgc_db_per_cm=tgc) for k, rf in rfs.items()}
    return images, pos.elapsed_s + neg.elapsed_s


def sidelobe_db(x, profile, x_peak, width):
    """Mayor nivel (dB respecto al pico) a más de 1.5 FWHM del pico y a menos de 4 mm."""
    far = (np.abs(x - x_peak) > 1.5 * width) & (np.abs(x - x_peak) < 4e-3)
    return 20 * np.log10(profile[far].max() / profile.max())


def main():
    t_total = 0.0
    # --- dispersores puntuales en agua (resolución lateral y lóbulos)
    p_w = longitudinal_limb("tibia", None, width=20e-3, depth=20e-3, dx=DX, seed=1)
    pw = water_phantom(p_w.grid)
    points = [(0.0, 8e-3), (0.0, 14e-3)]
    psf, t = scans(pw, point_scatterer_medium(pw.grid, F0, points))
    t_total += t
    # --- tibia sana y fracturada con la misma anatomía
    tib = {}
    for name, fr in (("sana", None), ("fractura", Fracture(displacement=1.0e-3, gap=0.5e-3))):
        p = longitudinal_limb("tibia", fr, width=20e-3, depth=20e-3, dx=DX, seed=1)
        tib[name] = (p, *scans(p))
        t_total += tib[name][2]

    p_f, img_f, _ = tib["fractura"]
    _, img_h, _ = tib["sana"]
    x, z = img_f["fundamental"].x, img_f["fundamental"].z
    fat = resample_mask(p_f, p_f.mask("fat"), x, z)
    roi = dilate(resample_mask(p_f, p_f.fracture_mask | p_f.masks["hematoma"], x, z), 4)

    print("| imagen | FWHM lateral 8 mm (mm) | 14 mm (mm) | lóbulo lateral 14 mm (dB) | grasa - cortical (dB) | "
          "cambio en la fractura (dB) |")
    print("|---|---|---|---|---|---|")
    rows = {}
    for mode in MODES:
        env_p = psf[mode].envelope
        lat, side = [], None
        for x0, z0 in points:
            r = psf_fwhm(env_p, psf[mode].x, psf[mode].z, x0, z0)
            lat.append(r["lateral"])
            j = np.argmin(np.abs(psf[mode].z - r["peak_z"]))
            side = sidelobe_db(psf[mode].x, env_p[j], r["peak_x"], r["lateral"])
        env = img_f[mode].envelope
        clutter = 10 * np.log10(np.mean(env[fat] ** 2) / np.max(env) ** 2)
        change = fracture_visibility(img_h[mode].db, img_f[mode].db, roi)["mean_abs_change"]
        rows[mode] = (lat, side, clutter, change)
        print(f"| {mode} | {lat[0] * 1e3:.2f} | {lat[1] * 1e3:.2f} | {side:.1f} | {clutter:.1f} | {change:.1f} |")
    print(f"Tiempo FDTD total: {t_total:.0f} s")

    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for k, mode in enumerate(MODES):
        plot_image(img_f[mode].db, img_f[mode].extent_mm(), axs[0, k], f"Tibia con fractura: {mode}", vmin=-50,
                   vmax=0)
        plot_image(psf[mode].db, psf[mode].extent_mm(), axs[1, k],
                   f"Puntos en agua: {mode} (FWHM {rows[mode][0][1] * 1e3:.2f} mm)", vmin=-50, vmax=0)
    fig.tight_layout()
    print("Guardado:", save(fig, OUT / "17_armonica.png", dpi=90))


if __name__ == "__main__":
    main()
