"""Imagen de ultrasonido 3D: M-PML, sondas 3D, PSF, igualdad con el 2D, coste y caso de la tibia.

Uso (desde la raíz del repositorio; numpy y numba):

    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/ultrasound3d_imaging.py --parte estabilidad   # ~15 min
    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/ultrasound3d_imaging.py --parte reflexion     # ~5 min
    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/ultrasound3d_imaging.py --parte psf           # ~15 min
    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/ultrasound3d_imaging.py --parte matricial     # ~15 min
    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/ultrasound3d_imaging.py --parte extrusion     # ~3 min
    NUMBA_NUM_THREADS=2 PYTHONPATH=$(pwd) python benchmarks/ultrasound3d_imaging.py --parte aplicacion    # ~1-2 h

Partes:

1. ``estabilidad``: tubo de cortical con fractura que atraviesa la CPML en x,
   sin atenuación, isótropo y anisótropo: energía a lo largo de muchos pasos
   con la CPML clásica (``pml_ratio=0``), con la elección automática (M-PML
   0.5) y con el hueso acortado (``bone_length``) como referencia.
2. ``reflexion``: reflexión de la capa con una fuente puntual (dominio pequeño
   frente a uno 3× mayor, banda de 10 celdas junto a la capa, 10 ppw) en agua
   (presión) y en cortical (fuerza), para p = 0, 0.2 y 0.5.
3. ``psf``: sonda lineal con y sin lente de elevación: PSF de un dispersor
   puntual en agua (FWHM lateral y axial frente a la teoría), perfil de
   elevación del haz y espesor de corte frente a la teoría de la lente.
4. ``matricial``: sonda matricial: PSF volumétrica (FWHM lateral y en
   elevación) con ondas planas (azimut y elevación), focalizada, STA y FMC.
5. ``extrusion``: B-mode 3D de un medio extruido con una sonda lineal sin
   lente que ocupa todo y frente a ``simulate_bmode`` 2D.
6. ``aplicacion``: ``limb_3d`` (tibia) sana, con fractura desplazada y con
   fisura: B-mode 3D frente al 2D del mismo corte; figura ``docs/img/ultrasonido3d.png``.

Las cifras van a ``docs/validacion/imagen_ultrasonido3d.md``.
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from wavesim.core.grid3d import Grid3D  # noqa: E402
from wavesim.core.signals import gaussian_pulse  # noqa: E402
from wavesim.phantoms.limb3d import LegSegmentSpec, TransverseFracture3D, homogeneous_phantom, leg_segment  # noqa: E402
from wavesim.core.signals import analytic_signal  # noqa: E402
from wavesim.ultrasound.elastic3d import ElasticMedium3D, ElasticSolver3D, Receiver3D, Source3D  # noqa: E402
from wavesim.ultrasound.quality import (fwhm_1d, point_scatterer_medium_3d, psf_fwhm,  # noqa: E402
                                        theoretical_axial_fwhm, theoretical_lateral_fwhm)
from wavesim.ultrasound.scan3d import simulate_bmode_3d  # noqa: E402
from wavesim.ultrasound.transducer import LinearArray  # noqa: E402
from wavesim.ultrasound.transducer3d import LinearArray3D  # noqa: E402

OUT = os.environ.get("WAVESIM_OUT", os.path.join(os.path.dirname(__file__), "..", "outputs", "ultrasonido3d"))
os.makedirs(OUT, exist_ok=True)

warnings.filterwarnings("ignore", message="Sólo")


def table(header, rows):
    print("| " + " | ".join(str(h) for h in header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r) + " |")
    print(flush=True)


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ----------------------------------------------------------------------------
# 1. Estabilidad de la M-PML
# ----------------------------------------------------------------------------
def tube_run(nt, aniso, ratio=None, short=False, npml=6, every=500):
    """Tubo pequeño con fractura incompleta (el de ``elastic3d_validation.long_run``), sin atenuación."""
    spec = LegSegmentSpec(outer_radius=2.5e-3, cortex=1e-3, muscle=0.5e-3, fat=0.5e-3, skin=0.5e-3, standoff=1e-3)
    dx, length = 0.3e-3, 8e-3
    ph = leg_segment(spec, TransverseFracture3D(gap=0.6e-3, position=0.4e-3, arc_deg=200.0), length=length, dx=dx,
                     margin=0.9e-3, bone_length=(length - 2 * (npml + 3) * dx) if short else None)
    s = ElasticSolver3D(ph, 1e6, npml=npml, attenuation=False, anisotropic_bone=aniso, pml_ratio=ratio)
    t = s.time_axis(nt)
    k, j, i = ph.grid.index_of(0.0, 0.0, 0.6e-3)
    s.add_source(Source3D(np.array([k]), np.array([j]), np.array([i]), np.array([0]), gaussian_pulse(t, 1e6)[None, :]))
    hist = []
    t0 = time.time()
    for n in range(nt):
        s.step(n)
        if n % every == 0:
            hist.append(float(np.sqrt(np.mean(s.vx**2 + s.vy**2 + s.vz**2))))
            if not np.isfinite(hist[-1]) or hist[-1] > 1e6:
                break
    return np.array(hist), s, time.time() - t0


def part_estabilidad(nt=40000):
    print(f"## Estabilidad de la M-PML 3D ({nt} pasos, tubo con fractura incompleta, sin atenuación)\n")
    rows = []
    for aniso in (False, True):
        for label, ratio, short in (("CPML clásica (p = 0)", 0.0, False), ("automática", None, False),
                                    ("hueso acortado, automática", None, True)):
            h, s, el = tube_run(nt, aniso, ratio, short)
            k5 = min(10, h.size - 1)  # paso 5000: la onda ya ha salido del dominio
            late = h[k5:]
            half = late[late.size // 2:]
            rows.append(("anisótropa" if aniso else "isótropa", label, f"{s.pml_ratio:.1f}", f"{h.max():.1e}",
                         f"{h[k5]:.1e}", f"{h[-1]:.1e}", f"{late[-1] / late.min():.2g}",
                         f"{half[-1] / half[0]:.2g}", f"{(h.size - 1) * 500}", f"{el:.0f}"))
    g = s.grid
    print(f"Malla {g.nx}×{g.ny}×{g.nz} ({g.size / 1e3:.0f} kceldas), CPML de 6 celdas.\n")
    table(("cortical", "capa", "p", "rms(v) máx", "rms(v) paso 5000", "rms(v) final", "final / mín. tardío",
           "2.ª mitad: final / inicio", "pasos", "s"), rows)


# ----------------------------------------------------------------------------
# 2. Reflexión de la capa
# ----------------------------------------------------------------------------
WATER = (1000.0, 1500.0, 0.0)
CORTICAL = (1908.0, 3500.0, 1800.0)


def _uniform_medium(grid, f0, vals):
    shape = grid.shape
    rho, cp, cs = (np.full(shape, v, np.float32) for v in vals)
    z = np.zeros((0, *shape), np.float32)
    return ElasticMedium3D(rho, cp, cs, z, z.copy(), np.zeros(0), f0)


def reflection(vals, kind, ratio, n_in=30, npml=10, ppw=10.0, factor=3):
    """Error máximo (relativo) en la banda de 10 celdas junto a la capa frente a un dominio ``factor`` veces mayor.

    La duración cubre la ida a la capa, la vuelta hasta el fondo de la banda y el pulso a la velocidad más lenta;
    el dominio grande es lo bastante grande para que su propia capa no contamine la banda en ese tiempo.
    """
    c_min = vals[2] if vals[2] > 0 else vals[1]
    f0 = 1e6
    dx = c_min / (ppw * f0)
    out = {}
    for big in (False, True):
        n = n_in + 2 * npml if not big else factor * (n_in + 2 * npml)
        g = Grid3D(n, n, n, dx)
        s = ElasticSolver3D(homogeneous_phantom(g), f0, npml=npml, medium=_uniform_medium(g, f0, vals),
                            pml_ratio=ratio if not big else 0.0)
        c = n // 2
        lo = c - n_in // 2
        band = np.zeros((n, n, n), bool)
        band[lo:lo + n_in, lo:lo + n_in, lo:lo + n_in] = True
        band[lo + 10:lo + n_in - 10, lo + 10:lo + n_in - 10, lo + 10:lo + n_in - 10] = False
        # tiempo para ir a la capa (n_in/2 + npml), volver hasta el fondo de la banda y que pase el pulso
        nt = int((n_in / 2 + n_in / 2 + 4 * ppw) * dx / (c_min * s.dt))
        t = s.time_axis(nt)
        sig = gaussian_pulse(t, f0)[None, :]
        s.add_source(Source3D(np.array([c]), np.array([c]), np.array([c]), np.array([0]), sig, kind))
        rec = []
        for it in range(nt):
            s.step(it)
            f = s.pressure() if kind == "pressure" else s.vz
            rec.append(np.array(f[band]))
        out[big] = np.array(rec)
    ref = np.abs(out[True]).max()
    return float(np.abs(out[False] - out[True]).max() / ref), nt


def part_reflexion():
    print("## Reflexión de la capa (fuente puntual en el centro, banda de 10 celdas junto a la capa, 10 ppw)\n")
    rows = []
    for name, vals, kind, factor in (("agua, presión", WATER, "pressure", 3),
                                     ("cortical, fuerza z", CORTICAL, "force_z", 4)):
        cells = []
        for ratio in (0.0, 0.2, 0.5):
            err, nt = reflection(vals, kind, ratio, factor=factor)
            cells.append(f"{20 * np.log10(err):.1f} dB")
        rows.append((name, *cells, nt))
    table(("medio", "CPML (p = 0)", "p = 0.2", "p = 0.5", "pasos"), rows)


# ----------------------------------------------------------------------------
# 3. PSF con la sonda lineal y la lente de elevación
# ----------------------------------------------------------------------------
F_PSF, C_W = 1.5e6, 1500.0


def _linear_setup(lens: bool, n_el=24, height_lam=6.0, focus=15e-3, depth=20e-3, npml=10, ppw=10.0, y_size=14e-3):
    """Malla de agua, sonda lineal de ``n_el`` elementos a λ/2 y altura ``height_lam`` λ con (o sin) lente."""
    lam = C_W / F_PSF
    dx = lam / ppw
    margin = (npml + 3) * dx
    ap = n_el * lam / 2
    g = Grid3D.from_size(ap + 2 * margin + 2e-3, y_size, depth + 2 * margin + 1e-3, dx)
    g = Grid3D(g.nx, g.ny, g.nz, dx, -(g.nx - 1) * dx / 2, -(g.ny - 1) * dx / 2, 0.0)
    arr = LinearArray(n_elements=n_el, pitch=lam / 2, z=margin, x_center=0.0, f0=F_PSF)
    probe = LinearArray3D(arr, height=height_lam * lam, elevation_focus=focus if lens else None, c_lens=C_W)
    return g, probe, lam


def _profile_receiver(g, x0=0.0, step=2):
    """Receptores de presión en el plano x = x0 (cada ``step`` celdas en y y z) para el perfil del haz."""
    i = g.index_of(x0, 0.0, 0.0)[2]
    jj, kk = np.meshgrid(np.arange(0, g.ny, step), np.arange(0, g.nz, step))
    n = jj.size
    return Receiver3D(kk.ravel(), jj.ravel(), np.full(n, i), np.arange(n), n, "p"), g.y[::step], g.z[::step]


def _peak_near(img, x, z, r=1.0e-3):
    near = (np.abs(img.x - x) <= r)[None, :] & (np.abs(img.z - z) <= r)[:, None]
    return float(np.max(np.where(near, img.envelope, 0.0)))


def part_psf():
    print("## PSF de la sonda lineal con y sin lente de elevación (agua, 1.5 MHz, 10 ppw, onda plana 0°)\n")
    xs = (-4.5e-3, -1.5e-3, 1.5e-3, 4.5e-3)
    ys = (0.6e-3, 1.2e-3, 1.8e-3, 2.4e-3)
    rows, prof_rows, lens_rows = [], [], []
    store = {}
    for lens in (True, False):
        g, probe, lam = _linear_setup(lens)
        zs = probe.z + 15e-3
        scans = []
        for offsets in ((0.0,) * 4, ys):
            med = point_scatterer_medium_3d(g, F_PSF, [(x, y, zs) for x, y in zip(xs, offsets)])
            rec, yr, zr = _profile_receiver(g)
            t0 = time.time()
            sc = simulate_bmode_3d(homogeneous_phantom(g), F_PSF, probe, c0=C_W, medium=med, n_mechanisms=0,
                                   tgc_db_per_cm=0, pixel=lam / 12, record=None if scans else {"perfil": rec})
            scans.append(sc)
            print(f"- lente {'sí' if lens else 'no'}, y = {[round(v * 1e3, 1) for v in offsets]} mm: "
                  f"{g.nx}×{g.ny}×{g.nz} = {g.size / 1e6:.2f} Mceldas, {sc.nt} pasos, {time.time() - t0:.0f} s "
                  f"(FDTD {sc.elapsed_s:.0f} s), memoria del solver {sc.memory_bytes / 2**20:.0f} MiB", flush=True)
        a = scans[0]
        img = a.image
        q = psf_fwhm(img.envelope, img.x, img.z, xs[2], zs)
        th_lat = theoretical_lateral_fwhm(probe.element_x, zs, lam, 1.5, "hann", array_z=probe.z, x_center=xs[2])
        rt = probe.round_trip_pulse(a.dt)
        th_ax = theoretical_axial_fwhm(rt, a.dt, C_W)
        th_ax2 = theoretical_axial_fwhm(rt, a.dt, C_W, spectral_tilt=2.0)
        rows.append(("sí" if lens else "no", f"{q['lateral'] * 1e3:.2f}", f"{th_lat * 1e3:.2f}",
                     f"{100 * (q['lateral'] / th_lat - 1):+.0f} %", f"{q['axial'] * 1e3:.3f}",
                     f"{th_ax * 1e3:.3f} / {th_ax2 * 1e3:.3f}", f"{q['offset_z'] * 1e3:+.3f}"))
        amp = [np.array([_peak_near(sc.image, x, zs) for x in xs]) for sc in scans]
        ratio_y = amp[1] / amp[0]
        # perfil de ida del haz: máximo de la envolvente en el tiempo, plano x = 0
        tr = a.recorded["perfil"]
        env = np.abs(analytic_signal(tr, axis=1)).max(axis=1).reshape(zr.size, yr.size)
        store[lens] = (yr, zr, env, amp[0], img)
        k = int(np.argmin(np.abs(zr - zs)))
        one_way = env[k] / env[k].max()
        pred = np.interp(np.array(ys), yr, one_way) ** 2 / np.interp(0.0, yr, one_way) ** 2
        prof_rows.append(("sí" if lens else "no", f"{fwhm_1d(yr, one_way) * 1e3:.2f}",
                          f"{fwhm_1d(yr, one_way**2) * 1e3:.2f}", " / ".join(f"{v:.2f}" for v in ratio_y),
                          " / ".join(f"{v:.2f}" for v in pred)))
        for zz in (probe.z + 7.5e-3, zs, probe.z + 19e-3):
            kz = int(np.argmin(np.abs(zr - zz)))
            p = env[kz] / env[kz].max()
            lens_rows.append(("sí" if lens else "no", f"{(zr[kz] - probe.z) * 1e3:.1f}", f"{fwhm_1d(yr, p) * 1e3:.2f}",
                              f"{fwhm_1d(yr, p**2) * 1e3:.2f}", f"{env[kz].max():.3g}"))
    g, probe, lam = _linear_setup(True)
    yrow = np.unique(g.y[probe._cells(g)[1]])
    zs = probe.z + 15e-3
    f_el = 15e-3 / (yrow.size * g.dx)
    th_one = theoretical_lateral_fwhm(yrow, zs, lam, f_el, "rect", array_z=probe.z)
    th_two = theoretical_lateral_fwhm(yrow, zs, lam, f_el, "rect", two_way=True, array_z=probe.z)
    print()
    print("PSF en el plano B (dispersor en x = 1.5 mm, y = 0, a 15 mm de la sonda; Hann, F# = 1.5):\n")
    table(("lente", "FWHM lateral (mm)", "teoría (mm)", "error", "FWHM axial (mm)", "teoría h∗h / con f² (mm)",
           "error de profundidad (mm)"), rows)
    print(f"Teoría de la lente en su focal (apertura de {yrow.size} filas = {yrow.size * g.dx * 1e3:.1f} mm, "
          f"F#_elev = {f_el:.2f}, monocromática): {th_one * 1e3:.2f} mm de ida y {th_two * 1e3:.2f} mm de ida y "
          f"vuelta.\n")
    table(("lente", "FWHM de ida en y a 15 mm (mm)", "FWHM de ida y vuelta (mm)",
           f"eco en y = {', '.join(f'{v * 1e3:.1f}' for v in ys)} mm / eco en y = 0",
           "predicho: perfil de ida al cuadrado"), prof_rows)
    print("Perfil del haz de ida en elevación (plano x = 0):\n")
    table(("lente", "profundidad (mm)", "FWHM de ida (mm)", "FWHM de ida y vuelta (mm)", "presión máx. (Pa)"),
          lens_rows)
    gain = store[True][3] / store[False][3]
    print(f"Ganancia del eco con la lente (dispersores en y = 0, a 15 mm, x = {', '.join(f'{x * 1e3:.1f}' for x in xs)}"
          f" mm): {', '.join(f'{20 * np.log10(v):+.1f}' for v in gain)} dB\n")
    np.savez_compressed(os.path.join(OUT, "psf_lineal.npz"),
                        **{f"{name}_{'lente' if lens else 'plana'}": v for lens, val in store.items()
                           for name, v in zip(("y", "z", "env"), val[:3])},
                        **{f"img_{'lente' if lens else 'plana'}": val[4].envelope for lens, val in store.items()},
                        img_x=store[True][4].x, img_z=store[True][4].z)


PARTS = {
    "estabilidad": part_estabilidad,
    "reflexion": part_reflexion,
    "psf": part_psf,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parte", choices=sorted(PARTS), action="append")
    ap.add_argument("--pasos", type=int, default=None, help="pasos de la parte de estabilidad")
    args = ap.parse_args()
    t0 = time.time()
    for name in args.parte or list(PARTS):
        t1 = time.time()
        if name == "estabilidad" and args.pasos:
            part_estabilidad(args.pasos)
        else:
            PARTS[name]()
        print(f"_(parte {name}: {time.time() - t1:.0f} s, pico de memoria del proceso {rss_mib():.0f} MiB)_\n",
              flush=True)
    print(f"Total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
