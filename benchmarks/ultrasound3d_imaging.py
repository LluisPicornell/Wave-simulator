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
        cells, cells2 = [], []
        for ratio in (0.0, 0.2, 0.5):
            err, nt = reflection(vals, kind, ratio, factor=factor)
            cells.append(f"{20 * np.log10(err):.1f} dB")
            cells2.append(f"{20 * np.log10(reflection_2d(vals, kind, ratio, factor=factor)):.1f} dB")
        rows.append((name + ", 3D", *cells, nt))
        rows.append((name + ", 2D (misma medida)", *cells2, "—"))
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
    # 4 mm entre dispersores (el doble del FWHM lateral con F# = 1): sus PSF no se mezclan
    xs = (-4.0e-3, 0.0, 4.0e-3)
    ys = (0.8e-3, 1.6e-3, 2.4e-3)
    rows, prof_rows, lens_rows = [], [], []
    store = {}
    for lens in (True, False):
        g, probe, lam = _linear_setup(lens)
        zs = probe.z + 15e-3
        scans = []
        for offsets in ((0.0,) * 3, ys):
            med = point_scatterer_medium_3d(g, F_PSF, [(x, y, zs) for x, y in zip(xs, offsets)])
            rec, yr, zr = _profile_receiver(g)
            t0 = time.time()
            sc = simulate_bmode_3d(homogeneous_phantom(g), F_PSF, probe, c0=C_W, medium=med, n_mechanisms=0,
                                   tgc_db_per_cm=0, pixel=lam / 12, f_number=1.0,
                                   record=None if scans else {"perfil": rec})
            scans.append(sc)
            print(f"- lente {'sí' if lens else 'no'}, y = {[round(v * 1e3, 1) for v in offsets]} mm: "
                  f"{g.nx}×{g.ny}×{g.nz} = {g.size / 1e6:.2f} Mceldas, {sc.nt} pasos, {time.time() - t0:.0f} s "
                  f"(FDTD {sc.elapsed_s:.0f} s), memoria del solver {sc.memory_bytes / 2**20:.0f} MiB", flush=True)
        a = scans[0]
        img = a.image
        q = psf_fwhm(img.envelope, img.x, img.z, xs[1], zs, search=1.5e-3)
        th_lat = theoretical_lateral_fwhm(probe.element_x, zs, lam, 1.0, "hann", array_z=probe.z, x_center=xs[1])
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
    print("PSF en el plano B (dispersor en x = 0, y = 0, a 15 mm de la sonda; Hann, F# = 1):\n")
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


def reflection_2d(vals, kind, ratio, n_in=30, npml=10, ppw=10.0, factor=3):
    """La medida de ``reflection`` con el solver 2D (mismo método, para comparar 2D y 3D)."""
    from wavesim.core.grid import Grid2D
    from wavesim.phantoms.phantom import Phantom
    from wavesim.ultrasound import ElasticMedium, ElasticSolver, Source

    c_min = vals[2] if vals[2] > 0 else vals[1]
    f0 = 1e6
    dx = c_min / (ppw * f0)
    out = {}
    for big in (False, True):
        n = n_in + 2 * npml if not big else factor * (n_in + 2 * npml)
        g = Grid2D(n, n, dx)
        z = np.zeros((n, n))
        med = ElasticMedium(*(np.full((n, n), v) for v in vals), z, z.copy(), np.zeros(0), f0)
        # el dt del 3D (cfl 0.9 con √3 en lugar de √2)
        s = ElasticSolver(Phantom(g, np.zeros(g.shape, np.int16)), f0, npml=npml, medium=med,
                          pml_ratio=ratio if not big else 0.0, cfl=0.9 * np.sqrt(2.0 / 3.0))
        c = n // 2
        lo = c - n_in // 2
        band = np.zeros((n, n), bool)
        band[lo:lo + n_in, lo:lo + n_in] = True
        band[lo + 10:lo + n_in - 10, lo + 10:lo + n_in - 10] = False
        nt = int((n_in + 4 * ppw) * dx / (c_min * s.dt))
        s.add_source(Source(np.array([c]), np.array([c]), np.array([0]), gaussian_pulse(s.time_axis(nt), f0)[None, :],
                            kind))
        rec = []
        for it in range(nt):
            s.step(it)
            rec.append(np.array((s.pressure() if kind == "pressure" else s.vz)[band]))
        out[big] = np.array(rec)
    return float(np.abs(out[False] - out[True]).max() / np.abs(out[True]).max())


# ----------------------------------------------------------------------------
# 4. Sonda matricial: PSF volumétrica, ondas planas, focalizada, STA (FMC)
# ----------------------------------------------------------------------------
def part_matricial():
    from wavesim.ultrasound.beamforming3d import das_3d
    from wavesim.ultrasound.fmc import synthesize_rf
    from wavesim.ultrasound.fmc3d import acquire_fmc_3d, blank_direct_3d, sta_image_3d
    from wavesim.ultrasound.scan3d import simulate_scan_3d
    from wavesim.ultrasound.transducer3d import MatrixArray

    print("## Sonda matricial 16 × 16 (λ/2, 1.5 MHz, agua, dispersor a 10 mm): PSF volumétrica\n")
    lam = C_W / F_PSF
    dx = lam / 10
    npml = 10
    margin = (npml + 3) * dx
    ap = 16 * lam / 2
    n_xy = int(round((ap + 2 * margin + 3e-3) / dx))
    nz = int(round((10e-3 + 2 * margin + 3e-3) / dx))
    g = Grid3D(n_xy, n_xy, nz, dx, -(n_xy - 1) * dx / 2, -(n_xy - 1) * dx / 2, 0.0)
    probe = MatrixArray(nx_el=16, ny_el=16, pitch=lam / 2, z=margin, f0=F_PSF)
    xs, ys, zs = 0.3e-3, -0.4e-3, margin + 10e-3
    med = point_scatterer_medium_3d(g, F_PSF, [(xs, ys, zs)], contrast=10.0)
    ph = homogeneous_phantom(g)
    print(f"Malla {g.nx}×{g.ny}×{g.nz} = {g.size / 1e6:.2f} Mceldas; F# de recepción 1.5 (Hann en x y en y).\n")
    px = lam / 10
    ax = np.arange(-3e-3, 3e-3 + 1e-9, px)
    az = np.arange(zs - 2.5e-3, zs + 2.5e-3 + 1e-9, px)
    common = dict(c0=C_W, medium=med, n_mechanisms=0, npml=npml, tgc_db_per_cm=0, f_number=1.5)
    cases = [("onda plana (0°, 0°)", "plane", dict(angles=((0.0, 0.0),))),
             ("5 ondas planas (0°; ±6° az.; ±6° elev.)", "plane",
              dict(angles=((0.0, 0.0), (-6.0, 0.0), (6.0, 0.0), (0.0, -6.0), (0.0, 6.0)))),
             ("focalizada en el dispersor (F# 2)", "focused",
              dict(focus_lines=[xs], focus_depth=zs, tx_f_number=2.0))]
    th_x = theoretical_lateral_fwhm(np.unique(probe.positions[:, 0]), zs, lam, 1.5, "hann", array_z=probe.z,
                                    x_center=xs)
    th_y = theoretical_lateral_fwhm(np.unique(probe.positions[:, 1]), zs, lam, 1.5, "hann", array_z=probe.z,
                                    x_center=ys)
    th_fx = theoretical_lateral_fwhm(np.unique(probe.positions[:, 0]), zs, lam, 1.5, "hann", two_way=True,
                                     array_z=probe.z, x_center=xs, tx_f_number=2.0)
    rows = []
    results = {}
    for name, mode, kw in cases:
        t0 = time.time()
        sc = simulate_scan_3d(ph, F_PSF, mode, probe, image="bplane", y_plane=ys, **common, **kw)
        # volumen pequeño alrededor del dispersor con las mismas señales
        Z, Y, X = np.meshgrid(az, ys + ax, xs + ax, indexing="ij")
        tx = sc.transmits
        if mode == "focused":
            for t_ in tx:
                t_.pixel_mask = None
        vol, cf = das_3d(sc.rf, tx, sc.t, probe, X, Y, Z, C_W, 1.5, "hann", coherence=True)
        env = np.abs(vol)
        r = _psf3d(env, xs + ax, ys + ax, az)
        results[name] = env
        th = th_fx if mode == "focused" else th_x
        rows.append((name, len(tx), f"{r['x'] * 1e3:.2f}", f"{r['y'] * 1e3:.2f}",
                     f"{th * 1e3:.2f}" if mode == "focused" else f"{th_x * 1e3:.2f} / {th_y * 1e3:.2f}",
                     f"{r['z'] * 1e3:.3f}", f"({r['dx'] * 1e3:+.2f}, {r['dy'] * 1e3:+.2f}, {r['dz'] * 1e3:+.2f})",
                     f"{r['side_db']:.0f}", f"{cf.max():.2f}", f"{sc.elapsed_s:.0f}", f"{time.time() - t0:.0f}"))
        print(f"- {name}: {len(tx)} emisiones, {sc.nt} pasos, FDTD {sc.elapsed_s:.0f} s, memoria del solver "
              f"{sc.memory_bytes / 2**20:.0f} MiB", flush=True)
    # STA dispersa con una FMC de 4 × 4 emisores (uno de cada 4 en x y en y) y los 256 receptores
    sub = np.array([m * 16 + n for m in range(1, 16, 4) for n in range(1, 16, 4)])
    t0 = time.time()
    fmc = acquire_fmc_3d(ph, probe, F_PSF, tx_elements=sub, npml=npml, medium=med, n_mechanisms=0)
    t_fmc = time.time() - t0
    rf = blank_direct_3d(fmc, C_W)
    Z, Y, X = np.meshgrid(az, ys + ax, xs + ax, indexing="ij")
    vol, cf = sta_image_3d(rf, fmc, X, Y, Z, C_W, f_number=1.5, window="hann", coherence=True)
    env = np.abs(vol)
    r = _psf3d(env, xs + ax, ys + ax, az)
    results["STA 4×4 emisores"] = env
    rows.append(("STA (FMC de 4 × 4 emisores, 256 receptores)", sub.size, f"{r['x'] * 1e3:.2f}",
                 f"{r['y'] * 1e3:.2f}", "—", f"{r['z'] * 1e3:.3f}",
                 f"({r['dx'] * 1e3:+.2f}, {r['dy'] * 1e3:+.2f}, {r['dz'] * 1e3:+.2f})", f"{r['side_db']:.0f}",
                 f"{cf.max():.2f}", f"{fmc.elapsed_s:.0f}", f"{t_fmc:.0f}"))
    # la onda plana sintetizada de esa FMC (sólo 16 emisores): lóbulos de rejilla de la apertura de emisión dispersa
    synth = synthesize_rf(fmc, probe.plane_wave_delays(0.0, 0.0, C_W)[sub])
    print()
    table(("emisión", "emisiones", "FWHM x (mm)", "FWHM y (mm)", "teoría x / y (mm)", "FWHM axial (mm)",
           "error de posición (mm)", "lóbulo máx. fuera de ±2 FWHM (dB)", "CF máx.", "FDTD (s)", "total (s)"), rows)
    print(f"Teoría: diagrama monocromático de la apertura dinámica (Hann, F# 1.5) a lo largo de x y de y; la "
          f"focalizada, ida y vuelta con F# 2 en emisión. Onda plana sintetizada de los 16 emisores de la FMC: "
          f"energía {np.sum(synth**2):.3g} (unidades arbitrarias), {synth.shape[0]} receptores.\n")
    np.savez_compressed(os.path.join(OUT, "psf_matricial.npz"), x=xs + ax, y=ys + ax, z=az,
                        **{f"vol{k}": v for k, v in enumerate(results.values())}, names=np.array(list(results)))


def _psf3d(env, x, y, z):
    """FWHM en x, y, z que pasan por el máximo del volumen, su posición y el mayor lóbulo lejos del pico."""
    k, j, i = np.unravel_index(np.argmax(env), env.shape)
    fx, fy, fz = fwhm_1d(x, env[k, j, :]), fwhm_1d(y, env[k, :, i]), fwhm_1d(z, env[:, j, i])
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    far = (np.abs(X - x[i]) > 2 * fx) | (np.abs(Y - y[j]) > 2 * fy) | (np.abs(Z - z[k]) > 2 * fz)
    side = 20 * np.log10(env[far].max() / env.max()) if far.any() else float("nan")
    return {"x": fx, "y": fy, "z": fz, "dx": x[i] - (x[0] + x[-1]) / 2, "dy": y[j] - (y[0] + y[-1]) / 2,
            "dz": z[k] - (z[0] + z[-1]) / 2, "side_db": side}


# ----------------------------------------------------------------------------
# 5. Igualdad con el 2D en una tibia extruida
# ----------------------------------------------------------------------------
def part_extrusion():
    from wavesim.phantoms import Fracture, longitudinal_limb
    from wavesim.phantoms.limb3d import extrude
    from wavesim.ultrasound import simulate_bmode
    from wavesim.ultrasound.elastic3d import extrude_medium
    from wavesim.ultrasound.elastic_fdtd import _layer_crosses_pml
    from wavesim.ultrasound.medium import elastic_medium

    f0 = 2e6
    print("## Tibia 2D extruida en y: B-mode 3D (sonda lineal sin lente en todo y) frente a simulate_bmode 2D\n")
    ph = longitudinal_limb("tibia", Fracture(displacement=1e-3, gap=0.5e-3), width=12e-3, depth=16e-3,
                           dx=1450 / f0 / 8, seed=1)
    g = ph.grid
    med = elastic_medium(ph, f0, 2, scattering=0.0)  # sin speckle: el 3D extruido no lo tiene
    arr = LinearArray(n_elements=26, pitch=1540 / f0 / 2, z=g.z0 + 13 * g.dx, x_center=g.x0 + g.width / 2 - g.dx / 2,
                      f0=f0)
    angles = (-8.0, 0.0, 8.0)
    t0 = time.time()
    s2 = simulate_bmode(ph, f0, arr, angles=angles, medium=med, npml=10, cfl=0.6)
    t2 = time.time() - t0
    ny = 4
    t0 = time.time()
    s3 = simulate_bmode_3d(extrude(ph, ny=ny), f0, LinearArray3D(arr, height=None), angles=angles,
                           medium=extrude_medium(med, ny), npml=(10, 0, 10), dt=s2.results[0].dt)
    t3 = time.time() - t0
    a, b = s2.image.envelope, s3.image.envelope
    rf_err = max(float(np.abs(x - y).max() / np.abs(x).max()) for x, y in zip(s2.rf, s3.rf))
    db_err = float(np.abs(s2.image.db - s3.image.db)[s2.image.db > -40].max())
    table(("magnitud", "valor"), [
        ("malla 2D / 3D", f"{g.nx}×{g.nz} / {g.nx}×{ny}×{g.nz}"),
        ("cociente M-PML 2D / 3D", f"{0.5 if _layer_crosses_pml(med.cs > 0, 10) else 0.0} / {s3.pml_ratio}"),
        ("pasos por emisión", s3.nt),
        ("máx |Δrf| / máx |rf|", f"{rf_err:.1e}"),
        ("máx |Δenvolvente| / máx", f"{np.abs(a - b).max() / a.max():.1e}"),
        ("máx |ΔdB| (píxeles > −40 dB)", f"{db_err:.1e}"),
        ("tiempo 2D / 3D (s)", f"{t2:.0f} / {t3:.0f}"),
    ])


# ----------------------------------------------------------------------------
# 6. Caso de aplicación: tibia de limb_3d
# ----------------------------------------------------------------------------
APP_F0 = 2e6
APP_BOX = (14e-3, 10e-3, 20e-3)  # x (eje del hueso) × y × z


def _app_cases():
    from wavesim.phantoms import Fracture3D

    return {
        "sana": None,
        "fractura desplazada": Fracture3D(displacement=1.0e-3, gap=0.5e-3),
        # fisura parcial: 0.15 mm (al menos una celda), 30 % de la cortical y 120° del perímetro hacia la sonda
        "fisura (0.15 mm)": Fracture3D(kind="fisura", gap=0.15e-3, depth_fraction=0.3, hematoma_thickness=0.3e-3,
                                       hematoma_length=4e-3, min_gap_cells=1, arc_deg=120.0),
    }


def part_aplicacion(f0=APP_F0, ppw=10.0):
    from wavesim.analysis import dilate, fracture_visibility, resample_mask_apparent_depth
    from wavesim.phantoms import limb_3d
    from wavesim.ultrasound import simulate_bmode
    from wavesim.ultrasound.scan3d import default_probe_3d

    dx = 1457.0 / f0 / ppw  # la S transversal de la cortical anisótropa es la onda más lenta
    nx, ny, nz = (int(round(s / dx)) for s in APP_BOX)
    g = Grid3D(nx, ny, nz, dx, -(nx // 2) * dx, -(ny // 2) * dx, 0.0)
    print(f"## Tibia (limb_3d 'pierna', cuerpo normal) a {f0 / 1e6:.1f} MHz: B-mode 3D frente al 2D del corte y = 0\n")
    print(f"Malla {nx}×{ny}×{nz} = {g.size / 1e6:.2f} Mceldas (dx = {dx * 1e6:.0f} µm, "
          f"{APP_BOX[0] * 1e3:.0f} × {APP_BOX[1] * 1e3:.0f} × {APP_BOX[2] * 1e3:.0f} mm), cortical anisótropa, "
          f"1 mecanismo de atenuación, CPML de 10 celdas. Onda plana a 0°.\n", flush=True)
    kw = dict(npml=10, n_mechanisms=1, anisotropic_bone=True)
    rows, cost, store = [], [], {}
    for name, fr in _app_cases().items():
        t0 = time.time()
        ph = limb_3d("pierna", fr, grid=g, seed=0)
        t_ph = time.time() - t0
        top = ph.meta["bone_top_depth"]
        lin = default_probe_3d(ph, f0, "linear", 10)
        lin.elevation_focus = top - lin.z  # lente enfocada en la superficie del hueso
        mat = default_probe_3d(ph, f0, "matrix", 10)
        out = {}
        for pname, probe, image in (("lineal", lin, "bplane"), ("matricial", mat, "volume")):
            t0 = time.time()
            sc = simulate_bmode_3d(ph, f0, probe, image=image, **kw)
            el = time.time() - t0
            cost.append((name, pname, f"{probe.n_elements}", sc.nt, f"{sc.memory_bytes / 2**20:.0f}",
                         f"{rss_mib():.0f}", f"{sc.pml_ratio:.1f}", f"{sc.elapsed_s:.0f}", f"{el:.0f}"))
            print(f"- {name}, sonda {pname} ({probe.n_elements} elementos): {sc.nt} pasos, FDTD {sc.elapsed_s:.0f} s, "
                  f"total {el:.0f} s, M-PML {sc.pml_ratio}, solver {sc.memory_bytes / 2**20:.0f} MiB, "
                  f"pico del proceso {rss_mib():.0f} MiB", flush=True)
            out[pname] = sc.image
        sl = ph.slice_y(0.0)
        t0 = time.time()
        s2 = simulate_bmode(sl, f0, lin.array, angles=(0.0,), **kw)
        print(f"- {name}, 2D: {s2.t.size} pasos, {time.time() - t0:.0f} s", flush=True)
        out["2D"] = s2.image
        roi_mask = sl.fracture_mask | sl.masks["hematoma"]
        store[name] = (out, sl, roi_mask, top, lin.z, t_ph)
    # --- métricas
    healthy = store["sana"][0]
    lin_z = store["sana"][4]
    for name, (out, sl, roi_mask, top, z_p, _) in store.items():
        for method in ("2D", "lineal", "matricial"):
            img = out[method] if method != "matricial" else out[method].plane("y", 0.0)
            ref = healthy[method] if method != "matricial" else healthy[method].plane("y", 0.0)
            shadow = _shadow_db(img, top)
            under = _under_fracture_db(img, ref, top)
            if name == "sana":
                rows.append((name, method, "—", "—", f"{shadow:.1f}", "—"))
                continue
            roi = dilate(resample_mask_apparent_depth(sl, roi_mask, img.x, img.z, z_p), 4) if roi_mask.any() else None
            v = fracture_visibility(ref.db, img.db, roi)
            rows.append((name, method, f"{v['mean_abs_change']:.1f}", f"{v['change_ratio']:.2f}", f"{shadow:.1f}",
                         f"{under:+.1f}"))
    print()
    table(("caso", "imagen", "cambio medio en la ROI (dB)", "razón de energía", "sombra: marrow − superficie (dB)",
           "bajo la fractura − sana (dB)"), rows)
    print("ROI: fractura + hematoma del corte y = 0 en profundidad aparente, dilatada 4 px. Sombra: media en dB "
          "(imagen normalizada a su máximo) en |x| ≤ 5 mm desde 4.5 mm bajo la superficie del hueso, menos la media "
          "en la banda de ±0.5 mm de la superficie. «Bajo la fractura»: media en dB en |x| ≤ 1 mm desde 4.5 mm bajo "
          "la superficie, imagen fracturada menos sana (las dos con la normalización de la sana).\n")
    table(("caso", "sonda", "elementos", "pasos", "memoria del solver (MiB)", "pico del proceso (MiB)", "M-PML",
           "FDTD (s)", "total (s)"), cost)
    # --- datos para la figura
    data = {}
    for k, (out, sl, _, top, _, _) in enumerate(store.values()):
        for method in ("2D", "lineal"):
            data[f"{k}_{method}_env"] = out[method].envelope
        v = out["matricial"]
        data[f"{k}_vol_env"] = v.envelope
        data[f"{k}_labels"] = sl.labels
        data[f"{k}_top"] = top
    data.update(x2=healthy["2D"].x, z2=healthy["2D"].z, xl=healthy["lineal"].x, zl=healthy["lineal"].z,
                xv=healthy["matricial"].x, yv=healthy["matricial"].y, zv=healthy["matricial"].z, gx=g.x, gz=g.z,
                names=np.array(list(store)), probe_z=lin_z)
    np.savez_compressed(os.path.join(OUT, "tibia3d.npz"), **data)
    figure_aplicacion()


def _norm_db(env, ref_max):
    return 20 * np.log10(np.maximum(env / ref_max, 1e-5))


def _shadow_db(img, top):
    """Media en dB bajo la cortical (desde 4.5 mm bajo la superficie) menos la media en la superficie (±0.5 mm)."""
    db = _norm_db(img.envelope, img.envelope.max())
    xm = np.abs(img.x) <= 5e-3
    surf = (np.abs(img.z - top) <= 0.5e-3)[:, None] & xm[None, :]
    deep = (img.z >= top + 4.5e-3)[:, None] & xm[None, :]
    if not deep.any():
        return float("nan")
    return float(db[deep].mean() - db[surf].mean())


def _under_fracture_db(img, ref, top):
    m = ref.envelope.max()
    sel = (img.z >= top + 4.5e-3)[:, None] & (np.abs(img.x) <= 1e-3)[None, :]
    if not sel.any():
        return float("nan")
    return float(_norm_db(img.envelope, m)[sel].mean() - _norm_db(ref.envelope, m)[sel].mean())


def figure_aplicacion(path=None):
    """Figura ``docs/img/ultrasonido3d.png`` a partir de ``tibia3d.npz`` (sin volver a simular)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(os.path.join(OUT, "tibia3d.npz"))
    names = list(d["names"])
    path = path or os.path.join(os.path.dirname(__file__), "..", "docs", "img", "ultrasonido3d.png")
    fig, axes = plt.subplots(4, len(names), figsize=(4.0 * len(names), 13.0), constrained_layout=True)
    dr = 50.0

    def show(ax, env, x, z, title, ref):
        db = np.clip(_norm_db(env, ref), -dr, 0)
        im = ax.imshow(db, extent=(x[0] * 1e3, x[-1] * 1e3, z[-1] * 1e3, z[0] * 1e3), cmap="gray", vmin=-dr, vmax=0,
                       aspect="equal")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x, eje del hueso (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
        return im

    for k, name in enumerate(names):
        e2, el, ev = d[f"{k}_2D_env"], d[f"{k}_lineal_env"], d[f"{k}_vol_env"]
        r2, rl, rv = (d[f"0_{m}_env"].max() for m in ("2D", "lineal", "vol"))
        show(axes[0, k], e2, d["x2"], d["z2"], f"{name}: 2D (corte y = 0, placa)", r2)
        show(axes[1, k], el, d["xl"], d["zl"], f"{name}: 3D, sonda lineal con lente", rl)
        j0 = int(np.argmin(np.abs(d["yv"])))
        show(axes[2, k], ev[:, j0, :], d["xv"], d["zv"], f"{name}: 3D matricial, plano B y = 0", rv)
        # C-scan: máximo en ±0.6 mm alrededor de la profundidad aparente del eco del hueso sano en el centro
        # (la banda sigue la curvatura del tubo en y, ~0.4 mm a 3 mm del eje)
        h0 = d["0_vol_env"]
        kz = int(np.argmax(h0[:, j0, h0.shape[2] // 2]))
        band = np.abs(d["zv"] - d["zv"][kz]) <= 0.6e-3
        cs = ev[band].max(axis=0)
        ax = axes[3, k]
        db = np.clip(_norm_db(cs, rv), -dr, 0)
        im = ax.imshow(db, extent=(d["xv"][0] * 1e3, d["xv"][-1] * 1e3, d["yv"][-1] * 1e3, d["yv"][0] * 1e3),
                       cmap="gray", vmin=-dr, vmax=0, aspect="equal")
        ax.set_title(f"{name}: C-scan matricial, z = {d['zv'][kz] * 1e3:.1f} ± 0.6 mm", fontsize=9)
        ax.set_xlabel("x, eje del hueso (mm)", fontsize=8)
        ax.set_ylabel("y (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
    for r in range(3):
        axes[r, 0].set_ylabel("profundidad (mm)", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.4, label="dB (respecto al máximo de la sana)")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Figura: {os.path.relpath(path)}")


PARTS = {
    "estabilidad": part_estabilidad,
    "reflexion": part_reflexion,
    "psf": part_psf,
    "matricial": part_matricial,
    "extrusion": part_extrusion,
    "aplicacion": part_aplicacion,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parte", choices=sorted(PARTS), action="append")
    ap.add_argument("--pasos", type=int, default=None, help="pasos de la parte de estabilidad")
    ap.add_argument("--solo-figura", action="store_true", help="aplicacion: rehace la figura con los datos guardados")
    args = ap.parse_args()
    t0 = time.time()
    for name in args.parte or list(PARTS):
        t1 = time.time()
        if name == "estabilidad" and args.pasos:
            part_estabilidad(args.pasos)
        elif name == "aplicacion" and args.solo_figura:
            figure_aplicacion()
        else:
            PARTS[name]()
        print(f"_(parte {name}: {time.time() - t1:.0f} s, pico de memoria del proceso {rss_mib():.0f} MiB)_\n",
              flush=True)
    print(f"Total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
