"""Validación del Bloch espacial 3D (``wavesim.mri.bloch3d``).

Uso (desde la raíz del repositorio; < 2 GB):

    NUMBA_NUM_THREADS=4 PYTHONPATH=$(pwd) python benchmarks/mri3d_bloch_validation.py              # todo (~3 min)
    NUMBA_NUM_THREADS=4 PYTHONPATH=$(pwd) python benchmarks/mri3d_bloch_validation.py --only perfil voxel

Secciones: ``perfil`` (perfil de corte frente a la transformada de Fourier del pulso y frente al del motor 2D),
``voxel`` (señal SE/GRE de un vóxel frente a la ecuación analítica), ``extruido`` (fantoma 2D extruido y cortado frente a
``bloch_scan`` 2D), ``susceptibilidad`` (antebrazo con hueso: Bloch 3D frente al modelo analítico de ``mri_scan3d``) y
``coste`` (µs por isocromato, línea y paso; memoria). Imprime tablas en Markdown.
"""

from __future__ import annotations

import argparse
import resource
import time

import numpy as np

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.materials.mri import GAMMA_BAR, MRI
from wavesim.mri import bloch3d as b3
from wavesim.mri import mri3d as m
from wavesim.mri.sequences import Sequence, signal, tissue_signal
from wavesim.mri.spatial import BlochPhysics, bloch_scan
from wavesim.phantoms import TISSUE_INDEX, Phantom, limb_3d
from wavesim.phantoms.limb3d import Phantom3D, extrude, homogeneous_phantom


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def seccion_perfil() -> None:
    print("\n## Perfil de corte (sinc-Hamming, tbw 4, 1 ms, 5 mm)\n")
    thk = 5e-3
    s, p5 = b3.slice_profile3d(thk, flip=np.radians(5.0), n=481)
    # analítico en ángulo pequeño: |M_xy(s)| = |sum_t b1(t) exp(-i γ G s t)| dt (transformada de Fourier del pulso)
    shape = b3._rf_shape(24, 4.0)
    t = (np.arange(24) + 0.5) / 24 * 1e-3 - 0.5e-3
    grad = 4.0 / (GAMMA_BAR * thk * 1e-3)
    ft = np.abs((shape[None, :] * np.exp(-1j * 2 * np.pi * GAMMA_BAR * grad * s[:, None] * t[None, :])).sum(1))
    ft *= p5.max() / ft.max()
    # el 5° y el pulso real difieren en la normalización de B1: se compara la forma
    err_ft = np.abs(p5 - ft).max() / p5.max()
    s90, p90 = b3.slice_profile3d(thk, n=481)
    sp = m.bloch_slice_profile(thk, n_iso=481)
    f3 = m._fwhm(s90, p90)
    # 2D: eje reescalado a FWHM = espesor; el 3D se reescala igual para comparar la forma
    s2 = np.linspace(-4 * thk, 4 * thk, 481)
    p2 = np.interp(s2, sp.s, sp.w / sp.w.max())
    q3 = np.interp(s2, (s90 / f3) * thk, p90 / p90.max())
    print("| comparación | resultado |\n|---|---|")
    print(f"| 5° frente a la FT del pulso discretizado: error máx / pico | {err_ft:.2e} |")
    print(f"| FWHM del Bloch 3D (90°) / espesor nominal | {f3 / thk:.4f} |")
    print(f"| FWHM nominal del Bloch 2D (`bloch_slice_profile`) / espesor | {sp.fwhm_nominal / thk:.4f} |")
    print(f"| perfiles 3D y 2D (FWHM = espesor): error máx / pico | {np.abs(p2 - q3).max():.2e} |")
    inside = p90[np.abs(s90) <= thk / 2].sum() / p90.sum()
    print(f"| fracción del peso dentro de ±espesor/2 (90°) | {inside:.3f} |")


def seccion_voxel() -> None:
    print("\n## Señal de un vóxel frente a la ecuación analítica (``signal``)\n")
    print("| secuencia | T1 [ms] | T2 [ms] | TR [ms] | TE [ms] | flip | analítica | Bloch 3D | error rel. |")
    print("|---|---|---|---|---|---|---|---|---|")
    casos = [("SE", 900, 80, 500, 40, 90), ("SE", 900, 80, 2000, 20, 90), ("SE", 250, 60, 400, 15, 90),
             ("SE", 1800, 120, 4000, 100, 90), ("GRE", 900, 80, 50, 5, 30), ("GRE", 900, 80, 30, 4, 20),
             ("GRE", 250, 60, 20, 4, 60), ("GRE", 1800, 120, 100, 6, 15)]
    peor = 0.0
    for kind, t1, t2, tr, te, flip in casos:
        seq = Sequence("x", kind, float(tr), float(te), flip_deg=float(flip))
        shape = (16, 8)
        sq = b3.build_sequence(seq, 1.5, mode="3d", fov={"x": 0.016, "y": 0.008}, shape=shape, readout="x",
                               phase=("y",), slice_axis=None, bandwidth=500.0)
        iso = b3.Isochromats3D(np.zeros((1, 3)), np.ones(1), np.array([t1 * 1e-3]), np.array([t2 * 1e-3]), np.zeros(1))
        k = b3.simulate_kspace(iso, sq, "numba")
        ref = float(signal(1.0, t1, t2, t2, seq))
        got = abs(k[shape[1] // 2, shape[0] // 2])
        peor = max(peor, abs(got / ref - 1))
        print(f"| {kind} | {t1} | {t2} | {tr} | {te} | {flip}° | {ref:.5f} | {got:.5f} | {got / ref - 1:+.2e} |")
    print(f"\nError relativo máximo: {peor:.2e}")


def _fantoma_2d() -> Phantom:
    lab = np.full((30, 40), TISSUE_INDEX["water"], int)
    lab[4:9] = TISSUE_INDEX["skin"]
    lab[9:15] = TISSUE_INDEX["fat"]
    lab[15:27, 6:34] = TISSUE_INDEX["muscle"]
    lab[18:24, 16:24] = TISSUE_INDEX["cortical_bone"]
    return Phantom(Grid2D(40, 30, 1e-3), lab)


def seccion_extruido() -> None:
    print("\n## Fantoma extruido en y: Bloch 3D frente a `bloch_scan` 2D (sin artefactos, sin T2')\n")
    print("| secuencia | adquisición 3D | factor de escala 3D/2D | residuo rms / media | correlación | "
          "grasa/músculo 3D | grasa/músculo 2D |")
    print("|---|---|---|---|---|---|---|")
    ph2 = _fantoma_2d()
    ph3 = extrude(ph2, ny=24)
    ph3h = extrude(ph2, ny=8)
    phys = BlochPhysics(chemical_shift=False, susceptibility=False, t2_prime=False)
    for name in ("T1", "GRE"):
        im2 = bloch_scan(ph2, name, 1.5, matrix=(30, 40), snr=0, texture=0.0, bandwidth=300.0, physics=phys)
        a2 = im2.magnitude
        # pulso duro y codificación de fase en y y z: cada plano y es el corte 2D (excitación uniforme)
        imh = b3.bloch_scan3d(ph3h, name, 1.5, mode="3d", matrix=(8, 30, 40), phase="z", bandwidth=300.0)
        # el 2D lee x y codifica z; el corte selectivo en y integra el perfil de corte (flancos incluidos)
        ims = b3.bloch_scan3d(ph3, name, 1.5, mode="slices", matrix=(30, 40), n_slices=1, thickness=4e-3,
                              slice_axis="y", readout="x", phase="z", bandwidth=300.0)
        for etiqueta, a3 in (("pulso duro 3D (8 planos)", np.abs(imh.volume[4])),
                             ("corte selectivo 4 mm", np.abs(ims.volume[0]))):
            sc = float((a3 * a2).sum() / (a2 * a2).sum())
            res = float(np.sqrt(((a3 - sc * a2) ** 2).mean()) / a3.mean())
            r = float(np.corrcoef(a2.ravel(), a3.ravel())[0, 1])
            rm3 = a3[11:13, 5:35].mean() / a3[20:23, 8:14].mean()
            rm2 = a2[11:13, 5:35].mean() / a2[20:23, 8:14].mean()
            print(f"| {name} | {etiqueta} | {sc:.4f} | {res:.3e} | {r:.5f} | {rm3:.4f} | {rm2:.4f} |")


def seccion_susceptibilidad() -> None:
    print("\n## Artefacto de susceptibilidad del hueso (antebrazo, GRE TE 10 ms, 3 T, 100 Hz/píxel, B0 según x)\n")
    ph = limb_3d("antebrazo", dx=1.5e-3, length=24e-3)
    nz, ny, nx = (n // 2 * 2 for n in ph.grid.shape)  # matriz par: el píxel de la imagen es la celda del fantoma
    g = ph.grid
    ph = Phantom3D(Grid3D(nx, ny, nz, g.dx, g.x0, g.y0, g.z0), np.ascontiguousarray(ph.labels[:nz, :ny, :nx]),
                   {k: v[:nz, :ny, :nx] for k, v in ph.masks.items()}, ph.meta)
    mat = (nz, ny, nx)
    seq = Sequence("GRE TE 10", "GRE", 30.0, 10.0, flip_deg=20.0)
    b0, bw = 3.0, 100.0
    phy_s = m.MRI3DPhysics(susceptibility=True, bandwidth=bw)
    t0 = time.perf_counter()
    kw = dict(mode="3d", matrix=(mat[0], mat[1], mat[2]), bandwidth=bw, readout="x", phase="y", n_sub=6)
    base = b3.bloch_scan3d(ph, seq, b0, **kw)
    sus = b3.bloch_scan3d(ph, seq, b0, physics=phy_s, **kw)
    dt = time.perf_counter() - t0
    sl = (slice(0, mat[0]), slice(0, mat[1]), slice(0, mat[2]))
    print("matriz analítica", m.mri_scan3d(ph, seq, b0, voxel=1.5e-3, snr=0).magnitude.shape)
    an0 = m.mri_scan3d(ph, seq, b0, voxel=1.5e-3, snr=0, physics=m.MRI3DPhysics(bandwidth=bw)).magnitude[sl]
    an1 = m.mri_scan3d(ph, seq, b0, voxel=1.5e-3, snr=0, physics=phy_s).magnitude[sl]
    a0, a1 = base.magnitude[sl], sus.magnitude[sl]
    f = m.field_map_hz3d(ph, b0, phy_s)
    print(f"Malla {nz}×{ny}×{nx} de 1.5 mm; {sus.n_isochromats} isocromatos (T2' con 6 cuantiles); "
          f"2 adquisiciones en {dt:.0f} s. |ΔB0| máx {np.abs(f).max():.0f} Hz, p99 {np.percentile(np.abs(f), 99):.0f} Hz "
          f"(desplazamiento máx {np.abs(f).max() / bw:.2f} píxeles).\n")

    def cc(u, v):
        return float(np.corrcoef(u.ravel(), v.ravel())[0, 1])

    print("| comparación | resultado |\n|---|---|")
    print(f"| correlación Bloch 3D (susc.) con analítico (susc.) | {cc(a1, an1):.4f} |")
    print(f"| correlación Bloch 3D (sin susc.) con analítico (sin susc.) | {cc(a0, an0):.4f} |")
    print(f"| correlación Bloch 3D (sin susc.) con analítico (susc.) | {cc(a0, an1):.4f} |")
    d_b, d_a = a1 - a0, an1 - an0
    print(f"| correlación de los mapas de diferencia (susc. − sin susc.) | {cc(d_b, d_a):.3f} |")
    print(f"| Σ|I_susc − I_0| / Σ I_0: Bloch 3D / analítico | {np.abs(d_b).sum() / a0.sum():.4f} / "
          f"{np.abs(d_a).sum() / an0.sum():.4f} |")
    print(f"| Σ I_susc / Σ I_0: Bloch 3D / analítico | {a1.sum() / a0.sum():.4f} / {an1.sum() / an0.sum():.4f} |")


def seccion_coste() -> None:
    print("\n## Coste\n")
    print("| caso | isocromatos | líneas | pasos | tiempo | µs / (isocromato·línea·paso) | RSS máx. del proceso |")
    print("|---|---|---|---|---|---|---|")
    for n_vox, shape in ((16 ** 3, (16, 16, 16)), (24 ** 3, (24, 24, 24))):
        n = shape[0]
        ph = homogeneous_phantom(Grid3D.from_size(n * 1e-3, n * 1e-3, n * 1e-3, 1e-3), "muscle")
        b3.bloch_scan3d(ph, "GRE", 1.5, mode="3d", matrix=(8, 8, 8), bandwidth=400.0)  # compilación
        t0 = time.perf_counter()
        im = b3.bloch_scan3d(ph, "GRE", 1.5, mode="3d", matrix=shape, bandwidth=400.0)
        dt = time.perf_counter() - t0
        sq = im.sequence
        lines = sq.gpe.shape[0]
        steps = sq.n_run
        print(f"| GRE 3D {n}³ | {im.n_isochromats} | {lines} | {steps} | {dt:.2f} s | "
              f"{dt / (im.n_isochromats * lines * steps) * 1e6:.4f} | {_rss_mb():.0f} MB |")
    n = 16
    ph = homogeneous_phantom(Grid3D.from_size(n * 1e-3, n * 1e-3, n * 1e-3, 1e-3), "muscle")
    t0 = time.perf_counter()
    im = b3.bloch_scan3d(ph, "T1", 1.5, mode="slices", matrix=(16, 16), n_slices=3, thickness=4e-3, bandwidth=300.0)
    dt = time.perf_counter() - t0
    sq = im.sequence
    print(f"| SE 2D 3 cortes 16² | {im.n_isochromats} (3 cortes) | {sq.gpe.shape[0]} | {sq.n_run} | {dt:.2f} s | "
          f"{dt / (im.n_isochromats * sq.gpe.shape[0] * sq.n_run) * 1e6:.4f} | {_rss_mb():.0f} MB |")
    t0 = time.perf_counter()
    im = b3.bloch_scan3d(ph, "T1", 1.5, mode="slices", matrix=(16, 16), n_slices=1, thickness=4e-3, bandwidth=300.0,
                         backend="numpy")
    print(f"\nRespaldo numpy, SE 1 corte 16²: {time.perf_counter() - t0:.1f} s ({im.n_isochromats} isocromatos).")
    print(f"\nTabla de T1/T2 usada: músculo a 1.5 T PD, T1, T2 = {MRI['muscle'].at_field(1.5)[:3]}; "
          f"muestras de tissue_signal GRE = {tissue_signal('muscle', 'GRE', 1.5):.4f}")


SECCIONES = {"perfil": seccion_perfil, "voxel": seccion_voxel, "extruido": seccion_extruido,
             "susceptibilidad": seccion_susceptibilidad, "coste": seccion_coste}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(SECCIONES), default=list(SECCIONES))
    args = ap.parse_args()
    for k in args.only:
        t0 = time.perf_counter()
        SECCIONES[k]()
        print(f"\n_({k}: {time.perf_counter() - t0:.1f} s)_")


if __name__ == "__main__":
    main()
