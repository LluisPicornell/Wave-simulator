"""Validación de la óptica 3D (Monte Carlo en vóxeles y difusión 3D) y aplicación al antebrazo a 800 nm.

Uso (desde la raíz del repositorio; un hilo y < 2 GB):

    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/optics3d_validation.py            # todo (~25 min)
    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/optics3d_validation.py --quick     # ~3 min
    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/optics3d_validation.py --only mcml radial limb

Secciones: ``mcml`` (totales de las seis losas de ``cross_optica`` con bordes periódicos), ``extruido`` (3D de un
fantoma 2D extruido frente al Monte Carlo 2D), ``radial`` (haz fino 3D: reflectancia integrada en y frente al
``R2d`` de MCML guardado en ``benchmarks/data/cross_optica``), ``difusion`` (fuente puntual analítica y convergencia
en ``dx``) y ``limb`` (antebrazo de ``limb_3d``). Imprime tablas en Markdown.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cross_optica as co  # noqa: E402

from wavesim.core.grid import Grid2D  # noqa: E402
from wavesim.core.grid3d import Grid3D  # noqa: E402
from wavesim.em import montecarlo as mc  # noqa: E402
from wavesim.em import optics3d as o  # noqa: E402
from wavesim.materials import optical  # noqa: E402
from wavesim.phantoms import TISSUE_INDEX, Phantom, limb_3d  # noqa: E402
from wavesim.phantoms.limb3d import extrude, homogeneous_phantom  # noqa: E402


def seccion_mcml(n_photons: int, n_seeds: int) -> None:
    print("\n## Totales de losas periódicas 3D frente a MCML (4 x 4e6 fotones guardados)\n")
    print("| caso | total | MCML | MC 3D | diferencia | 3D - MCML (σ) |\n|---|---|---|---|---|---|")
    for name, (layers, n_t, _) in co.CASES.items():
        # capas homogéneas por filas: mapas por capa de cross_optica, replicados en 2x2 columnas periódicas
        dx = 2.5e-4
        mua, mus, gg = co.layer_maps(layers, dx)
        nz = mua.size
        m = o.MCMedium3D(np.broadcast_to(mua[:, None, None], (nz, 2, 2)).copy(),
                         np.broadcast_to(mus[:, None, None], (nz, 2, 2)).copy(),
                         np.broadcast_to(gg[:, None, None], (nz, 2, 2)).copy(), np.full((nz, 2, 2), n_t),
                         np.ones((nz, 2, 2), bool), dx, 1.0)
        ref = np.load(co.DATA / f"mcml_{name}.npz")["tot"]
        rm, rs = co.mean_sem(ref)
        vals = []
        for sd in range(n_seeds):
            r = o.simulate_mc3d(m, n_photons, "top", periodic=(True, True), seed=sd, n_batches=4)
            vals.append([r.specular, r.reflectance, r.absorbed_total, r.transmittance])
        wm, ws = co.mean_sem(np.array(vals))
        for i, nombre in enumerate(co.TOT_NAMES):
            se = np.hypot(rs[i], ws[i])
            print(f"| {name} | {nombre} | {rm[i]:.5f} ± {rs[i]:.5f} | {wm[i]:.5f} ± {ws[i]:.5f} | {wm[i] - rm[i]:+.5f} "
                  f"| {(wm[i] - rm[i]) / se if se > 0 else float('nan'):+.1f} |")


def seccion_extruido(n_photons: int) -> None:
    print("\n## Fantoma 2D extruido: 3D frente a Monte Carlo 2D (x periódica, 800 nm)\n")
    dx = 5e-4
    lab = np.full((30, 4), TISSUE_INDEX["air"], int)
    lab[2:8] = TISSUE_INDEX["skin"]
    lab[8:14] = TISSUE_INDEX["fat"]
    lab[14:28] = TISSUE_INDEX["muscle"]
    ph2 = Phantom(Grid2D(4, 30, dx), lab)
    t = time.perf_counter()
    r2 = mc.simulate(mc.medium_from_phantom(ph2, 800.0), n_photons, "top", periodic_x=True, seed=1, backend="numba",
                     n_batches=10)
    t2 = time.perf_counter() - t
    t = time.perf_counter()
    r3 = o.simulate_mc3d(o.medium3d_from_phantom(extrude(ph2, ny=4), 800.0), n_photons, "top", periodic=(True, True),
                         seed=2, n_batches=10)
    t3 = time.perf_counter() - t
    print("| total | MC 2D | MC 3D | 3D - 2D |\n|---|---|---|---|")
    for n in ("specular", "reflectance", "transmittance", "absorbed_total"):
        a, b = getattr(r2, n), getattr(r3, n)
        s2, s3 = r2.sem.get(n, 0.0), r3.sem.get(n, 0.0)
        print(f"| {n} | {a:.5f} ± {s2:.5f} | {b:.5f} ± {s3:.5f} | {b - a:+.5f} |")
    print(f"\nTiempo: 2D {t2:.1f} s, 3D {t3:.1f} s ({n_photons:.0e} fotones; 3D {n_photons / t3:.0f} fotones/s)")


def seccion_radial(case: str, n_photons: int) -> None:
    layers, n_t, desc = co.CASES[case]
    a, s, g = co.tissue_props(layers[0][0])
    th = sum(d for _, d in layers)
    dx, nxy = 2.5e-4, 161
    m = o.slab_medium3d(a, s, g, th, n=n_t, dx=dx, nxy=nxy)
    m.x0 = m.y0 = -(nxy // 2) * dx
    t = time.perf_counter()
    r = o.simulate_mc3d(m, n_photons, "pencil", position=(0.0, 0.0, -dx), n_batches=8)
    sec = time.perf_counter() - t
    ref = np.load(co.DATA / f"mcml_{case}.npz")
    rm, rs = co.mean_sem(ref["tot"])
    print(f"\n## Haz fino 3D frente a MCML: {desc}  ({n_photons:.0e} fotones, {sec:.0f} s, malla {m.shape})\n")
    print("| total | MCML | MC 3D ± e.e. |\n|---|---|---|")
    for i, name in enumerate(co.TOT_NAMES):
        v = [r.specular, r.reflectance, r.absorbed_total, r.transmittance][i]
        e = r.sem.get(["specular", "reflectance", "absorbed_total", "transmittance"][i], 0.0)
        print(f"| {name} | {rm[i]:.5f} ± {rs[i]:.5f} | {v:.5f} ± {e:.5f} |")
    print(f"| lateral | - | {r.lateral:.2e} |")
    prof = o.line_profile(r.reflectance_map, dx)
    c = nxy // 2
    fold = prof[c:].copy()
    fold[1:] = 0.5 * (fold[1:] + prof[c - 1::-1][:c])
    # Integral acumulada F(x) = int_0^x R2d dx en los bordes de columna (la columna central cuenta a medias), que
    # se interpola a los bordes de cada intervalo: así no depende de que las columnas de 0.25 mm (3D) y de
    # 0.1 mm (MCML) caigan en los mismos intervalos.
    ref2 = ref["R2d"].mean(0)

    def acumulada(perfil, d):
        bordes = (np.arange(perfil.size) + 0.5) * d * 1e3
        f = np.cumsum(np.r_[0.5 * perfil[0], perfil[1:]]) * d
        return np.r_[0.0, bordes], np.r_[0.0, f]

    x3, f3 = acumulada(fold, dx)
    xr, fr = acumulada(ref2, co.DX)
    print("\nReflectancia difusa integrada en y, R2d(x), por intervalo de x (fracción incidente, semiperfil x >= 0):\n")
    print("| x [mm] | MCML | MC 3D | 3D / MCML - 1 |\n|---|---|---|---|")
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12), (12, 18)):
        a3 = np.interp(hi, x3, f3) - np.interp(lo, x3, f3)
        ar = np.interp(hi, xr, fr) - np.interp(lo, xr, fr)
        print(f"| {lo}-{hi} | {ar:.4e} | {a3:.4e} | {a3 / ar - 1:+.1%} |")


def seccion_difusion() -> None:
    print("\n## Difusión 3D frente a la fuente puntual analítica en medio infinito (músculo, 800 nm)\n")
    a, s = float(optical.mu_a("muscle", 800.0)), float(optical.mu_s_reduced("muscle", 800.0))
    print(f"mu_a = {a:.1f} 1/m, mu_s' = {s:.0f} 1/m, 1/mu_eff = {1e3 / np.sqrt(3 * a * (a + s)):.2f} mm\n")
    print("| dx [mm] | malla | iteraciones | tiempo [s] | error medio | rms | máx |\n|---|---|---|---|---|---|---|")
    for dx, n in ((6e-4, 41), (4e-4, 61), (3e-4, 81)):
        g = Grid3D(n, n, n, dx, x0=-(n // 2) * dx, y0=-(n // 2) * dx, z0=-(n // 2) * dx)
        t = time.perf_counter()
        res = o.solve_diffusion3d(homogeneous_phantom(g, "muscle"), 800.0, source=(0.0, 0.0, 0.0))
        sec = time.perf_counter() - t
        k, j, i = np.indices(g.shape)
        r = np.sqrt((i - n // 2) ** 2 + (j - n // 2) ** 2 + (k - n // 2) ** 2) * dx
        sel = (r >= 4 * dx) & (r <= 6e-3) if dx < 6e-4 else (r >= 3 * dx) & (r <= 6e-3)
        err = res.fluence[sel] / o.point_source_infinite(r[sel], a, s) - 1.0
        print(f"| {dx * 1e3:.1f} | {n}³ | {res.iterations} | {sec:.1f} | {err.mean():+.2%} | "
              f"{np.sqrt((err**2).mean()):.2%} | {np.abs(err).max():.2%} |")


def seccion_limb(n_photons: int) -> None:
    dx = 1e-3
    ph = limb_3d("antebrazo", dx=dx, length=60e-3)
    g = ph.grid
    y_b, z_bone = ph.meta["bone_centers"][0]
    surf = ph.meta["skin_depth"]
    print(f"\n## Antebrazo a 800 nm (limb_3d, malla {g.shape}, dx = {dx * 1e3:g} mm)\n")
    med = o.medium3d_from_phantom(ph, 800.0)
    pos = (0.0, y_b, surf - 3e-3)
    t = time.perf_counter()
    r = o.simulate_mc3d(med, n_photons, "gaussian", position=pos, direction=(0, 0, 1), radius=3e-3, n_batches=10)
    t_mc = time.perf_counter() - t
    t = time.perf_counter()
    d = o.solve_diffusion3d(ph, 800.0, source=(0.0, y_b), tol=1e-9)
    t_d = time.perf_counter() - t
    print(f"MC gaussiano (radio 1/e² 3 mm, sobre el radio): {n_photons:.0e} fotones en {t_mc:.0f} s "
          f"({r.photons_per_second:.0f} fotones/s); difusión (haz fino): {d.iterations} iteraciones, {t_d:.0f} s.\n")
    print("| destino de la potencia | fracción |\n|---|---|")
    for k in ("specular", "reflectance", "transmittance", "lateral", "absorbed_total", "missed"):
        print(f"| {k} | {getattr(r, k):.4f} |")
    print(f"| balance | {r.balance:.5f} |")
    # fracción absorbida por tejido
    print("\n| tejido | fracción de volumen | potencia absorbida |\n|---|---|---|")
    for k in ph.present_tissues():
        if k in ("water",):
            continue
        mk = ph.mask(k)
        print(f"| {k} | {mk.mean():.3f} | {r.absorbed[mk].sum():.4f} |")
    # fluencia a lo largo del eje del haz (promedio 3x3 columnas), MC gaussiano frente a difusión de un haz fino
    _, j, i = g.index_of(0.0, y_b, g.z0)
    sl = (slice(None), slice(j - 1, j + 2), slice(i - 1, i + 2))
    print("\nFluencia en el eje del haz (media de 3x3 columnas), normalizada a la de 3 mm bajo la piel:\n")
    print("| z [mm] | bajo la piel [mm] | MC gaussiano | difusión (haz fino) | tejido |\n|---|---|---|---|---|")
    k0 = int(round((surf + 3e-3) / dx))  # referencia: 3 mm bajo la piel
    f_mc = r.fluence[sl].mean(axis=(1, 2))
    f_df = d.fluence[sl].mean(axis=(1, 2))
    for kk in range(int(round(surf / dx)) + 2, int(round(ph.meta["bone_top_depth"] / dx)) + 3, 3):
        print(f"| {kk * dx * 1e3:.0f} | {(kk * dx - surf) * 1e3:.0f} | {f_mc[kk] / f_mc[k0]:.3e} | "
              f"{f_df[kk] / f_df[k0]:.3e} | {_tissue_at(ph, kk, j, i)} |")
    print(f"\nFluencia media en la cortical (MC): {r.fluence[ph.mask('cortical_bone')].mean():.3e} 1/m² por W; "
          f"en el músculo: {r.fluence[ph.mask('muscle')].mean():.3e}")


def _tissue_at(ph, k, j, i) -> str:
    from wavesim.materials.tissues import tissue_keys
    return tissue_keys()[int(ph.labels[k, j, i])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=["mcml", "extruido", "radial", "difusion", "limb"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    q = a.quick
    if "mcml" in a.only:
        seccion_mcml(60_000 if q else 300_000, 3 if q else 6)
    if "extruido" in a.only:
        seccion_extruido(100_000 if q else 1_000_000)
    if "radial" in a.only:
        for case in ("c_slab",) if q else ("a_slab", "c_slab"):
            seccion_radial(case, 200_000 if q else 1_000_000)
    if "difusion" in a.only:
        seccion_difusion()
    if "limb" in a.only:
        seccion_limb(200_000 if q else 2_000_000)


if __name__ == "__main__":
    main()
