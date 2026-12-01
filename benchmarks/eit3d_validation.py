"""Validación de la EIT 3D (``wavesim.em.eit3d``): imprime las tablas de ``docs/validacion/eit3d.md``.

Uso (desde la raíz del repositorio, con ``NUMBA_NUM_THREADS=1`` si hay otros procesos):

    python benchmarks/eit3d_validation.py analytic   # caja homogénea frente al método de imágenes   (~1 min)
    python benchmarks/eit3d_validation.py extruded   # fantoma extruido en x frente a la EIT 2D      (~1 min)
    python benchmarks/eit3d_validation.py finite     # error del 2D con un hematoma de longitud finita (~3 min)
    python benchmarks/eit3d_validation.py locate     # localización del hematoma por reconstrucción  (~5 min)
    python benchmarks/eit3d_validation.py precond    # multigrid frente a SSOR a dx 4, 2, 1 mm        (~2 min)
    python benchmarks/eit3d_validation.py gn         # Gauss-Newton 3D frente a un paso, esferas       (~30 min)
    python benchmarks/eit3d_validation.py gnfrac     # Gauss-Newton 3D, hematoma de fractura, bloques  (~15 min)
    python benchmarks/eit3d_validation.py            # A-D (analytic, extruded, finite, locate)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wavesim.core.grid3d import Grid3D  # noqa: E402
from wavesim.em import QuasiStaticSolver, ring_electrodes, simulate_eit  # noqa: E402
from wavesim.em.eit import add_noise  # noqa: E402
from wavesim.em.eit3d import (  # noqa: E402
    EIT3DModel, Electrodes3D, QuasiStatic3DSolver, box_dipole_potential, extrude_x, reconstruct_difference_3d,
    gauss_newton_3d, ring_electrodes_3d, sensitivity_matrix_3d, simulate_eit_3d,
)
from wavesim.em.quasistatic import admittivity  # noqa: E402
from wavesim.phantoms import cross_section_limb, limb_3d  # noqa: E402
from wavesim.phantoms.limb3d import homogeneous_phantom  # noqa: E402
from wavesim.phantoms.limb3d_full import Fracture3D  # noqa: E402
from wavesim.phantoms.phantom import TISSUE_INDEX  # noqa: E402

F = 50e3
Z_C = 0.02  # ohm·m² (contacto de electrodo húmedo, el mismo que en eit.md)


def analytic():
    print("## A. Caja homogénea de músculo, paredes aislantes: fuente y sumidero en la cara superior frente al "
          "método de imágenes\n")
    sig = admittivity("muscle", F)
    print("| dx (mm) | malla | iteraciones | t solve (s) | error medio (%) | error máx (%) | "
          "error máx a >= 6 celdas (%) |")
    print("|---|---|---|---|---|---|---|")
    for dx, n in ((4e-3, 24), (2e-3, 48)):
        nz = n * 2 // 3
        g = Grid3D(n, n, nz, dx)
        s = QuasiStatic3DSolver(homogeneous_phantom(g, "muscle"), F)
        src, snk = (n // 3, n // 2, 0), (2 * n // 3, n // 2, 0)  # (i, j, k), en la cara superior
        b = np.zeros(g.shape, complex)
        b[src[2], src[1], src[0]], b[snk[2], snk[1], snk[0]] = 1.0, -1.0
        t = time.time()
        r = s.solve(b, tol=1e-12)
        t = time.time() - t
        rng = np.random.default_rng(0)
        pts = np.stack([rng.integers(0, n, 60), rng.integers(0, n, 60), rng.integers(0, nz, 60)], axis=1)
        dist = np.minimum(np.linalg.norm(pts - src, axis=1), np.linalg.norm(pts - snk, axis=1))
        keep = dist >= 3  # a menos de 3 celdas de la fuente la discretización puntual no es comparable
        pts, dist = pts[keep], dist[keep]
        xyz = pts * dx
        an = box_dipole_potential(xyz, np.array(src) * dx, np.array(snk) * dx, (n * dx, n * dx, nz * dx),
                                  (-dx / 2,) * 3, sig, 1.0, n_images=8)
        num = r.phi[pts[:, 2], pts[:, 1], pts[:, 0]]
        # El potencial es relativo: se compara con diferencias respecto al primer punto, normalizadas por el rango
        err = np.abs((num - num[0]) - (an - an[0])) / np.abs(an - an[0]).max()
        far = dist >= 6
        print(f"| {dx * 1e3:.0f} | {n}x{n}x{nz} | {r.iterations} | {t:.2f} | {100 * err.mean():.2f} | "
              f"{100 * err.max():.2f} | {100 * err[far].max():.2f} |")
    print()



def extruded():
    print("## B. Corte transversal extruido en x frente a la EIT 2D (antebrazo, dx = 2 mm, 16 electrodos de 8 mm)\n")
    ph = cross_section_limb("antebrazo", None, dx=2e-3, seed=1)
    el2 = ring_electrodes(ph, 16, 8e-3)
    i2 = 1e-3
    v2 = simulate_eit(QuasiStaticSolver(ph, F), el2, i2, contact_impedance=Z_C).voltages
    print("Electrodos que cubren toda la longitud (invariante en x; I3D = I2D · L):\n")
    print("| L (mm) | error relativo máximo de V3D frente a V2D |")
    print("|---|---|")
    for length in (8e-3, 24e-3):
        p3 = extrude_x(ph, length)
        L = p3.grid.nx * p3.grid.dx
        el = ring_electrodes_3d(p3, 16, 8e-3, L)
        v3 = simulate_eit_3d(QuasiStatic3DSolver(p3, F), el, i2 * L, Z_C).voltages
        print(f"| {L * 1e3:.0f} | {np.abs(v3 / v2 - 1).max():.1e} |")
    print("\nElectrodos de altura h = 10 mm en un miembro de longitud L (I3D = I2D · h): efecto de borde.\n")
    print("| L/h | mediana V3D/V2D | error relativo mediano (%) | error relativo máx (%) |")
    print("|---|---|---|---|")
    h = 10e-3
    for ratio in (1, 2, 4, 8):
        p3 = extrude_x(ph, ratio * h)
        el = ring_electrodes_3d(p3, 16, 8e-3, h)
        v3 = simulate_eit_3d(QuasiStatic3DSolver(p3, F), el, i2 * h, Z_C).voltages
        q = np.abs(v3 / v2)
        e = np.abs(v3 / v2 - 1)
        print(f"| {ratio} | {np.median(q):.3f} | {100 * np.median(e):.1f} | {100 * e.max():.1f} |")
    print()


def _fracture_pair(kind, hem_len, dx):
    fr = Fracture3D(kind, hematoma_thickness=3e-3, hematoma_length=hem_len, edema_length=hem_len + 4e-3)
    healthy = limb_3d("pierna", None, length=80e-3, dx=dx)
    broken = limb_3d("pierna", fr, length=80e-3, dx=dx)
    return healthy, broken


def finite():
    dx, h = 3e-3, 10e-3
    print("## C. Error del 2D con un hematoma de longitud finita (pierna, fractura transversal, "
          f"dx = {dx * 1e3:.0f} mm, 16 electrodos de 10 x {h * 1e3:.0f} mm)\n")
    print("Cambio relativo de las tensiones `dV/V` entre pierna sana y fracturada. 3D: anillo de electrodos "
          "en el plano de la fractura. 2D: el corte de ese plano, es decir, un hematoma infinito en x.\n")
    print("| hematoma L (mm) | celdas | mediana de dV/V en 3D (%) | mediana de dV/V en 2D (%) | "
          "factor 2D/3D (mediana) | correlación 2D-3D |")
    print("|---|---|---|---|---|---|")
    for hem in (6e-3, 12e-3, 24e-3):
        healthy, broken = _fracture_pair("transversal", hem, dx)
        g = healthy.grid
        k, j, i = np.nonzero(broken.masks["hematoma"])
        xc = g.x0 + i.mean() * dx
        el = ring_electrodes_3d(healthy, 16, 10e-3, h, x_center=xc)
        v0 = simulate_eit_3d(QuasiStatic3DSolver(healthy, F), el, 1e-3, Z_C).voltages
        v1 = simulate_eit_3d(QuasiStatic3DSolver(broken, F), el, 1e-3, Z_C).voltages
        r3 = np.abs(v1 / v0 - 1)
        h2, b2 = healthy.slice_x(xc), broken.slice_x(xc)
        el2 = ring_electrodes(h2, 16, 10e-3)
        w0 = simulate_eit(QuasiStaticSolver(h2, F), el2, 1e-3, contact_impedance=Z_C).voltages
        w1 = simulate_eit(QuasiStaticSolver(b2, F), el2, 1e-3, contact_impedance=Z_C).voltages
        r2 = np.abs(w1 / w0 - 1)
        cc = np.corrcoef(r2, r3)[0, 1]
        print(f"| {hem * 1e3:.0f} | {int(broken.masks['hematoma'].sum())} | {100 * np.median(r3):.2f} | "
              f"{100 * np.median(r2):.2f} | {np.median(r2 / np.maximum(r3, 1e-12)):.2f} | {cc:.2f} |")
    print()


def _stacked(ph, xs, n=16, width=10e-3, height=10e-3):
    els = [ring_electrodes_3d(ph, n, width, height, x_center=x) for x in xs]
    return Electrodes3D(sum([e.cells for e in els], []), np.vstack([e.centers for e in els]),
                        np.concatenate([e.areas for e in els]))


def _sphere(ph, center, radius, tissue="hematoma"):
    g = ph.grid
    Z, Y, X = np.meshgrid(g.z, g.y, g.x, indexing="ij")
    m = (np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2 + (Z - center[2]) ** 2) <= radius) \
        & (ph.labels == TISSUE_INDEX["muscle"])
    labels = np.where(m, TISSUE_INDEX[tissue], ph.labels)
    return type(ph)(g, labels, {}, ph.meta), m


def locate():
    dx = 3e-3
    print(f"## D. Localización de un hematoma por reconstrucción de diferencias (pierna, dx = {dx * 1e3:.0f} mm, "
          "bloques de 3 celdas, 50 kHz)\n")
    healthy = limb_3d("pierna", None, length=80e-3, dx=dx)
    g = healthy.grid
    s0 = QuasiStatic3DSolver(healthy, F)
    centers = [(0.0, 0.0, 0.014), (0.005, -0.012, 0.025), (-0.008, 0.010, 0.030), (0.012, 0.0, 0.040)]
    cache = {}
    print("Hematomas esféricos de radio 8 mm en el músculo; error = distancia entre el máximo de |imagen| y el "
          "centroide verdadero.\n")
    print("| anillos | reg | error medio (mm) | errores por posición (mm) | error x medio (mm) |")
    print("|---|---|---|---|---|")
    for nr, label in ((1, "1 (x = x_hematoma)"), (2, "2 (x ± 8 mm)")):
        for reg in (1e-2, 1e-1, 1.0):
            errs, ex = [], []
            for cen in centers:
                bad, m = _sphere(healthy, cen, 8e-3)
                k, j, i = np.nonzero(m)
                truth = np.array([g.x0 + i.mean() * dx, g.y0 + j.mean() * dx, g.z0 + k.mean() * dx])
                xs = [truth[0]] if nr == 1 else [truth[0] - 8e-3, truth[0] + 8e-3]
                key = (nr, tuple(np.round(xs, 6)))
                if key not in cache:
                    el = _stacked(healthy, xs)
                    r0 = simulate_eit_3d(s0, el, 1e-3, Z_C)
                    cache[key] = (el, r0, sensitivity_matrix_3d(r0, 3))
                el, r0, sens = cache[key]
                v1 = simulate_eit_3d(QuasiStatic3DSolver(bad, F), el, 1e-3, Z_C).voltages
                d = reconstruct_difference_3d(sens, v1 - r0.voltages, reg)
                pk = sens.block_centers(g)[np.argmax(np.abs(d))]
                errs.append(np.linalg.norm(pk - truth) * 1e3)
                ex.append(abs(pk[0] - truth[0]) * 1e3)
            print(f"| {label} | {reg:g} | {np.mean(errs):.1f} | {', '.join(f'{e:.1f}' for e in errs)} | "
                  f"{np.mean(ex):.1f} |")
    print("\nHematoma realista de una fractura transversal (`Fracture3D`, 12 mm de largo, 3 mm de espesor).\n")
    healthy2, broken = _fracture_pair("transversal", 12e-3, dx)
    k, j, i = np.nonzero(broken.masks["hematoma"])
    truth = np.array([g.x0 + i.mean() * dx, g.y0 + j.mean() * dx, g.z0 + k.mean() * dx])
    print(f"Centroide verdadero ({truth[0] * 1e3:.1f}, {truth[1] * 1e3:.1f}, {truth[2] * 1e3:.1f}) mm.\n")
    print("| anillos | reg | máximo reconstruido (mm) | error (mm) | error x (mm) |\n|---|---|---|---|---|")
    s2 = QuasiStatic3DSolver(broken, F)
    for nr in (1, 2):
        xs = [truth[0]] if nr == 1 else [truth[0] - 8e-3, truth[0] + 8e-3]
        el = _stacked(healthy2, xs)
        r0 = simulate_eit_3d(QuasiStatic3DSolver(healthy2, F), el, 1e-3, Z_C)
        r1 = simulate_eit_3d(s2, el, 1e-3, Z_C)
        sens = sensitivity_matrix_3d(r0, 3)
        c = sens.block_centers(g)
        for reg in (1e-2, 1e-1):
            pk = c[np.argmax(np.abs(reconstruct_difference_3d(sens, r1.voltages - r0.voltages, reg)))]
            print(f"| {nr} | {reg:g} | ({pk[0] * 1e3:.1f}, {pk[1] * 1e3:.1f}, {pk[2] * 1e3:.1f}) | "
                  f"{np.linalg.norm(pk - truth) * 1e3:.1f} | {abs(pk[0] - truth[0]) * 1e3:.1f} |")
    print()


def precond():
    print("## E. Precondicionador: multigrid 3D frente a SSOR (pierna de 40 mm, 16 electrodos de 10 x 10 mm, "
          "inyección entre dos electrodos, tol 1e-8, 1 hilo)\n")
    print("| dx (mm) | malla | celdas | niveles | it SSOR | t SSOR (s) | it MG | t MG (s) | setup MG (s) | "
          "t SSOR / t MG |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    from wavesim.em.multigrid3d import Multigrid3D
    for dx in (4e-3, 2e-3, 1e-3):
        ph = limb_3d("pierna", None, length=40e-3, dx=dx)
        el = ring_electrodes_3d(ph, 16, 10e-3, 10e-3)
        b = np.zeros(ph.grid.shape, complex)
        b.flat[el.cells[0]], b.flat[el.cells[5]] = 1.0 / len(el.cells[0]), -1.0 / len(el.cells[5])
        QuasiStatic3DSolver(ph, F, preconditioner="mg").solve(b, tol=1e-3)  # compila antes de medir
        out = {}
        for pc in ("ssor", "mg"):
            sol = QuasiStatic3DSolver(ph, F, preconditioner=pc)
            tm = 0.0
            if pc == "mg":
                t = time.time()
                sol._mg = Multigrid3D(sol._fx, sol._fy, sol._fz, sol._diag_raw)
                tm = time.time() - t
            t = time.time()
            r = sol.solve(b, tol=1e-8)
            out[pc] = (r.iterations, time.time() - t, tm)
        n = ph.grid.shape
        print(f"| {dx * 1e3:.0f} | {n[0]}x{n[1]}x{n[2]} | {np.prod(n)} | {len(sol._mg.levels)} | {out['ssor'][0]} | "
              f"{out['ssor'][1]:.2f} | {out['mg'][0]} | {out['mg'][1]:.2f} | {out['mg'][2]:.2f} | "
              f"{out['ssor'][1] / out['mg'][1]:.1f} |")
    print()


CENTROS_ENTRENO = [(-0.004, 0.008, 0.020), (0.010, -0.006, 0.034), (-0.012, -0.010, 0.022)]
CENTROS_PRUEBA = [(0.0, 0.0, 0.014), (0.005, -0.012, 0.025), (-0.008, 0.010, 0.030), (0.012, 0.0, 0.040)]
SNR_DB = 60.0


def _caso(healthy, dx, cen, rng, radius=8e-3):
    """Esfera de hematoma: (fantoma enfermo, centroide, electrodos, v sano, v enfermo) con ruido a ``SNR_DB``."""
    g = healthy.grid
    bad, m = _sphere(healthy, cen, radius)
    k, j, i = np.nonzero(m)
    truth = np.array([g.x0 + i.mean() * dx, g.y0 + j.mean() * dx, g.z0 + k.mean() * dx])
    el = _stacked(healthy, [truth[0] - 8e-3, truth[0] + 8e-3])
    return bad, truth, el


def _datos(sano, enfermo, el, rng):
    v0 = simulate_eit_3d(QuasiStatic3DSolver(sano, F), el, 1e-3, Z_C).voltages
    v1 = simulate_eit_3d(QuasiStatic3DSolver(enfermo, F), el, 1e-3, Z_C).voltages
    n0, n1 = add_noise(v0, SNR_DB, rng), add_noise(v1, SNR_DB, rng)
    sigma = np.sqrt(2.0) * np.sqrt(np.mean(np.abs(v0) ** 2)) * 10.0 ** (-SNR_DB / 20.0)  # ruido de la diferencia
    return v0, n0, n1, sigma


def _pico(model, p, truth):
    pk = model.block_centers()[np.argmax(np.abs(p))]
    return np.linalg.norm(pk - truth) * 1e3


def gn():
    dx = 3e-3
    print(f"## F. Gauss-Newton 3D frente a un paso (esferas de 8 mm, pierna dx = {dx * 1e3:.0f} mm, bloques de 9 mm, "
          f"2 anillos, ruido {SNR_DB:.0f} dB)\n")
    print("`lam` se elige con tres posiciones de entrenamiento y se evalúa en otras cuatro distintas; `lcurve` y "
          "`discrepancy` no usan la verdad. Error = distancia del máximo de |p| al centroide verdadero (mm); "
          "`1 paso` = una iteración de GN (jacobiano del estado sano), `GN` = hasta 4 iteraciones con el "
          "jacobiano recalculado.\n")
    healthy = limb_3d("pierna", None, length=80e-3, dx=dx)
    rng = np.random.default_rng(1)
    casos = {}
    for nombre, centros in (("entreno", CENTROS_ENTRENO), ("prueba", CENTROS_PRUEBA)):
        casos[nombre] = []
        for cen in centros:
            bad, truth, el = _caso(healthy, dx, cen, rng)
            v0, n0, n1, sigma = _datos(healthy, bad, el, rng)
            casos[nombre].append((EIT3DModel(healthy, F, el, factor=3), truth, n0, n1, sigma))
    lams = (1e-3, 1e-2, 1e-1)
    res = {}  # (reg, lam, n_iter, conjunto) -> errores
    for reg in ("tikhonov", "laplaciano", "noser"):
        for lam in lams:
            for n_iter in (1, 4):
                for nombre in ("entreno", "prueba"):
                    errs = []
                    for model, truth, n0, n1, _ in casos[nombre]:
                        r = gauss_newton_3d(model, n1, data_ref=n0, reg=reg, lam=lam, n_iter=n_iter)
                        errs.append(_pico(model, r.p, truth))
                    res[reg, lam, n_iter, nombre] = errs
        print(f"{reg} listo", file=sys.stderr, flush=True)
    print("| reg | lam elegido en entreno (1 paso / GN) | error prueba, 1 paso (mm) | error prueba, GN (mm) | "
          "errores por posición con GN (mm) |")
    print("|---|---|---|---|---|")
    for reg in ("tikhonov", "laplaciano", "noser"):
        row = []
        for n_iter in (1, 4):
            lam_best = min(lams, key=lambda lm: np.mean(res[reg, lm, n_iter, "entreno"]))
            row.append((lam_best, np.mean(res[reg, lam_best, n_iter, "prueba"]), res[reg, lam_best, n_iter, "prueba"]))
        print(f"| {reg} | {row[0][0]:g} / {row[1][0]:g} | {row[0][1]:.1f} | {row[1][1]:.1f} | "
              f"{', '.join(f'{e:.1f}' for e in row[1][2])} |")
    print("\nBarrido completo (error medio de prueba, mm; en paréntesis, el de entreno):\n")
    print("| reg | lam | 1 paso | GN |\n|---|---|---|---|")
    for reg in ("tikhonov", "laplaciano", "noser"):
        for lam in lams:
            c = [f"{np.mean(res[reg, lam, n, 'prueba']):.1f} ({np.mean(res[reg, lam, n, 'entreno']):.1f})"
                 for n in (1, 4)]
            print(f"| {reg} | {lam:g} | {c[0]} | {c[1]} |")
    print("\nElección automática de `lam` (sin entrenar), GN de 4 iteraciones, posiciones de prueba:\n")
    print("| reg | criterio | error medio (mm) | errores por posición (mm) | lam medio |\n|---|---|---|---|---|")
    for reg in ("tikhonov", "laplaciano", "noser"):
        for crit in ("lcurve", "discrepancy"):
            errs, lm = [], []
            for model, truth, n0, n1, sigma in casos["prueba"]:
                r = gauss_newton_3d(model, n1, data_ref=n0, reg=reg, lam=crit, n_iter=4, noise_std=sigma)
                errs.append(_pico(model, r.p, truth))
                lm.append(r.lam[-1])
            print(f"| {reg} | {crit} | {np.mean(errs):.1f} | {', '.join(f'{e:.1f}' for e in errs)} | "
                  f"{np.mean(lm):.2g} |")
    print("\nNOSER sin suelo (el original) frente a con suelo `noser_floor = 0.05`, lam 1e-2, 1 paso, prueba:\n")
    print("| noser_floor | error medio (mm) | distancia del máximo al eje del hueso (mm) |\n|---|---|---|")
    for fl in (0.0, 0.05):
        errs, dist = [], []
        for model, truth, n0, n1, _ in casos["prueba"]:
            model.noser_floor = fl
            r = gauss_newton_3d(model, n1, data_ref=n0, reg="noser", lam=1e-2, n_iter=1)
            errs.append(_pico(model, r.p, truth))
            pk = model.block_centers()[np.argmax(np.abs(r.p))]
            dist.append(abs(pk[0] - truth[0]) * 1e3)
        print(f"| {fl:g} | {np.mean(errs):.1f} | {np.mean(dist):.1f} (error en x) |")
    print()


def gnfrac():
    dx = 3e-3
    print(f"## G. Gauss-Newton 3D en el hematoma realista de fractura (transversal, 12 mm, dx = {dx * 1e3:.0f} mm, "
          f"ruido {SNR_DB:.0f} dB)\n")
    healthy, broken = _fracture_pair("transversal", 12e-3, dx)
    g = healthy.grid
    k, j, i = np.nonzero(broken.masks["hematoma"])
    truth = np.array([g.x0 + i.mean() * dx, g.y0 + j.mean() * dx, g.z0 + k.mean() * dx])
    print(f"Centroide verdadero ({truth[0] * 1e3:.1f}, {truth[1] * 1e3:.1f}, {truth[2] * 1e3:.1f}) mm; 2 anillos "
          "en x ± 8 mm; `lam` por regularizador = el elegido en el entreno con esferas (tabla F: Tikhonov 1e-3, "
          "Laplaciano 1e-2), sin reajustar.\n")
    lam_reg = {"tikhonov": 1e-3, "laplaciano": 1e-2}
    el = _stacked(healthy, [truth[0] - 8e-3, truth[0] + 8e-3])
    rng = np.random.default_rng(2)
    v0, n0, n1, sigma = _datos(healthy, broken, el, rng)
    print("| bloque (celdas / mm) | parámetros | reg | iteraciones | error 1 paso (mm) | error GN (mm) | t GN (s) |")
    print("|---|---|---|---|---|---|---|")
    for fac in (3, 2):
        model = EIT3DModel(healthy, F, el, factor=fac)
        for reg in ("tikhonov", "laplaciano"):
            e1 = _pico(model, gauss_newton_3d(model, n1, data_ref=n0, reg=reg, lam=lam_reg[reg], n_iter=1).p, truth)
            t = time.time()
            r = gauss_newton_3d(model, n1, data_ref=n0, reg=reg, lam=lam_reg[reg], n_iter=4)
            t = time.time() - t
            print(f"| {fac} / {fac * dx * 1e3:.0f} | {model.n_params} | {reg} ({lam_reg[reg]:g}) | {r.iterations} | "
                  f"{e1:.1f} | {_pico(model, r.p, truth):.1f} | {t:.0f} |", flush=True)
    print()


if __name__ == "__main__":
    which = sys.argv[1:] or ["analytic", "extruded", "finite", "locate"]
    for name in which:
        globals()[name]()
