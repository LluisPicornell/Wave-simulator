"""Validación de la RM 3D (``wavesim.mri.mri3d``) y aplicación al antebrazo (``limb_3d``).

Uso (desde la raíz del repositorio; un hilo y < 2 GB):

    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/mri3d_validation.py              # todo (~3 min)
    NUMBA_NUM_THREADS=1 PYTHONPATH=$(pwd) python benchmarks/mri3d_validation.py --only esfera cilindro

Secciones: ``esfera`` (campo de susceptibilidad frente a la esfera analítica, B0 según z y oblicuo), ``cilindro``
(cilindro infinito con B0 oblicuo, cilindro finito frente al 2D infinito y cilindro inclinado respecto a la malla),
``corte`` (corte de un volumen extruido = 2D; elipse del corte oblicuo; perfil de Bloch), ``quimico`` (desplazamiento
químico y distorsión 3D frente al motor de Bloch 2D) y ``limb`` (antebrazo). Imprime tablas en Markdown.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.materials.mri import GAMMA_BAR
from wavesim.mri import BlochImage  # noqa: F401  (comprobación de que el paquete 2D importa)
from wavesim.mri import mri3d as m
from wavesim.mri import mri_scan
from wavesim.mri.spatial import BlochPhysics, bloch_scan
from wavesim.mri.susceptibility import cylinder_field, dipole_field
from wavesim.phantoms import TISSUE_INDEX, Phantom, limb_3d
from wavesim.phantoms.limb3d import Phantom3D, extrude


def _cube(n: int):
    g = np.arange(n) - n // 2
    return np.meshgrid(g, g, g, indexing="ij")


def seccion_esfera() -> None:
    print("\n## Esfera de susceptibilidad: dipolo 3D frente a la solución analítica (Δχ = 1)\n")
    print("| radio a [celdas] | B0 | malla | error medio fuera (1.5a-3a) / pico | error máx fuera "
          "| máx dentro (ideal 0) | t [s] |\n|---|---|---|---|---|---|---|")
    for a, n in ((4.0, 40), (6.0, 56), (8.0, 72), (10.0, 88)):
        Z, Y, X = _cube(n)
        chi = np.where(X**2 + Y**2 + Z**2 <= a * a, 1.0, 0.0)
        r = np.sqrt(X**2 + Y**2 + Z**2)
        for nombre, b in (("z", "z"), ("30° de z, en x-z", (np.sin(np.radians(30)), 0.0, np.cos(np.radians(30)))),
                          ("y-z a 45°", (0.0, np.sqrt(0.5), np.sqrt(0.5)))):
            t = time.perf_counter()
            f = m.dipole_field3d(chi, b, reference=0.0, padding=1.0)
            dt = time.perf_counter() - t
            an = m.sphere_field(X, Y, Z, a, 1.0, b)
            fuera = (r >= 1.5 * a) & (r < 3 * a)
            e = np.abs(f[fuera] - an[fuera])
            print(f"| {a:g} | {nombre} | {n}³ | {e.mean() / np.abs(an[fuera]).max():.2%} | {e.max():.4f} | "
                  f"{np.abs(f[r < a - 2]).max():.4f} | {dt:.2f} |")


def seccion_cilindro() -> None:
    print("\n## Cilindro con B0 oblicuo (Δχ = 1): 3D frente a la solución analítica del cilindro infinito\n")
    nx, ny, a = 48, 96, 6.0
    gx, gy = np.arange(nx) - nx // 2, np.arange(ny) - ny // 2
    Z, Y, X = np.meshgrid(gx, gy, gx, indexing="ij")
    chi = np.where(X**2 + Z**2 <= a * a, 1.0, 0.0)
    rho = np.sqrt(X**2 + Z**2)
    fuera = (rho > a + 1.5) & (rho < 3 * a)
    print("| ángulo B0-eje | error medio fuera / pico | error máx fuera | dentro 3D | dentro analítico |")
    print("|---|---|---|---|---|")
    for grados in (90, 75, 60, 45, 30, 0):
        th = np.radians(grados)
        b = (np.sin(th), np.cos(th), 0.0)
        f = m.dipole_field3d(chi, b, reference=0.0, padding=(1, 0, 1))
        an = m.cylinder_field3d(X, Y, Z, a, 1.0, "y", b)
        e = np.abs(f[fuera] - an[fuera])
        pico = np.abs(an[fuera]).max()
        rel = f"{e.mean() / pico:.2%}" if pico > 1e-6 else "campo exterior nulo"
        print(f"| {grados}° | {rel} | {e.max():.4f} | {f[rho < a - 2].mean():+.4f} | "
              f"{an[rho < a - 2].mean():+.4f} |")

    print("\nCilindro finito (B0 ⟂ eje, a = 6 celdas) en su plano medio: campo 3D frente al del cilindro infinito "
          "(= el 2D). Error relativo al pico exterior, medido a 1.5a-3a del eje:\n")
    print("| longitud / a | error medio del 2D infinito | error máx del 2D infinito |\n|---|---|---|")
    nxy = 48
    g1 = np.arange(nxy) - nxy // 2
    for ln in (2, 4, 8, 16):
        nyy = int(ln * a) + 64  # el cilindro termina antes del borde: 32 celdas de fondo a cada lado
        gyy = np.arange(nyy) - nyy // 2
        Z, Y, X = np.meshgrid(g1, gyy, g1, indexing="ij")
        chi = np.where((X**2 + Z**2 <= a * a) & (np.abs(Y) <= ln * a / 2), 1.0, 0.0)
        f = m.dipole_field3d(chi, "z", reference=0.0, padding=(1, 1, 1))
        mid = f[:, nyy // 2, :]
        rho = np.sqrt(X[:, 0, :] ** 2 + Z[:, 0, :] ** 2)
        sel = (rho > 1.5 * a) & (rho < 3 * a)
        an = m.cylinder_field3d(X, Y, Z, a, 1.0, "y", "z")[:, nyy // 2, :]
        e = np.abs(mid[sel] - an[sel])
        print(f"| {ln} | {e.mean() / np.abs(an[sel]).max():.1%} | {e.max() / np.abs(an[sel]).max():.1%} |")

    print("\nCilindro inclinado respecto a la malla (eje en el plano x-y a 30° de y, B0 = (0.6, 0, 0.8)), "
          "algo que el 2D no puede representar:\n")
    nz = nx = ny = 64
    gz = np.arange(nz) - nz // 2
    Z, Y, X = np.meshgrid(gz, gz, gz, indexing="ij")
    ax = np.array([np.sin(np.radians(30)), np.cos(np.radians(30)), 0.0])
    r = np.stack([X, Y, Z]).astype(float)
    rperp = r - np.tensordot(ax, r, axes=1)[None] * ax[:, None, None, None]
    rho = np.sqrt((rperp**2).sum(0))
    chi = np.where(rho <= 6.0, 1.0, 0.0)
    b = (0.6, 0.0, 0.8)
    f = m.dipole_field3d(chi, b, reference=0.0, padding=1.0)
    an = m.cylinder_field3d(X.astype(float), Y.astype(float), Z.astype(float), 6.0, 1.0, ax, b)
    sel = (rho > 9.0) & (rho < 18.0) & (np.abs(np.tensordot(ax, r, axes=1)) < 8)
    e = np.abs(f[sel] - an[sel])
    print(f"error medio {e.mean() / np.abs(an[sel]).max():.2%} del pico, máximo {e.max():.4f} "
          f"(pico {np.abs(an[sel]).max():.3f}); el ángulo entre B0 y el eje es "
          f"{np.degrees(np.arccos(abs(ax @ np.array(b)))):.0f}°.")
    print("\nCilindro extruido en y frente al 2D (`susceptibility.cylinder_field`/`dipole_field`), B0 según x:\n")
    nzz = nxx = 64
    g2 = np.arange(nzz) - nzz // 2
    Z2, X2 = np.meshgrid(g2, g2, indexing="ij")
    chi2 = np.where(X2**2 + Z2**2 <= 36.0, 1.0, 0.0)
    f2 = dipole_field(chi2, "x", reference=0.0)
    an2 = cylinder_field(X2.astype(float), Z2.astype(float), 6.0, 1.0, "x")
    rr = np.sqrt(X2**2 + Z2**2)
    s2 = (rr > 9) & (rr < 18)
    ph3 = np.broadcast_to(chi2[:, None, :], (nzz, 4, nxx)).copy()
    f3 = m.dipole_field3d(ph3, "x", reference=0.0, padding=(1, 0, 1))[:, 1, :]
    print(f"| error vs analítico | 2D | 3D (extruido) |\n|---|---|---|\n| medio / pico | "
          f"{np.abs(f2[s2] - an2[s2]).mean() / np.abs(an2[s2]).max():.2%} | "
          f"{np.abs(f3[s2] - an2[s2]).mean() / np.abs(an2[s2]).max():.2%} |")


def _fantoma_2d(dx: float = 1e-3) -> Phantom:
    lab = np.full((40, 60), TISSUE_INDEX["water"], int)
    lab[5:12] = TISSUE_INDEX["skin"]
    lab[12:20, 8:52] = TISSUE_INDEX["fat"]
    lab[20:36, 10:50] = TISSUE_INDEX["muscle"]
    lab[24:32, 25:35] = TISSUE_INDEX["cortical_bone"]
    return Phantom(Grid2D(60, 40, dx), lab)


def seccion_corte() -> None:
    print("\n## Corte de un volumen extruido frente al 2D existente\n")
    ph2 = _fantoma_2d()
    ph3 = extrude(ph2, ny=8)
    print("| secuencia | grosor | perfil | máx |ideal 3D - 2D| | máx |imagen 3D - 2D| |\n|---|---|---|---|---|")
    for seq in ("T1", "T2", "PD"):
        r2 = mri_scan(ph2, seq, 1.5, voxel=2e-3, snr=0, texture=0)
        for th, prof in ((0.0, "ideal"), (3e-3, "ideal"), (3e-3, "bloch")):
            s = m.slice_scan(ph3, seq, 1.5, voxel=2e-3, snr=0, thickness=th, profile=prof)
            print(f"| {seq} | {th * 1e3:g} mm | {prof} | {np.abs(s.ideal - r2.ideal).max():.1e} | "
                  f"{np.abs(s.magnitude - r2.magnitude).max():.1e} |")
    print("\n## Corte oblicuo de un cilindro: área de la elipse = πa²/cos θ\n")
    n, a = 64, 10.0
    g = Grid3D(n, n, n, 1e-3, x0=-(n // 2) * 1e-3, y0=-(n // 2) * 1e-3, z0=-(n // 2) * 1e-3)
    K, J, _ = np.indices(g.shape) - n // 2
    lab = np.full(g.shape, TISSUE_INDEX["water"], np.int16)
    lab[(J**2 + K**2) <= a * a] = TISSUE_INDEX["muscle"]
    ph = Phantom3D(g, lab)
    print("| θ | área medida [mm²] | πa²/cos θ [mm²] | error |\n|---|---|---|---|")
    for grados in (0, 20, 40, 55, 65):
        th = np.radians(grados)
        s = m.slice_scan(ph, "T1", 1.5, voxel=1e-3, center=(0.0, 0.0, 0.0), normal=(np.cos(th), np.sin(th), 0.0),
                         snr=0, fov=(0.05, 0.05))
        area = ((s.ideal - s.ideal.min()) / (s.ideal.max() - s.ideal.min())).sum()
        ref = np.pi * a * a / np.cos(th)
        print(f"| {grados}° | {area:.1f} | {ref:.1f} | {area / ref - 1:+.2%} |")
    print("\n## Perfil de corte con el motor de Bloch (pulso sinc-Hamming, TBW = 4, 2 ms, 90°)\n")
    print("| grosor [mm] | FWHM nominal / grosor | fracción en ±grosor/2 | fracción fuera de ±1.5 grosor | t [s] |"
          "\n|---|---|---|---|")
    for th in (1e-3, 3e-3, 6e-3):
        t = time.perf_counter()
        p = m.bloch_slice_profile(th)
        print(f"| {th * 1e3:g} | {p.fwhm_nominal / th:.3f} | {p.w[np.abs(p.s) <= th / 2].sum():.3f} | "
              f"{p.w[np.abs(p.s) > 1.5 * th].sum():.4f} | {time.perf_counter() - t:.2f} |")


def seccion_quimico() -> None:
    print("\n## Desplazamiento químico y distorsión: analítico 3D (cortado) frente al motor de Bloch 2D\n")
    ph2 = _fantoma_2d()
    ph3 = extrude(ph2, ny=8)
    bw = 130.0
    esperado = -3.4e-6 * GAMMA_BAR * 1.5 / bw
    print(f"Desplazamiento esperado de la grasa: {esperado:.3f} píxeles (BW = {bw:g} Hz/píxel, 1.5 T).\n")
    print("| artefacto | desplazamiento del perfil de la fila de grasa, 3D analítico [px] | Bloch 2D [px] "
          "| correlación de las imágenes |"
          "\n|---|---|---|---|")
    casos = (("químico (un pico)", BlochPhysics(chemical_shift=True, susceptibility=False, t2_prime=False),
              m.MRI3DPhysics(chemical_shift=True, bandwidth=bw)),
             ("susceptibilidad, B0 en z", BlochPhysics(chemical_shift=False, susceptibility=True, b0_direction="z",
                                                       t2_prime=False),
              m.MRI3DPhysics(susceptibility=True, b0_direction="z", bandwidth=bw)))
    sin2 = BlochPhysics(chemical_shift=False, susceptibility=False, t2_prime=False)
    base2 = bloch_scan(ph2, "T1", 1.5, 1e-3, snr=0, texture=0, physics=sin2, bandwidth=bw)
    base3 = m.slice_scan(ph3, "T1", 1.5, 1e-3, snr=0)
    fila = 15  # fila dentro de la capa de grasa (bloque x = 8..52)
    for nombre, p2, p3 in casos:
        b2 = bloch_scan(ph2, "T1", 1.5, 1e-3, snr=0, texture=0, physics=p2, bandwidth=bw)
        s3 = m.slice_scan(ph3, "T1", 1.5, 1e-3, snr=0, physics=p3)
        c3 = _desplazamiento(base3.magnitude[fila], s3.magnitude[fila])
        c2 = _desplazamiento(base2.magnitude[fila], b2.magnitude[fila])
        corr = np.corrcoef(s3.magnitude.ravel(), b2.magnitude.ravel())[0, 1]
        print(f"| {nombre} | {c3:+.2f} | {c2:+.2f} | {corr:.4f} |")
    print("\n(Desplazamiento = el que minimiza la diferencia cuadrática entre el perfil con artefacto y el de la "
          "imagen sin él, desplazado con interpolación lineal; el motor de Bloch añade relajación y desfase "
          "intra-vóxel.)")


def _desplazamiento(base: np.ndarray, art: np.ndarray) -> float:
    """Desplazamiento (píxeles, + hacia x creciente) de ``art`` respecto de ``base`` por mínimos cuadrados."""
    x = np.arange(base.size, dtype=float)
    cand = np.linspace(-4.0, 4.0, 801)
    err = [np.sum((art - np.interp(x - c, x, base)) ** 2) for c in cand]
    return float(cand[int(np.argmin(err))])


def seccion_limb() -> None:
    print("\n## Antebrazo (`limb_3d('antebrazo')`) a 1.5 T\n")
    for dx in (2e-3, 1e-3):
        ph = limb_3d("antebrazo", dx=dx, length=60e-3)
        g = ph.grid
        t = time.perf_counter()
        m.mri_scan3d(ph, "T2", 1.5, voxel=dx, snr=30, physics=m.MRI3DPhysics.all(b0_direction=(1.0, 0.0, 0.0)))
        dt = time.perf_counter() - t
        print(f"dx = {dx * 1e3:g} mm, malla {g.shape} ({g.size / 1e6:.2f} Mvóxeles): mri_scan3d con toda la física "
              f"{dt:.1f} s ({dt / g.size * 1e6:.2f} µs/vóxel).")
    ph = limb_3d("antebrazo", dx=1e-3, length=60e-3)
    print("\nΔB0 (Hz a 1.5 T, referido al agua) por tejido, mediana [p5, p95], según la dirección de B0:\n")
    print("| tejido | B0 // x (eje del hueso) | B0 // y | B0 // z (profundidad) |\n|---|---|---|---|")
    campos = {d: m.field_map_hz3d(ph, 1.5, m.MRI3DPhysics(susceptibility=True, b0_direction=d))
              for d in ("x", "y", "z")}
    for k in ("muscle", "fat", "cortical_bone", "marrow"):
        mk = ph.mask(k)
        fila = []
        for d in ("x", "y", "z"):
            q = np.percentile(campos[d][mk], [5, 50, 95])
            fila.append(f"{q[1]:+.1f} [{q[0]:+.1f}, {q[2]:+.1f}]")
        print(f"| {k} | " + " | ".join(fila) + " |")
    print("\nCorte oblicuo del antebrazo (normal inclinada θ del eje del hueso en el plano x-y): área de hueso "
          "(cortical + médula) en el corte, que para un hueso cilíndrico crece como 1/cos θ.\n")
    yb, zb = ph.meta["bone_centers"][0]
    # sólo el primer hueso (|y - y_hueso| < 12 mm): el segundo entra en el campo de visión de los cortes oblicuos
    cerca = (np.abs(ph.grid.y - yb) < 12e-3)[None, :, None]
    hueso = ((ph.mask("cortical_bone") | ph.mask("marrow")) & cerca).astype(float)
    print("| θ | área de hueso [mm²] | área(θ)/área(0) | 1 / cos θ |\n|---|---|---|---|")
    a0 = None
    for grados in (0, 20, 40, 55):
        th = np.radians(grados)
        img, *_ = m.resample_slice(hueso, ph.grid, (0.0, yb, zb), (np.cos(th), np.sin(th), 0.0), fov=(0.04, 0.04))
        area = img.sum() * (ph.grid.dx * 1e3) ** 2
        a0 = area if a0 is None else a0
        print(f"| {grados}° | {area:.0f} | {area / a0:.3f} | {1 / np.cos(th):.3f} |")
    s = m.slice_scan(ph, "T1", 1.5, voxel=1e-3, center=(0.0, yb, zb), normal=(np.cos(0.35), np.sin(0.35), 0.0),
                     thickness=5e-3, profile="bloch", snr=40, fov=(0.05, 0.05))
    print(f"\nCorte de 5 mm con perfil Bloch, θ = 20°: imagen {s.magnitude.shape}, píxel {s.voxel * 1e3:.2f} mm.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=["esfera", "cilindro", "corte", "quimico", "limb"])
    a = ap.parse_args()
    for nombre, fn in (("esfera", seccion_esfera), ("cilindro", seccion_cilindro), ("corte", seccion_corte),
                       ("quimico", seccion_quimico), ("limb", seccion_limb)):
        if nombre in a.only:
            fn()


if __name__ == "__main__":
    main()
