"""Visibilidad en ecografía de las fracturas pediátricas y de la fisis normal, frente a un gemelo sano.

Uso (desde la raíz del repositorio):

    NUMBA_NUM_THREADS=4 python benchmarks/pediatric_visibility.py               # 2 muestras por tipo (26 min medidos)
    NUMBA_NUM_THREADS=4 python benchmarks/pediatric_visibility.py --n 1         # rápido (~13 min)
    NUMBA_NUM_THREADS=4 python benchmarks/pediatric_visibility.py --figuras     # sólo docs/img/pediatrico_*.png (3 min)

Para cada tipo de ``PEDIATRIC_FRACTURE_KINDS`` se sortea un niño (``random_pediatric_spec``: radio
distal, o tibia distal de 0.75-4 años para la fractura del niño que empieza a andar), una fractura
(``random_pediatric_fracture``) y se simula la ecografía del generador de datasets (3 MHz, ondas planas
(-8, 0, 8)°, modo realista, sin ruido) del fantoma fracturado y de su gemelo sano (misma anatomía y
semilla). Medida, como en ``docs/dataset.md``: Δ = RMS de |dB(fractura) − dB(sano)| en la ROI de la
máscara (ampliada ±2 mm en x y ±1.5 mm en z) menos el mismo RMS fuera de la ROI. El criterio
``fracture_visible`` se compara con Δ ≥ 4 dB.

La fisis normal como imitador: el mismo niño con y sin fisis (``physis=None``: hueso de adulto en el
extremo), ROI alrededor de la fisis.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wavesim.datasets.generate import _ultrasound, auto_depth, fracture_visible  # noqa: E402
from wavesim.datasets.scanner import ScannerParams  # noqa: E402
from wavesim.phantoms import longitudinal_limb  # noqa: E402
from wavesim.phantoms.pediatric import (  # noqa: E402
    PEDIATRIC_FRACTURE_KINDS, pediatric_spec, random_pediatric_fracture, random_pediatric_spec,
)

WIDTH = 24e-3
THRESHOLD_DB = 4.0
ROOT = Path(__file__).resolve().parents[1]


def image(spec, fr, seed: int):
    """Ecografía del generador (ecógrafo por defecto, sin ruido) de ``spec`` con la fractura ``fr``."""
    sp = ScannerParams()
    ph = longitudinal_limb(spec, fr, width=WIDTH, depth=auto_depth(spec), dx=sp.dx, seed=seed, realism="realista")
    img, mask, x, z, _ = _ultrasound(ph, np.random.default_rng(seed), scanner=sp)
    return ph, img, mask.astype(bool), x, z


def delta_db(a: np.ndarray, b: np.ndarray, roi_mask: np.ndarray, x: np.ndarray, z: np.ndarray) -> float:
    """RMS de |a − b| (dB) en la ROI (máscara ±2 mm en x, ±1.5 mm en z) menos el RMS fuera de ella."""
    rows, cols = np.nonzero(roi_mask)
    if rows.size == 0:
        return float("nan")
    xi = (x >= x[cols.min()] - 2e-3) & (x <= x[cols.max()] + 2e-3)
    zi = (z >= z[rows.min()] - 1.5e-3) & (z <= z[rows.max()] + 1.5e-3)
    roi = zi[:, None] & xi[None, :]
    d = np.abs(a - b)
    return float(np.sqrt(np.mean(d[roi] ** 2)) - np.sqrt(np.mean(d[~roi] ** 2)))


def pair(kind: str, k: int):
    rng = np.random.default_rng(1000 + 37 * k + PEDIATRIC_FRACTURE_KINDS.index(kind))
    if kind == "nino_que_empieza_a_andar":
        spec = random_pediatric_spec(rng, "tibia_distal_pediatrica", age_range=(0.75, 4.0))
    else:
        spec = random_pediatric_spec(rng, "radio_distal_pediatrico", age_range=(2.0, 13.0))
    fr = replace(random_pediatric_fracture(rng, kind, physis=spec.physis, x_range=5e-3), min_gap_cells=1.0)
    seed = int(rng.integers(0, 2**31 - 1))
    _, frac_img, mask, x, z = image(spec, fr, seed)
    _, healthy, _, _, _ = image(spec, None, seed)
    return spec, fr, delta_db(frac_img, healthy, mask, x, z), bool(mask.any())


def physis_pair(k: int):
    rng = np.random.default_rng(5000 + k)
    spec = random_pediatric_spec(rng, "radio_distal_pediatrico", age_range=(2.0, 13.0))
    seed = int(rng.integers(0, 2**31 - 1))
    ph, with_physis, _, x, z = image(spec, None, seed)
    _, without, _, _, _ = image(replace(spec, physis=None), None, seed)
    roi = np.zeros_like(with_physis, dtype=bool)
    col = np.argmin(np.abs(x - spec.physis.position))
    top = np.argmin(np.abs(z - ph.meta["bone_top_depth"]))
    roi[top:top + 3, col] = True
    return spec, delta_db(with_physis, without, roi, x, z)


def measure(n: int) -> None:
    print("| tipo | edad | parámetros | Δ (dB) | criterio | Δ ≥ 4 dB |")
    print("|---|---|---|---|---|---|")
    agree = total = 0
    for kind in PEDIATRIC_FRACTURE_KINDS:
        for k in range(n):
            t0 = time.time()
            spec, fr, delta, inside = pair(kind, k)
            vis = fracture_visible(fr) and inside
            agree += vis == (delta >= THRESHOLD_DB)
            total += 1
            par = (f"buckle {fr.buckle * 1e3:.1f} bow {fr.bow * 1e3:.1f} SH{fr.salter_harris} "
                   f"ens {fr.physis_widening * 1e3:.1f} desp {fr.epiphysis_shift * 1e3:.1f} "
                   f"subp {fr.subperiosteal * 1e3:.1f} gap {fr.gap * 1e3:.2f} span {fr.span}")
            print(f"| {kind} | {spec.age:.1f} | {par} | {delta:.1f} | {int(vis)} | {int(delta >= THRESHOLD_DB)} |"
                  f" <!-- {time.time() - t0:.0f} s -->", flush=True)
    print(f"\nCoinciden {agree}/{total} con el umbral de {THRESHOLD_DB} dB.\n")
    print("| fisis normal (imitador) | edad | Δ (dB) frente al mismo niño sin fisis |")
    print("|---|---|---|")
    for k in range(n):
        spec, delta = physis_pair(k)
        print(f"| radio distal | {spec.age:.1f} | {delta:.1f} |", flush=True)


def figures() -> None:
    """Ecografías de ejemplo: fisis normal, rodete, tallo verde y Salter-Harris II frente al niño sano."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from wavesim.viz.plots import TISSUE_CMAP

    out = ROOT / "docs" / "img"
    out.mkdir(parents=True, exist_ok=True)
    spec = pediatric_spec("radio_distal_pediatrico", 7.0, "F", physis_position=3e-3)
    cases = {
        "rodete": replace(random_pediatric_fracture(np.random.default_rng(1), "rodete", physis=spec.physis,
                                                    x_range=5e-3), buckle=1.5e-3, min_gap_cells=1.0),
        "tallo_verde": replace(random_pediatric_fracture(np.random.default_rng(2), "tallo_verde", physis=spec.physis,
                                                         x_range=5e-3), bow=1.5e-3, span=(0.0, 1.2), position=-3e-3,
                               min_gap_cells=1.0),
        "salter_harris_2": replace(random_pediatric_fracture(np.random.default_rng(3), "salter_harris_2",
                                                             physis=spec.physis), epiphysis_shift=-1.5e-3,
                                   sh_near=True, sh_extent=7e-3, min_gap_cells=1.0),
    }
    seed = 11
    ph0, healthy, _, x, z = image(spec, None, seed)
    ext = (x[0] * 1e3, x[-1] * 1e3, z[-1] * 1e3, z[0] * 1e3)

    def show(ax, img, title, mask=None):
        ax.imshow(img, cmap="gray", vmin=-60, vmax=0, extent=ext, aspect="equal")
        if mask is not None and mask.any():
            ax.contour(x * 1e3, z * 1e3, mask, levels=[0.5], colors="r", linewidths=0.7)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x (mm)")

    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
    g = ph0.grid
    axs[0].imshow(ph0.display_labels(), cmap=TISSUE_CMAP, vmin=-0.5, vmax=TISSUE_CMAP.N - 0.5, interpolation="nearest",
                  extent=(g.x[0] * 1e3, g.x[-1] * 1e3, g.z[-1] * 1e3, g.z[0] * 1e3))
    axs[0].set_ylim(z[-1] * 1e3, z[0] * 1e3)
    axs[0].set_xlim(x[0] * 1e3, x[-1] * 1e3)
    axs[0].set_title("fantoma: niña de 7 años, radio distal", fontsize=9)
    axs[0].set_ylabel("z (mm)")
    show(axs[1], healthy, "ecografía: fisis normal (sin fractura)")
    axs[1].axvline(spec.physis.position * 1e3, color="c", ls=":", lw=0.8)
    fig.tight_layout()
    fig.savefig(out / "pediatrico_fisis_normal.png", dpi=110)
    plt.close(fig)
    for name, fr in cases.items():
        _, img, mask, _, _ = image(spec, fr, seed)
        fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
        show(axs[0], healthy, "niña sana (gemelo)")
        show(axs[1], img, f"{name.replace('_', ' ')} (máscara en rojo)", mask)
        axs[0].set_ylabel("z (mm)")
        fig.tight_layout()
        fig.savefig(out / f"pediatrico_{name}.png", dpi=110)
        plt.close(fig)
        print(name, "Δ =", f"{delta_db(img, healthy, mask, x, z):.1f} dB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=2, help="muestras por tipo de fractura")
    ap.add_argument("--figuras", action="store_true", help="sólo las figuras de docs/img/pediatrico_*.png")
    args = ap.parse_args()
    if args.figuras:
        figures()
    else:
        measure(args.n)


if __name__ == "__main__":
    main()
