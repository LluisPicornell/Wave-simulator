"""Visibilidad en ecografía de las fracturas pediátricas y de la fisis normal, frente a un gemelo sano.

Uso (desde la raíz del repositorio):

    NUMBA_NUM_THREADS=2 python benchmarks/pediatric_visibility.py               # 6 niños (90 simulaciones)
    NUMBA_NUM_THREADS=2 python benchmarks/pediatric_visibility.py --informe     # tabla de lo ya medido
    NUMBA_NUM_THREADS=2 python benchmarks/pediatric_visibility.py --figuras     # sólo docs/img/pediatrico_*.png

Para cada niño ``k`` (``random_pediatric_spec``: radio distal de 2-13 años) se sortea una fractura de cada
tipo de ``PEDIATRIC_FRACTURE_KINDS`` (``random_pediatric_fracture``) y se simula la ecografía del generador
de datasets (3 MHz, ondas planas (-8, 0, 8)°, modo realista) del fantoma fracturado y de su gemelo sano
(misma anatomía y semilla); la fractura del niño que empieza a andar, en una tibia distal de 0.75-4 años
con su propio gemelo. Medidas sin ruido y con el ruido de canal calibrado de un ecógrafo aleatorio, en la
ROI de la máscara y en la ventana de 4 × 3 mm que más cambia (ver ``_visibilidad.py``). El criterio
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _visibilidad as _vis  # noqa: E402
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


def sim(spec, fr, seed: int):
    """Fantoma del generador (``spec``, fractura ``fr``) y su simulación: (fantoma, scan, imagen, máscara, x, z)."""
    sp = _vis.SP
    ph = longitudinal_limb(spec, fr, width=WIDTH, depth=auto_depth(spec), dx=sp.dx, seed=seed, realism="realista")
    sc, img, mask, _ = _vis.scan(ph)
    return ph, sc, img, mask, sc.image.x, sc.image.z


def _params(fr) -> dict:
    return {"rodete_mm": fr.buckle * 1e3, "arco_mm": fr.bow * 1e3, "sh": fr.salter_harris,
            "ensanchamiento_mm": fr.physis_widening * 1e3, "desplazamiento_mm": fr.epiphysis_shift * 1e3,
            "subperiostico_mm": fr.subperiosteal * 1e3, "grieta_mm": fr.gap * 1e3, "span": fr.span}


def _case_name(kind: str, fr) -> str:
    if kind == "tallo_verde":
        return "tallo_verde (grieta cercana)" if fr.span is None or fr.span[0] <= 0 else "tallo_verde (grieta lejana)"
    return kind


def measure(n: int, out: Path) -> None:
    """``n`` niños (radio distal de 2-13 años; tibia distal de 0.75-4 años para el niño que empieza a andar).

    Cada niño ``k`` tiene una sola anatomía y un solo gemelo sano para todos los tipos (cada tipo con su propia
    fractura aleatoria), y un ecógrafo aleatorio para las medidas con ruido (ver ``_visibilidad``).
    """
    res = _vis.Results(out)
    radius_kinds = [k for k in PEDIATRIC_FRACTURE_KINDS if k != "nino_que_empieza_a_andar"]
    for k in range(n):
        sp_noise = _vis.noise_scanner(20000 + k)
        rng = np.random.default_rng(1000 + 37 * k)
        spec = random_pediatric_spec(rng, "radio_distal_pediatrico", age_range=(2.0, 13.0))
        seed = int(rng.integers(0, 2**31 - 1))
        twin = None
        for j, kind in enumerate(radius_kinds):
            frng = np.random.default_rng(3000 + 37 * k + j)
            fr = replace(random_pediatric_fracture(frng, kind, physis=spec.physis, x_range=5e-3), min_gap_cells=1.0)
            name = _case_name(kind, fr)
            if res.has("pediatrico", f"{name}#{j}", k):
                continue
            twin = twin or sim(spec, None, seed)
            t0 = time.time()
            _, sc, img, mask, x, z = sim(spec, fr, seed)
            m = _vis.measures((sc, img), twin[1:3], mask, x, z, sp_noise, 40000 + 100 * k + j,
                              _vis.cache_key("pediatrico", f"{name}#{j}", k))
            res.add({"bloque": "pediatrico", "caso": f"{name}#{j}", "k": k, "edad": spec.age,
                     "params": _params(fr), "dentro": bool(mask.any()),
                     "criterio": bool(fracture_visible(fr) and mask.any()), **m, "s": round(time.time() - t0)})
        if not res.has("pediatrico", "fisis normal", k):
            twin = twin or sim(spec, None, seed)
            ph, sc_w, with_physis, _, x, z = twin
            _, sc_n, without, _, _, _ = sim(replace(spec, physis=None), None, seed)
            roi = np.zeros_like(with_physis, dtype=bool)
            col = np.argmin(np.abs(x - spec.physis.position))
            top = np.argmin(np.abs(z - ph.meta["bone_top_depth"]))
            roi[top:top + 3, col] = True
            m = _vis.measures((sc_w, with_physis), (sc_n, without), roi, x, z, sp_noise, 40000 + 100 * k + 90,
                              _vis.cache_key("pediatrico", "fisis normal", k))
            res.add({"bloque": "pediatrico", "caso": "fisis normal", "k": k, "edad": spec.age, "criterio": None,
                     **m})
        if not res.has("pediatrico", "nino_que_empieza_a_andar", k):
            rng = np.random.default_rng(1500 + 37 * k)
            tspec = random_pediatric_spec(rng, "tibia_distal_pediatrica", age_range=(0.75, 4.0))
            tseed = int(rng.integers(0, 2**31 - 1))
            fr = replace(random_pediatric_fracture(rng, "nino_que_empieza_a_andar", physis=tspec.physis, x_range=5e-3),
                         min_gap_cells=1.0)
            _, sc, img, mask, x, z = sim(tspec, fr, tseed)
            ttwin = sim(tspec, None, tseed)
            m = _vis.measures((sc, img), ttwin[1:3], mask, x, z, sp_noise, 40000 + 100 * k + 95,
                              _vis.cache_key("pediatrico", "nino_que_empieza_a_andar", k))
            res.add({"bloque": "pediatrico", "caso": "nino_que_empieza_a_andar", "k": k, "edad": tspec.age,
                     "params": _params(fr), "dentro": bool(mask.any()),
                     "criterio": bool(fracture_visible(fr) and mask.any()), **m})
    report(_vis.recompute(res.rows))


def report(rows: list[dict]) -> None:
    """Tabla por tipo (los sufijos ``#j`` se agrupan) y acuerdo del criterio con cada medida."""
    rows = [{**r, "caso": r["caso"].split("#")[0]} for r in rows]
    print("\n".join(_vis.summarize(rows, "pediatrico")))
    for key in ("roi", "roi_ruido", "reg", "reg_ruido", ("roi", "reg"), ("roi_ruido", "reg_ruido")):
        ok, tot = _vis.agreement(rows, "pediatrico", key)
        print(f"Acuerdo del criterio con {key} ≥ {_vis.THRESHOLD_DB} dB: {ok}/{tot}")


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
    ap.add_argument("--n", type=int, default=6, help="niños (muestras por tipo de fractura)")
    ap.add_argument("--salida", type=Path, default=ROOT / "benchmarks" / "data" / "visibilidad" / "pediatrico.jsonl",
                    help="resultados (JSONL, reanudable)")
    ap.add_argument("--figuras", action="store_true", help="sólo las figuras de docs/img/pediatrico_*.png")
    ap.add_argument("--informe", action="store_true", help="sólo la tabla de los resultados ya medidos")
    ap.add_argument("--cache", type=Path, default=None,
                    help="carpeta donde guardar las imágenes de cada caso (y de donde recalcular las medidas)")
    args = ap.parse_args()
    _vis.CACHE = args.cache
    if args.figuras:
        figures()
    elif args.informe:
        report(_vis.recompute(_vis.Results(args.salida).rows))
    else:
        measure(args.n, args.salida)


if __name__ == "__main__":
    main()
