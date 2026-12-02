"""Validación del dataset de transmisión axial (``wavesim.datasets.axial``): referencia, visibilidad y coste.

Uso (desde la raíz del repositorio):

    PYTHONPATH=. python benchmarks/transmision_axial.py --procesos 4
    ... --fase calibrar     amplitud del FAS de la tibia de referencia por frecuencia (``REFERENCE_FAS``)
    ... --fase gemelos      muestras con fractura y su gemela sana (outputs/transmision_axial/gemelos/)
    ... --fase sanas        muestras sin fractura (detección del FAS)
    ... --fase imitadores   muestras sin fractura con un imitador y su gemela sin él
    ... --fase coste        segundos por muestra en 1 núcleo, sin gemela
    ... --fase informe      tablas (stdout) y figuras docs/img/axial_*.png

Las muestras se guardan con ``generate_axial_dataset`` (reanudable): repetir el comando no rehace nada.
Resultados en docs/validacion/transmision_axial.md.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

from wavesim.datasets.axial import (PATH_MARGIN, PLACEMENTS, REFERENCE_FAS, TWIN_RHO_MIN, AxialDevice, axial_visible,
                                    generate_axial_dataset, generate_axial_sample, kind_detectable,
                                    reference_fas_amplitude)
from wavesim.ultrasound.axial import direct_wave_limit

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "transmision_axial"
IMG = ROOT / "docs" / "img"
N_TWIN = 120
N_HEALTHY = 40
N_MIMIC = 40
CHILD_FRACTION = 0.25
SEED_TWIN, SEED_HEALTHY, SEED_MIMIC = 11, 12, 13


def calibrate() -> None:
    for f0 in sorted(REFERENCE_FAS):
        t0 = time.time()
        a = reference_fas_amplitude(f0)
        print(f"f0 = {f0 / 1e6:.2f} MHz: FAS a 50 mm = {a:.3g} Pa (tabla {REFERENCE_FAS[f0]:.3g}; "
              f"{time.time() - t0:.0f} s)", flush=True)


def run_twins(procesos: int) -> None:
    generate_axial_dataset(OUT / "gemelos", N_TWIN, seed=SEED_TWIN, fracture_prob=1.0, twin_check=True,
                           child_fraction=CHILD_FRACTION, workers=procesos, save_clean=True)


def run_healthy(procesos: int) -> None:
    generate_axial_dataset(OUT / "sanas", N_HEALTHY, seed=SEED_HEALTHY, fracture_prob=0.0,
                           child_fraction=CHILD_FRACTION, workers=procesos)


def run_mimics(procesos: int) -> None:
    generate_axial_dataset(OUT / "imitadores", N_MIMIC, seed=SEED_MIMIC, fracture_prob=0.0, mimic_fraction=1.0,
                           twin_check=True, child_fraction=CHILD_FRACTION, workers=procesos, save_clean=True)


def cost(n: int = 6) -> None:
    """Segundos por muestra (sin gemela) en un núcleo, como en un proceso del pool."""
    warnings.filterwarnings("ignore", message="Sólo .* puntos por longitud de onda")
    rows = []
    for k in range(n):
        rng = np.random.default_rng(1000 + k)
        t0 = time.time()
        s = generate_axial_sample(rng, fracture=bool(k % 2))
        dt = time.time() - t0
        g = s["geometry"]["grid"]
        rows.append((dt, s["n_tx"], s["f0_hz"], g[0] * g[1], s["traces"].shape[-1]))
        print(f"muestra {k}: {dt:.0f} s, n_tx={s['n_tx']}, f0={s['f0_hz'] / 1e6:.2f} MHz, malla {g[0]}x{g[1]}, "
              f"nt={s['traces'].shape[-1]}", flush=True)
    r = np.array(rows)
    print(f"media {r[:, 0].mean():.0f} s/muestra ({(r[:, 0] / r[:, 1]).mean():.0f} s por disparo)")


def _load(name: str) -> list[dict]:
    path = OUT / name / "index.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _pct(a) -> str:
    a = np.asarray(a, dtype=float)
    return f"{100 * a.mean():.0f} %" if a.size else "-"


def _device(rec: dict) -> AxialDevice:
    return AxialDevice(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in rec["device"].items()})


def _u(rec: dict) -> float:
    """Posición (m) de la fractura (o de la virtual) en el eje de la sonda."""
    if rec["present"]:
        return rec["fracture_u_mm"] / 1e3
    g = rec["geometry"]
    return (g["fracture_x_mm"] - g["tx_x_mm"][0]) * g["direction"] / 1e3


def _margin(rec: dict) -> float:
    """Distancia (mm) de la fractura al borde del tramo emisor-receptor más favorable (negativa: fuera)."""
    tx, rx = _device(rec).layout()
    u = _u(rec)
    return 1e3 * max(min(u - min(a, b), max(a, b) - u) for a in tx for b in rx)


def _rule(rec: dict) -> bool:
    """El criterio de visibilidad actual (``axial_visible``) aplicado a una muestra ya generada."""
    tx, rx = _device(rec).layout()
    return axial_visible(rec["meta"].get("fracture"), _u(rec), tx, rx)


def _agreement(rows: list[dict]) -> str:
    r = np.array([_rule(x) for x in rows], bool)
    m = np.array([x["visible_measured"] for x in rows], bool)
    return (f"{len(rows)} | {_pct(r)} | {_pct(m)} | {_pct(r == m)} | {int(np.sum(r & ~m))} | "
            f"{int(np.sum(~r & m))}")


def report() -> None:
    twins = _load("gemelos")
    mimics = _load("imitadores")
    healthy = _load("sanas")
    print(f"## Visibilidad: criterio frente a la medida con gemelo ({len(twins)} fracturas)\n")
    print("| Grupo | n | Visible (criterio) | Visible (medida) | Acuerdo | Criterio sí, medida no "
          "| Criterio no, medida sí |")
    print("|---|---|---|---|---|---|---|")
    print(f"| Todas | {_agreement(twins)} |")
    for title, key, values in (("Colocación", "placement", PLACEMENTS),
                               ("Tipo", "fracture_kind", sorted({x["fracture_kind"] for x in twins})),
                               ("Cuerpo", "body_type", sorted({x["body_type"] for x in twins}))):
        for v in values:
            sub = [x for x in twins if x[key] == v]
            if sub:
                print(f"| {title}: {v} | {_agreement(sub)} |")
    for lo, hi in ((20, 27), (27, 34), (34, 41)):
        sub = [x for x in twins if lo <= x["snr_db"] < hi]
        print(f"| SNR {lo}-{hi} dB | {_agreement(sub)} |")
    for lo, hi in ((0.5, 0.75), (0.75, 1.01)):
        sub = [x for x in twins if lo * 1e6 <= x["f0_hz"] < hi * 1e6]
        print(f"| f0 {lo}-{hi:.2g} MHz | {_agreement(sub)} |")
    for lo, hi in ((-99, -PATH_MARGIN * 1e3), (-PATH_MARGIN * 1e3, 0), (0, 99)):
        sub = [x for x in twins if lo <= _margin(x) < hi]
        print(f"| Margen {lo:g} a {hi:g} mm | {_agreement(sub)} |")
    print("\nDesacuerdos:")
    for x in twins:
        if _rule(x) != bool(x["visible_measured"]):
            print(f"  {x['file']}: {x['fracture_kind']}, {x['body_type']}, {x['placement']}, margen "
                  f"{_margin(x):.1f} mm, d' {np.nanmax(x['twin_dprime']):.0f}, rho {np.nanmax(x['twin_rho']):.2f}, "
                  f"criterio {int(_rule(x))}, medida {x['visible_measured']}")

    print("\n## Tamaño del cambio frente al gemelo (fracturas dentro del tramo)\n")
    inside = [x for x in twins if _margin(x) > 0]
    rho = np.array([np.nanmax(x["twin_rho"]) for x in inside])
    dpr = np.array([np.nanmax(x["twin_dprime"]) for x in inside])
    dt = np.array([np.nanmax(np.abs(x["twin_dtof_ns"])) if np.isfinite(x["twin_dtof_ns"]).any() else np.nan
                   for x in inside])
    for name, v in (("rho", rho), ("d'", dpr), ("|Δt apilado| (ns)", dt)):
        print(f"- {name}: mediana {np.nanmedian(v):.2f}, p10-p90 {np.nanpercentile(v, 10):.2f}-"
              f"{np.nanpercentile(v, 90):.2f} (n = {np.isfinite(v).sum()})")

    print("\n## Imitadores frente a la pierna sin imitador\n")
    print("| Imitador | n | Dentro del tramo (±3 mm) | Cambio medible (todos) | Cambio medible (dentro) |")
    print("|---|---|---|---|---|")
    for v in sorted({x["mimic_kind"] for x in mimics}):
        sub = [x for x in mimics if x["mimic_kind"] == v]
        inp = [x for x in sub if _mimic_margin(x) >= -PATH_MARGIN * 1e3]
        print(f"| {v} | {len(sub)} | {len(inp)} | {_pct([x['mimic_measured'] for x in sub])} | "
              f"{_pct([x['mimic_measured'] for x in inp])} |")

    allr = twins + healthy + mimics
    print("\n## FAS detectado con ruido (al menos un emisor)\n")
    print("| Grupo | n | FAS detectado |")
    print("|---|---|---|")
    for v in sorted({x["body_type"] for x in allr}):
        sub = [x for x in allr if x["body_type"] == v]
        print(f"| Cuerpo: {v} | {len(sub)} | {_pct([_fas_found(x) for x in sub])} |")
    for lo, hi in ((35, 42), (42, 49), (49, 56)):
        sub = [x for x in allr if lo <= x["device"]["offset"] * 1e3 < hi]
        print(f"| Separación {lo}-{hi} mm | {len(sub)} | {_pct([_fas_found(x) for x in sub])} |")
    for n in (1, 2, 4, 8):
        sub = [x for x in allr if x["n_rx"] == n]
        print(f"| {n} receptores | {len(sub)} | {_pct([_fas_found(x) for x in sub])} |")
    for lo, hi in ((20, 27), (27, 34), (34, 41)):
        sub = [x for x in allr if lo <= x["snr_db"] < hi]
        print(f"| SNR {lo}-{hi} dB | {len(sub)} | {_pct([_fas_found(x) for x in sub])} |")
    sep = [_fas_found(x) for x in allr if x["fas_separable"]]
    nsep = [_fas_found(x) for x in allr if not x["fas_separable"]]
    print(f"| Separable según min_separable_offset | {len(sep)} | {_pct(sep)} |")
    print(f"| No separable | {len(nsep)} | {_pct(nsep)} |")
    figures(twins)


def _mimic_margin(rec: dict) -> float:
    tx, rx = _device(rec).layout()
    g = rec["geometry"]
    u = (rec["meta"]["mimics"][0]["position"] * 1e3 - g["tx_x_mm"][0]) * g["direction"] / 1e3
    return 1e3 * max(min(u - min(a, b), max(a, b) - u) for a in tx for b in rx)


def _fas_found(rec: dict) -> bool:
    folder = "gemelos" if rec.get("present") else ("imitadores" if rec.get("mimic_kind") else "sanas")
    with np.load(OUT / folder / rec["file"]) as d:
        return bool(np.isfinite(d["stack_tof_us"]).any())


def figures(twins: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    IMG.mkdir(parents=True, exist_ok=True)
    # 1. Trazas sin ruido de una fractura dentro del tramo frente a su gemela, y las mismas con ruido
    cand = [x for x in twins if x["visible_measured"] and x["n_rx"] >= 4 and x["n_tx"] == 1
            and x["placement"] == "entre" and x["snr_db"] >= 30 and x["body_type"] != "nino"
            and x["fracture_kind"] in ("transversal", "oblicua", "fisura", "desplazada", "incompleta")]
    rec = max(cand, key=lambda x: min(np.nanmax(x["twin_rho"]), 1.5)) if cand else twins[0]
    with np.load(OUT / "gemelos" / rec["file"]) as d:
        tr, cl, tw, fs, off = d["traces"], d["traces_clean"], d["traces_twin_clean"], float(d["fs"]), d["offsets_mm"]
    t = np.arange(1, tr.shape[-1] + 1) / fs * 1e6
    lim = direct_wave_limit(rec["f0_hz"], off[0] / 1e3) * 1e6
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    step = np.diff(off[0]).min() if off.shape[1] > 1 else 2.0
    for ax, (title, a, b) in zip(axs, (("sin ruido", cl[0], tw[0]), ("registrada (con ruido)", tr[0], None))):
        for r in range(a.shape[0]):
            # cada traza a su máximo en la ventana del FAS (la onda directa, que llega después, es mucho mayor)
            win = t < lim[r]
            norm = 0.45 * step / max(np.abs((a if b is None else b)[r][win]).max(), 1e-12)
            if b is not None:
                ax.plot(t, off[0, r] + np.clip(norm * b[r], -0.5 * step, 0.5 * step), color="#9a9a9a", lw=1.4,
                        label="gemela sana" if r == 0 else None)
            ax.plot(t, off[0, r] + np.clip(norm * a[r], -0.5 * step, 0.5 * step), color="#2a6f97", lw=0.8,
                    label="con fractura" if r == 0 else None)
            ax.plot([lim[r]] * 2, [off[0, r] - 0.4 * step, off[0, r] + 0.4 * step], color="#c8553d", lw=1.2)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("t (µs)")
        ax.set_xlim(0.4 * lim.min(), lim.max() + 0.5)
    axs[0].set_ylabel("distancia emisor-receptor (mm)")
    axs[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"{rec['fracture_kind']} a {rec['fracture_u_mm']:.0f} mm del emisor, {rec['body_type']}, "
                 f"f0 = {rec['f0_hz'] / 1e6:.2f} MHz, SNR {rec['snr_db']:.0f} dB; rojo: límite de la onda directa",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(IMG / "axial_trazas.png", dpi=130)
    plt.close(fig)
    # 2. Cambio relativo frente al gemelo según la posición de la fractura respecto al tramo emisor-receptor
    fig, ax = plt.subplots(figsize=(7, 4))
    det = np.array([kind_detectable(x["meta"]["fracture"]) for x in twins])
    mg = np.array([_margin(x) for x in twins])
    rho = np.array([np.nanmax(x["twin_rho"]) for x in twins])
    meas = np.array([x["visible_measured"] for x in twins], bool)
    for sel, mk, lab in ((det, "o", "tipo detectable"), (~det, "s", "tipo no detectable")):
        ax.scatter(mg[sel & meas], rho[sel & meas], marker=mk, s=18, color="#2a6f97", label=f"{lab}: medida visible")
        ax.scatter(mg[sel & ~meas], rho[sel & ~meas], marker=mk, s=18, facecolors="none", edgecolors="#c8553d",
                   label=f"{lab}: medida no visible")
    ax.axhline(TWIN_RHO_MIN, color="#7a7a7a", lw=0.8, ls="--")
    ax.axvline(-PATH_MARGIN * 1e3, color="#7a7a7a", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 20)
    ax.set_xlabel("margen de la fractura dentro del tramo emisor-receptor (mm; negativo = fuera)")
    ax.set_ylabel("ρ = ‖Δ‖ / ‖gemela‖ en la ventana del FAS")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(IMG / "axial_cambio.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fase", choices=("todo", "calibrar", "gemelos", "sanas", "imitadores", "coste",
                                                       "informe"), default="todo")
    parser.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.fase in ("todo", "calibrar"):
        calibrate()
    if args.fase in ("todo", "gemelos"):
        run_twins(args.procesos)
    if args.fase in ("todo", "sanas"):
        run_healthy(args.procesos)
    if args.fase in ("todo", "imitadores"):
        run_mimics(args.procesos)
    if args.fase in ("todo", "coste"):
        cost()
    if args.fase in ("todo", "informe"):
        report()


if __name__ == "__main__":
    main()
