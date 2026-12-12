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
                                    ReferenceProtocol, generate_axial_dataset, generate_axial_sample,
                                    kind_detectable, reference_fas_amplitude)
from wavesim.ultrasound.axial import direct_wave_limit

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "transmision_axial"
IMG = ROOT / "docs" / "img"
N_TWIN = 120
N_HEALTHY = 40
N_MIMIC = 40
CHILD_FRACTION = 0.25
SEED_TWIN, SEED_HEALTHY, SEED_MIMIC = 11, 12, 13

# Riesgos (docs/validacion/transmision_axial.md, «Riesgos y su medida»): sensibilidad al aparato supuesto, umbrales
# pediátricos con n >= 10, clasificador con AUC real y fracturas de la cortical lejana.
N_SENS = 24
SEED_SENS = 21
#: Variantes del aparato de la sensibilidad (desviación típica de cada efecto). Con la misma semilla el aparato
#: sorteado es el mismo salvo la escala de estos tres valores (los sorteos normales se escalan), así que las
#: comparaciones entre variantes son pareadas. La ganancia se barre después, sin simular (se aplica a las trazas
#: limpias guardadas).
SENS_VARIANTS = {"base": {}, "incl0": {"tilt_sigma_deg": 0.0}, "incl3": {"tilt_sigma_deg": 3.0},
                 "pos0": {"jitter_sigma": 0.0}, "pos1": {"jitter_sigma": 1e-3}}
#: Aparato fijo en lo que cambia el coste: 1 emisor, 2-4 receptores, 0.5-0.8 MHz; fracturas dentro de la sonda.
SENS_KW = dict(n_tx_choices=(1,), n_rx_choices=(2, 4))
SENS_F = (0.5e6, 0.8e6)
N_PED = 14
SEED_PED = 31
N_LEJANA = 14
SEED_LEJANA = 41
N_CLF = 200
SEED_CLF = 51
#: Protocolos con referencia del propio paciente: la misma población y semilla que el clasificador, con 1 emisor
#: (por coste: cada muestra son 4 disparos), más 2 secciones del mismo hueso y el contralateral.
N_PROTO = 200
PROTO_KW = dict(n_tx_choices=(1,))
#: Diagnóstico «como el estudio»: aparato fijo (1 emisor + 1 receptor a 50 mm, 1 MHz, 40 dB, sin errores de
#: colocación), fractura que abre la cortical entre emisor y receptor; cuerpo normal o sorteado.
N_DIAG = 40
SEED_DIAG = 61
DIAG_KW = dict(n_tx_choices=(1,), n_rx_choices=(1,), offset_range=(50e-3, 50e-3), snr_range_db=(40.0, 40.0),
               gain_sigma_db=0.0, tilt_sigma_deg=0.0, jitter_sigma=0.0)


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


def run_sens(procesos: int) -> None:
    for tag, kw in SENS_VARIANTS.items():
        generate_axial_dataset(OUT / f"sens_{tag}", N_SENS, seed=SEED_SENS, fracture_prob=1.0, twin_check=True,
                               child_fraction=CHILD_FRACTION, workers=procesos, save_clean=True, f_range=SENS_F,
                               placement_probs=(0.6, 0.4, 0.0), device_kw=SENS_KW | kw)


#: Tipos pediátricos con umbral o con n pequeño en el estudio inicial: n >= 10 cada uno, sólo niños, la sonda
#: sobre la fractura (entre/bajo) para que el tipo y el tamaño sean lo único que decide.
PED_KINDS = ("rodete", "hematoma_subperiostico", "deformacion_plastica", "tallo_verde")


def run_pediatric(procesos: int) -> None:
    for kind in PED_KINDS:
        generate_axial_dataset(OUT / f"ped_{kind}", N_PED, seed=SEED_PED, fracture_prob=1.0, twin_check=True,
                               child_fraction=1.0, fracture_kinds=(kind,), workers=procesos, save_clean=False,
                               f_range=SENS_F, placement_probs=(0.6, 0.4, 0.0), device_kw=SENS_KW)


def run_far(procesos: int) -> None:
    generate_axial_dataset(OUT / "lejana", N_LEJANA, seed=SEED_LEJANA, fracture_prob=1.0, twin_check=True,
                           fracture_kinds=("cortical_lejana",), workers=procesos, f_range=SENS_F,
                           placement_probs=(0.6, 0.4, 0.0), device_kw=SENS_KW, far_cortex=True)


def run_classifier(procesos: int) -> None:
    generate_axial_dataset(OUT / "clasificador", N_CLF, seed=SEED_CLF, fracture_prob=0.5, mimic_fraction=0.4,
                           child_fraction=CHILD_FRACTION, workers=procesos, splits=(0.7, 0.15, 0.15))


def run_protocols(procesos: int) -> None:
    generate_axial_dataset(OUT / "protocolos", N_PROTO, seed=SEED_CLF, fracture_prob=0.5, mimic_fraction=0.4,
                           child_fraction=CHILD_FRACTION, workers=procesos, splits=(0.7, 0.15, 0.15),
                           device_kw=PROTO_KW, reference=ReferenceProtocol())


def run_diagnosis(procesos: int) -> None:
    for tag, body in (("normal", "normal"), ("mezcla", None)):
        generate_axial_dataset(OUT / f"diag_{tag}", N_DIAG, seed=SEED_DIAG, fracture_prob=0.5, body=body,
                               fracture_kinds=("desplazada", "fisura"), workers=procesos, f_range=(1e6, 1e6),
                               placement_probs=(1.0, 0.0, 0.0), device_kw=DIAG_KW)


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
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines()]
    # generación en curso (sin índice todavía): los registros de las muestras ya terminadas
    return [json.loads(p.read_text()) for p in sorted((OUT / name).glob("axial_*.json"))]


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


# --------------------------------------------------------------------------
# Riesgos: sensibilidad al aparato, umbrales pediátricos, clasificador, cortical lejana
# --------------------------------------------------------------------------
def _clean(folder: str, rec: dict) -> dict:
    """Trazas limpias (fractura y gemela), ejes y rasgos guardados de una muestra."""
    with np.load(OUT / folder / rec["file"]) as d:
        out = {k: d[k] for k in ("traces_clean", "traces_twin_clean", "offsets_mm", "fs", "f0_hz", "snr_db")
               if k in d.files}
    out["t"] = np.arange(1, out["traces_clean"].shape[-1] + 1) / float(out["fs"])
    return out


def _gain_matrix(rec: dict, scale: float) -> np.ndarray:
    """Ganancia lineal (n_tx, n_rx) con las desviaciones del aparato (base 2 dB) reescaladas a ``scale`` dB."""
    dev = _device(rec)
    z_t = np.asarray(dev.gain_tx_db) / 2.0
    z_r = np.asarray(dev.gain_rx_db) / 2.0
    return 10 ** (scale * (z_t[:, None] + z_r[None, :]) / 20)


def _sens_row(folder: str, recs: list[dict], gain_db: float) -> dict:
    """Medidas de una variante de la sensibilidad con ganancia ``gain_db`` (se aplica a las trazas limpias)."""
    from wavesim.datasets.axial import measure_against_twin
    from wavesim.ultrasound.axial import axial_features

    vis, agree, dpr, rho, dtof, base_tof, vel, amp = [], [], [], [], [], [], [], []
    for r in recs:
        c = _clean(folder, r)
        g = _gain_matrix(r, gain_db)[:, :, None]
        off = c["offsets_mm"] / 1e3
        sigma = 10 ** (-r["snr_db"] / 20)
        m = measure_against_twin(g * c["traces_clean"], g * c["traces_twin_clean"], c["t"], off, float(c["f0_hz"]),
                                 sigma, _device(r).bandwidth)
        vis.append(m["detectable"])
        agree.append(m["detectable"] == _rule(r))
        dpr.append(np.max(m["dprime"]))
        rho.append(np.max(m["rho"]))
        ft = axial_features(g * c["traces_twin_clean"], c["t"], off, float(c["f0_hz"]), 0.0)
        base_tof.append(np.nanmin(ft["stack_tof"]) if np.isfinite(ft["stack_tof"]).any() else np.nan)
        vel.append(np.nanmean(ft["velocity"]) if np.isfinite(ft["velocity"]).any() else np.nan)
        amp.append(np.nanmean(ft["amp_db"]) if np.isfinite(ft["amp_db"]).any() else np.nan)
        dtof.append(np.nanmax(np.abs(m["dtof"])) if np.isfinite(m["dtof"]).any() else np.nan)
    return {"vis": np.array(vis), "agree": np.array(agree), "dprime": np.array(dpr), "rho": np.array(rho),
            "tof": np.array(base_tof), "vel": np.array(vel), "amp": np.array(amp), "dtof": np.array(dtof)}


def report_sensitivity() -> None:
    base = _load("sens_base")
    if not base:
        return
    print(f"## Sensibilidad al aparato supuesto (n = {len(base)} fracturas con gemela, mismas anatomías y aparatos)\n")
    ref = _sens_row("sens_base", base, 2.0)
    inside = np.array([_margin(r) > 0 for r in base])
    print("Cambio por la fractura (gemela sana frente a fracturada), fracturas dentro del tramo "
          f"(n = {inside.sum()}): |Δt apilado| mediana {np.nanmedian(ref['dtof'][inside]) * 1e9:.0f} ns, "
          f"d' mediana {np.median(ref['dprime'][inside]):.0f}, ρ mediana {np.median(ref['rho'][inside]):.2f}.\n")
    print("| Variante | n | Visible (medida) | Acuerdo con el criterio | d' mediana (dentro) | ρ mediana (dentro) "
          "| Δ amp. FAS gemela (dB, mediana abs.) | Δ velocidad gemela (m/s, mediana abs.) "
          "| Δ t apilado gemela (ns, mediana abs.) |")
    print("|---|---|---|---|---|---|---|---|---|")
    ref0 = _sens_row("sens_base", base, 0.0)  # sin ganancia: referencia de los rasgos
    for g in (0.0, 2.0, 4.0, 6.0):
        row = _sens_row("sens_base", base, g)
        dv = np.abs(row["vel"] - ref0["vel"])
        print(f"| Ganancia σ = {g:g} dB | {len(base)} | {_pct(row['vis'])} | {_pct(row['agree'])} | "
              f"{np.median(row['dprime'][inside]):.0f} | {np.median(row['rho'][inside]):.2f} | "
              f"{np.nanmedian(np.abs(row['amp'] - ref0['amp'])):.2f} | {np.nanmedian(dv):.0f} | "
              f"{np.nanmedian(np.abs(row['tof'] - ref0['tof'])) * 1e9:.0f} |")
    for tag in ("base", "incl0", "incl3", "pos0", "pos1"):
        recs = _load(f"sens_{tag}")
        if len(recs) != len(base):
            continue
        row = _sens_row(f"sens_{tag}", recs, 2.0)
        dv = np.abs(row["vel"] - ref["vel"])
        sig = {"incl0": "inclinación σ = 0°", "base": "base (0.3°, 0.05 mm, 2 dB)", "incl3": "inclinación σ = 3°",
               "pos0": "posición σ = 0 mm", "pos1": "posición σ = 1 mm"}[tag]
        ins = np.array([_margin(r) > 0 for r in recs])
        print(f"| {sig} | {len(recs)} | {_pct(row['vis'])} | {_pct(row['agree'])} | "
              f"{np.median(row['dprime'][ins]):.0f} | {np.median(row['rho'][ins]):.2f} | "
              f"{np.nanmedian(np.abs(row['amp'] - ref['amp'])):.2f} | {np.nanmedian(dv):.0f} | "
              f"{np.nanmedian(np.abs(row['tof'] - ref['tof'])) * 1e9:.0f} |")
    print("\nLa fila de ganancia 0 dB es la referencia de los rasgos de la gemela; las filas de inclinación y de "
          "posición se comparan con la base. Muestras cuya visibilidad medida cambia respecto a la base:")
    for tag in ("incl0", "incl3", "pos0", "pos1"):
        recs = _load(f"sens_{tag}")
        if len(recs) == len(base):
            ch = sum(bool(a["visible_measured"]) != bool(b["visible_measured"]) for a, b in zip(recs, base))
            print(f"  - {tag}: {ch} de {len(base)}")
    for g in (0.0, 4.0, 6.0):
        row = _sens_row("sens_base", base, g)
        print(f"  - ganancia {g:g} dB: {int(np.sum(row['vis'] != ref['vis']))} de {len(base)}")


def report_pediatric() -> None:
    print("\n## Umbrales pediátricos con n >= 10 por tipo\n")
    for kind in PED_KINDS:
        recs = [r for r in _load(f"ped_{kind}") if r["present"]]
        if not recs:
            continue
        ins = [r for r in recs if _margin(r) > -PATH_MARGIN * 1e3]
        fr = [r["meta"]["fracture"] for r in ins]
        key = {"rodete": "buckle", "hematoma_subperiostico": "subperiosteal"}.get(kind)
        print(f"\n### {kind}: {len(recs)} muestras, {len(ins)} dentro del tramo (±3 mm); visible medida "
              f"{_pct([r['visible_measured'] for r in ins])}; criterio {_pct([_rule(r) for r in ins])}")
        print("| Tamaño (mm) | Cuerpo/edad | d' | ρ | Visible (medida) | Criterio |")
        print("|---|---|---|---|---|---|")
        order = sorted(range(len(ins)), key=lambda i: (fr[i].get(key) or 0.0) if key else 0.0)
        for i in order:
            r = ins[i]
            size = f"{(fr[i].get(key) or 0.0) * 1e3:.1f}" if key else "-"
            print(f"| {size} | {r['body_type']}, {r['meta'].get('age', float('nan')):.1f} a | "
                  f"{np.nanmax(r['twin_dprime']):.1f} | {np.nanmax(r['twin_rho']):.2f} | "
                  f"{r['visible_measured']} | {int(_rule(r))} |")


def report_far() -> None:
    recs = [r for r in _load("lejana") if r["present"]]
    if not recs:
        return
    print(f"\n## Cortical lejana ({len(recs)} fracturas con gemela)\n")
    ins = [r for r in recs if _margin(r) > -PATH_MARGIN * 1e3]
    print(f"Dentro del tramo (±3 mm): {len(ins)}; visible medida {_pct([r['visible_measured'] for r in ins])} "
          f"(todas: {_pct([r['visible_measured'] for r in recs])}).")
    print("| Cuerpo | f0 (MHz) | margen (mm) | d' | ρ | visible medida |")
    print("|---|---|---|---|---|---|")
    for r in recs:
        print(f"| {r['body_type']} | {r['f0_hz'] / 1e6:.2f} | {_margin(r):.1f} | {np.nanmax(r['twin_dprime']):.1f} | "
              f"{np.nanmax(r['twin_rho']):.3f} | {r['visible_measured']} |")


# --- clasificador ---------------------------------------------------------
def _features(rec: dict, folder: str = "clasificador") -> np.ndarray:
    """Rasgos de un aparato (sin gemela ni etiquetas) a partir de los derivados guardados de la muestra."""
    with np.load(OUT / folder / rec["file"]) as d:
        tof, amp = d["fas_tof_us"], d["fas_amp_db"]
        st, vel, att, off = d["stack_tof_us"], d["velocity_ms"], d["atten_db_cm"], d["offsets_mm"]
    def nm(a):
        a = np.asarray(a, dtype=float)
        return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan
    resid_t, resid_a = [], []
    for a in range(tof.shape[0]):
        for y, out in ((tof[a], resid_t), (amp[a], resid_a)):
            ok = np.isfinite(y)
            if ok.sum() >= 3:
                c = np.polyfit(off[a][ok], y[ok], 1)
                out.append(float(np.std(y[ok] - np.polyval(c, off[a][ok]))))
    far = off.max()
    asym = abs(st[0] - st[1]) if st.size == 2 and np.isfinite(st).all() else np.nan
    return np.array([nm(vel), nm(att), nm(amp), nm(st) / far if np.isfinite(nm(st)) else np.nan, nm(st),
                     nm(resid_t) if resid_t else np.nan, nm(resid_a) if resid_a else np.nan, asym,
                     float(np.isfinite(st).any()), float(np.isfinite(tof).mean()), rec["f0_hz"] / 1e6, far,
                     rec["snr_db"], float(rec["n_rx"]), float(rec["n_tx"])])


FEATURE_NAMES = ("velocidad", "atenuación", "amp. FAS", "tof/offset", "tof apilado", "resid. tof", "resid. amp",
                 "asimetría 2 emisores", "FAS apilado hallado", "fracción de FAS", "f0", "offset lejano", "SNR",
                 "n_rx", "n_tx")


def _fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0, it: int = 50) -> np.ndarray:
    """Regresión logística con L2 por Newton (numpy); ``x`` con columna de unos."""
    w = np.zeros(x.shape[1])
    pen = l2 * np.eye(x.shape[1])
    pen[0, 0] = 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        g = x.T @ (p - y) + pen @ w
        h = (x * (p * (1 - p))[:, None]).T @ x + pen + 1e-8 * np.eye(x.shape[1])
        step = np.linalg.solve(h, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    """AUC de Mann-Whitney (empates a la mitad); nan si falta una clase."""
    pos, neg = score[y == 1], score[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float((np.sum(d > 0) + 0.5 * np.sum(d == 0)) / d.size)


def _oof_scores(x: np.ndarray, y: np.ndarray, groups: np.ndarray, reps: int = 20, k: int = 5, seed: int = 0):
    """Puntuación fuera de muestra (media de ``reps`` validaciones cruzadas por paciente, estratificadas)."""
    rng = np.random.default_rng(seed)
    pats = np.unique(groups)
    acc, cnt = np.zeros(len(y)), np.zeros(len(y))
    for _ in range(reps):
        order = rng.permutation(pats)
        fold = {p: i % k for i, p in enumerate(order)}
        f = np.array([fold[g] for g in groups])
        for i in range(k):
            tr, te = f != i, f == i
            med = np.nanmedian(x[tr], axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            xt = np.where(np.isfinite(x[tr]), x[tr], med)
            xe = np.where(np.isfinite(x[te]), x[te], med)
            mu, sd = xt.mean(0), xt.std(0) + 1e-9
            xt, xe = (xt - mu) / sd, (xe - mu) / sd
            w = _fit_logistic(np.c_[np.ones(len(xt)), xt], y[tr])
            acc[te] += np.c_[np.ones(len(xe)), xe] @ w
            cnt[te] += 1
    return acc / np.maximum(cnt, 1)


def _boot_ci(score: np.ndarray, y: np.ndarray, n: int = 1000, seed: int = 1) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        a = _auc(score[i], y[i])
        if np.isfinite(a):
            v.append(a)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (np.nan, np.nan)


def report_classifier() -> None:
    recs = _load("clasificador")
    if not recs:
        return
    x = np.array([_features(r) for r in recs])
    groups = np.array([r["patient_id"] for r in recs])
    present = np.array([r["present"] for r in recs])
    visible = np.array([r["label"] if r["label"] is not None else 0 for r in recs])
    body = np.array([r["body_type"] for r in recs])
    kind = np.array([r["fracture_kind"] or "" for r in recs])
    hard = np.array([r["hard_negative"] for r in recs])
    print(f"\n## Clasificador (regresión logística, validación cruzada de 5 particiones por paciente, 20 repeticiones; "
          f"n = {len(recs)}: {int(present.sum())} fracturas, {int(visible.sum())} visibles, {int(hard.sum())} "
          f"negativos difíciles)\n")
    print("Rasgos:", ", ".join(FEATURE_NAMES), "(NaN imputado con la mediana del entrenamiento).\n")
    print("| Objetivo | Conjunto | n (+/−) | AUC | IC 95 % (bootstrap) |")
    print("|---|---|---|---|---|")
    for tname, y in (("fractura (presente)", present), ("visible (criterio)", visible)):
        sc = _oof_scores(x, y, groups, seed=3)
        sets = [("todos", np.ones(len(y), bool))]
        sets += [(f"cuerpo {b}", body == b) for b in sorted(set(body))]
        if tname.startswith("visible"):
            snr = np.array([r["snr_db"] for r in recs])
            sep = np.array([r["fas_separable"] for r in recs]) == 1
            ent = np.array([r["placement"] == "entre" for r in recs])
            sets += [("SNR >= 30 dB", snr >= 30), ("FAS separable", sep),
                     ("negativos + positivos «entre»", (y == 0) | ent),
                     ("SNR >= 30 dB, FAS separable, sin negativos difíciles", (snr >= 30) & sep & (hard == 0))]
            sets += [("sin negativos difíciles", hard == 0),
                     ("sólo negativos difíciles + positivos", (hard == 1) | (y == 1))]
        for name, m in sets:
            a = _auc(sc[m], y[m])
            if not np.isfinite(a):
                continue
            lo, hi = _boot_ci(sc[m], y[m])
            print(f"| {tname} | {name} | {int(y[m].sum())}/{int((1 - y[m]).sum())} | {a:.2f} | {lo:.2f}-{hi:.2f} |")
    sc = _oof_scores(x, visible, groups, seed=3)
    print("\nPor tipo de fractura (positivos del tipo frente a todos los negativos de la etiqueta «visible»):\n")
    print("| Tipo | n | de ellos visibles | AUC frente a negativos |")
    print("|---|---|---|---|")
    neg = visible == 0
    for k in sorted(set(kind) - {""}):
        m = (kind == k) & (present == 1)
        if m.sum() < 3:
            continue
        mm = m | neg
        yy = m[mm].astype(int)
        print(f"| {k} | {int(m.sum())} | {int(visible[m].sum())} | {_auc(sc[mm], yy):.2f} |")
    # Con el espesor de tejido blando (no lo conoce un aparato real): ¿es la variación entre personas lo que tapa
    # el retraso? Se añaden el espesor y el tiempo apilado menos el esperado por geometría (offset/3000 + 2·soft/1500).
    soft = np.array([r["soft_mm"] for r in recs])
    xo = np.c_[x, soft, x[:, 4] - (x[:, 11] / 3.0 + 2 * soft / 1.5) * 1e-3 * 1e3 / 1e3]
    sco = _oof_scores(xo, visible, groups, seed=3)
    print("\nCon el espesor de tejido blando como rasgo (referencia; un aparato real no lo conoce), objetivo "
          "«visible»:\n")
    print("| Conjunto | n (+/−) | AUC | IC 95 % |")
    print("|---|---|---|---|")
    for name, m in [("todos", np.ones(len(recs), bool))] + [(f"cuerpo {b}", body == b) for b in sorted(set(body))]:
        a = _auc(sco[m], visible[m])
        if np.isfinite(a):
            lo, hi = _boot_ci(sco[m], visible[m])
            print(f"| {name} | {int(visible[m].sum())}/{int((1 - visible[m]).sum())} | {a:.2f} | {lo:.2f}-{hi:.2f} |")
    # importancia: AUC univariable de cada rasgo (signo libre)
    print("\nAUC univariable por rasgo (objetivo «visible», todos los cuerpos; máx(a, 1−a)):\n")
    print("| Rasgo | AUC |")
    print("|---|---|")
    for j, nme in enumerate(FEATURE_NAMES):
        col = np.where(np.isfinite(x[:, j]), x[:, j], np.nanmedian(x[:, j]))
        a = _auc(col, visible)
        print(f"| {nme} | {max(a, 1 - a):.2f} |")


# --------------------------------------------------------------------------
# Protocolos con referencia del propio paciente
# --------------------------------------------------------------------------
def _nanmean(a) -> float:
    a = np.asarray(a, dtype=float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def _nanmax(a) -> float:
    a = np.asarray(a, dtype=float)
    return float(np.nanmax(a)) if np.isfinite(a).any() else np.nan


def _gradient_features(tof: np.ndarray, amp: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Anomalía local a lo largo de los receptores de un disparo (sin referencia): máximo residuo de la recta
    tiempo-distancia, salto de tiempo entre receptores vecinos menos su mediana (un escalón como el de una fractura
    bajo el tramo) y lo mismo en amplitud. NaN con menos de 3 receptores con FAS."""
    rows = []
    for a in range(tof.shape[0]):
        ok = np.isfinite(tof[a]) & np.isfinite(amp[a])
        if ok.sum() < 3:
            continue
        o, t, m = off[a][ok], tof[a][ok], amp[a][ok]
        order = np.argsort(o)
        o, t, m = o[order], t[order], m[order]
        rt = t - np.polyval(np.polyfit(o, t, 1), o)
        ra = m - np.polyval(np.polyfit(o, m, 1), o)
        jt, ja = np.diff(t), np.diff(m)
        rows.append([np.abs(rt).max(), np.abs(jt - np.median(jt)).max(), np.abs(ra).max(),
                     np.abs(ja - np.median(ja)).max()])
    return np.nanmax(np.array(rows), axis=0) if rows else np.full(4, np.nan)


GRAD_NAMES = ("máx. resid. tof", "salto tof", "máx. resid. amp", "salto amp")


def _xcorr(p: np.ndarray, r: np.ndarray, max_lag: int) -> tuple[float, float]:
    """Retraso (muestras, positivo si ``p`` llega tarde) y correlación normalizada máxima entre ``p`` y ``r``."""
    n = np.sqrt(np.sum(p * p) * np.sum(r * r))
    if n <= 0:
        return np.nan, np.nan
    lags = np.arange(-max_lag, max_lag + 1)
    c = np.array([np.sum(p[max(k, 0):len(p) + min(k, 0)] * r[max(-k, 0):len(r) + min(-k, 0)]) for k in lags]) / n
    i = int(np.argmax(c))
    frac = 0.0
    if 0 < i < len(c) - 1:  # pico parabólico: retraso por debajo de una muestra
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        frac = 0.5 * (c[i - 1] - c[i + 1]) / den if den != 0 else 0.0
    return float(lags[i] + frac), float(c[i])


def _compare(d: dict, k: int) -> np.ndarray:
    """Rasgos de la medida principal frente a la referencia ``k`` del mismo paciente con el mismo aparato.

    Diferencias (principal − referencia) de los rasgos del FAS y, en la ventana del FAS de cada par
    emisor-receptor (antes de la onda directa), el retraso por correlación cruzada (dentro de ±½ periodo, para no
    saltar de ciclo), la decorrelación de la forma de onda (1 − correlación máxima) y la razón de energía (dB).
    """
    f0, fs = float(d["f0_hz"]), float(d["fs"])
    tr, rt = d["traces"].astype(float), d["ref_traces"][k].astype(float)
    off = d["offsets_mm"] / 1e3
    t = np.arange(1, tr.shape[-1] + 1) / fs
    max_lag = int(round(0.5 / f0 * fs))
    lag, dec, de = [], [], []
    for a in range(tr.shape[0]):
        lim = direct_wave_limit(f0, off[a])
        for r in range(tr.shape[1]):
            w = t < lim[r]
            lg, c = _xcorr(tr[a, r][w], rt[a, r][w], max_lag)
            lag.append(lg / fs * 1e9)
            dec.append(1 - c)
            de.append(10 * np.log10(np.sum(tr[a, r][w] ** 2) / max(np.sum(rt[a, r][w] ** 2), 1e-30)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.array([
            1e3 * _nanmean(d["stack_tof_us"] - d["ref_stack_tof_us"][k]),
            1e3 * _nanmean(d["fas_tof_us"] - d["ref_fas_tof_us"][k]),
            _nanmean(d["fas_amp_db"] - d["ref_fas_amp_db"][k]),
            _nanmean(d["velocity_ms"] - d["ref_velocity_ms"][k]),
            _nanmean(d["atten_db_cm"] - d["ref_atten_db_cm"][k]),
            float(np.isfinite(d["stack_tof_us"]).mean() - np.isfinite(d["ref_stack_tof_us"][k]).mean()),
            _nanmean(lag), _nanmean(dec), _nanmean(de)])


CMP_NAMES = ("Δ tof apilado (ns)", "Δ tof por receptor (ns)", "Δ amp. FAS (dB)", "Δ velocidad", "Δ atenuación",
             "Δ FAS hallado", "retraso xcorr (ns)", "decorrelación", "Δ energía (dB)")


def _scan_combine(c: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Combina las comparaciones con las secciones del barrido: la recta de cada diferencia frente al
    desplazamiento evaluada en 0 (con referencias a los dos lados es su media: cancela la tendencia lineal del hueso;
    en el niño, a un solo lado, extrapola) salvo la decorrelación, que es la mínima (la referencia más parecida)."""
    out = np.full(c.shape[1] + 1, np.nan)
    for j in range(c.shape[1]):
        ok = np.isfinite(c[:, j])
        if ok.sum() == 0:
            continue
        if CMP_NAMES[j] == "decorrelación":
            out[j] = c[ok, j].min()
        elif ok.sum() >= 2 and np.ptp(moves[ok]) > 0:
            out[j] = np.polyval(np.polyfit(moves[ok], c[ok, j], 1), 0.0)
        else:
            out[j] = c[ok, j].mean()
    # dispersión entre las secciones (tiempo apilado): cuánto varía el paciente sin fractura
    out[-1] = np.ptp(c[np.isfinite(c[:, 0]), 0]) if np.isfinite(c[:, 0]).sum() >= 2 else np.nan
    return out


SCAN_NAMES = tuple(f"barrido {n}" for n in CMP_NAMES) + ("barrido dispersión tof (ns)",)
CONTRA_NAMES = tuple(f"contralateral {n}" for n in CMP_NAMES)


def _protocol_features(rec: dict, folder: str = "protocolos") -> dict:
    """Rasgos de cada protocolo de la muestra ``rec`` (sólo lo que mide el aparato)."""
    base = _features(rec, folder)
    with np.load(OUT / folder / rec["file"]) as z:
        d = {k: z[k] for k in z.files if k not in ("meta_json",)}
    kinds = str(d["ref_kind"]).split(",")
    grad = _gradient_features(d["fas_tof_us"], d["fas_amp_db"], d["offsets_mm"])
    cmps = np.array([_compare(d, k) for k in range(len(kinds))])
    scan = [i for i, k in enumerate(kinds) if k == "barrido"]
    contra = [i for i, k in enumerate(kinds) if k == "contralateral"]
    sc = _scan_combine(cmps[scan], d["ref_move_mm"][scan]) if scan else np.full(len(SCAN_NAMES), np.nan)
    co = cmps[contra[0]] if contra else np.full(len(CONTRA_NAMES), np.nan)
    healthy_spread = {  # para la descomposición de la varianza (sin etiquetas: tiempos apilados absolutos)
        "stack": 1e3 * _nanmean(d["stack_tof_us"]),
        "ref_stack": [1e3 * _nanmean(d["ref_stack_tof_us"][i]) for i in range(len(kinds))], "kinds": kinds,
        "moves": d["ref_move_mm"].tolist()}
    compact = np.r_[sc[list(COMPACT)], co[list(COMPACT)]]
    return {"base": base, "grad": grad, "scan": sc, "contra": co, "compact": compact, "raw": healthy_spread}


#: Conjuntos de rasgos de cada protocolo (el aparato no conoce el cuerpo ni la etiqueta)
PROTOCOLS = {
    "único (línea base)": ("base",),
    "gradiente entre receptores": ("base", "grad"),
    "barrido (2 secciones del hueso)": ("base", "grad", "scan"),
    "contralateral": ("base", "grad", "contra"),
    "barrido + contralateral": ("base", "grad", "scan", "contra"),
    "sólo relativos (barrido + contralateral)": ("scan", "contra"),
    "compacto (8 rasgos relativos)": ("compact",),
}
#: Rasgos relativos de la forma de onda, elegidos por la física (retraso y pérdida del FAS por la fractura): Δ tof
#: por receptor, retraso por correlación, decorrelación y Δ energía, frente al barrido y frente al contralateral.
#: Con 200 muestras, 38 rasgos sobreajustan; 8 no tanto.
COMPACT = (1, 6, 7, 8)


def _protocol_table(rows: list[dict], recs: list[dict], y: np.ndarray, sets: list[tuple[str, np.ndarray]],
                    groups: np.ndarray, title: str) -> dict:
    aucs = {}
    print(f"\n{title}\n")
    print("| Protocolo | " + " | ".join(f"{n} ({int(y[m].sum())}/{int((1 - y[m]).sum())})" for n, m in sets) + " |")
    print("|---|" + "---|" * len(sets))
    for pname, parts in PROTOCOLS.items():
        x = np.array([np.concatenate([r[p] for p in parts]) for r in rows])
        sc = _oof_scores(x, y, groups, seed=3)
        cells = []
        for name, m in sets:
            a = _auc(sc[m], y[m])
            lo, hi = _boot_ci(sc[m], y[m]) if np.isfinite(a) else (np.nan, np.nan)
            aucs[(pname, name)] = (a, lo, hi)
            cells.append(f"{a:.2f} ({lo:.2f}-{hi:.2f})" if np.isfinite(a) else "-")
        print(f"| {pname} | " + " | ".join(cells) + " |")
    return aucs


def report_protocols() -> None:
    recs = _load("protocolos")
    if not recs:
        return
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rows = [_protocol_features(r) for r in recs]
    groups = np.array([r["patient_id"] for r in recs])
    present = np.array([r["present"] for r in recs])
    visible = np.array([r["label"] or 0 for r in recs])
    body = np.array([r["body_type"] for r in recs])
    kind = np.array([r["fracture_kind"] or "" for r in recs])
    hard = np.array([r["hard_negative"] for r in recs])
    placement = np.array([r["placement"] or "" for r in recs])
    print(f"\n## Protocolos (n = {len(recs)}: {int(present.sum())} fracturas, {int(visible.sum())} visibles, "
          f"{int(hard.sum())} negativos difíciles; regresión logística, VC por paciente 5×20, IC bootstrap)")
    # 1. Descomposición de la varianza del tiempo apilado en las muestras sin fractura
    neg = present == 0
    st = np.array([r["raw"]["stack"] for r in rows])
    dev = np.array([[r["f0_hz"] / 1e6, max(r["geometry"]["rx_x_mm"]) - min(r["geometry"]["tx_x_mm"]),
                     r["n_rx"], r["n_tx"], r["snr_db"]] for r in recs])
    ok = neg & np.isfinite(st)
    a = np.c_[np.ones(ok.sum()), dev[ok]]
    resid = st[ok] - a @ np.linalg.lstsq(a, st[ok], rcond=None)[0]
    d_scan = np.array([r["scan"][0] for r in rows])
    d_con = np.array([r["contra"][0] for r in rows])
    print("\nVariación del tiempo apilado (ns, desviación típica robusta = 1.4826·MAD) en las muestras sin fractura:\n")
    print("| Fuente | n | DT (ns) |")
    print("|---|---|---|")

    def rsd(v):
        v = v[np.isfinite(v)]
        return 1.4826 * np.median(np.abs(v - np.median(v))), v.size

    for name, v in (("entre pacientes, tras quitar f0, offset, n_rx, n_tx y SNR (regresión)", resid),
                    ("mismo paciente, principal − barrido (2 secciones)", d_scan[neg]),
                    ("mismo paciente, principal − contralateral", d_con[neg])):
        sdv, n = rsd(v)
        print(f"| {name} | {n} | {sdv:.0f} |")
    for name, m in (("fractura visible, principal − barrido", visible == 1), ("ídem, contralateral", visible == 1)):
        v = d_scan[m] if "barrido" in name else d_con[m]
        v = v[np.isfinite(v)]
        print(f"| {name} (mediana) | {v.size} | {np.median(v):.0f} |")
    for b in sorted(set(body)):
        m = ok & (body == b)
        print(f"| entre pacientes, {b} (sin quitar el aparato) | {m.sum()} | {rsd(st[m])[0]:.0f} |")
    # 2. AUC por protocolo
    sets = [("todos", np.ones(len(recs), bool))] + [(b, body == b) for b in sorted(set(body))]
    res = {"visible": _protocol_table(rows, recs, visible, sets, groups, "### Objetivo «visible» por cuerpo")}
    res["present"] = _protocol_table(rows, recs, present, sets[:1], groups, "### Objetivo «fractura presente»")
    sub = [("sin negativos difíciles", hard == 0),
           ("sólo negativos difíciles + positivos", (hard == 1) | (visible == 1)),
           ("positivos «entre» + negativos", (visible == 0) | (placement == "entre")),
           ("positivos «bajo» + negativos", (visible == 0) | (placement == "bajo"))]
    res["sub"] = _protocol_table(rows, recs, visible, sub, groups, "### Objetivo «visible», subconjuntos")
    # 3. Por tipo, con el mejor protocolo y con la línea base
    print("\n### Por tipo de fractura (positivos del tipo frente a todos los negativos de «visible»)\n")
    print("| Tipo | n | visibles | AUC único | AUC barrido + contralateral |")
    print("|---|---|---|---|---|")
    scs = {}
    for pname in ("único (línea base)", "barrido + contralateral"):
        x = np.array([np.concatenate([r[p] for p in PROTOCOLS[pname]]) for r in rows])
        scs[pname] = _oof_scores(x, visible, groups, seed=3)
    negm = visible == 0
    for k in sorted(set(kind) - {""}):
        m = (kind == k) & (present == 1)
        if m.sum() < 3:
            continue
        mm = m | negm
        yy = m[mm].astype(int)
        print(f"| {k} | {int(m.sum())} | {int(visible[m].sum())} | {_auc(scs['único (línea base)'][mm], yy):.2f} | "
              f"{_auc(scs['barrido + contralateral'][mm], yy):.2f} |")
    # 4. AUC univariable de los rasgos nuevos
    print("\n### AUC univariable (objetivo «visible», máx(a, 1−a); signo entre paréntesis: + si sube con la "
          "fractura)\n")
    print("| Rasgo | AUC |")
    print("|---|---|")
    for part, names in (("grad", GRAD_NAMES), ("scan", SCAN_NAMES), ("contra", CONTRA_NAMES)):
        x = np.array([r[part] for r in rows])
        for j, nme in enumerate(names):
            col = x[:, j]
            col = np.where(np.isfinite(col), col, np.nanmedian(col))
            a = _auc(col, visible)
            print(f"| {nme} | {max(a, 1 - a):.2f} ({'+' if a >= 0.5 else '−'}) |")
    figure_protocols(res, sets)


def report_diagnosis() -> None:
    """¿Por qué el estudio daba AUC 0.84-0.94? Aparato fijo y fractura entre emisor y receptor: tiempo apilado
    absoluto como estadística (sin clasificador) en el cuerpo normal y con los cuerpos sorteados."""
    print("\n### Diagnóstico: aparato fijo (1 MHz, 1 + 1 a 50 mm, 40 dB), desplazada/fisura «entre»\n")
    print("| Población | n (+/−) | AUC tiempo apilado | IC 95 % | DT tof sanas (ns) | retraso mediano (ns) | "
          "AUC con el tejido blando conocido | DT residual sanas (ns) |")
    print("|---|---|---|---|---|---|---|---|")
    for tag in ("normal", "mezcla"):
        recs = _load(f"diag_{tag}")
        if not recs:
            continue
        st = []
        for r in recs:
            with np.load(OUT / f"diag_{tag}" / r["file"]) as d:
                st.append(1e3 * _nanmean(d["stack_tof_us"]))
        st = np.array(st)
        y = np.array([r["present"] for r in recs])
        sc = np.where(np.isfinite(st), st, np.nanmax(st) + 1)  # sin FAS = sospechoso (no medible)
        a = _auc(sc, y)
        lo, hi = _boot_ci(sc, y)
        sd = np.nanstd(st[y == 0])
        dl = np.nanmedian(st[y == 1]) - np.nanmedian(st[y == 0])
        # Oráculo: el tiempo menos la recta frente al espesor de tejido blando (ajustada en las sanas, sin los
        # saltos de detección > 5 µs sobre la mediana). Un aparato real no conoce ese espesor.
        soft = np.array([r["soft_mm"] for r in recs])
        ok = (y == 0) & np.isfinite(st) & (st < np.nanmedian(st[y == 0]) + 5e3)
        res = st - np.polyval(np.polyfit(soft[ok], st[ok], 1), soft)
        ao = _auc(np.where(np.isfinite(res), res, np.nanmax(res) + 1), y)
        print(f"| {tag} | {int(y.sum())}/{int((1 - y).sum())} | {a:.2f} | {lo:.2f}-{hi:.2f} | {sd:.0f} | {dl:.0f} | "
              f"{ao:.2f} | {np.std(res[ok]):.0f} |")


def figure_protocols(res: dict, sets: list) -> None:
    """AUC (objetivo «visible») de cada protocolo, con su IC 95 %, en todos y en cada tipo de cuerpo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(PROTOCOLS)
    fig, axes = plt.subplots(1, len(sets), figsize=(2.0 * len(sets) + 2.2, 3.4), sharey=True)
    for ax, (sname, _) in zip(axes, sets):
        for i, p in enumerate(names):
            a, lo, hi = res["visible"][(p, sname)]
            col = "#666666" if i == 0 else "#257de0"  # la línea base en gris, los protocolos en azul
            ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
            ax.plot(a, i, "o", color=col, ms=6, mec="white", mew=1.5)
        ax.axvline(0.5, color="#bbbbbb", lw=1, ls="--", zorder=0)
        ax.set_xlim(0.1, 1.0)
        ax.set_title(sname, fontsize=9, color="#191919")
        ax.tick_params(labelsize=8, colors="#666666")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(names)), names, fontsize=8, color="#191919")
    axes[0].invert_yaxis()
    fig.supxlabel("AUC (objetivo «visible», VC por paciente) e IC 95 %", fontsize=9, color="#191919")
    fig.tight_layout()
    fig.savefig(IMG / "axial_protocolos.png", dpi=130)
    plt.close(fig)


def report_risks() -> None:
    report_sensitivity()
    report_pediatric()
    report_far()
    report_classifier()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fase", choices=("todo", "calibrar", "gemelos", "sanas", "imitadores", "coste",
                                                       "informe", "sensibilidad", "pediatricos", "lejana",
                                                       "clasificador", "informe_riesgos", "diagnostico", "protocolos",
                                                       "informe_protocolos"), default="todo")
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
    if args.fase in ("todo", "sensibilidad"):
        run_sens(args.procesos)
    if args.fase in ("todo", "pediatricos"):
        run_pediatric(args.procesos)
    if args.fase in ("todo", "lejana"):
        run_far(args.procesos)
    if args.fase in ("todo", "clasificador"):
        run_classifier(args.procesos)
    if args.fase == "informe_riesgos":
        report_risks()
    if args.fase == "diagnostico":
        run_diagnosis(args.procesos)
    if args.fase == "protocolos":
        run_protocols(args.procesos)
    if args.fase == "informe_protocolos":
        report_diagnosis()
        report_protocols()
    if args.fase in ("todo", "informe"):
        report()


if __name__ == "__main__":
    main()
