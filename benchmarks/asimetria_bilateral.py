"""Sensibilidad del protocolo contralateral de transmisión axial a la asimetría bilateral de la calidad ósea.

Uso (desde la raíz del repositorio; ~1 h por variante con 2 procesos y la CPU compartida):

    NUMBA_NUM_THREADS=1 python benchmarks/asimetria_bilateral.py --generar base
    NUMBA_NUM_THREADS=1 python benchmarks/asimetria_bilateral.py --generar lit
    python benchmarks/asimetria_bilateral.py --informe base,lit

Muestras de ``generate_axial_dataset`` (tibia, adultos, cuerpos sorteados, fracturas 50 %, 1 emisor, semilla 51) con
``ReferenceProtocol(scan_refs=0)`` (sólo el contralateral). Las variantes sólo cambian ``asym_quality_sigma``; las
referencias se sortean con su propio flujo, así que la medida principal es la misma en todas y la comparación es
pareada. ``base`` = 1 % (valor por defecto); ``lit`` = 1.5 %, que lleva la asimetría de la c_p cortical del modelo
(~1.5 %) a la publicada para el SOS del radio (~2.1 % propia del hueso; ``docs/validacion/verificacion_valores.md``).
Resultados en ``benchmarks/data/transmision_axial/asimetria_bilateral.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import transmision_axial as ta  # noqa: E402

from wavesim.datasets.axial import ReferenceProtocol, generate_axial_dataset  # noqa: E402

VARIANTS = {"base": {}, "lit": {"asym_quality_sigma": 0.015}}
N = 50
OUT_JSON = ROOT / "benchmarks" / "data" / "transmision_axial" / "asimetria_bilateral.json"


def generate(v: str, n: int, workers: int) -> None:
    generate_axial_dataset(ta.OUT / f"sens_asim_{v}", n, seed=ta.SEED_CLF, fracture_prob=0.5, workers=workers,
                           splits=(0.7, 0.15, 0.15), device_kw=dict(ta.PROTO_KW),
                           reference=ReferenceProtocol(scan_refs=0, **VARIANTS[v]), verbose=False)


def _paired_delta(sa: np.ndarray, sb: np.ndarray, y: np.ndarray, reps: int = 1000) -> list[float]:
    """ΔAUC (b − a) con bootstrap pareado sobre las muestras: mediana e IC 95 %."""
    rng = np.random.default_rng(1)
    d = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(ta._auc(sb[i], y[i]) - ta._auc(sa[i], y[i]))
    return [round(float(np.median(d)), 3), round(float(np.percentile(d, 2.5)), 3),
            round(float(np.percentile(d, 97.5)), 3)]


def report(variants: list[str]) -> dict:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    data = {v: {r["file"]: r for r in ta._load(f"sens_asim_{v}")} for v in variants}
    files = sorted(set.intersection(*[set(d) for d in data.values()]))
    rows = {v: [ta._protocol_features(data[v][f], f"sens_asim_{v}") for f in files] for v in variants}
    recs = [data[variants[0]][f] for f in files]
    groups = np.array([r["patient_id"] for r in recs])
    out: dict = {"n": len(files)}
    sets = {"contralateral": None, "4 rasgos relativos": [1, 6, 7, 8]}
    for target in ("label", "present"):
        y = np.array([r[target] or 0 for r in recs])
        res: dict = {"positivos": int(y.sum())}
        scores = {}
        for v in variants:
            for name, cols in sets.items():
                x = (np.array([np.concatenate([r[k] for k in ta.PROTOCOLS["contralateral"]]) for r in rows[v]])
                     if cols is None else np.array([r["contra"] for r in rows[v]])[:, cols])
                scores[(v, name)] = ta._oof_scores(x, y, groups, seed=3)
                res[f"AUC {v} {name}"] = round(ta._auc(scores[(v, name)], y), 3)
            c = np.array([r["contra"] for r in rows[v]])
            col = np.where(np.isfinite(c[:, 1]), c[:, 1], np.nanmedian(c[:, 1]))
            res[f"AUC {v} univariable Δtof por receptor"] = round(ta._auc(col, y), 3)
        for v in variants[1:]:
            for name in sets:
                res[f"ΔAUC {v}−{variants[0]} {name}"] = _paired_delta(scores[(variants[0], name)], scores[(v, name)], y)
        out[target] = res
    neg = np.array([r["present"] for r in recs]) == 0
    for v in variants:
        dt = np.array([r["contra"][0] for r in rows[v]])[neg]
        dt = dt[np.isfinite(dt)]
        out[f"DT robusta Δtof apilado sanas {v} (ns)"] = round(float(1.4826 * np.median(np.abs(dt - np.median(dt)))), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--generar", choices=tuple(VARIANTS))
    ap.add_argument("--informe", default=None, help="variantes separadas por comas, la primera es la referencia")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--procesos", type=int, default=2)
    args = ap.parse_args()
    if args.generar:
        generate(args.generar, args.n, args.procesos)
    if args.informe:
        res = report(args.informe.split(","))
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
