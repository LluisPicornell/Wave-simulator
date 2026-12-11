"""Negativos difíciles (imitadores de fractura) y vista transversal en ecografía, frente a un gemelo sano.

Uso (desde la raíz del repositorio):

    NUMBA_NUM_THREADS=4 python benchmarks/hard_negatives.py                     # todo, 2 muestras por caso
    NUMBA_NUM_THREADS=4 python benchmarks/hard_negatives.py --parte imitadores --n 1
    NUMBA_NUM_THREADS=4 python benchmarks/hard_negatives.py --parte transversal
    NUMBA_NUM_THREADS=4 python benchmarks/hard_negatives.py --figuras     # docs/img/negativos_*, transversal_*

Ecografía del generador de datasets (3 MHz, ondas planas (-8, 0, 8)°, modo realista, sin ruido). Medida, como en
``docs/dataset.md`` y ``benchmarks/pediatric_visibility.py``: Δ = RMS de |dB(caso) − dB(gemelo sano)| en la ROI
de la máscara (ampliada ±2 mm en x y ±1.5 mm en z) menos el mismo RMS fuera de la ROI; gemelo = misma anatomía y
semilla sin el imitador o sin la fractura.

- Imitadores (``phantoms.mimics``): tibia de un adulto normal y radio distal de un niño de 2-13 años, colocados
  con ``draw_mimic`` (como en el dataset). Referencia: fisuras y fracturas transversales en la misma anatomía.
  Un imitador es «difícil» si su Δ es del orden del de una fractura visible (≥ 4 dB).
- Vista transversal: tibia (pierna) de un adulto normal, grietas radiales a varios ángulos desde la vertical y
  las fracturas internas; el criterio ``fracture_visible`` se compara con Δ ≥ 4 dB.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _visibilidad as _vis  # noqa: E402

from wavesim.datasets.generate import _ultrasound, auto_depth, draw_mimic, fracture_visible  # noqa: E402
from wavesim.datasets.scanner import ScannerParams  # noqa: E402
from wavesim.datasets.transverse import draw_ring_fracture, draw_ring_mimic, transverse_phantom  # noqa: E402
from wavesim.phantoms import (  # noqa: E402
    MIMIC_KINDS, longitudinal_limb, random_fracture, random_limb_spec, random_pediatric_spec,
)
from wavesim.phantoms.pediatric import random_pediatric_ring_fracture, size_factor  # noqa: E402

WIDTH = 24e-3
THRESHOLD_DB = 4.0
ROOT = Path(__file__).resolve().parents[1]
SP = ScannerParams()
HALF_VIEW = 0.5 * SP.fill * (WIDTH - 2 * 23 * SP.dx)
X_RANGE = HALF_VIEW - 1e-3


def image(spec, fr=None, seed: int = 0, mimics=(), view: str = "longitudinal"):
    """Ecografía del generador (ecógrafo por defecto, sin ruido): fantoma, imagen, máscaras de fractura e imitador."""
    if view == "transverse":
        ph = transverse_phantom(spec, fr, WIDTH, auto_depth(spec), SP.dx, seed)
    else:
        ph = longitudinal_limb(spec, fr, width=WIDTH, depth=auto_depth(spec), dx=SP.dx, seed=seed, realism="realista",
                               mimics=mimics)
    img, mask, x, z, extras = _ultrasound(ph, np.random.default_rng(seed), scanner=SP)
    mimic_mask = extras.get("mask_mimic", np.zeros_like(mask)).astype(bool)
    return ph, img, mask.astype(bool), mimic_mask, x, z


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


def _patient(k: int, child: bool, salt: int):
    rng = np.random.default_rng(7000 + 101 * k + salt + (50 if child else 0))
    spec = (random_pediatric_spec(rng, "radio_distal_pediatrico", age_range=(2.0, 13.0)) if child
            else random_limb_spec(rng, "tibia", body="normal"))
    return rng, spec, int(rng.integers(0, 2**31 - 1))


#: Casos de imitador: (nombre, tipo, línea residual forzada o None).
MIMIC_CASES = [(k, k, None) for k in MIMIC_KINDS if k != "callo_en_consolidacion"] + [
    ("callo_en_consolidacion sin línea", "callo_en_consolidacion", False),
    ("callo_en_consolidacion con línea", "callo_en_consolidacion", True),
]


def sim(spec, fr=None, seed: int = 0, mimics=(), view: str = "longitudinal"):
    """Fantoma del generador y su simulación: (fantoma, scan, imagen, máscara de fractura, máscara de imitador)."""
    if view == "transverse":
        ph = transverse_phantom(spec, fr, WIDTH, auto_depth(spec), SP.dx, seed, mimics=mimics)
    else:
        ph = longitudinal_limb(spec, fr, width=WIDTH, depth=auto_depth(spec), dx=SP.dx, seed=seed, realism="realista",
                               mimics=mimics)
    sc, img, mask, mm = _vis.scan(ph)
    return ph, sc, img, mask, mm if mm is not None else np.zeros_like(mask)


def _mimic_params(m) -> dict:
    d = {k: getattr(m, k) for k in ("position", "angle_deg", "arc_deg", "length", "height", "width", "depth",
                                    "obliquity_deg", "residual_line", "tendon") if hasattr(m, k)}
    return {k: (v * 1e3 if k in ("position", "length", "height", "width", "tendon") else v) for k, v in d.items()}


def measure_mimics(n: int, res) -> None:
    """Imitadores del corte longitudinal (adulto y niño): un paciente y un gemelo por ``k`` para todos los casos."""
    for child in (False, True):
        who = "niño" if child else "adulto"
        bloque = f"imitadores_{who}"
        for k in range(n):
            rng, spec, seed = _patient(k, child, 0)
            sp_noise = _vis.noise_scanner(21000 + k + (500 if child else 0))
            twin = None
            for case, (name, kind, line) in enumerate(MIMIC_CASES):
                crng = np.random.default_rng(7100 + 101 * k + case + (50 if child else 0))
                m = draw_mimic(crng, spec, None, (kind,), HALF_VIEW, X_RANGE, fit_view=True)
                if line is not None:
                    m = replace(m, residual_line=line)
                if res.has(bloque, name, k):
                    continue
                twin = twin or sim(spec, None, seed)
                _, sc, img, _, mm = sim(spec, None, seed, (m,))
                x, z = sc.image.x, sc.image.z
                meas = _vis.measures((sc, img), twin[1:3], mm, x, z, sp_noise, 50000 + 100 * k + case,
                                     _vis.cache_key(bloque, name, k))
                res.add({"bloque": bloque, "caso": name, "k": k, "edad": spec.age, "params": _mimic_params(m),
                         "dentro": bool(mm.any()), "criterio": None, **meas})
            for j, kind in enumerate(("fisura", "transversal")):
                name = f"fractura {kind} (referencia)"
                if res.has(bloque, name, k):
                    continue
                frng = np.random.default_rng(7300 + 101 * k + j + (50 if child else 0))
                fr = replace(random_fracture(frng, kind, x_range=X_RANGE), min_gap_cells=1.0)
                twin = twin or sim(spec, None, seed)
                _, sc, img, mask, _ = sim(spec, fr, seed)
                x, z = sc.image.x, sc.image.z
                meas = _vis.measures((sc, img), twin[1:3], mask, x, z, sp_noise, 50000 + 100 * k + 20 + j,
                                     _vis.cache_key(bloque, name, k))
                res.add({"bloque": bloque, "caso": name, "k": k, "edad": spec.age,
                         "params": {"grieta_mm": fr.gap * 1e3},
                         "dentro": bool(mask.any()), "criterio": bool(fracture_visible(fr) and mask.any()), **meas})


#: Casos de la vista transversal: (nombre, generador de la fractura).
def _ring_cases():
    def crack(angle):
        return lambda rng: replace(draw_ring_fracture(rng, ("longitudinal/espiroidea",)), angle_deg=angle)

    def kind(name):
        return lambda rng: draw_ring_fracture(rng, (name,))

    return [(f"grieta radial a {a:.0f}°", crack(a)) for a in (0.0, 30.0, 45.0, 60.0, 75.0)] + [
        ("intracortical", kind("intracortical")), ("contusion_osea", kind("contusion_osea")),
        ("estres", kind("estres"))]


def _child_ring_cases():
    def ped(name, far=None):
        def make(rng):
            fr = random_pediatric_ring_fracture(rng, name)
            if far is not None:
                fr = replace(fr, angle_deg=float(rng.uniform(-45, 45)) + (180.0 if far else 0.0))
            return fr
        return make

    return [("rodete", ped("rodete")), ("tallo_verde (grieta cercana)", ped("tallo_verde", False)),
            ("tallo_verde (grieta lejana)", ped("tallo_verde", True)),
            ("hematoma_subperiostico", ped("hematoma_subperiostico")),
            ("grieta radial ±45° (referencia)", lambda rng: draw_ring_fracture(rng, ("longitudinal/espiroidea",)))]


def _ring_params(fr) -> dict:
    return {"angulo": fr.angle_deg, "grieta_mm": fr.gap * 1e3, "span": fr.span,
            "reaccion_mm": (fr.periosteal_reaction * 1e3, fr.endosteal_reaction * 1e3), "rodete_mm": fr.buckle * 1e3,
            "subperiostico_mm": fr.subperiosteal * 1e3, "arco": fr.arc_deg}


def _transverse_block(res, bloque: str, k: int, spec, seed: int, cases, mimic_cases, sp_noise, salt: int) -> None:
    twin = None
    for j, (name, make) in enumerate(cases):
        if res.has(bloque, name, k):
            continue
        fr = make(np.random.default_rng(salt + 101 * k + j))
        twin = twin or sim(spec, None, seed, view="transverse")
        _, sc, img, mask, _ = sim(spec, fr, seed, view="transverse")
        x, z = sc.image.x, sc.image.z
        meas = _vis.measures((sc, img), twin[1:3], mask, x, z, sp_noise, salt * 10 + 100 * k + j,
                             _vis.cache_key(bloque, name, k))
        res.add({"bloque": bloque, "caso": name, "k": k, "edad": spec.age, "params": _ring_params(fr),
                 "dentro": bool(mask.any()), "criterio": bool(fracture_visible(fr) and mask.any()), **meas})
    scale = size_factor(spec.age, spec.sex) if spec.age is not None else 1.0
    for j, (name, kind, line) in enumerate(mimic_cases):
        if res.has(bloque, f"imitador: {name}", k):
            continue
        m = draw_ring_mimic(np.random.default_rng(salt + 50 + 101 * k + j), spec, None, (kind,), scale)
        if line is not None:
            m = replace(m, residual_line=line)
        twin = twin or sim(spec, None, seed, view="transverse")
        _, sc, img, _, mm = sim(spec, None, seed, (m,), view="transverse")
        x, z = sc.image.x, sc.image.z
        meas = _vis.measures((sc, img), twin[1:3], mm, x, z, sp_noise, salt * 10 + 100 * k + 50 + j,
                             _vis.cache_key(bloque, f"imitador: {name}", k))
        res.add({"bloque": bloque, "caso": f"imitador: {name}", "k": k, "edad": spec.age,
                 "params": _mimic_params(m), "dentro": bool(mm.any()), "criterio": None, **meas})


def measure_transverse(n: int, res) -> None:
    """Vista transversal: tibia de adulto (grietas e internas, imitadores) y radio distal de niño de 2-13 años
    (fracturas pediátricas con sección, imitadores y una grieta de referencia); la fractura del niño que empieza a
    andar, en la tibia distal de 0.75-4 años."""
    for k in range(n):
        sp_noise = _vis.noise_scanner(22000 + k)
        rng = np.random.default_rng(9000 + 101 * k)
        spec = random_limb_spec(rng, "tibia", body="normal")
        _transverse_block(res, "transversal_adulto", k, spec, int(rng.integers(0, 2**31 - 1)), _ring_cases(),
                          MIMIC_CASES, sp_noise, 9100)
        rng = np.random.default_rng(9500 + 101 * k)
        spec = random_pediatric_spec(rng, "radio_distal_pediatrico", age_range=(2.0, 13.0))
        _transverse_block(res, "transversal_nino", k, spec, int(rng.integers(0, 2**31 - 1)), _child_ring_cases(),
                          MIMIC_CASES, sp_noise, 9600)
        rng = np.random.default_rng(9800 + 101 * k)
        spec = random_pediatric_spec(rng, "tibia_distal_pediatrica", age_range=(0.75, 4.0))
        _transverse_block(res, "transversal_nino", k, spec, int(rng.integers(0, 2**31 - 1)),
                          [("nino_que_empieza_a_andar", lambda r: random_pediatric_ring_fracture(
                              r, "nino_que_empieza_a_andar"))], [], sp_noise, 9900)


def report(rows: list[dict]) -> None:
    for bloque in dict.fromkeys(r["bloque"] for r in rows):
        print(f"\n### {bloque}\n")
        print("\n".join(_vis.summarize(rows, bloque)))
        for key in ("roi", "roi_ruido", "reg", "reg_ruido", ("roi", "reg"), ("roi_ruido", "reg_ruido")):
            ok, tot = _vis.agreement(rows, bloque, key)
            if tot:
                print(f"Acuerdo del criterio con {key} ≥ {_vis.THRESHOLD_DB} dB: {ok}/{tot}")


def figures() -> None:
    """Imitadores (fantoma y ecografía) y vista transversal (fantoma, sano, fractura)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from wavesim.phantoms import Mimic
    from wavesim.viz.plots import TISSUE_CMAP

    out = ROOT / "docs" / "img"
    out.mkdir(parents=True, exist_ok=True)

    def labels(ax, ph, x, z, title):
        g = ph.grid
        ax.imshow(ph.display_labels(), cmap=TISSUE_CMAP, vmin=-0.5, vmax=TISSUE_CMAP.N - 0.5,
                  interpolation="nearest", extent=(g.x[0] * 1e3, g.x[-1] * 1e3, g.z[-1] * 1e3, g.z[0] * 1e3))
        ax.set_xlim(x[0] * 1e3, x[-1] * 1e3)
        ax.set_ylim(z[-1] * 1e3, z[0] * 1e3)
        ax.set_title(title, fontsize=9)

    def show(ax, img, x, z, title, mask=None, color="r"):
        ax.imshow(img, cmap="gray", vmin=-60, vmax=0, extent=(x[0] * 1e3, x[-1] * 1e3, z[-1] * 1e3, z[0] * 1e3),
                  aspect="equal")
        if mask is not None and mask.any():
            ax.contour(x * 1e3, z * 1e3, mask, levels=[0.5], colors=color, linewidths=0.7)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x (mm)")

    spec = random_limb_spec(np.random.default_rng(5), "tibia", body="normal")
    seed = 11
    cases = {
        "foramen nutricio": Mimic("foramen_nutricio", 1e-3, width=0.8e-3, angle_deg=55.0, seed=1),
        "callo remodelado": Mimic("callo_remodelado", 0.0, length=16e-3, height=1.5e-3, endosteal=0.5e-3,
                                  irregularity=0.05e-3, seed=2),
        "callo en consolidación (con línea)": Mimic("callo_en_consolidacion", 0.0, length=16e-3, height=2.5e-3,
                                                     irregularity=0.15e-3, residual_line=True, width=0.25e-3,
                                                     angle_deg=8.0, seed=3),
        "inserción tendinosa": Mimic("insercion", 0.0, length=9e-3, height=0.8e-3, tendon=1.5e-3, angle_deg=12.0,
                                     seed=4),
    }
    ph0, healthy, _, _, x, z = image(spec, None, seed)
    fig, axs = plt.subplots(2, 5, figsize=(17, 6.4))
    labels(axs[0, 0], ph0, x, z, "tibia sana (gemelo)")
    show(axs[1, 0], healthy, x, z, "sana")
    for j, (name, m) in enumerate(cases.items(), start=1):
        ph, img, _, mmask, _, _ = image(spec, None, seed, (m,))
        labels(axs[0, j], ph, x, z, name)
        show(axs[1, j], img, x, z, f"Δ = {delta_db(img, healthy, mmask, x, z):.1f} dB (máscara en cian)", mmask, "c")
        print(name, "Δ =", f"{delta_db(img, healthy, mmask, x, z):.1f} dB", flush=True)
    axs[0, 0].set_ylabel("z (mm)")
    axs[1, 0].set_ylabel("z (mm)")
    fig.tight_layout()
    fig.savefig(out / "negativos_imitadores.png", dpi=100)
    plt.close(fig)

    # Imitador frente a fractura real en la misma tibia: foramen nutricio y fisura oblicua de anchura parecida
    fr = random_fracture(np.random.default_rng(6), "oblicua", x_range=1e-3)
    fr = replace(fr, position=1e-3, angle_deg=40.0, gap=0.6e-3, min_gap_cells=1.0)
    _, broken, fmask, _, _, _ = image(spec, fr, seed)
    _, canal, _, cmask, _, _ = image(spec, None, seed, (cases["foramen nutricio"],))
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    show(axs[0], healthy, x, z, "sana")
    show(axs[1], canal, x, z, "foramen nutricio (negativo, label 0)", cmask, "c")
    show(axs[2], broken, x, z, "fractura oblicua (label 1)", fmask)
    axs[0].set_ylabel("z (mm)")
    fig.tight_layout()
    fig.savefig(out / "negativos_foramen_vs_fractura.png", dpi=110)
    plt.close(fig)

    # Vista transversal
    for preset, name in (("tibia", "pierna"), ("antebrazo", "antebrazo")):
        spec_t = random_limb_spec(np.random.default_rng(8), preset, body="normal")
        ring = replace(draw_ring_fracture(np.random.default_rng(9), ("longitudinal/espiroidea",)), angle_deg=20.0,
                       gap=0.5e-3)
        ph_h, h_img, _, _, xt, zt = image(spec_t, None, seed, view="transverse")
        ph_f, f_img, f_mask, _, _, _ = image(spec_t, ring, seed, view="transverse")
        fig, axs = plt.subplots(1, 3, figsize=(12, 4.6))
        labels(axs[0], ph_f, xt, zt, f"{name}: corte transversal (fantoma)")
        show(axs[1], h_img, xt, zt, "sana (gemelo)")
        show(axs[2], f_img, xt, zt, f"grieta radial a 20° (Δ = {delta_db(f_img, h_img, f_mask, xt, zt):.1f} dB)",
             f_mask)
        axs[0].set_ylabel("z (mm)")
        fig.tight_layout()
        fig.savefig(out / f"transversal_{name}.png", dpi=110)
        plt.close(fig)
        print("transversal", name, "Δ =", f"{delta_db(f_img, h_img, f_mask, xt, zt):.1f} dB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=6, help="pacientes (muestras por caso)")
    ap.add_argument("--parte", choices=("imitadores", "transversal", "todo"), default="todo")
    ap.add_argument("--salida", type=Path, default=ROOT / "benchmarks" / "data" / "visibilidad" / "negativos.jsonl",
                    help="resultados (JSONL, reanudable)")
    ap.add_argument("--figuras", action="store_true", help="sólo las figuras de docs/img/")
    ap.add_argument("--informe", action="store_true", help="sólo las tablas de los resultados ya medidos")
    ap.add_argument("--cache", type=Path, default=None,
                    help="carpeta donde guardar las imágenes de cada caso (y de donde recalcular las medidas)")
    args = ap.parse_args()
    if args.figuras:
        figures()
        return
    _vis.CACHE = args.cache
    res = _vis.Results(args.salida)
    if not args.informe:
        if args.parte in ("imitadores", "todo"):
            measure_mimics(args.n, res)
        if args.parte in ("transversal", "todo"):
            measure_transverse(args.n, res)
    report(_vis.recompute(res.rows))


if __name__ == "__main__":
    main()
