"""Distancia simulación-realidad de las ecografías del dataset: métricas objetivas sobre imágenes reales y simuladas.

Uso (desde la raíz del repositorio):

    python benchmarks/sim_vs_real.py --descargar             # baja las imágenes reales de ejemplo (UltraBones100k)
    python benchmarks/sim_vs_real.py --generar 16 --workers 4    # A: dataset por defecto (tibia), ~18 min
    python benchmarks/sim_vs_real.py --generar 12 --workers 4 --preset antebrazo --sim-dir outputs/sim_vs_real/antebrazo
    python benchmarks/sim_vs_real.py --generar 12 --workers 4 --preset antebrazo --calibrado \
        --sim-dir outputs/sim_vs_real/antebrazo_calibrado2        # D: con REAL_LIKE_RANGES (figura del documento)
    python benchmarks/sim_vs_real.py                         # sólo compara (imágenes ya generadas)
    python benchmarks/sim_vs_real.py --real-dir mis_png --real-pixel-mm 0.08 --real-dr 60   # imágenes propias

Reales por defecto: los 135 fotogramas de ejemplo del repositorio de UltraBones100k (Wu et al. 2025, CC BY 4.0),
ecografía ex vivo de tibia, peroné y pie de 14 piernas de cadáver adulto. Se descargan a
``outputs/real_us/ultrabones100k`` (ignorado por git) desde el repositorio original; aquí sólo se guardan
estadísticas. Simuladas: el dataset de ecografía con ecógrafo aleatorio (``randomize=True``, cuerpos y fracturas
sorteados; ``--calibrado`` = ``scanner_ranges=REAL_LIKE_RANGES``), en ``outputs/sim_vs_real/<nombre>``.

Las métricas (``wavesim.datasets.realism_metrics``) son las mismas para las dos fuentes y se calculan sobre el gris
mostrado; ver ``docs/validacion/sim_vs_real.md``. Escribe ``outputs/sim_vs_real/metricas_<nombre>.json`` y la figura
``docs/validacion/sim_vs_real.png`` (sólo distribuciones; ninguna imagen real).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wavesim.datasets.scanner import REAL_LIKE_RANGES  # noqa: E402
from wavesim.datasets.realism_metrics import (  # noqa: E402
    FD_KEYS, db_to_gray, feature_matrix, frechet_distance, image_metrics, load_gray, summarize,
)

UB_REPO = "https://github.com/luohwu/UltraBones100k"
UB_SUBDIR = "AI_ultrasound_segmentation/example_ultrasound_images"
UB_DIR = ROOT / "outputs" / "real_us" / "ultrabones100k"
#: mm/píxel de las imágenes de UltraBones100k (``3D reconstruction/3D_reconstruction_from_US.py`` del repositorio)
UB_PIXEL_MM = 0.05392
#: La marca vertical del borde derecho mide 5 mm: 93 px × 0.05392 mm = 5.0 mm (deducido, no documentado)
UB_TICK_MM = 5.0
OUT = ROOT / "outputs" / "sim_vs_real"
FIG = ROOT / "docs" / "validacion" / "sim_vs_real.png"

# (clave, etiqueta, unidad) de la tabla y la figura
ROWS = [("speckle_gray_std", "Desv. del gris en tejido blando (parches de 2 mm)", ""),
        ("speckle_log_std_db", "Desv. del log en tejido blando", "dB"),
        ("speckle_snr", "SNR de la envolvente", ""),
        ("nakagami_m", "m de Nakagami", ""),
        ("grain_axial_mm", "Grano axial (FWHM)", "mm"),
        ("grain_lateral_mm", "Grano lateral (FWHM)", "mm"),
        ("grain_axial_lambda", "Grano axial", "λ"),
        ("grain_lateral_lambda", "Grano lateral", "λ"),
        ("bone_fraction", "Columnas con hueso detectado", ""),
        ("surface_depth_mm", "Profundidad de la superficie", "mm"),
        ("bone_contrast_g", "Contraste hueso − tejido (gris)", ""),
        ("bone_contrast_db", "Contraste hueso − tejido", "dB"),
        ("bone_thickness_mm", "Espesor del eco cortical (−6 dB)", "mm"),
        ("bone_thickness_lambda", "Espesor del eco cortical", "λ"),
        ("shadow_contrast_g", "Sombra − tejido (gris)", ""),
        ("shadow_contrast_db", "Sombra − tejido", "dB"),
        ("shadow_floor_frac", "Sombra en el negro", ""),
        ("bone_g", "Gris del eco óseo", ""),
        ("soft_g", "Gris del tejido sobre el hueso", ""),
        ("gray_mean", "Gris medio", ""),
        ("gray_std", "Desv. del gris", ""),
        ("gray_skew", "Asimetría del gris", ""),
        ("frac_floor", "Fracción de la imagen en el negro", ""),
        ("frac_sat", "Fracción saturada", ""),
        ("deep_g", "Gris del 10 % más profundo", "")]


def download(dest: Path = UB_DIR) -> Path:
    """Clona sólo la carpeta de imágenes de ejemplo de UltraBones100k (~100 MB, medido) en ``dest``."""
    if (dest / UB_SUBDIR).is_dir():
        return dest / UB_SUBDIR
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", UB_REPO, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", UB_SUBDIR], check=True)
    return dest / UB_SUBDIR


def tick_pixel_mm(gray: np.ndarray, tick_mm: float = UB_TICK_MM, margin: int = 40) -> float | None:
    """mm/píxel a partir de la marca vertical del borde derecho (imágenes de UltraBones100k); ``None`` si no hay."""
    best = None
    for j in range(gray.shape[1] - margin, gray.shape[1]):
        on = gray[:, j] > 0.6
        # la marca es una línea fina y recta: un único tramo largo de píxeles claros
        if on.sum() > 40 and on.sum() > 0.9 * (np.ptp(np.nonzero(on)[0]) + 1):
            best = int(on.sum())
    return tick_mm / best if best else None


def real_metrics(real_dir: Path, pixel_mm: float | None, dr: float, crop_right: int, f0_mhz: float | None,
                 c0: float = 1540.0) -> list[dict]:
    """Métricas de las imágenes reales de ``real_dir`` (PNG/JPG/TIFF/NPY)."""
    files = sorted(p for p in real_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff",
                                                                         ".npy"))
    lam = c0 / (f0_mhz * 1e6) * 1e3 if f0_mhz else None
    rows = []
    for p in files:
        g = load_gray(p)
        px = pixel_mm or tick_pixel_mm(g) or UB_PIXEL_MM
        if crop_right:
            g = g[:, :-crop_right]
        r = image_metrics(g, (px, px), dr, wavelength_mm=lam)
        r.update(file=p.name, pixel_mm=px)
        rows.append(r)
    return rows


def generate(sim_dir: Path, n: int, workers: int, f_range: tuple[float, float], seed: int, preset: str = "tibia",
             ranges: dict | None = None, save_raw: bool = False) -> None:
    """Dataset de ecografía con ecógrafo aleatorio (como ``docs/dataset.md``); ``ranges`` = ``scanner_ranges``.

    ``save_raw`` guarda la IQ y su parte de ruido (``iq_noise``): con ellas ``--reprocesar`` rehace las imágenes con
    otros rangos del posprocesado sin repetir la FDTD.
    """
    from wavesim.datasets import generate_dataset

    generate_dataset(sim_dir, n, modality="ultrasound", preset=preset, seed=seed, randomize=True, workers=workers,
                     f_range=f_range, scanner_ranges=ranges, save_raw=save_raw)


def guided_surface(gray: np.ndarray, row: float, pixel_mm: float, tol_mm: float = 1.0) -> np.ndarray:
    """Superficie conocida (simulación): el máximo de cada columna a ±``tol_mm`` de la profundidad del fantoma.

    La profundidad del fantoma es la del centro; la inclinación del hueso (≤ 5°) la mueve < 1 mm en la imagen.
    """
    g = gray.astype(float)
    lo, hi = max(int(row - tol_mm / pixel_mm), 0), min(int(row + tol_mm / pixel_mm) + 1, g.shape[0])
    if hi - lo < 2:
        return np.full(g.shape[1], np.nan)
    return (lo + np.argmax(g[lo:hi], axis=0)).astype(float)


def sim_metrics(sim_dir: Path) -> tuple[list[dict], list[dict]]:
    """Métricas de las muestras ``.npz`` (gris = dB con el rango dinámico sorteado).

    Devuelve dos listas: con el detector de superficie (como las reales) y con la superficie conocida del fantoma
    (``guided_surface``), que no descarta las imágenes en las que el hueso no se distingue.
    """
    rows, guided = [], []
    for p in sorted(sim_dir.glob("ultrasound_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            info = json.loads(str(z["meta_json"]))
            sc, meta = info["scanner"], info["meta"]
            dr = float(sc["dynamic_range_db"])
            pz, px = (float(v) for v in z["pixel_mm"])
            g = db_to_gray(z["image"], dr)
            lam = 1540.0 / sc["f0"] * 1e3
            # Profundidad real de la superficie (para validar el detector): z de la imagen empieza en z_mm[0]
            true_mm = float(meta["bone_top_depth"]) * 1e3 - float(z["z_mm"][0])
            extra = dict(file=p.name, f0_mhz=sc["f0"] / 1e6, dr=dr, noise_margin_db=sc.get("noise_margin_db"),
                         gain_db=sc["gain_db"], true_surface_mm=true_mm, body=meta.get("body_type", ""))
            r = image_metrics(g, (pz, px), dr, wavelength_mm=lam)
            r.update(extra)
            q = image_metrics(g, (pz, px), dr, surface=guided_surface(g, true_mm / pz, pz), wavelength_mm=lam)
            q.update(extra)
        rows.append(r)
        guided.append(q)
    return rows, guided


def _fmt(s: dict) -> str:
    if not s["n"]:
        return "—"
    return f"{s['median']:.3g} [{s['p10']:.3g}, {s['p90']:.3g}]"


def table(real: list[dict], sim: list[dict], guided: list[dict]) -> str:
    """Tabla markdown: mediana [p10, p90] por métrica, diferencia de medianas y la simulada con superficie conocida."""
    keys = [k for k, _, _ in ROWS]
    sr, ss, sg = summarize(real, keys), summarize(sim, keys), summarize(guided, keys)
    out = ["| Métrica | Real | Simulada | Sim − real | Simulada, superficie conocida |", "|---|---|---|---|---|"]
    for k, lab, unit in ROWS:
        d = ss[k]["median"] - sr[k]["median"]
        out.append(f"| {lab}{f' ({unit})' if unit else ''} | {_fmt(sr[k])} | {_fmt(ss[k])} | "
                   f"{'—' if not np.isfinite(d) else f'{d:+.3g}'} | {_fmt(sg[k])} |")
    nr = sum(np.isfinite(r["bone_contrast_g"]) for r in real)
    ns = sum(np.isfinite(r["bone_contrast_g"]) for r in sim)
    out.append(f"| Imágenes con hueso detectado | {nr}/{len(real)} | {ns}/{len(sim)} | | |")
    return "\n".join(out)


def figure(real: list[dict], sim: list[dict], path: Path, name: str = "") -> None:
    """Histogramas de las métricas principales (real frente a simulada)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ["speckle_gray_std", "nakagami_m", "grain_axial_mm", "grain_lateral_mm", "bone_g", "soft_g",
            "bone_contrast_g", "bone_thickness_mm", "shadow_contrast_g"]
    labels = {k: (lab + (f" ({u})" if u else "")) for k, lab, u in ROWS}
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.5))
    for ax, k in zip(axes.ravel(), keys):
        vr = np.array([r.get(k, np.nan) for r in real], float)
        vs = np.array([r.get(k, np.nan) for r in sim], float)
        vr, vs = vr[np.isfinite(vr)], vs[np.isfinite(vs)]
        allv = np.concatenate([vr, vs])
        if not allv.size:
            ax.set_visible(False)
            continue
        bins = np.linspace(allv.min(), allv.max() + 1e-9, 16)
        ax.hist(vr, bins=bins, density=True, alpha=0.55, color="#3b6ea5", label=f"real (n={vr.size})")
        ax.hist(vs, bins=bins, density=True, alpha=0.55, color="#d9822b", label=f"simulada (n={vs.size})")
        ax.set_title(labels[k], fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Ecografía de hueso, métricas de imagen: real (UltraBones100k) frente a simulada ({name})",
                 fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descargar", action="store_true", help="descarga las imágenes de ejemplo de UltraBones100k")
    ap.add_argument("--real-dir", type=Path, default=UB_DIR / UB_SUBDIR, help="carpeta de imágenes reales")
    ap.add_argument("--real-pixel-mm", type=float, default=None,
                    help="mm/píxel de las reales (por defecto: la marca de 5 mm de UltraBones100k, o 0.05392)")
    ap.add_argument("--real-dr", type=float, default=60.0, help="rango dinámico supuesto de las reales (dB)")
    ap.add_argument("--real-f0", type=float, default=10.0, help="frecuencia central supuesta de las reales (MHz)")
    ap.add_argument("--real-crop-right", type=int, default=20, help="columnas a quitar a la derecha (marca de escala)")
    ap.add_argument("--sim-dir", type=Path, default=OUT / "aleatorio")
    ap.add_argument("--generar", type=int, default=0, help="genera (o completa) N imágenes simuladas")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--f-range", type=float, nargs=2, default=(2.5, 5.0), help="MHz (como el dataset por defecto)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", default="tibia", help="anatomía simulada (antebrazo: ~11 mm de tejido sobre el hueso)")
    ap.add_argument("--calibrado", action="store_true",
                    help="genera con REAL_LIKE_RANGES (rangos del ecógrafo ajustados a las reales)")
    ap.add_argument("--raw", action="store_true", help="con --generar: guarda la IQ (para --reprocesar)")
    ap.add_argument("--figura", type=Path, default=FIG)
    args = ap.parse_args()

    if args.descargar:
        print("Imágenes reales en", download())
    if args.generar:
        generate(args.sim_dir, args.generar, args.workers, (args.f_range[0] * 1e6, args.f_range[1] * 1e6), args.seed,
                 args.preset, REAL_LIKE_RANGES if args.calibrado else None, args.raw)
    if not args.real_dir.is_dir():
        sys.exit(f"No hay imágenes reales en {args.real_dir}: usa --descargar o --real-dir")
    real = real_metrics(args.real_dir, args.real_pixel_mm, args.real_dr, args.real_crop_right, args.real_f0)
    sim, guided = sim_metrics(args.sim_dir) if args.sim_dir.is_dir() else ([], [])
    print(f"reales: {len(real)}  simuladas: {len(sim)}")
    if not sim:
        for k, s in summarize(real, [k for k, _, _ in ROWS]).items():
            print(f"{k:28s} {_fmt(s)}")
        return
    print(table(real, sim, guided))
    fr, fs = feature_matrix(real), feature_matrix(sim)
    fd = frechet_distance(fr, fs) if len(fr) > 2 and len(fs) > 2 else float("nan")
    # Referencia: la misma distancia entre reales, con un subconjunto del tamaño de las simuladas frente al resto
    # (con pocas muestras la covarianza es ruidosa y la distancia crece aunque no haya diferencia de fondo)
    rng = np.random.default_rng(0)
    refs = []
    for _ in range(50):
        if len(fs) > 2 and len(fr) > len(fs) + 2:
            idx = rng.permutation(len(fr))
            refs.append(frechet_distance(fr[idx[:len(fs)]], fr[idx[len(fs):]]))
    half = float(np.median(refs)) if refs else float("nan")
    print(f"\nDistancia de Fréchet (métricas {', '.join(FD_KEYS)}; {len(fs)} simuladas completas): sim-real {fd:.2f}; "
          f"real-real con {len(fs)} frente al resto {half:.2f} (mediana de 50 sorteos)")
    det = [(r["surface_depth_mm"], r["true_surface_mm"]) for r in sim if np.isfinite(r["surface_depth_mm"])]
    if det:
        err = np.array([a - b for a, b in det])
        print(f"Detector en las simuladas: hueso en {len(det)}/{len(sim)}; |error de profundidad| mediano "
              f"{np.median(np.abs(err)):.2f} mm")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"metricas_{args.sim_dir.name}.json").write_text(
        json.dumps({"real": real, "sim": sim, "sim_guided": guided, "fd": fd, "fd_real_halves": half}, default=float,
                   ensure_ascii=False, indent=1), encoding="utf-8")
    figure(real, sim, args.figura, args.sim_dir.name)
    print("Figura:", args.figura)


if __name__ == "__main__":
    main()
