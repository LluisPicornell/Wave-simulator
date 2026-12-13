"""Distancia simulación-realidad de las ecografías del dataset: métricas objetivas sobre imágenes reales y simuladas.

Uso (desde la raíz del repositorio):

    python benchmarks/sim_vs_real.py --descargar             # baja las imágenes reales de ejemplo (UltraBones100k)
    python benchmarks/sim_vs_real.py --generar 40 --workers 2 --preset antebrazo --calibrado --raw \
        --sim-dir outputs/sim_vs_real/antebrazo_raw              # FDTD una vez, guardando la IQ (~2 h)
    python benchmarks/sim_vs_real.py --sim-dir outputs/sim_vs_real/antebrazo_raw --reprocesar defecto   # B
    python benchmarks/sim_vs_real.py --sim-dir outputs/sim_vs_real/antebrazo_raw --reprocesar real_like_v1  # D
    python benchmarks/sim_vs_real.py --sim-dir outputs/sim_vs_real/antebrazo_raw --reprocesar real_like  # E (figura)
    python benchmarks/sim_vs_real.py --generar 40 --workers 2 --raw --sim-dir outputs/sim_vs_real/tibia_raw  # A
    python benchmarks/sim_vs_real.py                         # sólo compara (imágenes ya generadas)
    python benchmarks/sim_vs_real.py --real-dir mis_png --real-pixel-mm 0.08 --real-dr 60   # imágenes propias

Reales por defecto: los 135 fotogramas de ejemplo del repositorio de UltraBones100k (Wu et al. 2025, CC BY 4.0),
ecografía ex vivo de tibia, peroné y pie de 14 piernas de cadáver adulto. Se descargan a
``outputs/real_us/ultrabones100k`` (ignorado por git) desde el repositorio original; aquí sólo se guardan
estadísticas. Simuladas: el dataset de ecografía con ecógrafo aleatorio (``randomize=True``, cuerpos y fracturas
sorteados; ``--calibrado`` = ``scanner_ranges=REAL_LIKE_RANGES``), en ``outputs/sim_vs_real/<nombre>``. Con ``--raw``
se guarda la IQ y ``--reprocesar`` rehace las imágenes con otros rangos del ecógrafo sin repetir la FDTD.

Las métricas (``wavesim.datasets.realism_metrics``) son las mismas para las dos fuentes y se calculan sobre el gris
mostrado; ver ``docs/validacion/sim_vs_real.md``. Escribe ``outputs/sim_vs_real/metricas_<nombre>.json`` y la figura
``docs/validacion/sim_vs_real.png`` (sólo distribuciones; ninguna imagen real).
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wavesim.datasets.scanner import REAL_LIKE_RANGES, UNSMOOTHED_REAL_RANGES  # noqa: E402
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
#: Segunda referencia: volúmenes 3D de hombro in vivo (Sewify et al., Zenodo 10.5281/zenodo.20283247, CC BY 4.0)
SH_ZIP = "https://zenodo.org/api/records/20283247/files/shoulder_3d_us_mosaicking_dataset.zip/content"
SH_PREFIX = "De-identified US Trials/"
SH_DIR = ROOT / "outputs" / "real_us" / "hombro"
#: Rangos del ecógrafo con los que ``--reprocesar`` rehace las imágenes guardadas con ``--raw``: ``real_like`` es la
#: versión actual de ``REAL_LIKE_RANGES`` (F en el documento), ``real_like_e`` la anterior (E: suavizado σ 1.5-2.5,
#: rango dinámico 50-75 dB, composición coherente), ``real_like_v1`` la primera (D) y ``sin_suavizar`` es
#: ``UNSMOOTHED_REAL_RANGES`` (G), para comparar
RANGE_PRESETS = {"defecto": {}, "real_like": REAL_LIKE_RANGES, "sin_suavizar": UNSMOOTHED_REAL_RANGES,
                 "real_like_e": {"gain_db": (-20.0, -6.0), "dynamic_range_db": (50.0, 75.0),
                                 "noise_margin_db": (-6.0, 6.0), "gamma": (1.0, 1.6), "speckle_prob": (1.0, 1.0),
                                 "speckle_sigma_px": (1.5, 2.5), "edge_prob": (0.2, 0.2), "edge_gain": (0.1, 0.4)},
                 "sin_suavizar_v1": {"gain_db": (-14.0, 0.0), "dynamic_range_db": (60.0, 64.0),
                                     "noise_margin_db": (-6.0, 6.0), "gamma": (1.0, 1.6), "tgc": (0.0, 0.3),
                                     "edge_gain": (0.1, 0.4)},
                 "real_like_v1": {"gain_db": (-14.0, 0.0), "dynamic_range_db": (50.0, 75.0),
                                  "noise_margin_db": (-6.0, 6.0), "edge_gain": (0.1, 0.4)}}
#: Métricas de la distancia de Fréchet sin el grano: el grano en mm lo fija sobre todo la frecuencia, y el de las
#: reales varía tan poco (un solo equipo) que, estandarizado, domina la distancia
FD_KEYS_NO_GRAIN = tuple(k for k in FD_KEYS if not k.startswith("grain"))
FIG = ROOT / "docs" / "validacion" / "sim_vs_real.png"

# (clave, etiqueta, unidad) de la tabla y la figura
ROWS = [("speckle_gray_std", "Desv. del gris en tejido blando (parches de 2 mm)", ""),
        ("speckle_gray_skew", "Asimetría del gris en tejido blando (−1.14 sin suavizar)", ""),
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


class _HttpRangeFile(io.RawIOBase):
    """Fichero remoto de sólo lectura con peticiones HTTP Range (para leer miembros de un ZIP sin bajarlo entero)."""

    def __init__(self, url: str):
        import urllib.request

        self._urlopen, self._req = urllib.request.urlopen, urllib.request.Request
        with self._urlopen(self._req(url, method="HEAD"), timeout=60) as r:
            self.size, self.url = int(r.headers["Content-Length"]), r.geturl()
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = self._req(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with self._urlopen(req, timeout=120) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download_shoulder(dest: Path = SH_DIR, per_trial: int = 2) -> Path:
    """Baja ``per_trial`` volúmenes con húmero segmentado de cada uno de los 7 ensayos del conjunto de hombro.

    Sólo se leen del ZIP de Zenodo (8.5 GB) los miembros necesarios (~53 MB por volumen), con peticiones HTTP Range.
    Los datos son no fiables: sólo se leen como bytes (cabecera MetaImage en texto y vóxeles ``uint8``).
    """
    import csv
    import zipfile

    vol = dest / "volumenes"
    vol.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(io.BufferedReader(_HttpRangeFile(SH_ZIP), buffer_size=1 << 20))
    rows = list(csv.DictReader(io.TextIOWrapper(zf.open(SH_PREFIX + "metadata/humerus_segmentations.csv"),
                                                encoding="utf-8")))
    by_trial: dict[str, list[dict]] = {}
    for r in rows:
        by_trial.setdefault(r["trial_label"], []).append(r)
    for trial, rs in sorted(by_trial.items()):
        for r in np.array(rs)[np.linspace(1, len(rs) - 2, per_trial).astype(int)]:
            vid = r["matching_volume_id"]
            base = f"{SH_PREFIX}data/participants/{r['participant_id']}/trials/{r['trial_id']}/ultrasound/volumes/" \
                   f"{vid}/{vid}_frame1"
            for ext in (".mhd", ".raw"):
                out = vol / f"{trial}_{vid}{ext}"
                if not out.exists():
                    with zf.open(base + ext) as src, open(out.with_suffix(".tmp"), "wb") as dst:
                        dst.write(src.read())
                    out.with_suffix(".tmp").rename(out)
    return vol


def _read_mhd(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Volumen MetaImage ``uint8`` sin comprimir: ``(nz, ny, nx)`` y paso ``(dz, dy, dx)`` en mm (sólo se aceptan
    los campos numéricos necesarios)."""
    hdr = {}
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            hdr[k.strip()] = v.strip()
    if hdr.get("ElementType") != "MET_UCHAR" or hdr.get("CompressedData", "False") != "False":
        raise ValueError(f"{path.name}: sólo MET_UCHAR sin comprimir")
    nx, ny, nz = (int(v) for v in hdr["DimSize"].split())
    sx, sy, sz = (float(v) for v in hdr["ElementSpacing"].split())
    raw = path.with_suffix(".raw")
    if raw.stat().st_size != nx * ny * nz:
        raise ValueError(f"{raw.name}: tamaño inesperado")
    return np.fromfile(raw, np.uint8).reshape(nz, ny, nx), (sz, sy, sx)


def shoulder_frames(vol_dir: Path, out_dir: Path, step: int = 16) -> Path:
    """Cortes de los volúmenes de hombro como imágenes B en gris (PNG de 8 bits, en ``outputs/``, nunca versionadas).

    Cada volumen es un barrido de una sonda lineal: el corte de índice fijo en el eje lento (paso 0.24 mm) es una
    imagen B con profundidad en filas (0.107 mm) y lateral en columnas (0.110 mm). Se toma uno de cada ``step``
    cortes de la mitad central y se recorta el mayor rectángulo sin el relleno negro del barrido (fuera del campo de
    la sonda), para que el fondo negro del volumen no cuente como imagen.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for mhd in sorted(vol_dir.glob("*.mhd")):
        v, (_, sy, sx) = _read_mhd(mhd)
        # sólo la mitad central del barrido: en los extremos el campo útil se estrecha
        for k in range(v.shape[0] // 4, 3 * v.shape[0] // 4 + 1, step):
            f = v[k]
            # extensión del campo en cada fila (los ceros interiores, p. ej. una sombra negra, no cuentan)
            nz = f > 0
            any_row = nz.any(axis=1)
            left = np.where(any_row, nz.argmax(axis=1), f.shape[1])
            right = np.where(any_row, f.shape[1] - nz[:, ::-1].argmax(axis=1), 0)
            rows = np.nonzero(right - left > 0.5 * f.shape[1])[0]
            if rows.size < 50:
                continue
            r0, r1 = rows[0] + 3, rows[-1] + 1
            c0, c1 = int(left[r0:r1].max()) + 2, int(right[r0:r1].min()) - 2
            if c1 - c0 < 100:
                continue
            plt.imsave(out_dir / f"{mhd.stem}_{k:03d}.png", f[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=255)
    (out_dir / "pixel_mm.txt").write_text(f"{sy} {sx}\n", encoding="utf-8")
    return out_dir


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
                 c0: float = 1540.0, frame_ratio: float | None = None) -> list[dict]:
    """Métricas de las imágenes reales de ``real_dir`` (PNG/JPG/TIFF/NPY).

    ``frame_ratio``: recorta cada real en profundidad para que la superficie ósea quede a esa fracción de la
    altura (las simuladas la tienen a ~0.53; las reales a 0.17-0.28). Las métricas de imagen entera (gris
    medio, desviación, asimetría) dependen de cuánta área hay bajo el hueso (sombra oscura); con el mismo
    encuadre se comparan sólo la física y el procesado.
    """
    files = sorted(p for p in real_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff",
                                                                         ".npy"))
    lam = c0 / (f0_mhz * 1e6) * 1e3 if f0_mhz else None
    # píxel (axial, lateral) de la carpeta, si lo trae (cortes de hombro: ``shoulder_frames``)
    fixed = real_dir / "pixel_mm.txt"
    pix_dir = tuple(float(v) for v in fixed.read_text().split()[:2]) if fixed.exists() and not pixel_mm else None
    rows = []
    for p in files:
        g = load_gray(p)
        pz = px = pixel_mm or tick_pixel_mm(g) or UB_PIXEL_MM
        if pix_dir:
            pz, px = pix_dir
        if crop_right:
            g = g[:, :-crop_right]
        r = image_metrics(g, (pz, px), dr, wavelength_mm=lam)
        if frame_ratio and np.isfinite(r.get("surface_depth_mm", np.nan)):
            rows_keep = int(round(r["surface_depth_mm"] / frame_ratio / pz))
            if rows_keep < g.shape[0]:
                r = image_metrics(g[:rows_keep], (pz, px), dr, wavelength_mm=lam)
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


def _sample_metrics(img_db: np.ndarray, sc: dict, meta: dict, z_mm: np.ndarray, pixel_mm, name: str):
    """Métricas de una imagen simulada en dB (con el detector y con la superficie conocida del fantoma)."""
    dr = float(sc["dynamic_range_db"])
    pz, px = (float(v) for v in pixel_mm)
    g = db_to_gray(img_db, dr)
    lam = 1540.0 / sc["f0"] * 1e3
    # Profundidad real de la superficie (para validar el detector): z de la imagen empieza en z_mm[0]
    true_mm = float(meta["bone_top_depth"]) * 1e3 - float(z_mm[0])
    extra = dict(file=name, f0_mhz=sc["f0"] / 1e6, dr=dr, noise_margin_db=sc.get("noise_margin_db"),
                 gain_db=sc["gain_db"], speckle_sigma_px=sc.get("speckle_sigma_px"), edge_gain=sc.get("edge_gain"),
                 true_surface_mm=true_mm, body=meta.get("body_type", ""))
    r = image_metrics(g, (pz, px), dr, wavelength_mm=lam)
    r.update(extra)
    q = image_metrics(g, (pz, px), dr, surface=guided_surface(g, true_mm / pz, pz), wavelength_mm=lam)
    q.update(extra)
    return r, q


def angle_raw(path: Path, z, sc: dict) -> tuple[np.ndarray, np.ndarray]:
    """IQ de cada onda plana de una muestra coherente guardada con ``--raw`` y una plantilla de su ruido.

    Para reprocesar con composición incoherente un conjunto generado con composición coherente: se vuelve a formar la
    imagen de cada ángulo desde el RF guardado (que ya lleva el ruido de canal; la suma reproduce la IQ guardada con
    correlación > 0.999) y se sortea ruido nuevo con la misma estadística (banda, nivel), porque el ruido de cada
    ángulo no se guardó. Devuelve ``(iq_angles, plantilla)``, con la plantilla al nivel del ruido que ya llevan
    (estimado con ``iq_noise``). Se guarda en ``<sim-dir>/angulos/`` para no repetirlo.
    """
    from wavesim.core.signals import pulse_peak_time
    from wavesim.ultrasound.beamforming import das_plane_wave
    from wavesim.ultrasound.fmc import band_noise

    cache = path.parent / "angulos" / path.name
    if cache.exists():
        with np.load(cache) as c:
            return c["iq_angles"], c["noise_angles"]
    rf, dt = z["rf"], float(z["rf_dt"])
    t = np.arange(rf.shape[-1]) * dt
    ex = z["element_x_mm"].astype(float) * 1e-3
    x, zz = z["x_mm"] * 1e-3, z["z_mm"] * 1e-3
    bf = lambda r, a: das_plane_wave(np.asarray(r, float), t, ex, zz[0] - 0.5e-3, float(a), x, zz,  # noqa: E731
                                     sc["bf_c0"], pulse_peak_time(sc["f0"]))
    iq_k = np.stack([bf(r, a) for r, a in zip(rf, z["angles_deg"])])
    rng = np.random.default_rng([int(z["seed"]), int(z["sample_index"]), 77])
    nk = np.stack([bf(band_noise(r.shape, dt, sc["f0"], sc["noise_bandwidth"], rng), a)
                   for r, a in zip(rf, z["angles_deg"])])
    a_old = np.sqrt(np.mean(np.abs(z["iq_noise"]) ** 2) / np.mean(np.abs(nk.sum(axis=0)) ** 2))
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, iq_angles=iq_k.astype(np.complex64), noise_angles=(a_old * nk).astype(np.complex64))
    return iq_k, a_old * nk


def incoherent_from_coherent(path: Path, z, old, new, depth: np.ndarray) -> np.ndarray:
    """Imagen en dB con composición incoherente (``new``) de una muestra coherente (``old``) guardada con ``--raw``.

    Aproximación de ``reprocess_bmode`` (que necesita el ruido de cada ángulo): el nivel del ruido se calibra como
    en ``noisy_envelope`` con la plantilla de ``angle_raw``; si pide más ruido del que ya lleva el RF se añade la
    diferencia (las varianzas se suman), y si pide menos se deja el que hay (no se puede quitar).
    """
    from wavesim.datasets.scanner import compound_envelope, postprocess_bmode

    iq_k, tmpl = angle_raw(path, z, old.to_dict())
    tgc = new.tgc_db_per_cm if new.tgc_db_per_cm is not None else 0.5 * new.f0 / 1e6
    gain = (10.0 ** (tgc * np.maximum(depth, 0.0) * 100.0 / 20.0))[:, None]
    target = 10.0 ** ((-new.dynamic_range_db + new.noise_margin_db - new.gain_db) / 20.0)
    deep = (compound_envelope(tmpl) * gain)[-max(1, depth.size // 10):]
    want = target * (compound_envelope(iq_k) * gain).max() / (np.sqrt(np.mean(deep ** 2)) + 1e-30)
    if want > 1.0:
        iq_k = iq_k + np.sqrt(want ** 2 - 1.0) * tmpl
    return postprocess_bmode(compound_envelope(iq_k) * gain, new)


def sim_metrics(sim_dir: Path, ranges: dict | None = None, f_range: tuple[float, float] = (2.5e6, 5e6),
                seed: int | None = None, params=None) -> tuple[list[dict], list[dict]]:
    """Métricas de las muestras ``.npz`` (gris = dB con el rango dinámico sorteado).

    Devuelve dos listas: con el detector de superficie (como las reales) y con la superficie conocida del fantoma
    (``guided_surface``), que no descarta las imágenes en las que el hueso no se distingue.

    Con ``ranges`` (o ``params``) las imágenes se rehacen desde la IQ guardada (``--raw``) con ``reprocess_bmode``:
    ``ranges`` vuelve a sortear el ecógrafo de cada muestra con su semilla (``generate_sample`` gasta un número
    aleatorio en la fractura y después sortea el ecógrafo), de modo que la imagen es la que daría
    ``generate_dataset(..., scanner_ranges=ranges)`` sin repetir la FDTD; ``params(sp)`` devuelve un ecógrafo fijo
    a partir del guardado (experimentos controlados).
    """
    from wavesim.datasets.generate import _spawn
    from wavesim.datasets.scanner import ScannerParams, reprocess_bmode, sample_scanner

    rows, guided = [], []
    for p in sorted(sim_dir.glob("ultrasound_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            info = json.loads(str(z["meta_json"]))
            sc, meta = info["scanner"], info["meta"]
            img = z["image"]
            if ranges is not None or params is not None:
                old = ScannerParams(**{k: (tuple(v) if k == "angles" else v) for k, v in sc.items()
                                       if k in ScannerParams.__dataclass_fields__})
                if params is not None:
                    new = params(old)
                else:
                    rng = np.random.default_rng(_spawn(int(z["seed"]) if seed is None else seed, 1,
                                                       int(z["sample_index"])))
                    rng.random()  # la fractura
                    new = sample_scanner(rng, f_range, ranges)
                depth = (z["z_mm"] - z["z_mm"][0]) * 1e-3 + 0.5e-3
                if new.compound == "incoherent" and "iq_angles" in z.files:
                    img = reprocess_bmode(z["iq_angles"], z["iq_noise_angles"], depth, old, new)
                elif new.compound == "incoherent":  # conjunto coherente: imágenes por ángulo desde el RF
                    from dataclasses import replace

                    img = incoherent_from_coherent(p, z, old, new, depth)
                    # una sola onda no se compone (en el generador serían tres: haría falta otra FDTD)
                    new = replace(new, angles=old.angles)
                else:
                    img = reprocess_bmode(z["iq"], z["iq_noise"], depth, old, new)
                sc = new.to_dict()
            r, q = _sample_metrics(img, sc, meta, z["z_mm"], z["pixel_mm"], p.name)
        rows.append(r)
        guided.append(q)
    return rows, guided


def real_group(row: dict) -> str:
    """Paciente o espécimen de una imagen real: prefijo del nombre hasta el primer «_» (``PA001_…`` en el hombro,
    ``10_3_ultrasound.png`` en UltraBones100k). Los cortes de un mismo volumen o barrido se parecen entre sí."""
    return str(row.get("file", "")).split("_")[0]


def frechet_group_reference(real: list[dict], n: int, keys=FD_KEYS, n_ref: int = 100,
                            seed: int = 1) -> tuple[float, float]:
    """Referencia real-real con pacientes disjuntos: ``n`` imágenes de unos pacientes frente a las del resto.

    Es la cota para juzgar una simulación: lo que se separa de su propia fuente una tanda de pacientes nuevos. La
    referencia de ``frechet_with_reference`` (subconjunto al azar) mezcla cortes del mismo volumen en las dos partes y
    sale optimista (1-3 frente a 4-9). Devuelve ``(mediana, percentil 90)``.
    """
    m = np.array([[r.get(k, np.nan) for k in keys] for r in real], float)
    ok = np.isfinite(m).all(axis=1)
    x, g = m[ok], np.array([real_group(r) for r, k in zip(real, ok) if k])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_ref):
        sel: list[int] = []
        for u in rng.permutation(np.unique(g)):
            sel += list(np.nonzero(g == u)[0])
            if len(sel) >= n:
                break
        rest = np.setdiff1d(np.arange(len(x)), sel)
        if len(rest) > len(keys) and len(sel) > 2:
            out.append(frechet_distance(x[rng.permutation(sel)[:n]], x[rest]))
    return (float(np.median(out)), float(np.percentile(out, 90))) if out else (float("nan"), float("nan"))


def frechet_with_reference(real: list[dict], sim: list[dict], keys=FD_KEYS, n_ref: int = 50):
    """Distancia de Fréchet sim-real con ``keys`` y su referencia real-real (mediana de ``n_ref`` sorteos).

    Referencia: la misma distancia entre reales, con un subconjunto del tamaño de las simuladas frente al resto (con
    pocas muestras la covarianza es ruidosa y la distancia crece aunque no haya diferencia de fondo). Devuelve
    ``(fd, referencia, simuladas con todas las métricas)``.
    """
    fr, fs = feature_matrix(real, keys), feature_matrix(sim, keys)
    fd = frechet_distance(fr, fs) if len(fr) > 2 and len(fs) > 2 else float("nan")
    rng = np.random.default_rng(0)
    refs = []
    for _ in range(n_ref):
        if len(fs) > 2 and len(fr) > len(fs) + 2:
            idx = rng.permutation(len(fr))
            refs.append(frechet_distance(fr[idx[:len(fs)]], fr[idx[len(fs):]]))
    return fd, float(np.median(refs)) if refs else float("nan"), len(fs)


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
    ref = "hombro in vivo" if name.endswith("_hombro") else "UltraBones100k"
    fig.suptitle(f"Ecografía de hueso, métricas de imagen: real ({ref}) frente a simulada ({name})",
                 fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descargar", action="store_true", help="descarga las imágenes de ejemplo de UltraBones100k")
    ap.add_argument("--real-dir", type=Path, default=None, help="carpeta de imágenes reales (sustituye a --referencia)")
    ap.add_argument("--referencia", choices=("ultrabones", "hombro"), default="ultrabones",
                    help="reales: UltraBones100k (cadáver, tibia/peroné/pie) o hombro in vivo (Zenodo 20283247)")
    ap.add_argument("--descargar-hombro", action="store_true",
                    help="baja 14 volúmenes del conjunto de hombro (~750 MB) y extrae los cortes")
    ap.add_argument("--real-pixel-mm", type=float, default=None,
                    help="mm/píxel de las reales (por defecto: la marca de 5 mm de UltraBones100k, o 0.05392)")
    ap.add_argument("--real-dr", type=float, default=62.0,
                    help="rango dinámico de las reales (dB; 62 en UltraBones100k, tabla 1 del artículo)")
    ap.add_argument("--real-f0", type=float, default=10.0, help="frecuencia central supuesta de las reales (MHz)")
    ap.add_argument("--real-crop-right", type=int, default=None,
                    help="columnas a quitar a la derecha (marca de escala; 20 en UltraBones100k, 0 en el resto)")
    ap.add_argument("--real-encuadre", type=float, default=None,
                    help="recorta las reales para que el hueso quede a esa fracción de la altura (0.53 = encuadre de "
                         "las simuladas); las métricas de imagen entera dependen del área de sombra bajo el hueso")
    ap.add_argument("--sim-dir", type=Path, default=OUT / "aleatorio")
    ap.add_argument("--generar", type=int, default=0, help="genera (o completa) N imágenes simuladas")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--f-range", type=float, nargs=2, default=(2.5, 5.0), help="MHz (como el dataset por defecto)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", default="tibia", help="anatomía simulada (antebrazo: ~11 mm de tejido sobre el hueso)")
    ap.add_argument("--calibrado", action="store_true",
                    help="genera con REAL_LIKE_RANGES (rangos del ecógrafo ajustados a las reales)")
    ap.add_argument("--raw", action="store_true", help="con --generar: guarda la IQ (para --reprocesar)")
    ap.add_argument("--reprocesar", choices=sorted(RANGE_PRESETS),
                    help="rehace las imágenes de --sim-dir (generadas con --raw) con esos rangos del ecógrafo")
    ap.add_argument("--figura", type=Path, default=FIG)
    args = ap.parse_args()

    if args.descargar:
        print("Imágenes reales en", download())
    if args.descargar_hombro:
        print("Cortes de hombro en", shoulder_frames(download_shoulder(), SH_DIR / "cortes"))
    if args.real_dir is None:
        args.real_dir = UB_DIR / UB_SUBDIR if args.referencia == "ultrabones" else SH_DIR / "cortes"
    if args.real_crop_right is None:
        args.real_crop_right = 20 if args.real_dir == UB_DIR / UB_SUBDIR else 0
    if args.generar:
        generate(args.sim_dir, args.generar, args.workers, (args.f_range[0] * 1e6, args.f_range[1] * 1e6), args.seed,
                 args.preset, REAL_LIKE_RANGES if args.calibrado else None, args.raw)
    if not args.real_dir.is_dir():
        sys.exit(f"No hay imágenes reales en {args.real_dir}: usa --descargar o --real-dir")
    real = real_metrics(args.real_dir, args.real_pixel_mm, args.real_dr, args.real_crop_right, args.real_f0,
                        frame_ratio=args.real_encuadre)
    f_range = (args.f_range[0] * 1e6, args.f_range[1] * 1e6)
    ranges = RANGE_PRESETS[args.reprocesar] if args.reprocesar else None
    sim, guided = sim_metrics(args.sim_dir, ranges, f_range) if args.sim_dir.is_dir() else ([], [])
    print(f"reales: {len(real)}  simuladas: {len(sim)}")
    if not sim:
        for k, s in summarize(real, [k for k, _, _ in ROWS]).items():
            print(f"{k:28s} {_fmt(s)}")
        return
    print(table(real, sim, guided))
    fd, half, n_fd = frechet_with_reference(real, sim)
    print(f"\nDistancia de Fréchet (métricas {', '.join(FD_KEYS)}; {n_fd} simuladas completas): sim-real {fd:.2f}; "
          f"real-real con {n_fd} frente al resto {half:.2f} (mediana de 50 sorteos)")
    fd_ng, half_ng, _ = frechet_with_reference(real, sim, FD_KEYS_NO_GRAIN)
    print(f"Sin el grano (resolución en mm, que fija sobre todo la frecuencia): sim-real {fd_ng:.2f}; real-real "
          f"{half_ng:.2f}")
    grp = frechet_group_reference(real, n_fd)
    grp_ng = frechet_group_reference(real, n_fd, FD_KEYS_NO_GRAIN)
    print(f"Real-real con pacientes disjuntos ({n_fd} frente al resto; la cota para juzgar la simulación): "
          f"{grp[0]:.2f} (p90 {grp[1]:.2f}); sin grano {grp_ng[0]:.2f} (p90 {grp_ng[1]:.2f})")
    det = [(r["surface_depth_mm"], r["true_surface_mm"]) for r in sim if np.isfinite(r["surface_depth_mm"])]
    if det:
        err = np.array([a - b for a, b in det])
        print(f"Detector en las simuladas: hueso en {len(det)}/{len(sim)}; |error de profundidad| mediano "
              f"{np.median(np.abs(err)):.2f} mm")
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.sim_dir.name + (f"_{args.reprocesar}" if args.reprocesar else "")
    if args.real_dir == SH_DIR / "cortes":
        name += "_hombro"
    (OUT / f"metricas_{name}.json").write_text(
        json.dumps({"real": real, "sim": sim, "sim_guided": guided, "fd": fd, "fd_real_halves": half,
                    "fd_no_grain": fd_ng, "fd_no_grain_real_halves": half_ng,
                    "fd_real_patients": grp, "fd_no_grain_real_patients": grp_ng}, default=float,
                   ensure_ascii=False, indent=1), encoding="utf-8")
    figure(real, sim, args.figura, name)
    print("Figura:", args.figura)


if __name__ == "__main__":
    main()
