"""Métricas objetivas de realismo para comparar imágenes de ecografía simuladas y reales.

Todas las métricas se calculan igual sobre las dos fuentes y no dependen del escáner: parten de la imagen
mostrada en gris ``g`` en ``[0, 1]`` (lo que ve una red) y del tamaño del píxel en mm. Las que necesitan la
envolvente lineal (estadística del speckle) deshacen la compresión logarítmica suponiendo un mapa lineal
``dB = (g - 1)·DR`` con el rango dinámico ``DR`` conocido (simulación: el sorteado por ``scanner.py``) o supuesto
(imagen real exportada: ver ``docs/validacion/sim_vs_real.md``). Un escáner real aplica además curvas de gris y
filtros propios, así que esas cifras son aproximadas en la imagen real; las de gris (contraste, histograma) no
dependen de la suposición.

Métricas por imagen (``image_metrics``):

- superficie ósea: detector de "pico con sombra" (``detect_bone_surface``) o la que se pase (máscara del dataset);
- speckle del tejido blando: desviación típica del log (dB; 5.57 dB en speckle de Rayleigh desarrollado), SNR
  de la envolvente (1.91 en Rayleigh) y ``m`` de Nakagami (1 en Rayleigh), en parches de 2 mm;
- tamaño del grano: anchura a media altura de la autocovarianza de la envolvente, axial y lateral (mm);
- contraste de la superficie ósea frente al tejido de encima, espesor axial del eco cortical (anchura a −6 dB)
  y sombra acústica posterior (dB bajo el tejido de encima y fracción de la sombra en el negro);
- histograma: media, desviación, asimetría y curtosis del gris, fracción en el suelo y saturada, y gris mediano
  del 10 % más profundo (``deep_g``: dónde queda el fondo de ruido; ``noise_margin_db`` del ecógrafo simulado).

``frechet_distance`` resume la distancia entre dos conjuntos de vectores de métricas (gaussianas ajustadas,
como el FID pero sobre estas métricas sencillas). Sin SciPy.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .scanner import _gauss_blur

#: Métricas de ``image_metrics`` que entran por defecto en la distancia de Fréchet (todas escalares e
#: independientes del campo de visión).
FD_KEYS = ("speckle_gray_std", "speckle_log_std_db", "speckle_snr", "nakagami_m", "grain_axial_mm", "grain_lateral_mm",
           "bone_contrast_g", "bone_thickness_mm", "shadow_contrast_g", "gray_mean", "gray_std", "gray_skew")
#: Desviación típica de 20·log10 de una envolvente de Rayleigh (speckle totalmente desarrollado), dB.
RAYLEIGH_LOG_STD_DB = 5.57
#: SNR media/desviación de una envolvente de Rayleigh.
RAYLEIGH_SNR = 1.91
#: Asimetría de log(I) con I exponencial (speckle totalmente desarrollado): −2·ζ(3)/ζ(2)^1.5 ≈ −1.14.
RAYLEIGH_LOG_SKEW = -1.1395


def db_to_gray(img_db: np.ndarray, dynamic_range_db: float) -> np.ndarray:
    """Imagen en dB (``[-DR, 0]``, como el dataset) → gris mostrado en ``[0, 1]`` (mapa lineal del escáner)."""
    return np.clip((np.asarray(img_db, float) + dynamic_range_db) / dynamic_range_db, 0.0, 1.0)


def gray_to_db(gray: np.ndarray, dynamic_range_db: float) -> np.ndarray:
    """Inverso de ``db_to_gray``: gris en ``[0, 1]`` → dB en ``[-DR, 0]``."""
    return (np.asarray(gray, float) - 1.0) * dynamic_range_db


def load_gray(path: str | Path, crop: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Lee una imagen (PNG/JPG/TIFF vía matplotlib, o ``.npy``) como gris en ``[0, 1]``.

    Las imágenes en color se pasan a luminancia. ``crop = (fila0, fila1, col0, col1)`` recorta marcas del
    equipo (escalas, texto). Para DICOM, exportar antes a PNG (sin anotaciones ni datos del paciente).
    """
    path = Path(path)
    if path.suffix.lower() == ".npy":
        a = np.load(path, allow_pickle=False).astype(float)
        a = (a - a.min()) / (np.ptp(a) + 1e-12)
    else:
        import matplotlib.pyplot as plt

        raw = plt.imread(str(path))
        a = raw.astype(float)
        if raw.dtype.kind in "iu":
            a = a / float(np.iinfo(raw.dtype).max)
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.299, 0.587, 0.114]) if a.shape[2] >= 3 else a[..., 0]
    if crop is not None:
        a = a[crop[0]:crop[1], crop[2]:crop[3]]
    return np.clip(a, 0.0, 1.0)


def _window_mean(a: np.ndarray, start: int, length: int) -> np.ndarray:
    """Media por columna de ``a[z+start : z+start+length]`` para cada fila ``z`` (NaN si se sale)."""
    nz = a.shape[0]
    cs = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
    out = np.full(a.shape, np.nan)
    z = np.arange(nz)
    lo, hi = z + start, z + start + length
    ok = (lo >= 0) & (hi <= nz)
    out[ok] = (cs[hi[ok]] - cs[lo[ok]]) / length
    return out


def _median_filter_1d(v: np.ndarray, half: int) -> np.ndarray:
    """Mediana móvil que ignora los NaN (para limpiar la traza de la superficie)."""
    out = np.full(v.shape, np.nan)
    for i in range(v.size):
        w = v[max(0, i - half):i + half + 1]
        w = w[np.isfinite(w)]
        if w.size:
            out[i] = np.median(w)
    return out


def detect_bone_surface(gray: np.ndarray, pixel_mm: tuple[float, float], min_depth_mm: float = 2.0,
                        shadow_mm: tuple[float, float] = (1.0, 6.0), min_contrast: float = 0.15,
                        min_peak_quantile: float = 0.9, max_shadow_ratio: float = 0.5, max_jump_mm: float = 1.5,
                        min_run_mm: float = 2.0) -> np.ndarray:
    """Fila de la superficie ósea (más superficial) por columna; NaN donde no hay hueso.

    Detector de "pico con sombra" (la firma del hueso en ecografía): en cada columna se busca la fila que
    maximiza ``g(z) − media(g[z+a, z+b])``, el eco más brillante con sombra debajo (``shadow_mm = (a, b)``).
    Se acepta si el contraste supera ``min_contrast`` (gris), el pico está por encima del cuantil
    ``min_peak_quantile`` de la imagen y la media de debajo es menor que ``max_shadow_ratio`` veces el pico
    (una fascia brilla pero deja tejido gris debajo). Después se descartan las columnas que se apartan más de
    ``max_jump_mm`` de la mediana móvil de la traza (2 mm laterales) y los tramos continuos (saltos < 0.3 mm)
    más cortos que ``min_run_mm``: el hueso es una línea larga, los falsos positivos son puntos sueltos.
    Sirve igual para imágenes simuladas y reales y no usa etiquetas; con etiquetas, pasar la superficie
    directamente a ``image_metrics``.
    """
    pz, px = pixel_mm
    g = _gauss_blur(np.asarray(gray, float), max(0.1 / pz, 0.5))
    a, b = (max(int(round(m / pz)), 1) for m in shadow_mm)
    below = _window_mean(g, a, b - a)
    score = g - below
    z0 = int(round(min_depth_mm / pz))
    score[:z0] = np.nan
    if not np.isfinite(score).any():
        return np.full(g.shape[1], np.nan)
    rows = np.nanargmax(np.where(np.isfinite(score), score, -np.inf), axis=0)
    cols = np.arange(g.shape[1])
    best = score[rows, cols]
    thr = np.quantile(g, min_peak_quantile)
    peak = g[rows, cols]
    ok = (best > min_contrast) & (peak >= thr) & (below[rows, cols] < max_shadow_ratio * peak)
    surf = np.where(ok, rows.astype(float), np.nan)
    ref = _median_filter_1d(surf, max(int(round(1.0 / px)), 1))
    surf[np.abs(surf - ref) > max_jump_mm / pz] = np.nan
    return _keep_runs(surf, 0.3 / pz, min_run_mm / px)


def _keep_runs(surf: np.ndarray, max_step: float, min_len: float) -> np.ndarray:
    """Deja sólo los tramos de columnas consecutivas con saltos de fila < ``max_step`` y longitud ≥ ``min_len``."""
    out = np.full(surf.shape, np.nan)
    start = None
    for i in range(surf.size + 1):
        cont = i < surf.size and np.isfinite(surf[i]) and (
            start is not None and abs(surf[i] - surf[i - 1]) < max(max_step, 1.0))
        if start is not None and not cont:
            if i - start >= min_len:
                out[start:i] = surf[start:i]
            start = None
        if start is None and i < surf.size and np.isfinite(surf[i]):
            start = i
    return out


def _fwhm(profile: np.ndarray, center: int) -> float:
    """Anchura (en muestras, con interpolación lineal) a media altura alrededor del máximo ``center``."""
    half = 0.5 * profile[center]
    i = center
    while i > 0 and profile[i - 1] > half:
        i -= 1
    j = center
    while j < profile.size - 1 and profile[j + 1] > half:
        j += 1
    left = i - 1 + (half - profile[i - 1]) / (profile[i] - profile[i - 1]) if i > 0 else float(i)
    right = j + (profile[j] - half) / (profile[j] - profile[j + 1]) if j < profile.size - 1 else float(j)
    return float(right - left)


def _patches(mask: np.ndarray, size: tuple[int, int]) -> list[tuple[int, int]]:
    """Esquinas de los parches ``size`` no solapados que caen enteros dentro de ``mask``."""
    hz, hx = size
    out = []
    for i in range(0, mask.shape[0] - hz + 1, hz):
        for j in range(0, mask.shape[1] - hx + 1, hx):
            if mask[i:i + hz, j:j + hx].all():
                out.append((i, j))
    return out


def speckle_stats(gray: np.ndarray, mask: np.ndarray, pixel_mm: tuple[float, float], dynamic_range_db: float,
                  patch_mm: float = 2.0, floor: float = 0.02, ceil: float = 0.98) -> dict:
    """Estadística del speckle en parches de ``patch_mm`` dentro de ``mask`` (tejido blando).

    Se descartan los parches con más de un 5 % de píxeles en el suelo o saturados (el recorte falsea la
    estadística). Devuelve medianas sobre parches: ``speckle_gray_std`` (desviación del gris, no depende del
    rango dinámico supuesto), ``speckle_log_std_db`` (desviación del log), ``speckle_snr``
    (media/desviación de la envolvente ``10^(dB/20)``), ``nakagami_m`` (estimador de momentos sobre la
    intensidad ``A²``), ``grain_axial_mm`` / ``grain_lateral_mm`` (FWHM de la autocovarianza de la
    envolvente) y ``speckle_gray_skew`` (asimetría del gris en el parche), más ``n_patches``.

    La asimetría separa las dos explicaciones de un speckle poco rugoso: no depende del rango dinámico ni de la
    ganancia (el gris es lineal en dB), y en speckle sin suavizar es la del log de una intensidad exponencial,
    ``RAYLEIGH_LOG_SKEW`` (−1.14); promediar el speckle (suavizado, composición) la lleva hacia 0 o la vuelve
    positiva. Con un rango dinámico mayor y sin suavizar, la desviación baja pero la asimetría sigue en −1.1.
    """
    pz, px = pixel_mm
    size = (max(int(round(patch_mm / pz)), 8), max(int(round(patch_mm / px)), 8))
    db = gray_to_db(gray, dynamic_range_db)
    res = {k: [] for k in ("speckle_gray_std", "speckle_log_std_db", "speckle_snr", "nakagami_m", "grain_axial_mm",
                           "grain_lateral_mm", "speckle_gray_skew")}
    for i, j in _patches(mask, size):
        g = gray[i:i + size[0], j:j + size[1]]
        if np.mean((g <= floor) | (g >= ceil)) > 0.05:
            continue
        d = db[i:i + size[0], j:j + size[1]]
        amp = 10.0 ** (d / 20.0)
        inten = amp ** 2
        res["speckle_gray_std"].append(float(g.std()))
        res["speckle_gray_skew"].append(float(np.mean((g - g.mean()) ** 3) / (g.std() ** 3 + 1e-30)))
        res["speckle_log_std_db"].append(float(d.std()))
        res["speckle_snr"].append(float(amp.mean() / (amp.std() + 1e-30)))
        res["nakagami_m"].append(float(inten.mean() ** 2 / (inten.var() + 1e-30)))
        # Autocovarianza por FFT (relleno a 2x para que no sea circular)
        a = amp - amp.mean()
        f = np.fft.fft2(a, s=(2 * a.shape[0], 2 * a.shape[1]))
        ac = np.real(np.fft.ifft2(np.abs(f) ** 2))
        ac = np.fft.fftshift(ac)
        c0, c1 = ac.shape[0] // 2, ac.shape[1] // 2
        res["grain_axial_mm"].append(_fwhm(ac[:, c1], c0) * pz)
        res["grain_lateral_mm"].append(_fwhm(ac[c0, :], c1) * px)
    out = {k: float(np.median(v)) if v else np.nan for k, v in res.items()}
    out["n_patches"] = len(res["speckle_log_std_db"])
    return out


def _moments(v: np.ndarray) -> tuple[float, float, float, float]:
    m, s = float(v.mean()), float(v.std())
    if s == 0:
        return m, s, 0.0, 0.0
    z = (v - m) / s
    return m, s, float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0)


def image_metrics(gray: np.ndarray, pixel_mm: tuple[float, float], dynamic_range_db: float,
                  surface: np.ndarray | None = None, top_skip_mm: float = 2.0,
                  soft_band_mm: tuple[float, float] = (5.0, 1.0),
                  shadow_band_mm: tuple[float, float] = (2.0, 6.0), patch_mm: float = 2.0,
                  wavelength_mm: float | None = None) -> dict:
    """Métricas de realismo de una imagen (gris en ``[0, 1]``, píxel ``(axial, lateral)`` en mm).

    ``surface``: fila de la superficie ósea por columna (NaN sin hueso); por defecto ``detect_bone_surface``.
    Tejido blando de referencia: banda de ``soft_band_mm = (5, 1)`` mm por encima de la superficie (sin los
    ``top_skip_mm`` primeros, piel y gel); el speckle se mide en todo el tejido entre la piel y 1 mm sobre el
    hueso (o en toda la imagen sin hueso). Sombra: banda ``shadow_band_mm`` bajo la superficie.
    Los contrastes van en gris (``*_g``, lo que ve la red) y en dB con ``dynamic_range_db``.
    ``wavelength_mm``: si se da, añade el grano y el espesor en longitudes de onda (``*_lambda``).
    """
    g = np.asarray(gray, float)
    pz, px = pixel_mm
    nz, nx = g.shape
    if surface is None:
        surface = detect_bone_surface(g, pixel_mm)
    surface = np.asarray(surface, float)
    cols = np.nonzero(np.isfinite(surface))[0]
    rows = np.arange(nz)[:, None]
    top = int(round(top_skip_mm / pz))
    out: dict = {"bone_fraction": float(cols.size / nx)}
    # Tejido blando para el speckle: entre la piel y 1 mm por encima del hueso (sin hueso: toda la columna)
    limit = np.where(np.isfinite(surface), surface - 1.0 / pz, nz)
    soft = (rows >= top) & (rows < limit[None, :])
    out.update(speckle_stats(g, soft, pixel_mm, dynamic_range_db, patch_mm))
    m, s, sk, ku = _moments(g.ravel())
    out.update(gray_mean=m, gray_std=s, gray_skew=sk, gray_kurt=ku, frac_floor=float(np.mean(g <= 0.02)),
               frac_sat=float(np.mean(g >= 0.98)), deep_g=float(np.median(g[-max(nz // 10, 1):])))
    keys = ("surface_depth_mm", "bone_g", "soft_g", "bone_contrast_g", "bone_contrast_db", "bone_thickness_mm",
            "shadow_g", "shadow_contrast_g", "shadow_contrast_db", "shadow_floor_frac")
    out.update({k: np.nan for k in keys})
    if cols.size >= max(5, int(0.05 * nx)):
        gs = _gauss_blur(g, max(0.1 / pz, 0.5))
        win = max(int(round(0.3 / pz)), 1)
        peak_rows, peaks, softs, shadows, widths, floors = [], [], [], [], [], []
        for c in cols:
            r0 = int(surface[c])
            lo, hi = max(r0 - win, 0), min(r0 + win + 1, nz)
            r = lo + int(np.argmax(g[lo:hi, c]))
            peak_rows.append(r)
            peaks.append(g[r, c])
            s0, s1 = r - int(round(soft_band_mm[0] / pz)), r - int(round(soft_band_mm[1] / pz))
            s0 = max(s0, top)
            if s1 > s0:
                softs.append(np.median(g[s0:s1, c]))
            h0, h1 = r + int(round(shadow_band_mm[0] / pz)), r + int(round(shadow_band_mm[1] / pz))
            if h1 <= nz:
                shadows.append(np.median(g[h0:h1, c]))
                floors.append(np.mean(g[h0:h1, c] <= 0.02))
            # Espesor: anchura a −6 dB (mitad de amplitud) del eco cortical en la columna suavizada
            prof = 10.0 ** (gray_to_db(gs[:, c], dynamic_range_db) / 20.0)
            rr = lo + int(np.argmax(prof[lo:hi]))
            widths.append(_fwhm(prof, rr) * pz)
        bone, soft_g = float(np.median(peaks)), float(np.median(softs)) if softs else np.nan
        shadow = float(np.median(shadows)) if shadows else np.nan
        out.update(surface_depth_mm=float(np.median(peak_rows)) * pz, bone_g=bone, soft_g=soft_g,
                   bone_contrast_g=bone - soft_g, bone_contrast_db=(bone - soft_g) * dynamic_range_db,
                   bone_thickness_mm=float(np.median(widths)), shadow_g=shadow, shadow_contrast_g=shadow - soft_g,
                   shadow_contrast_db=(shadow - soft_g) * dynamic_range_db,
                   shadow_floor_frac=float(np.mean(floors)) if floors else np.nan)
    if wavelength_mm:
        for k in ("grain_axial_mm", "grain_lateral_mm", "bone_thickness_mm"):
            out[k.replace("_mm", "_lambda")] = out[k] / wavelength_mm
    return out


def summarize(rows: Sequence[dict], keys: Sequence[str] | None = None) -> dict:
    """Mediana, p10 y p90 de cada métrica sobre un conjunto de imágenes (ignora NaN)."""
    keys = keys or [k for k in rows[0] if isinstance(rows[0][k], (int, float, np.floating))]
    out = {}
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in rows], float)
        v = v[np.isfinite(v)]
        out[k] = ({"median": float(np.median(v)), "p10": float(np.quantile(v, 0.1)), "p90": float(np.quantile(v, 0.9)),
                   "n": int(v.size)} if v.size else {"median": np.nan, "p10": np.nan, "p90": np.nan, "n": 0})
    return out


def _sqrtm_psd(a: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (a + a.T))
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T


def frechet_distance(a: np.ndarray, b: np.ndarray, standardize: bool = True) -> float:
    """Distancia de Fréchet entre gaussianas ajustadas a dos conjuntos de vectores ``(n, d)``.

    ``‖μa − μb‖² + tr(Σa + Σb − 2 (Σa^½ Σb Σa^½)^½)``. Con ``standardize`` cada métrica se divide por
    la desviación típica del conjunto unido (si no, dominan las de mayor escala). 0 = mismas medias y covarianzas.
    """
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    if standardize:
        s = np.vstack([a, b]).std(axis=0)
        s[s == 0] = 1.0
        a, b = a / s, b / s
    mu = a.mean(0) - b.mean(0)
    ca, cb = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    ra = _sqrtm_psd(ca)
    cross = _sqrtm_psd(ra @ cb @ ra)
    return float(mu @ mu + np.trace(ca + cb - 2.0 * cross))


def feature_matrix(rows: Sequence[dict], keys: Sequence[str] = FD_KEYS) -> np.ndarray:
    """Matriz ``(n, len(keys))`` de métricas; quita las filas con algún NaN."""
    m = np.array([[r.get(k, np.nan) for k in keys] for r in rows], float)
    return m[np.isfinite(m).all(axis=1)]
