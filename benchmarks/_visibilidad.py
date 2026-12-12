"""Utilidades comunes de los benchmarks de visibilidad en ecografía frente a un gemelo sano.

Una simulación por fantoma (ecógrafo por defecto del generador: 3 MHz, ondas planas (-8, 0, 8)°) da dos imágenes:

- **sin ruido**: ``postprocess_bmode`` con el ecógrafo por defecto (la medida de siempre);
- **con ruido**: el ruido de canal calibrado (``scanner.noisy_envelope``) y el posprocesado de un ecógrafo
  aleatorio (``scanner.sample_scanner``: margen de ruido 4-20 dB sobre el suelo del rango dinámico, ganancia,
  rango dinámico, gamma, suavizado y realce de bordes). La adquisición (frecuencia, ángulos, apertura, TGC) es la
  del ecógrafo por defecto, para no repetir la simulación; el fantoma con el caso y su gemelo comparten ecógrafo y
  llevan **realizaciones de ruido independientes** (como dos exploraciones distintas).

Medidas (dB, sobre imágenes en dB):

- ``delta_roi``: RMS de |a − b| en la ROI de la máscara (±2 mm en x, ±1.5 mm en z) menos el RMS fuera (la de
  ``docs/dataset.md``).
- ``delta_win``: el máximo, sobre todas las ventanas de 4 × 3 mm de la imagen, del RMS de |a − b| dentro de la
  ventana menos el RMS fuera. No usa la máscara: encuentra el cambio local más fuerte esté donde esté (p. ej. la
  epífisis desplazada de un Salter-Harris, que cambia la imagen lejos del trazo). Un cambio global (todo el hueso
  arqueado) sigue dando poco.
- ``reg``: medida por ventanas **compensando desplazamientos**: en cada ventana de 4 × 3 mm, el menor RMS de
  |a − b| desplazando el gemelo hasta ±1 mm en x y ±2 mm en z; la medida es el máximo de ese residuo menos su
  mediana sobre las ventanas. Un desplazamiento rígido (el arco de una deformación plástica, una epífisis que se
  mueve entera) se compensa y no cuenta; lo que no se explica con un desplazamiento (el escalón entre metáfisis y
  epífisis de un Salter-Harris, una grieta, un bulto) sí.
- ``null_*``: las mismas medidas entre dos imágenes con ruido del gemelo sano (sólo cambia el ruido): el suelo
  de las medidas con ruido.

Los resultados se escriben en JSONL (una línea por caso) y se reanudan: un caso ya escrito no se repite.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from wavesim.datasets.generate import _apparent_mask
from wavesim.datasets.scanner import ScannerParams, noisy_envelope, postprocess_bmode, sample_scanner
from wavesim.ultrasound import simulate_bmode
from wavesim.ultrasound.scan import default_array

SP = ScannerParams()
THRESHOLD_DB = 4.0
WIN_MM = (4.0, 3.0)  # (x, z) de la ventana de ``delta_win``


def scan(ph):
    """Simulación del ecógrafo por defecto: (scan, imagen sin ruido, máscara de fractura, máscara de imitador)."""
    array = default_array(ph, SP.f0, c0=SP.c0, fill=SP.fill)
    sc = simulate_bmode(ph, SP.f0, array=array, angles=SP.angles, c0=SP.c0, bf_c0=SP.bf_c0, pixel=SP.pixel,
                        tgc_db_per_cm=SP.tgc_db_per_cm)
    img = sc.image
    mask = _apparent_mask(ph, img, sc.array.z, SP.bf_c0).astype(bool)
    mm = None
    if "mimic" in ph.masks:
        mm = _apparent_mask(ph, img, sc.array.z, SP.bf_c0, ph.masks["mimic"]).astype(bool)
    return sc, postprocess_bmode(img.envelope, SP), mask, mm


def noise_scanner(seed: int) -> ScannerParams:
    """Ecógrafo aleatorio del dataset con la adquisición del ecógrafo por defecto (ver el docstring)."""
    sp = sample_scanner(np.random.default_rng(seed))
    return replace(sp, f0=SP.f0, angles=SP.angles, c0=SP.c0, bf_c0=SP.bf_c0, fill=SP.fill, depth_extra=0.0,
                   tgc_db_per_cm=SP.tgc_db_per_cm)


def noisy(sc, sp: ScannerParams, seed: int) -> np.ndarray:
    """Imagen en dB con el ruido de canal calibrado y el posprocesado de ``sp``."""
    return postprocess_bmode(noisy_envelope(sc, sp, np.random.default_rng(seed))["envelope"], sp)


def _roi(mask: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray | None:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    xi = (x >= x[cols.min()] - 2e-3) & (x <= x[cols.max()] + 2e-3)
    zi = (z >= z[rows.min()] - 1.5e-3) & (z <= z[rows.max()] + 1.5e-3)
    return zi[:, None] & xi[None, :]


def delta_roi(a: np.ndarray, b: np.ndarray, mask: np.ndarray, x: np.ndarray, z: np.ndarray) -> float:
    """RMS de |a − b| (dB) en la ROI de ``mask`` menos el RMS fuera de ella (NaN sin máscara)."""
    roi = _roi(mask, x, z)
    if roi is None or roi.all():
        return float("nan")
    d = np.abs(a - b)
    return float(np.sqrt(np.mean(d[roi] ** 2)) - np.sqrt(np.mean(d[~roi] ** 2)))


def delta_win(a: np.ndarray, b: np.ndarray, x: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """Máximo sobre las ventanas de ``WIN_MM`` de (RMS dentro − RMS fuera) de |a − b|; y el centro (x, z) en m."""
    d2 = (a - b) ** 2
    nx = max(int(round(WIN_MM[0] * 1e-3 / (x[1] - x[0]))), 1)
    nz = max(int(round(WIN_MM[1] * 1e-3 / (z[1] - z[0]))), 1)
    c = np.zeros((d2.shape[0] + 1, d2.shape[1] + 1))
    c[1:, 1:] = d2.cumsum(0).cumsum(1)
    # max(·, 0): la resta de sumas acumuladas deja ceros como −1e-12 donde las imágenes son iguales
    s = np.maximum(c[nz:, nx:] - c[:-nz, nx:] - c[nz:, :-nx] + c[:-nz, :-nx], 0.0)
    n_in, n_all, total = nz * nx, d2.size, c[-1, -1]
    val = np.sqrt(s / n_in) - np.sqrt(np.maximum(total - s, 0.0) / (n_all - n_in))
    j, i = np.unravel_index(int(np.argmax(val)), val.shape)
    return float(val[j, i]), float(x[i + nx // 2]), float(z[j + nz // 2])


SHIFT_MM = (1.0, 2.0)  # (x, z) máximos de ``delta_reg``


def _box(d2: np.ndarray, nz: int, nx: int) -> np.ndarray:
    c = np.zeros((d2.shape[0] + 1, d2.shape[1] + 1))
    c[1:, 1:] = d2.cumsum(0).cumsum(1)
    return np.maximum(c[nz:, nx:] - c[:-nz, nx:] - c[nz:, :-nx] + c[:-nz, :-nx], 0.0) / (nz * nx)


def delta_reg(a: np.ndarray, b: np.ndarray, x: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """Residuo por ventanas con el gemelo desplazado (ver el docstring del módulo); y el centro (x, z) en m."""
    px, pz = x[1] - x[0], z[1] - z[0]
    sx, sz = int(round(SHIFT_MM[0] * 1e-3 / px)), int(round(SHIFT_MM[1] * 1e-3 / pz))
    nx = max(int(round(WIN_MM[0] * 1e-3 / px)), 1)
    nz = max(int(round(WIN_MM[1] * 1e-3 / pz)), 1)
    core = a[sz:a.shape[0] - sz, sx:a.shape[1] - sx]
    best = None
    for dz in range(-sz, sz + 1):
        for dx in range(-sx, sx + 1):
            sh = b[sz + dz:b.shape[0] - sz + dz, sx + dx:b.shape[1] - sx + dx]
            m = _box((core - sh) ** 2, nz, nx)
            best = m if best is None else np.minimum(best, m)
    r = np.sqrt(best)
    j, i = np.unravel_index(int(np.argmax(r)), r.shape)
    return float(r[j, i] - np.median(r)), float(x[sx + i + nx // 2]), float(z[sz + j + nz // 2])


def metrics(img_c, img_t, nc, nt, nt2, mask, x, z) -> dict:
    """Todas las medidas a partir de las imágenes (sin ruido: ``img_*``; con ruido: ``nc``, ``nt``, ``nt2``)."""
    return {"roi": delta_roi(img_c, img_t, mask, x, z), "win": delta_win(img_c, img_t, x, z)[0],
            "reg": delta_reg(img_c, img_t, x, z)[0],
            "roi_ruido": delta_roi(nc, nt, mask, x, z), "win_ruido": delta_win(nc, nt, x, z)[0],
            "reg_ruido": delta_reg(nc, nt, x, z)[0],
            "null_roi": delta_roi(nt2, nt, mask, x, z), "null_win": delta_win(nt2, nt, x, z)[0],
            "null_reg": delta_reg(nt2, nt, x, z)[0]}


#: Carpeta de las imágenes de cada caso (para recalcular las medidas sin simular); ``None`` = no se guardan.
CACHE: Path | None = None


def measures(case, twin, mask, x, z, sp_noise: ScannerParams, seed: int, key: str | None = None) -> dict:
    """Medidas sin ruido y con ruido de un caso frente a su gemelo (``case``/``twin`` = (scan, imagen)).

    Con ``CACHE`` y ``key``, guarda las imágenes en ``CACHE/<key>.npz``.
    """
    sc_c, img_c = case
    sc_t, img_t = twin
    nc, nt, nt2 = noisy(sc_c, sp_noise, seed), noisy(sc_t, sp_noise, seed + 1), noisy(sc_t, sp_noise, seed + 2)
    if CACHE is not None and key is not None:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE / f"{key}.npz", img_c=img_c.astype(np.float32), img_t=img_t.astype(np.float32),
                            nc=nc.astype(np.float32), nt=nt.astype(np.float32), nt2=nt2.astype(np.float32),
                            mask=mask, x=x, z=z)
    return {**metrics(img_c, img_t, nc, nt, nt2, mask, x, z), "margen_ruido_db": sp_noise.noise_margin_db,
            "rango_db": sp_noise.dynamic_range_db}


def cache_key(bloque: str, caso: str, k: int) -> str:
    return "".join(c if c.isalnum() else "_" for c in f"{bloque}_{caso}_{k}")


def recompute(rows: list[dict]) -> list[dict]:
    """Recalcula las medidas de las filas cuyas imágenes están en ``CACHE`` (sin simular)."""
    out = []
    for r in rows:
        f = CACHE / f"{cache_key(r['bloque'], r['caso'], r['k'])}.npz" if CACHE is not None else None
        if f is not None and f.exists():
            with np.load(f) as d:
                r = {**r, **metrics(d["img_c"], d["img_t"], d["nc"], d["nt"], d["nt2"], d["mask"], d["x"], d["z"])}
        out.append(r)
    return out


class Results:
    """Resultados en JSONL, reanudables por clave ``(bloque, caso, k)``."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = []
        if self.path.exists():
            self.rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]
        self.done = {(r["bloque"], r["caso"], r["k"]) for r in self.rows}

    def has(self, bloque: str, caso: str, k: int) -> bool:
        return (bloque, caso, k) in self.done

    def add(self, row: dict) -> None:
        row = json.loads(json.dumps(row, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows.append(row)
        self.done.add((row["bloque"], row["caso"], row["k"]))
        print(json.dumps(row, ensure_ascii=False), flush=True)


def summarize(rows: list[dict], bloque: str) -> list[str]:
    """Tabla Markdown por caso: medias y rangos de las medidas y acuerdo del criterio con Δ ≥ 4 dB."""
    rows = [r for r in rows if r["bloque"] == bloque]
    cases = list(dict.fromkeys(r["caso"] for r in rows))
    out = ["| caso | n | Δ ROI sin ruido | Δ ROI con ruido | Δ ventana sin ruido | Δ registrado sin ruido | "
           "Δ registrado con ruido | suelo con ruido (ROI / registrado) | ≥ 4 dB (ROI / reg. sin ruido / "
           "reg. con ruido) | criterio (visibles) |",
           "|---|---|---|---|---|---|---|---|---|---|"]

    def count(rc, keys):
        v = [max(r[q] if r[q] is not None and np.isfinite(r[q]) else -np.inf for q in keys) for r in rc]
        return sum(x >= THRESHOLD_DB for x in v)

    def fmt(v):
        v = np.array([q for q in v if q is not None and np.isfinite(q)])
        if v.size == 0:
            return "—"
        return f"{v.mean():.1f} ({v.min():.1f} a {v.max():.1f})"

    for c in cases:
        rc = [r for r in rows if r["caso"] == c]
        vis = [r.get("criterio") for r in rc]
        crit = "—" if all(v is None for v in vis) else f"{sum(bool(v) for v in vis)}/{len(vis)}"
        out.append(f"| {c} | {len(rc)} | {fmt(r['roi'] for r in rc)} | {fmt(r['roi_ruido'] for r in rc)} | "
                   f"{fmt(r['win'] for r in rc)} | {fmt(r['reg'] for r in rc)} | {fmt(r['reg_ruido'] for r in rc)} | "
                   f"{fmt(r['null_roi'] for r in rc)} / {fmt(r['null_reg'] for r in rc)} | "
                   f"{count(rc, ('roi',))} / {count(rc, ('reg',))} / {count(rc, ('reg_ruido',))} | {crit} |")
    return out


def agreement(rows: list[dict], bloque: str, key: str, threshold: float = THRESHOLD_DB) -> tuple[int, int]:
    """Casos con criterio en los que ``criterio == (medida ≥ umbral)`` (las medidas NaN no cuentan)."""
    ok = tot = 0
    for r in rows:
        if r["bloque"] != bloque or r.get("criterio") is None:
            continue
        v = r[key] if not isinstance(key, tuple) else max(r[q] for q in key)
        if v is None or not np.isfinite(v):
            continue
        tot += 1
        ok += bool(r["criterio"]) == (v >= threshold)
    return ok, tot


def noise_threshold(rows: list[dict], bloque: str, key: str, q: float = 95.0) -> float:
    """Umbral con ruido de la medida ``key`` (``roi_ruido``/``reg_ruido``): el percentil ``q`` de su suelo
    (``null_roi``/``null_reg``, dos exploraciones del gemelo sano) en el bloque.

    Con ruido, un umbral fijo de 4 dB no sirve: el suelo de ``reg`` con ruido va de ~1 a ~4.5 dB según el ecógrafo
    sorteado (margen de ruido, suavizado). El percentil 95 del suelo da ~5 % de falsas detecciones en el gemelo sano.
    """
    null = np.array([r["null_" + key.split("_")[0]] for r in rows if r["bloque"] == bloque], float)
    null = null[np.isfinite(null)]
    return float(np.percentile(null, q)) if null.size else float("nan")


def agreement_lines(rows: list[dict], bloque: str) -> list[str]:
    """Acuerdo del criterio con cada medida: sin ruido con ``THRESHOLD_DB``; con ruido con ``noise_threshold``."""
    out = []
    for key in ("roi", "reg", ("roi", "reg")):
        ok, tot = agreement(rows, bloque, key)
        if tot:
            out.append(f"Acuerdo del criterio con {key} ≥ {THRESHOLD_DB} dB (sin ruido): {ok}/{tot}")
    for key in ("roi_ruido", "reg_ruido"):
        thr = noise_threshold(rows, bloque, key)
        ok, tot = agreement(rows, bloque, key, thr)
        if tot:
            out.append(f"Acuerdo del criterio con {key} ≥ {thr:.1f} dB (p95 del suelo con ruido): {ok}/{tot}")
    return out
