"""Eco de la cortical frente al ángulo de incidencia y en la metáfisis del niño.

Uso (desde la raíz del repositorio):

    NUMBA_NUM_THREADS=2 python benchmarks/metaphysis_echo.py      # 10 simulaciones

¿Es físico que el eco de la cortical se apague en la metáfisis ensanchada del niño? Dos medidas con la ecografía
del generador (3 MHz, ondas planas (-8, 0, 8)°, modo realista, sin ruido):

1. Inclinación: tibia de adulto (cuerpo normal, anatomía fija) con el hueso inclinado 0-25° (``bone_tilt_deg``).
   Eco = máximo de la envolvente lineal (dB, sin normalizar a la imagen) en una franja de ±1.5 mm
   alrededor de la superficie del hueso en las columnas de |x| < 3 mm, relativo al hueso horizontal.
2. Metáfisis: niña de 7 años (radio distal) y la misma sin ensanchamiento (``flare = 0``) y sin
   adelgazamiento de la cortical (``metaphysis_thinning = 0``): eco de la superficie del hueso columna a columna
   frente a la pendiente local del periostio.

La reflexión en una superficie lisa es especular: si la superficie se inclina θ, el eco sale desviado 2θ y sólo una
parte de la apertura lo recibe; con superficies rugosas a la escala de la longitud de onda queda una parte difusa
que decae despacio con el ángulo.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _visibilidad as _vis  # noqa: E402
from wavesim.datasets.generate import auto_depth  # noqa: E402
from wavesim.phantoms import longitudinal_limb, random_limb_spec  # noqa: E402
from wavesim.phantoms.pediatric import pediatric_spec  # noqa: E402

WIDTH = 24e-3


def surface_echo(spec, seed: int = 11):
    """Eco del periostio cercano por columna: máximo de la envolvente lineal (dB, sin normalizar).

    Devuelve (x, eco_dB, profundidad del periostio) en las columnas de la imagen. La profundidad del periostio
    sale de las etiquetas del fantoma (primera celda de hueso cortical o trabecular bajo las partes blandas).
    """
    from wavesim.phantoms.phantom import TISSUE_INDEX

    ph = longitudinal_limb(spec, None, width=WIDTH, depth=auto_depth(spec), dx=_vis.SP.dx, seed=seed,
                           realism="realista")
    sc, _, _, _ = _vis.scan(ph)
    img = sc.image
    env = img.envelope
    g = ph.grid
    bone = np.isin(ph.labels, [TISSUE_INDEX[k] for k in ("cortical_bone", "trabecular_bone", "physis",
                                                         "epiphyseal_cartilage")])
    top_idx = np.argmax(bone, axis=0)
    top = g.z[top_idx]
    # La imagen usa la profundidad aparente (c = 1540 m/s); las partes blandas tienen c ≈ 1450-1600: la
    # diferencia es < 0.3 mm a esta profundidad, dentro de la franja de ±1.5 mm.
    surf = np.interp(img.x, g.x, top)
    echo = np.full(img.x.size, -np.inf)
    for i in range(img.x.size):
        band = np.abs(img.z - surf[i]) <= 1.5e-3
        if band.any():
            echo[i] = 20 * np.log10(env[band, i].max() + 1e-30)
    return img.x, echo, surf


def tilt_study() -> None:
    spec = random_limb_spec(np.random.default_rng(5), "tibia", body="normal")
    ref = None
    print("| inclinación (°) | eco en |x| < 3 mm (dB, relativo a 0°) |")
    print("|---|---|")
    for tilt in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0):
        x, echo, _ = surface_echo(replace(spec, bone_tilt_deg=tilt))
        v = float(np.median(echo[np.abs(x) < 3e-3]))
        ref = v if ref is None else ref
        print(f"| {tilt:.0f} | {v - ref:+.1f} |", flush=True)


def metaphysis_study() -> None:
    base = pediatric_spec("radio_distal_pediatrico", 7.0, "F", physis_position=3e-3)
    variants = {"niña de 7 años": base,
                "sin ensanchamiento": replace(base, physis=replace(base.physis, flare=0.0)),
                "sin adelgazamiento": replace(base, physis=replace(base.physis, metaphysis_thinning=0.0))}
    out = {}
    for name, spec in variants.items():
        x, echo, surf = surface_echo(spec)
        slope = np.degrees(np.arctan(np.gradient(surf, x)))
        out[name] = (x, echo, slope)
    x, e0, s0 = out["niña de 7 años"]
    p = base.physis.position
    ref = float(np.median(e0[x < p - 9e-3]))  # diáfisis
    print("\n| tramo (distancia a la fisis) | pendiente (°) | eco (dB) | sin ensanchamiento | sin adelgazamiento |")
    print("|---|---|---|---|---|")
    for lo, hi in ((9, 14), (6, 9), (3, 6), (1.5, 3)):
        sel = (x >= p - hi * 1e-3) & (x < p - lo * 1e-3)
        if not sel.any():
            continue
        row = [f"{np.median(np.abs(s0[sel])):.1f}", f"{np.median(e0[sel]) - ref:+.1f}"]
        for name in ("sin ensanchamiento", "sin adelgazamiento"):
            xv, ev, _ = out[name]
            row.append(f"{np.median(ev[(xv >= p - hi * 1e-3) & (xv < p - lo * 1e-3)]) - ref:+.1f}")
        print(f"| {lo:g}-{hi:g} mm | " + " | ".join(row) + " |", flush=True)


if __name__ == "__main__":
    tilt_study()
    metaphysis_study()
