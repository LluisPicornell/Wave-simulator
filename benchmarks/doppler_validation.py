"""Doppler de la ecografía frente a la ecuación Doppler: velocidad medida contra velocidad impuesta.

Uso (desde la raíz; con 4 núcleos y Numba, unos 3 min cada parte):

    python benchmarks/doppler_validation.py --parte angulos
    python benchmarks/doppler_validation.py --parte velocidades
    python benchmarks/doppler_validation.py --parte perfil
    python benchmarks/doppler_validation.py --parte prf
    python benchmarks/doppler_validation.py --parte filtro

Un vaso recto de 3 mm de radio dentro de músculo, que cruza el corte inclinado respecto al eje del haz, a 5 MHz con
celdas de λ/8 y una tanda de doce ondas planas. Lo que se mide es la componente de la velocidad a lo largo del haz,
``v cos θ``, con θ el ángulo entre el haz y la sangre: 0° es de frente a la sonda y 180°, de espaldas. Por encima de la
velocidad de Nyquist, ``c prf / (4 f0)``, la medida se envuelve en el intervalo ``±`` Nyquist, y la tabla la compara con
esa cuenta. Los resultados están en ``docs/validacion/doppler.md``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wavesim.core.grid import Grid2D  # noqa: E402
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom  # noqa: E402
from wavesim.ultrasound.doppler import BloodFlow, doppler_scan, gate_spectrum  # noqa: E402

F0, C0 = 5e6, 1540.0


def measure(angle: float, speed: float, prf: float = 4e3, profile: str = "tapon", shots: int = 12, order: int = 1,
            nx: int = 320, nz: int = 360) -> dict:
    """Simula la tanda sobre un vaso recto a ``angle`` grados del haz y devuelve lo que mide el Doppler."""
    g = Grid2D(nx, nz, C0 / F0 / 8)
    labels = np.full((nz, nx), TISSUE_INDEX["muscle"], np.uint8)
    z, x = np.meshgrid(g.z, g.x, indexing="ij")
    rad = np.deg2rad(angle)
    way = (float(np.sin(rad)), float(np.cos(rad)))
    middle = (0.5 * (g.x[0] + g.x[-1]), 0.5 * (g.z[0] + g.z[-1]))
    labels[np.abs((x - middle[0]) * way[1] - (z - middle[1]) * way[0]) <= 3e-3] = TISSUE_INDEX["blood"]
    noise = np.random.default_rng(7).standard_normal((nz, nx)).astype(np.float32)
    image = doppler_scan(Phantom(g, labels, heterogeneity=noise), BloodFlow(speed, way, profile=profile), f0=F0,
                         prf=prf, ensemble=shots, order=order, keep_frames=True, max_depth=0.9 * nz * g.dx)
    zz, xx = np.meshgrid(image.z, image.x, indexing="ij")
    seen = np.abs((xx - middle[0]) * way[1] - (zz - middle[1]) * way[0])
    inside, quiet = seen <= 2e-3, seen > 3.2e-3
    speeds, spectrum = gate_spectrum(image, inside)
    axial = -speed * way[1]  # positiva, hacia la sonda
    wrapped = axial - 2 * image.nyquist * np.round(axial / (2 * image.nyquist))
    return {"axial": axial, "wrapped": wrapped, "median": float(np.median(image.velocity[inside])),
            "top": float(np.percentile(np.abs(image.velocity[inside]), 90)) * np.sign(wrapped or 1.0),
            "peak": float(speeds[np.argmax(spectrum)]), "nyquist": image.nyquist,
            "contrast_db": 10 * np.log10(np.median(image.power[inside]) / np.median(image.power[quiet]))}


def table(head: list[str], rows: list[list[str]]) -> None:
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main() -> None:
    parts = ("angulos", "velocidades", "perfil", "prf", "filtro")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parte", choices=parts, default="angulos")
    args = ap.parse_args()
    if args.parte == "angulos":
        rows = []
        for angle in (0, 30, 60, 90, 120, 150, 180):
            r = measure(angle, 0.2)
            rows.append([f"{angle}°", f"{r['axial']:+.3f}", f"{r['median']:+.3f}", f"{r['peak']:+.3f}",
                         f"{r['contrast_db']:.0f} dB"])
        table(["Ángulo", "Axial (m/s)", "Mediana medida", "Pico del espectro", "Contraste con el tejido"], rows)
    elif args.parte == "velocidades":
        rows = [[f"{v:.2f}", f"{(r := measure(60, v))['axial']:+.3f}", f"{r['median']:+.3f}"]
                for v in (0.05, 0.1, 0.2, 0.4, 0.6)]
        table(["Velocidad del vaso (m/s)", "Axial (m/s)", "Mediana medida"], rows)
    elif args.parte == "perfil":
        rows = [[name, f"{(r := measure(60, 0.4, profile=key))['median']:+.3f}", f"{r['top']:+.3f}"]
                for name, key in (("tapón", "tapon"), ("Poiseuille", "poiseuille"))]
        table(["Perfil", "Mediana medida", "Percentil 90"], rows)
    elif args.parte == "prf":
        rows = [[f"{prf / 1e3:.0f}", f"{(r := measure(30, 0.8, prf=prf))['nyquist']:.3f}", f"{r['wrapped']:+.3f}",
                 f"{r['median']:+.3f}"] for prf in (2e3, 4e3, 8e3, 16e3)]
        table(["prf (kHz)", "Nyquist (m/s)", "Esperada con la vuelta", "Medida"], rows)
    else:
        rows = []
        for order, shots in ((0, 8), (1, 8), (1, 16), (2, 16), (3, 8), (3, 12)):
            small = {"nx": 200, "nz": 240, "order": order, "shots": shots}
            flat = measure(90, 0.3, **small)["median"]
            slant = measure(60, 0.3, **small)["median"] if order < 3 else None
            rows.append([str(order), str(shots), f"{flat:+.3f}", "—" if slant is None else f"{slant:+.3f}"])
        table(["Grado", "Emisiones", "Medida a 90°", "Medida a 60°"], rows)


if __name__ == "__main__":
    main()
