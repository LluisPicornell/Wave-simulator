"""Resistencia de la mano al pie a 50 kHz del cuerpo entero, frente a lo medido en personas.

Uso: python benchmarks/bioimpedancia3d.py [celda en mm ...]        # por defecto 6 y 4; con 3 hacen falta unos 6 GB

Los cuatro electrodos van donde manda la técnica: la corriente entra por el dorso de la mano y sale por el del pie, y la
tensión se mide en la muñeca, a la altura de la cabeza del cúbito, y en el tobillo, entre los maléolos.

La resistencia depende del grosor de los miembros, así que además de dividirla por la altura se multiplica por una
sección media sacada de los perímetros (Buffa et al., PLoS ONE 8, 2013, e58533): ``R·A/L`` con ``L`` 1.1 veces la altura
y ``A`` un 45 % la del brazo, un 45 % la del gemelo y un 10 % la de la cintura.
"""

import sys

import numpy as np

from wavesim.lang.session import Session
from wavesim.phantoms.body3d import body_phantom, limb_cells

SCENE = """cuerpo_3d persona { region: cuerpo }
impedancia_3d medida { cuerpo: persona, frecuencia: 50 kHz, corriente: 0.8 mA
  electrodo { punto: [815, -270, 80] mm }
  electrodo { punto: [40, -90, 100] mm }
  electrodo { punto: [888, -260, 80] mm }
  electrodo { punto: [76, -90, 100] mm } }"""
VARIANTS = {"": "", "sin fibras en el músculo": "\n fibras: falso", "con la piel seca": "\n piel: seca"}


def resistance(session: Session, cell: int, options: str) -> complex:
    session.run_line(f"impedancia_3d q = medida con {{ resolucion: {cell} mm {options} }}")
    session.run_line("q.impedancia")
    u = session.names["q"].data["u"]
    return complex(u[2] - u[3]) / 0.8e-3


def girth(section: np.ndarray, dx: float) -> float:
    """Perímetro (m) de una cinta métrica, el del contorno convexo: ``pi`` por la anchura media (Cauchy)."""
    points = np.argwhere(section) * dx
    turns = np.linspace(0, np.pi, 180, endpoint=False)
    return np.pi * np.mean([np.ptp(points @ (np.cos(t), np.sin(t))) + dx for t in turns])


def main(cells: list[int]) -> None:
    body = body_phantom()
    g, solid = body.grid, ~body.organ_mask("outside")
    limbs, left = limb_cells(g, solid), (g.y > 0)[None, :, None]
    along = np.flatnonzero(solid.any(axis=(0, 1)))
    height = (along[-1] - along[0] + 1) * g.dx

    def around(mask: np.ndarray, low: float, high: float) -> list[float]:
        return [girth(mask[:, :, i], g.dx) for i in np.flatnonzero((g.x >= low) & (g.x <= high))]

    arm = around(limbs & left & (g.y > 0.12)[None, :, None], 1.27, 1.272)[0]
    calf, waist = max(around(solid & left, 0.25, 0.40)), min(around(solid & ~limbs, 1.00, 1.16))
    area = (0.45 * arm**2 + 0.45 * calf**2 + 0.10 * waist**2) / (4 * np.pi)
    print(f"altura {height:.3f} m; brazo {100 * arm:.1f}, gemelo {100 * calf:.1f} y cintura {100 * waist:.1f} cm")
    session = Session(".")
    session.run(SCENE)
    for name, options in VARIANTS.items():
        for cell in cells:
            z = resistance(session, cell, options)
            print(f"{cell} mm {name}: R = {z.real:.0f} ohm, Xc = {-z.imag:.1f} ohm, R/H = {z.real / height:.0f}, "
                  f"Xc/H = {-z.imag / height:.0f} ohm/m, R·A/L = {100 * z.real * area / (1.1 * height):.0f} ohm·cm",
                  flush=True)


if __name__ == "__main__":
    main([int(c) for c in sys.argv[1:]] or [6, 4])
