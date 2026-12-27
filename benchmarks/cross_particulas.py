"""Comparación cruzada del transporte de partículas (``wavesim.particles``) con Geant4.

Uso (desde la raíz del repositorio):

    # 1) Comparar con las referencias guardadas en benchmarks/data/cross_particulas/ (no hace falta Geant4):
    python benchmarks/cross_particulas.py                       # todos los casos, ~2 min con 4 hilos
    python benchmarks/cross_particulas.py --cases e10 p150 --histories 2e5

    # 2) Regenerar las referencias (Geant4 11 instalado, por ejemplo con conda-forge; ~20 min):
    cmake -S benchmarks/geant4 -B build_g4 && cmake --build build_g4
    python benchmarks/cross_particulas.py --regen build_g4/laminas

Cada caso es un haz de lápiz sobre láminas anchas y se compara la energía que queda en cada lámina y a qué distancia
del eje. Las composiciones, densidades y energías de excitación son las de ``wavesim`` en los dos programas. Geant4 usa
``G4EmStandardPhysics_option4`` (electrones y fotones) y ``QGSP_BIC_EMZ`` (protones).
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wavesim.core.parallel import map_threads
from wavesim.particles import Precision, _transport as tr
from wavesim.particles.atoms import composition, compound
from wavesim.particles.tables import build_tables

DATA = Path(__file__).resolve().parent / "data" / "cross_particulas"
KINDS = {"gamma": tr.PHOTON, "e-": tr.ELECTRON, "e+": tr.POSITRON, "proton": tr.PROTON}
FAR = 100.0  # cm que se añaden a cada lado de la zona medida: las láminas de Geant4 tienen 1 m a cada lado del eje


@dataclass(frozen=True)
class Case:
    """``layers``: ``(tejido, espesor en cm, láminas)``; ``nx`` columnas de ``dx`` cm alrededor del eje."""

    particle: str
    energy: float
    reference: float  # historias de Geant4
    histories: float
    nx: int
    dx: float
    layers: tuple[tuple[str, float, int], ...]


CASES = {
    "e1": Case("e-", 1.0, 3e5, 4e5, 201, 0.004, (("water", 0.5, 25),)),
    "e10": Case("e-", 10.0, 2e5, 2e5, 201, 0.03, (("water", 6, 30),)),
    "e15": Case("e-", 15.0, 1.5e5, 1.5e5, 201, 0.05,
                (("water", 2, 10), ("cortical_bone", 1, 5), ("lung", 6, 30), ("water", 3, 15))),
    "pos5": Case("e+", 5.0, 2e5, 2e5, 201, 0.015, (("water", 3, 30),)),
    "g006": Case("gamma", 0.06, 4e6, 4e6, 81, 0.5, (("water", 4, 8), ("cortical_bone", 2, 4), ("water", 6, 12))),
    "g01": Case("gamma", 0.1, 3e6, 4e6, 81, 0.5, (("water", 20, 40),)),
    "g125": Case("gamma", 1.25, 2e6, 2e6, 81, 0.5, (("water", 10, 20), ("lung", 10, 20), ("water", 10, 20))),
    "g6": Case("gamma", 6.0, 2e6, 2e6, 81, 0.5, (("water", 30, 60),)),
    "p70": Case("proton", 70.0, 6e4, 6e4, 201, 0.01, (("water", 5, 100),)),
    "p150": Case("proton", 150.0, 4e4, 4e4, 201, 0.03, (("water", 18, 180),)),
    "p150b": Case("proton", 150.0, 4e4, 4e4, 201, 0.03,
                  (("water", 3, 30), ("cortical_bone", 2, 20), ("lung", 10, 100), ("water", 8, 80))),
    "p200": Case("proton", 200.0, 3e4, 3e4, 201, 0.05, (("water", 30, 300),)),
}


def thickness(case: Case) -> float:
    """Espesor de las láminas (cm), el mismo en todo el caso."""
    return case.layers[0][1] / case.layers[0][2]


def reference(name: str) -> tuple[np.ndarray, np.ndarray]:
    """``(energía, escapada)`` de Geant4, en MeV por historia.

    ``energía[lámina, columna]``: la última columna es lo que cae fuera de las ``nx``. ``escapada``: la que se llevan
    fotones, neutrones, protones y lo demás.
    """
    with np.load(DATA / f"{name}.npz") as d:
        return d["energy"].astype(float), d["escaped"]


def simulate(name: str, histories: float | None = None, precision: Precision = Precision(electron_cut=0.05),
             batches: int = 8, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """``(energía, error)`` de wavesim en las mismas celdas."""
    case = CASES[name]
    keys = list(dict.fromkeys(tissue for tissue, _, _ in case.layers))
    tables = build_tables(keys, precision=precision)
    column = np.repeat([keys.index(tissue) for tissue, _, _ in case.layers], [n for *_, n in case.layers])
    margin = int(np.ceil(FAR / case.dx))
    nx = case.nx + 2 * margin
    cells = np.broadcast_to(column.astype(np.uint8)[:, None, None], (column.size, 1, nx)).copy()
    h = np.array([case.dx, 2.0 * FAR, thickness(case)])
    size = h * np.array([nx, 1, column.size])
    each = int((histories or case.histories) / batches)
    particles = np.empty((each, 9))
    particles[:] = [KINDS[case.particle], case.energy, 0.5 * size[0], 0.5 * size[1], -0.1, 0.0, 0.0, 1.0, 1.0]
    cuts = np.array([precision.photon_cut, precision.electron_cut])

    def run(batch: int) -> np.ndarray:
        dose = np.zeros(cells.shape)
        tr.run_batch(particles, seed, batch * each, tables, cells, size, h, dose, cuts)
        inside = dose[:, 0, margin:margin + case.nx]
        return np.hstack([inside, dose[:, 0].sum(axis=1, keepdims=True) - inside.sum(axis=1, keepdims=True)]) / each

    values = np.array(list(map_threads(run, range(batches))))
    return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(batches)


def depth_dose(energy: np.ndarray) -> np.ndarray:
    return energy.sum(axis=1)


def spread(name: str, energy: np.ndarray, percent: float = 80.0) -> np.ndarray:
    """Distancia al eje (en una dirección) que encierra ese tanto por ciento de la energía de cada lámina (cm)."""
    case = CASES[name]
    middle = case.nx // 2
    folded = energy[:, middle:case.nx].copy()
    folded[:, 1:] += energy[:, middle - 1::-1][:, :case.nx - middle - 1]
    inside = np.cumsum(folded, axis=1)
    edges = (np.arange(folded.shape[1]) + 0.5) * case.dx
    return np.array([np.interp(percent / 100.0 * row[-1], row, edges) for row in inside])


def distal(name: str, energy: np.ndarray, level: float = 0.8) -> float:
    """Profundidad (cm) a la que la dosis cae a ``level`` del máximo, pasado el pico."""
    curve = depth_dose(energy)
    top = int(curve.argmax())
    z = (np.arange(curve.size) + 0.5) * thickness(CASES[name])
    return float(np.interp(-level * curve[top], -curve[top:], z[top:]))


def regenerate(program: Path, names: list[str]) -> None:
    program = program.resolve()
    with tempfile.TemporaryDirectory() as folder:
        for tissue in ("cortical_bone", "lung"):
            elements, density = composition(tissue)
            parts = " ".join(f"{e} {w / sum(elements.values()):.6g}" for e, w in elements.items())
            excitation = 1e6 * compound(tissue).excitation
            (Path(folder) / f"{tissue}.mat").write_text(f"{density} {len(elements)}\n{parts}\n{excitation:.4g}\n")
        for name in names:
            case = CASES[name]
            layers = [f"{'G4_WATER' if t == 'water' else t}:{d}:{n}" for t, d, n in case.layers]
            seed = 101 + list(CASES).index(name)
            words = [case.particle, case.energy, int(case.reference), seed, case.nx, case.dx, *layers]
            subprocess.run([program, "salida.txt", *map(str, words)], cwd=folder, check=True, capture_output=True)
            save(name, Path(folder) / "salida.txt")
            print(name, "hecho")


def save(name: str, text: Path) -> None:
    """Guarda la salida de ``laminas`` con cuatro cifras, menos que su ruido."""
    head, _, energy, escaped = text.read_text().strip().split("\n")
    _, slices, columns, _ = head.split()
    values = np.array([f"{float(v):.3e}" for v in energy.split()], np.float32).reshape(int(slices), int(columns))
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / f"{name}.npz", energy=values, escaped=np.array(escaped.split(), float))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--histories", type=float)
    parser.add_argument("--regen", type=Path, metavar="PROGRAMA", help="ejecutable laminas de benchmarks/geant4")
    args = parser.parse_args()
    if args.regen:
        regenerate(args.regen, args.cases)
    print("caso   total (MeV): G4  wavesim    dif. | mayor dif. por lámina (% máx.) | anchura 80 % a media prof. (cm)"
          " | R80 (cm)")
    for name in args.cases:
        theirs, _ = reference(name)
        ours, _ = simulate(name, args.histories)
        a, b = depth_dose(theirs), depth_dose(ours)
        middle = int(0.5 * a.size) if CASES[name].particle != "proton" else int(0.95 * a.argmax())
        widths = [spread(name, e)[middle] for e in (theirs, ours)]
        line = (f"{name:6s} {a.sum():9.4f} {b.sum():9.4f} {100 * (b.sum() / a.sum() - 1):+6.2f} % | "
                f"{100 * np.abs(b - a).max() / a.max():5.2f} (media {100 * np.abs(b - a).mean() / a.max():.2f}) | "
                f"{widths[0]:.4f} {widths[1]:.4f}")
        if CASES[name].particle == "proton":
            line += f" | {distal(name, theirs):.3f} {distal(name, ours):.3f}"
        print(line)


if __name__ == "__main__":
    main()
