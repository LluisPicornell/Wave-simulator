"""Genera ``wavesim/particles/datos/protones.npz``: las reacciones nucleares de los protones con el tejido.

Sólo hace falta para rehacer el archivo. Resume simulaciones propias con Geant4 11 (cascada binaria, ``QGSP_BIC``) de la
primera interacción de protones de 10 a 300 MeV en H, C, O y Ca puros. El programa que las hace está en
``benchmarks/geant4/nuclear.cc``: ``nuclear O16 150 60000 7 O16_150.bin > O16_150.log``. No se copia ningún dato de
Geant4, sólo se ajusta lo que sale.

Uso: ``python -m wavesim.datasets.proton_nuclear carpeta``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..particles.atoms import N_A
from ..particles.protons import DATA_FILE

ENERGIES = (10, 14, 20, 28, 40, 55, 75, 100, 130, 165, 205, 250, 300)  # MeV
ELEMENTS = {"C": (6, 12.011), "O16": (8, 15.995), "Ca": (20, 40.078)}
FLOOR = 1.0  # MeV; los protones más lentos no salen de donde nacen
PROTON, HEAVIER = 1, (4, 5, 6, 7, 8)  # códigos de nuclear.cc


def _cross_sections(folder: Path, element: str, energy: int, mass: float) -> tuple[float, float]:
    """``(elástica, inelástica)`` en cm²: sucesos por camino recorrido en 1 g/cm³."""
    line = next(row for row in (folder / f"{element}_{energy}.log").read_text().splitlines() if row.startswith("RES"))
    words = line.split()
    path = float(words[-1]) * N_A / mass
    return float(words[4]) / path, float(words[6]) / path


def _events(folder: Path, element: str, energy: int) -> tuple[np.ndarray, np.ndarray, int]:
    """``(código, energía, cos θ)`` de cada partícula, si su suceso es inelástico, y cuántos sucesos lo son."""
    rows = np.fromfile(folder / f"{element}_{energy}.bin", np.float32).reshape(-1, 3).astype(float)
    header = rows[:, 0] == -1
    inelastic = rows[header, 1][np.cumsum(header) - 1] == 1
    return rows[~header], inelastic[~header], int((rows[header, 1] == 1).sum())


def _concentration(mean: float) -> float:
    """``a`` tal que la densidad ``exp(a cos θ)`` tiene ese ``cos θ`` medio."""
    a = np.linspace(-60.0, 60.0, 24000)
    return float(np.interp(mean, 1.0 / np.tanh(a) - 1.0 / a, a))


def build(folder: Path) -> None:
    shape = (len(ELEMENTS), len(ENERGIES))
    elastic, inelastic, elastic_angle = np.empty(shape), np.empty(shape), np.empty((*shape, 33))
    hydrogen, number, local = (np.empty(len(ENERGIES)) for _ in range(3))
    share, forward = np.empty((len(ENERGIES), 33)), np.empty((len(ENERGIES), 8))
    for j, energy in enumerate(ENERGIES):
        hydrogen[j] = _cross_sections(folder, "H", energy, 1.008)[0]
        for i, (element, (_, mass)) in enumerate(ELEMENTS.items()):
            elastic[i, j], inelastic[i, j] = _cross_sections(folder, element, energy, mass)
            rows, bad, _ = _events(folder, element, energy)
            sine = np.sqrt(0.5 * (1.0 - rows[~bad & (rows[:, 0] == PROTON), 2]))  # sin(θ/2)
            elastic_angle[i, j] = np.quantile(sine, np.linspace(0.0, 1.0, elastic_angle.shape[2]))
        rows, good, events = _events(folder, "O16", energy)
        rows = rows[good]
        fast = (rows[:, 0] == PROTON) & (rows[:, 1] > FLOOR)
        stopped = np.isin(rows[:, 0], HEAVIER) | ((rows[:, 0] == PROTON) & ~fast)
        number[j], local[j] = fast.sum() / events, rows[stopped, 1].sum() / events / energy
        x, cosine = rows[fast, 1] / energy, rows[fast, 2]
        share[j] = np.quantile(x, np.linspace(0.0, 1.0, share.shape[1]))
        for k in range(forward.shape[1]):  # por octavos de la energía del protón que llega
            inside = np.minimum((x * 8).astype(int), 7) == k
            forward[j, k] = _concentration(cosine[inside].mean()) if inside.sum() > 20 else 0.0
    np.savez_compressed(
        DATA_FILE, energy=np.array(ENERGIES, float), z=np.array([z for z, _ in ELEMENTS.values()]), elastic=elastic,
        inelastic=inelastic, elastic_angle=elastic_angle.astype(np.float32), hydrogen=hydrogen, number=number,
        local=local, share=share.astype(np.float32), forward=forward.astype(np.float32))
    print(f"{DATA_FILE}: {DATA_FILE.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("carpeta", type=Path, help="donde están los .bin y .log de nuclear.cc")
    build(parser.parse_args().carpeta)
