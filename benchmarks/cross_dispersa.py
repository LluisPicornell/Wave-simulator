"""Comparación cruzada de la radiación dispersa con Geant4: haz cónico (``em.cone_scatter``) y 2D (``em.xray_scatter``).

Uso (desde la raíz del repositorio):

    # 1) Comparar con las referencias guardadas en benchmarks/data/cross_dispersa/ (~20 s):
    python benchmarks/cross_dispersa.py

    # 2) Regenerarlas (Geant4 11 instalado; ~3 min):
    cmake -S benchmarks/geant4 -B build_g4 && cmake --build build_g4
    python benchmarks/cross_dispersa.py --regen build_g4/dispersa

    # 3) Bloques estrechos: el código 2D con el largo del cuerpo frente al cono 3D, sin Geant4 (~10 s):
    python benchmarks/cross_dispersa.py --estrecho

Cada caso es un bloque de láminas visto por un foco puntual. Se cuentan los fotones que llegan a cada celda del
detector, los directos por un lado y los dispersados por otro. Las composiciones son las de ``wavesim`` en los dos
programas y Geant4 usa ``G4EmStandardPhysics_option4``. Los bloques de Geant4 son anchos (30 y 72 cm), donde el corte
2D sin fin a lo largo del eje es buena aproximación; lo que pasa en un cuerpo corto lo mide ``--estrecho`` contra el
cono en 3D, que ve el bloque entero.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.em.cone_scatter import ConeScatter, scatter_views
from wavesim.em.conebeam import ConeGeometry
from wavesim.em.fanbeam import FanGeometry
from wavesim.em.xray import monoenergetic
from wavesim.em.xray_scatter import simulate_scatter
from wavesim.particles.atoms import composition
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom

DATA = Path(__file__).resolve().parent / "data" / "cross_dispersa"
DX = 0.5  # cm, celda del bloque en wavesim


@dataclass(frozen=True)
class Case:
    """``layers``: ``(tejido, cm)`` empezando por el lado del foco.

    Lo demás, en cm: el foco a ``sid`` del centro del bloque, que mide ``body`` de lado, y el detector a ``sdd`` del
    foco, de lado ``side`` y con ``cells`` x ``cells`` celdas.
    """

    energy: float  # keV
    layers: tuple[tuple[str, float], ...]
    histories: float = 2e7
    sid: float = 100.0
    sdd: float = 120.0
    side: float = 36.0
    cells: int = 18
    body: float = 30.0


CASES = {
    "agua60": Case(60.0, (("water", 20.0),)),
    "agua100": Case(100.0, (("water", 20.0),)),
    "torax80": Case(80.0, (("muscle", 3.0), ("cortical_bone", 0.5), ("lung", 14.0), ("cortical_bone", 0.5),
                           ("muscle", 3.0))),
    "ancho60": Case(60.0, (("water", 16.0),), body=72.0),
    # casi todo lo que se desvía poco es Rayleigh: 3.6 cm de haz en el centro del bloque
    "fino60": Case(60.0, (("water", 16.0),), 6e7, sid=60.0, sdd=100.0, side=6.0, cells=3, body=72.0),
}
WIDE = ("ancho60", "fino60")


def reference(name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """``(directos, dispersados, historias)`` de Geant4, respecto al haz sin cuerpo."""
    with np.load(DATA / f"{name}.npz") as d:
        return d["direct"].astype(float), d["scattered"].astype(float), float(d["histories"])


def _column(case: Case) -> np.ndarray:
    """Tejido de cada celda, de delante a atrás."""
    return np.repeat([TISSUE_INDEX[t] for t, _ in case.layers],
                     [int(round(d / DX)) for _, d in case.layers]).astype(np.int16)


def simulate(name: str, photons: float = 1e7, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Lo mismo, con el haz cónico de wavesim."""
    case, column = CASES[name], _column(CASES[name])
    n = int(round(case.body / DX))
    labels = np.broadcast_to(column[:, None, None], (column.size, n, n)).copy()
    block = Phantom3D(Grid3D(n, n, column.size, 1e-2 * DX), labels)
    geometry = ConeGeometry(1e-2 * case.sid, 1e-2 * case.sdd, 4 * case.cells, 4 * case.cells,
                            1e-2 * case.side / (4 * case.cells))
    options = ConeScatter(photons, cell=1e-2 * case.side / case.cells, seed=seed)
    direct, scattered = scatter_views(block, 0.0, monoenergetic(case.energy), geometry, options=options)
    return direct[0], scattered[0]


def simulate_2d(name: str, photons: float = 5e6, seed: int = 1, length: float | None = None) -> tuple[float, float]:
    """Directos y dispersados en todo el detector con el código 2D, que sólo distingue columnas.

    ``length`` (cm) es lo que mide el bloque a lo largo del eje; sin ella, el corte se extruye sin fin.
    """
    case, column = CASES[name], _column(CASES[name])
    n = int(round(case.body / DX))
    slab = Phantom(Grid2D(n, column.size, 1e-2 * DX, -0.5e-2 * DX * (n - 1)), np.repeat(column[:, None], n, axis=1))
    fan = FanGeometry(1e-2 * case.sid, 1e-2 * case.sdd, case.cells, 1e-2 * case.side / case.cells, curved=False)
    result = simulate_scatter(slab, 0.0, monoenergetic(case.energy), fan, None, int(photons),
                              1e-2 * case.side * case.sid / case.sdd, seed=seed,
                              object_length=1e-2 * length if length else None)
    return float(result.prim.sum() / result.n_emitted), float(result.scat.sum() / result.n_emitted)


def narrow(photons: float = 2e6) -> None:
    """Bloques de 16 cm de agua y anchura creciente: el 2D con y sin el largo, contra el cono en 3D."""
    print("| ancho del bloque | dispersados: 3D | 2D sin largo | 2D con el largo |\n|---|---|---|---|")
    for body in (40.0, 16.0, 8.0):
        case = Case(60.0, (("water", 16.0),), photons, side=18.0, cells=6, body=body)
        CASES["estrecho"] = case
        reference = simulate("estrecho", photons)[1].mean()
        row = [f"| {body:.0f} cm | {reference:.5f}"]
        for length in (None, body):
            value = simulate_2d("estrecho", photons, length=length)[1]
            row.append(f"{value:.5f} ({100 * (value / reference - 1):+.1f} %)")
        print(" | ".join(row) + " |")


def regenerate(program: Path, names: list[str], parts: int = 4) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    program = program.resolve()
    with tempfile.TemporaryDirectory() as folder:
        for tissue in {t for name in names for t, _ in CASES[name].layers} - {"water"}:
            elements, density = composition(tissue)
            total = sum(elements.values())
            (Path(folder) / f"{tissue}.mat").write_text(
                f"{density} {len(elements)}\n" + " ".join(f"{e} {w / total:.6g}" for e, w in elements.items()))
        for name in names:
            case = CASES[name]
            slabs = [f"{'G4_WATER' if t == 'water' else t}:{d}" for t, d in case.layers]
            setup = [*map(str, (case.sid, case.sdd, case.side, case.cells, case.body)), *slabs]
            runs = [subprocess.Popen(
                [str(program), f"{name}{k}.txt", str(case.energy), str(case.histories / parts), str(k + 1), *setup],
                cwd=folder, stdout=subprocess.DEVNULL) for k in range(parts)]
            if any(r.wait() for r in runs):
                raise RuntimeError(f"Geant4 ha fallado en {name}")
            both = np.mean([np.loadtxt(Path(folder) / f"{name}{k}.txt") for k in range(parts)], axis=0)
            direct, scattered = (both * case.cells**2).reshape(2, case.cells, case.cells).astype(np.float32)
            np.savez_compressed(DATA / f"{name}.npz", direct=direct, scattered=scattered, histories=case.histories)


def rings(image: np.ndarray, edges=(0.0, 4.0, 8.0, 12.0, 16.0)) -> np.ndarray:
    """Media en anillos alrededor del centro de un detector de 18 x 18 celdas de 2 cm (radios en cm)."""
    at = 2.0 * np.arange(18) - 17.0
    r = np.hypot(at[:, None], at)
    return np.array([image[(r >= a) & (r < b)].mean() for a, b in zip(edges, edges[1:])])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--regen", type=Path, help="programa «dispersa» compilado")
    parser.add_argument("--photons", type=float, default=2e7)
    parser.add_argument("--estrecho", action="store_true", help="bloques estrechos: 2D contra el cono 3D, sin Geant4")
    parser.add_argument("names", nargs="*", default=list(CASES), help="casos; por defecto, todos")
    args = parser.parse_args()
    if args.estrecho:
        narrow(min(args.photons, 2e6))
        return
    if args.regen:
        regenerate(args.regen, args.names)
    print("| caso | directos: Geant4 / 3D / 2D | dispersados: Geant4 / 3D / 2D | dispersados, 3D | 2D | "
          "dispersados en 3D, por anillos |\n|---|---|---|---|---|---|")
    for name in args.names:
        direct, scattered, _ = reference(name)
        ours = simulate(name, args.photons)
        rows = [[direct.mean(), ours[0].mean()], [scattered.mean(), ours[1].mean()]]
        if name in WIDE:
            for row, value in zip(rows, simulate_2d(name, 0.5 * args.photons)):
                row.append(value)
        off = [f"{100 * (x / rows[1][0] - 1):+.1f} %" for x in rows[1][1:]] + ["-"]
        around = ""
        if direct.shape == (18, 18):
            around = ", ".join(f"{100 * x:+.1f} %" for x in rings(ours[1]) / rings(scattered) - 1)
        print(f"| {name} | " + " | ".join(" / ".join(f"{x:.5f}" for x in row) for row in rows)
              + f" | {off[0]} | {off[1]} | {around} |")


if __name__ == "__main__":
    main()
