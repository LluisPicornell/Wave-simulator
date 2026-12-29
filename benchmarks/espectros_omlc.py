"""Espectros de absorción de la luz (hemoglobina, agua, lípido) de OMLC, a ``wavesim/materials/datos/espectros.npz``.

    PYTHONPATH=$PWD python benchmarks/espectros_omlc.py CARPETA

``CARPETA`` lleva los archivos de https://omlc.org/spectra (se descargan a mano; este script no usa la red):

- ``hemoglobin/summary.html``: coeficiente de extinción molar de HbO2 y Hb, 250-1000 nm cada 2 nm (S. Prahl, con
  datos de Gratzer y Kollias).
- ``water/data/hale73.txt``, ``pope97.txt`` y ``segelstein81.txt``: absorción del agua (Hale y Querry 1973, 200 nm-200
  µm; Pope y Fry 1997, 380-727 nm; Segelstein 1981, 10 nm-10 m).
- ``fat/fat.txt``: absorción de la grasa de cerdo (van Veen et al. 2004), 429-1098 nm, en 1/m.

El agua es Hale y Querry por debajo de 380 nm, Pope y Fry entre 380 y 700 y Segelstein por encima, hasta 300 µm. Los
datos densos del agua y de la grasa se aclaran hasta que la interpolación logarítmica de
``wavesim.materials.optical`` no se aparte más de un 3 % de ninguno de los puntos originales. Los archivos pueden
llamarse como en la URL con ``_`` en lugar de ``/`` (``spectra_water_data_hale73.txt``) o sin más (``hale73.txt``).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

TOLERANCE = 0.03
OUT = Path(__file__).parents[1] / "wavesim" / "materials" / "datos" / "espectros.npz"


def _find(folder: Path, name: str) -> Path:
    """El archivo de la carpeta que acaba en ``name`` (con o sin el prefijo de la ruta de OMLC)."""
    for path in sorted(folder.iterdir()):
        if path.name.endswith(name):
            return path
    raise FileNotFoundError(f"falta {name} en {folder}")


def read_pairs(path: Path, columns: int = 2) -> np.ndarray:
    """Las filas del archivo que son sólo números, con ``columns`` columnas; el resto (cabeceras) se salta."""
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines():
        parts = line.split()
        if len(parts) == columns:
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    return np.array(rows)


def thin(table: np.ndarray, tolerance: float) -> np.ndarray:
    """Pocos puntos de ``table`` tales que la interpolación log-log no se aparte más de ``tolerance`` de ninguno."""
    x, y = np.log(table[:, 0]), np.log(table[:, 1])
    keep = {0, len(table) - 1}
    while True:
        idx = sorted(keep)
        gap = np.abs(np.interp(x, x[idx], y[idx]) - y)
        gap[idx] = 0.0
        worst = int(gap.argmax())
        if gap[worst] <= np.log1p(tolerance):
            return table[idx]
        keep.add(worst)


def build(folder: Path) -> dict[str, np.ndarray]:
    hemoglobin = read_pairs(_find(folder, "summary.html"), 3)
    hale, pope, segelstein = (read_pairs(_find(folder, f"{n}.txt")) for n in ("hale73", "pope97", "segelstein81"))
    water = np.vstack([hale[(hale[:, 0] >= 200) & (hale[:, 0] < 380)],
                       pope[(pope[:, 0] >= 380) & (pope[:, 0] <= 700)],
                       segelstein[(segelstein[:, 0] > 700) & (segelstein[:, 0] <= 3e5)]])
    fat = read_pairs(_find(folder, "fat.txt"))
    fat[:, 1] *= 0.01  # 1/m -> 1/cm
    return {"hemoglobina": hemoglobin, "agua": thin(water, TOLERANCE), "lipido": thin(fat, TOLERANCE)}


def main() -> None:
    if len(sys.argv) != 2 or not re.search(r"\w", sys.argv[1]):
        sys.exit(__doc__)
    tables = build(Path(sys.argv[1]))
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **tables)
    for name, table in tables.items():
        print(f"{name}: {len(table)} puntos, {table[0, 0]:g}-{table[-1, 0]:g} nm")


if __name__ == "__main__":
    main()
