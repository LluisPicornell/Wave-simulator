"""El banco de pruebas transcraneal (Aubry et al., JASA 152:1003, 2022) con el ultrasonido 3D de wavesim.

    python benchmarks/cross_transcranial.py 3 1            # placa de cortical con el cuenco, celdas de 0.5 mm (~2 min)
    python benchmarks/cross_transcranial.py 3 1 --dx 0.25  # ~16 veces más
    python benchmarks/cross_transcranial.py 7 1 --data dir  # un cráneo; pide h5py y dos ficheros de los autores

Un cuenco o un pistón de 500 kHz delante de seis medios de geometría sencilla, que once programas resolvieron por
separado. Aquí se compara con dos de ellos, k-Wave (pseudoespectral) y OptimUS (elementos de contorno), cuyos campos
están en ``benchmarks/data/cross_transcranial``: un punto por milímetro, en unidades de 50 Pa, de los datos de los
autores (https://doi.org/10.5281/zenodo.6020543, CC BY 4.0). Tablas y método en
``docs/validacion/cruzada_transcraneal.md``.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wavesim.core.grid3d import Grid3D
from wavesim.materials import register_material
from wavesim.phantoms.body3d import _smooth
from wavesim.phantoms.limb3d import CutCells, Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX
from wavesim.ultrasound.focused import FocusedField, Transducer, simulate_focused, tone_weights

REFERENCE = Path(__file__).parent / "data" / "cross_transcranial" / "reference.npz"
#: puntos del plano z = 0 en los que se compara (m): el vértice del transductor está en (0, 0)
X, Y = np.arange(121) * 1e-3, (np.arange(71) - 35) * 1e-3
FREQUENCY = 0.5e6
PRESSURE = 60e3  # la de una onda plana en agua con la velocidad de 0.04 m/s de la superficie
SOURCES = {1: dict(diameter=64e-3, radius=64e-3), 2: dict(diameter=20e-3)}

#: velocidad (m/s), densidad (kg/m³) y atenuación (dB/cm a 500 kHz). Todos son fluidos
FLUIDS = {
    "water": (1500.0, 1000.0, 0.0),
    "lossy": (1500.0, 1000.0, 1.0),
    "skin": (1610.0, 1090.0, 0.2),
    "brain": (1560.0, 1040.0, 0.3),
    "cortical": (2800.0, 1850.0, 4.0),
    "trabecular": (2300.0, 1700.0, 8.0),
}
_BONE = (("cortical", 30e-3, 36.5e-3),)
_HEAD = (("skin", 26e-3, 30e-3), ("cortical", 30e-3, 31.5e-3), ("trabecular", 31.5e-3, 35.5e-3),
         ("cortical", 35.5e-3, 36.5e-3), ("brain", 36.5e-3, np.inf))
#: medio de fondo, capas (a qué distancia del transductor empiezan y acaban en el eje) y si son esferas
BENCHMARKS = {1: ("water", (), False), 2: ("lossy", (), False), 3: ("water", _BONE, False), 4: ("water", _HEAD, False),
              5: ("water", _BONE, True), 6: ("water", _HEAD, True)}
_OUTER_RADIUS = 75e-3  # de la cara externa del hueso en los medios curvos


def fluid(name: str) -> str:
    speed, density, loss = FLUIDS[name]
    return register_material(f"banco_{name}", "water", density=density, c_p=speed, c_s=0.0,
                             alpha_p=loss / 0.5, alpha_exponent=1.0)


def phantom(number: int, dx: float, length: float = 120e-3, width: float = 70e-3, npml: int = 10) -> Phantom3D:
    """El medio, con las caras de las capas en caras de celdas: x = 0 en el vértice y margen para la fuente y la PML."""
    margin = (npml + 4) * dx
    nx, ny = (round((size + 2 * margin) / dx) for size in (length, width))
    ny += 1 - ny % 2  # con una celda en el eje
    grid = Grid3D(nx, ny, ny, dx, 0.5 * dx - margin, *2 * (-(ny // 2) * dx,))
    background, layers, curved = BENCHMARKS[number]

    def labels_at(grid: Grid3D) -> np.ndarray:
        labels = np.full(grid.shape, TISSUE_INDEX[fluid(background)], np.int16)
        depth = grid.x[None, None, :]
        if curved:
            across = grid.z[:, None, None]**2 + grid.y[None, :, None]**2
            center = 30e-3 + _OUTER_RADIUS
            depth = center - np.sqrt(across + (depth - center)**2)
        for name, start, end in layers:
            labels[np.broadcast_to((depth > start) & (depth < end), grid.shape)] = TISSUE_INDEX[fluid(name)]
        return labels

    labels = labels_at(grid)
    return Phantom3D(grid, labels, cut=CutCells.find(grid, labels, labels_at) if curved else None)


def skull(folder: Path, npml: int = 10) -> Phantom3D:
    """BM7: el cráneo de los autores en agua. Los vóxeles, de 0.5 mm, son las celdas. Se prolonga en el margen.

    La superficie es la que pasa entre los vóxeles, suavizada como los contornos del cuerpo entero.

    En los campos publicados el hueso no está donde dice la máscara: la velocidad que se deduce de ellos en cada punto
    (``-∇²p/p``) lo sitúa 1 mm más lejos del transductor y medio milímetro hacia +y y +z, igual en k-Wave, OptimUS y
    Stride. Aquí se coloca donde lo calcularon.
    """
    import h5py

    with h5py.File(folder / "skull_mask_bm7_dx_0.5mm.mat") as file:
        bone = np.pad(file["skull_mask"][()] > 0, npml + 4, mode="edge")  # [z, y, x]
    bone = np.roll(bone, (1, 1, 2), axis=(0, 1, 2))
    grid = Grid3D(*bone.shape[::-1], 0.5e-3, -(npml + 4) * 0.5e-3, *2 * (-(bone.shape[0] // 2) * 0.5e-3,))
    field = np.pad(_smooth(bone.astype(np.float32), 1.0), 1, mode="edge")

    def labels_at(moved: Grid3D) -> np.ndarray:
        value = field
        for axis, shift in enumerate(((moved.z0 - grid.z0) / grid.dx, (moved.y0 - grid.y0) / grid.dx,
                                      (moved.x0 - grid.x0) / grid.dx)):
            value = (1 - abs(shift)) * value + abs(shift) * np.roll(value, -1 if shift > 0 else 1, axis)
        return np.where(value[1:-1, 1:-1, 1:-1] > 0.5, TISSUE_INDEX[fluid("cortical")],
                        TISSUE_INDEX[fluid("water")]).astype(np.int16)

    labels = labels_at(grid)
    return Phantom3D(grid, labels, cut=CutCells.find(grid, labels, labels_at))


def simulate(medium: Phantom3D, source: int, progress=False) -> FocusedField:
    transducer = Transducer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), **SOURCES[source])
    return simulate_focused(medium, transducer, FREQUENCY, PRESSURE, progress=progress)


def on_plane(field: FocusedField, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Amplitud de la presión en los puntos (x, y) del plano z = 0, ``[x, y]``, interpolando la compleja."""
    grid = field.grid
    plane = field.amplitude[grid.nz // 2].T  # [x, y]
    for axis, (points, origin) in enumerate(((x, grid.x0), (y, grid.y0))):
        at = (points - origin) / grid.dx
        base = np.floor(at + 1e-9).astype(int)
        weights = tone_weights((at - base)[:, None], 1500.0 / (FREQUENCY * grid.dx))[..., 0]
        shape = (-1, 1) if axis == 0 else (1, -1)
        plane = sum(w.reshape(shape) * np.take(plane, base + n - 1, axis) for n, w in enumerate(weights.T))
    return np.abs(plane)


def reference(number: int, source: int, program: str) -> np.ndarray:
    """Amplitud (Pa) en ``(X, Y)`` según "kwave" u "optimus"."""
    return 50.0 * np.load(REFERENCE)[f"{number}_{source}_{program}"]


def difference(a: np.ndarray, b: np.ndarray, source: int) -> tuple[float, float, float]:
    """Media cuadrática, máxima (sobre el pico de ``b``) y la de la presión en el foco, las tres en %.

    Como en el artículo, se salta la zona del transductor. El foco es el máximo detrás del hueso con el cuenco, y el
    del plano x = 60 mm con el pistón.
    """
    first, focus = (10, slice(40, None)) if source == 1 else (1, slice(60, 61))
    d = a[first:] - b[first:]
    return (100 * np.linalg.norm(d) / np.linalg.norm(b[first:]), 100 * np.abs(d).max() / b[first:].max(),
            100 * (a[focus].max() / b[focus].max() - 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("number", type=int, choices=(*BENCHMARKS, 7))
    parser.add_argument("source", type=int, choices=SOURCES)
    parser.add_argument("--dx", type=float, default=0.5, help="celda en mm")
    parser.add_argument("--data", type=Path, help="carpeta con la máscara del cráneo y PH1-BM7-SC?_KWAVE.mat")
    parser.add_argument("--save", type=Path, help="guarda la amplitud en los puntos del banco")
    args = parser.parse_args()
    start = time.perf_counter()
    medium = skull(args.data) if args.number == 7 else phantom(args.number, 1e-3 * args.dx)
    field = simulate(medium, args.source)
    print(f"BM{args.number}-SC{args.source}, celdas de {args.dx:g} mm, {time.perf_counter() - start:.0f} s")
    amplitude = on_plane(field, X, Y)
    if args.number == 7:
        import h5py

        with h5py.File(args.data / f"PH1-BM7-SC{args.source}_KWAVE.mat") as file:
            others = {"kwave": file["p_amp"][70, ::2, ::2].T}
    else:
        others = {program: reference(args.number, args.source, program) for program in ("kwave", "optimus")}
    for program, other in others.items():
        rms, worst, focus = difference(amplitude, other, args.source)
        print(f"  frente a {program}: media cuadrática {rms:.1f} %, máxima {worst:.1f} %, foco {focus:+.1f} %")
    if args.save:  # en todos los puntos de los datos originales, cada 0.5 mm
        np.save(args.save, on_plane(field, np.arange(241) * 0.5e-3, (np.arange(141) - 70) * 0.5e-3))


if __name__ == "__main__":
    main()
