"""Comparación cruzada de la luz en 3D: ``em.montecarlo3d`` frente a MCX en un trozo de antebrazo.

Uso (desde la raíz del repositorio):

    # 1) Comparar con lo guardado en benchmarks/data/cross_optica3d/ (no hace falta MCX), un par de minutos:
    PYTHONPATH=$(pwd) python benchmarks/cross_optica3d.py

    # 2) Volver a hacer el volumen y las referencias, con MCXCL en un entorno aparte (ver cross_optica.py):
    PYTHONPATH=$(pwd) python benchmarks/cross_optica3d.py --volume
    OCL_ICD_VENDORS=$PWD/icd PYTHONPATH=$(pwd) venv_mcx/bin/python benchmarks/cross_optica3d.py --regen-mcx
    # (o sólo algunos casos: --regen-mcx propio)

El volumen son 90 mm del antebrazo del cuerpo entero en celdas de 1 mm, a 800 nm, con un haz de 6 mm de diámetro que
entra por delante. Hay tres casos: con el mismo índice de refracción dentro y fuera, con 1.4 dentro y aire fuera, y con
el índice y la ``g`` de cada tejido, que es lo que wavesim usa por defecto. Los dos primeros llevan una ``g`` de 0.9.

MCX refleja en las caras de las celdas, así que los otros dos se comparan con ``smooth_normals=False``. La normal
suavizada, que es lo que wavesim usa por defecto, se comprueba con soluciones exactas en ``tests/test_montecarlo3d.py``.
El aire se le da a MCX como un medio más, transparente, para que siga por él los fotones.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data" / "cross_optica3d"
WAVELENGTH, DX = 800.0, 1e-3
RADIUS = 3e-3  # del haz
INDEX = {"igual": 1.0, "aire": 1.4, "propio": None}


def make_volume() -> None:
    """Recorta el antebrazo y guarda las etiquetas con su nombre: así la referencia no depende del atlas."""
    from wavesim.lang.session import Session
    from wavesim.phantoms.phantom import TISSUE_INDEX

    session = Session(Path("."))
    session.run("cuerpo_3d brazo { region: antebrazo, resolucion: 1 mm }")
    body = session.names["brazo"].volume
    labels = body.labels[:, :, 60:150]
    solid = labels != TISSUE_INDEX["air"]
    window = tuple(slice(max(int(w[0]) - 3, 0), int(w[-1]) + 4) for w in (
        np.nonzero(solid.any(axis=axes))[0] for axes in ((1, 2), (0, 2))))
    labels = labels[window]
    keys = {v: k for k, v in TISSUE_INDEX.items()}
    present = np.unique(labels)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "antebrazo.npz", labels=np.searchsorted(present, labels).astype(np.uint8),
                        tissues=np.array([keys[t] for t in present]))


def load_volume(n_tissue: float | None):
    """Medio y fuente. La celda 0 está en el origen."""
    from wavesim.core.grid3d import Grid3D
    from wavesim.em.montecarlo3d import LightSource, VoxelMedium
    from wavesim.em.optics import NON_TISSUE
    from wavesim.materials import optical

    with np.load(DATA / "antebrazo.npz") as d:
        labels, tissues = d["labels"], [str(t) for t in d["tissues"]]
    rows = []
    for t in tissues:
        g = optical.OPTICAL[t].anisotropy if n_tissue is None else 0.9
        n = optical.refractive_index(t) if n_tissue is None else n_tissue
        rows.append((0.0, 0.0, 0.0, 1.0) if t in NON_TISSUE else
                    (float(optical.mu_a(t, WAVELENGTH)), float(optical.mu_s_reduced(t, WAVELENGTH)) / (1 - g), g, n))
    nz, ny, nx = labels.shape
    medium = VoxelMedium(labels, *(np.array(c) for c in zip(*rows)), Grid3D(nx, ny, nz, DX))
    solid = labels != tissues.index("air")
    j = int(np.average(np.arange(ny), weights=solid.sum(axis=(0, 2))))
    return medium, LightSource((25 * DX, j * DX, -0.5 * DX), (0.0, 0.0, 1.0), 2 * RADIUS), tissues


def summary(fluence: np.ndarray, labels: np.ndarray, mua: np.ndarray, source) -> dict[str, np.ndarray]:
    """Lo que se compara: absorción por tejido y tres perfiles de fluencia (1/m²)."""
    i, j = (int(round(c / DX)) for c in source.position[:2])
    absorbed = fluence * mua[labels] * DX**3
    beside = (slice(j - 1, j + 2), slice(i - 1, i + 2))
    down = int(np.argmax(mua[labels[:, j, i]] > 0))
    return {"absorbed": np.bincount(labels.ravel(), absorbed.ravel(), minlength=mua.size),
            "depth": fluence[(slice(None), *beside)].mean(axis=(1, 2)),
            "along": fluence[down + 8:down + 11, j - 1:j + 2].mean(axis=(0, 1)),
            "across": fluence[down + 8:down + 11, :, i - 1:i + 2].mean(axis=(0, 2))}


def run_mcx(name: str, n_photons: int, seed: int) -> dict[str, np.ndarray]:
    import pmcxcl

    medium, source, _ = load_volume(INDEX[name])
    labels = medium.labels
    prop = [[0.0, 0.0, 1.0, 1.0]] + [[a / 1e3, s / 1e3, g, n] for a, s, g, n in
                                    zip(medium.mua, medium.mus, medium.g, medium.n)]
    r = pmcxcl.run(dict(
        nphoton=n_photons, vol=np.ascontiguousarray(labels.transpose(2, 1, 0) + 1).astype(np.uint8),
        prop=np.array(prop), tstart=0, tend=2e-8, tstep=2e-8, unitinmm=DX * 1e3, issrcfrom0=1, srctype="disk",
        srcpos=[source.position[0] / DX + 0.5, source.position[1] / DX + 0.5, 0.0], srcdir=[0, 0, 1],
        srcparam1=[RADIUS / DX, 0, 0, 0], isreflect=int(name != "igual"), seed=seed, autopilot=1, gpuid=1,
        outputtype="fluence", bc="aaaaaa"))
    return summary(np.asarray(r["flux"])[..., 0].transpose(2, 1, 0) * 1e6, labels, medium.mua, source)


def run_wavesim(name: str, n_photons: int, seed: int) -> dict[str, np.ndarray]:
    from wavesim.em.montecarlo3d import simulate_light

    medium, source, _ = load_volume(INDEX[name])
    r = simulate_light(medium, source, n_photons, seed=seed, smooth_normals=False)
    return summary(r.fluence, medium.labels, medium.mua, source)


def reference(name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Media y error estándar de las tandas de MCX."""
    with np.load(DATA / f"mcx_{name}.npz") as d:
        return {k: (d[k].mean(axis=0), d[k].std(axis=0, ddof=1) / len(d[k])**0.5) for k in d.files}


def difference(ours: np.ndarray, theirs: np.ndarray) -> tuple[float, float]:
    """Diferencia (%) de la suma del perfil, y media cuadrática relativa donde pasa del 1 % de su máximo."""
    there = theirs > 0.01 * theirs.max()
    a, b = ours[there], theirs[there]
    return 100 * (a.sum() / b.sum() - 1), 100 * float(np.sqrt(np.mean((a / b - 1)**2)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--volume", action="store_true")
    parser.add_argument("--regen-mcx", nargs="*", choices=list(INDEX), help="casos que rehacer; sin nada, todos")
    parser.add_argument("--photons", type=float, default=8e6)
    args = parser.parse_args()
    if args.volume:
        make_volume()
        return
    if args.regen_mcx is not None:
        for name in args.regen_mcx or INDEX:
            runs = [run_mcx(name, int(args.photons / 4), 11 + seed) for seed in range(4)]
            np.savez_compressed(DATA / f"mcx_{name}.npz", **{k: np.array([r[k] for r in runs]) for k in runs[0]})
        return
    tissues = load_volume(1.0)[2]
    for name in INDEX:
        ours, theirs = run_wavesim(name, int(args.photons), 1), reference(name)
        print(f"índice {name}: absorbida {ours['absorbed'].sum():.4f}, MCX {theirs['absorbed'][0].sum():.4f}")
        for tissue, a, b, e in zip(tissues, ours["absorbed"], *theirs["absorbed"]):
            if b > 1e-3:
                print(f"  {tissue:14s} {a:.4f}  MCX {b:.4f} ± {e:.4f}")
        for profile in ("depth", "along", "across"):
            total, rms = difference(ours[profile], theirs[profile][0])
            print(f"  fluencia, perfil {profile:6s} suma {total:+.2f} %, media cuadrática {rms:.1f} %")


if __name__ == "__main__":
    main()
