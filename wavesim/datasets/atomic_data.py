"""Genera ``wavesim/particles/datos/atomos.npz``, los datos atómicos del transporte de partículas.

Sólo hace falta para rehacer el archivo. Pide dos paquetes que wavesim no usa para nada más (``pip install xraylib
h5py``) y descarga dos archivos de OpenMC. Todo es de licencia abierta:

- `xraylib <https://github.com/tschoonj/xraylib>`_ (BSD): sección fotoeléctrica, factores de forma ``F(x, Z)`` y
  funciones de dispersión incoherente ``S(x, Z)``, borde K, salto, rendimiento de fluorescencia y rayas.
- `OpenMC <https://github.com/openmc-dev/openmc>`_ (MIT): espectros de frenado de Seltzer y Berger (``BREMX.DAT``,
  National Bureau of Standards, 1984) y energías de excitación y capas de la ICRU (``density_effect.h5``).

Uso: ``python -m wavesim.datasets.atomic_data carpeta``.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np

from ..particles.atoms import DATA_FILE, ENERGY, MEC2, N_ELEMENTS

URL = "https://raw.githubusercontent.com/openmc-dev/openmc/v0.15.2/openmc/data/"
X_GRID = np.geomspace(5e-3, 200.0, 140)  # sin(θ/2)/λ en 1/Å
_XRAYLIB_MAX = 0.79  # MeV


def _sauter(energy: np.ndarray) -> np.ndarray:
    """Forma de la sección fotoeléctrica de la capa K a energías relativistas (Sauter, 1931)."""
    g = 1.0 + energy / MEC2
    b = np.sqrt(1.0 - 1.0 / g ** 2)
    bracket = 4.0 / 3.0 + g * (g - 2.0) / (g + 1.0) * (1.0 - np.log((1 + b) / (1 - b)) / (2.0 * b * g ** 2))
    return (b * g) ** 3 / (g - 1.0) ** 5 * bracket


def _photons(xrl) -> dict[str, np.ndarray]:
    photo = np.empty((N_ELEMENTS, ENERGY.size))
    form, incoherent = (np.empty((N_ELEMENTS, X_GRID.size)) for _ in range(2))
    k_shell = np.zeros((N_ELEMENTS, 6))  # borde, salto, rendimiento, energía de Kα y de Kβ, fracción de Kα
    low = ENERGY <= _XRAYLIB_MAX
    for i in range(N_ELEMENTS):
        z = i + 1
        barns = 1e-24
        photo[i, low] = [xrl.CSb_Photo(z, e * 1e3) * barns for e in np.maximum(ENERGY[low], 1.001e-3)]
        join = np.nonzero(low)[0][-1]
        photo[i, ~low] = photo[i, join] * _sauter(ENERGY[~low]) / _sauter(ENERGY[join])
        form[i] = [max(xrl.FF_Rayl(z, x), 1e-12) for x in X_GRID]
        incoherent[i] = [min(xrl.SF_Compt(z, x), z) for x in X_GRID]
        try:
            alpha = xrl.LineEnergy(z, xrl.KA_LINE) * 1e-3
            try:
                beta, share = xrl.LineEnergy(z, xrl.KB_LINE) * 1e-3, xrl.RadRate(z, xrl.KA_LINE)
            except ValueError:
                beta, share = alpha, 1.0
            k_shell[i] = (xrl.EdgeEnergy(z, xrl.K_SHELL) * 1e-3, xrl.JumpFactor(z, xrl.K_SHELL),
                          xrl.FluorYield(z, xrl.K_SHELL), alpha, beta, share)
        except ValueError:  # los más ligeros no tienen fluorescencia tabulada
            continue
    return {"photo": np.log(photo), "form": np.log(form), "incoherent": incoherent, "k_shell": k_shell}


def _bremsstrahlung(path: Path) -> dict[str, np.ndarray]:
    values = np.array(path.read_text().split("SEP 84.")[1].strip("\x1a \r\n").split(), dtype=float)
    n_e, n_k = int(values[0]), int(values[1])
    energy, kappa = values[2:2 + n_e], values[2 + n_e:2 + n_e + n_k]
    chi = values[2 + n_e + n_k:].reshape(100, n_e, n_k)
    used = energy <= 1.5 * ENERGY[-1]
    return {"brem_energy": energy[used], "brem_kappa": kappa, "brem": chi[:N_ELEMENTS, used]}


def _shells(path: Path) -> dict[str, np.ndarray]:
    import h5py

    excitation, counts, electrons, binding = [], [], [], []
    with h5py.File(path) as f:
        for z in range(1, N_ELEMENTS + 1):
            g = f[f"{z:03d}"]
            excitation.append(g.attrs["I"])
            counts.append(g["num_electrons"].size)
            electrons.append(g["num_electrons"][()])
            binding.append(g["ionization_energy"][()])
    return {"excitation": np.array(excitation), "shell_count": np.array(counts),
            "shell_electrons": np.concatenate(electrons), "shell_energy": np.concatenate(binding)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("carpeta", type=Path, help="dónde están, o dónde descargar, los archivos de OpenMC")
    ap.add_argument("--salida", default=DATA_FILE)
    args = ap.parse_args(argv)
    import xraylib

    args.carpeta.mkdir(parents=True, exist_ok=True)
    for name in ("BREMX.DAT", "density_effect.h5"):
        if not (args.carpeta / name).exists():
            urllib.request.urlretrieve(URL + name, args.carpeta / name)
    tables = _photons(xraylib) | _bremsstrahlung(args.carpeta / "BREMX.DAT")
    tables |= _shells(args.carpeta / "density_effect.h5")
    tables["weight"] = np.array([xraylib.AtomicWeight(z) for z in range(1, N_ELEMENTS + 1)])
    tables["x_grid"] = X_GRID
    np.savez_compressed(args.salida, **{k: v.astype(np.float32) for k, v in tables.items()})


if __name__ == "__main__":
    main()
