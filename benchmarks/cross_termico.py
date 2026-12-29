"""Comparación cruzada del calentamiento con FiPy (volúmenes finitos implícitos).

Uso (desde la raíz; FiPy sólo en un entorno aparte, nunca en ``pyproject.toml``; el entorno necesita además
``numba`` y ``matplotlib`` para importar wavesim):

    python -m venv venv_fipy && venv_fipy/bin/pip install fipy numba matplotlib
    PYTHONPATH=$(pwd) NUMBA_NUM_THREADS=1 venv_fipy/bin/python benchmarks/cross_termico.py --save   # ~2 min

Casos (``--only``): ``fijo`` (Pennes con el riego de reposo), ``variable`` (el riego sube con la temperatura) y
``coagulacion`` (además, el tejido se muere y sus vasos se paran). ``--save`` escribe
``benchmarks/data/cross_termico/fipy.npz``, que usa ``tests/test_cross_termico.py`` sin tener FiPy. Las tablas son
las de ``docs/validacion/cruzada_termico.md``.

El caso es un cilindro de músculo de 40 mm con una fuente gaussiana en el centro, diez minutos encendida y cinco
enfriándose. Todo varía en una dirección, así que FiPy lo resuelve en 1D y wavesim en un corte de tres columnas; las
caras exteriores no dejan pasar calor en ninguno de los dos. Los dos resuelven la misma ecuación con esquemas
distintos: wavesim avanza en el tiempo con Euler explícito y FiPy con Euler implícito y barridos hasta converger,
así que coincidir quiere decir que ninguno de los dos tiene un error de método que importe.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from wavesim.core.grid import Grid2D
from wavesim.materials.acoustic import ACOUSTIC
from wavesim.materials.thermal import THERMAL
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.thermal import BLOOD, BODY_TEMPERATURE, DAMAGE_FLOOR, GAS_CONSTANT
from wavesim.thermal import simulate_heating, vasodilation

DATA = Path(__file__).parent / "data" / "cross_termico"
TISSUE = "muscle"
DX, LENGTH = 0.5e-3, 40e-3
SIGMA, CENTER = 4e-3, 20e-3
EXPOSURE, COOLING = 600.0, 300.0
#: Potencia de cada caso (W/m³). Los dos primeros son el mismo calentamiento con y sin respuesta del riego, y se
#: quedan por debajo de 45 °C, donde no hay coagulación; el tercero coagula el centro sin llegar a hervir, que es
#: hasta donde los dos resuelven lo mismo (FiPy no lleva el calor latente del agua).
POWERS = {"fijo": 1.2e5, "variable": 1.2e5, "coagulacion": 4e5}


def medium() -> tuple[float, float, float, float]:
    """``(rho c, k, w de reposo, veces que puede subir)`` del tejido del caso."""
    rho, p = ACOUSTIC[TISSUE].density, THERMAL[TISSUE]
    return rho * p.heat_capacity, p.conductivity, rho * p.perfusion * 1e-6 / 60 * BLOOD[0] * BLOOD[1], p.vasodilation


def source(z: np.ndarray) -> np.ndarray:
    return np.exp(-((z - CENTER) ** 2) / (2 * SIGMA**2))


def wavesim_run(case: str) -> np.ndarray:
    """Perfiles de temperatura (°C) al apagar la fuente y al acabar el enfriamiento."""
    n = int(round(LENGTH / DX))
    g = Grid2D(3, n, DX, 0.0, DX / 2)
    ph = Phantom(g, np.full(g.shape, TISSUE_INDEX[TISSUE], np.uint8))
    q = POWERS[case] * source(g.z)[:, None] * np.ones(g.shape)
    runs = [simulate_heating(ph, q, EXPOSURE, wait, response=case != "fijo") for wait in (0.0, COOLING)]
    return np.array([r.final[:, 1] for r in runs])


def fipy_run(case: str, steps: int = 1800) -> np.ndarray:
    """Lo mismo con FiPy: Euler implícito con barridos, que no necesita un paso pequeño para ser estable."""
    from fipy import CellVariable, DiffusionTerm, Grid1D, ImplicitSourceTerm, TransientTerm

    capacity, k, w0, most = medium()
    n = int(round(LENGTH / DX))
    mesh = Grid1D(dx=DX, nx=n)
    t = CellVariable(mesh=mesh, value=BODY_TEMPERATURE, hasOld=True)
    q = CellVariable(mesh=mesh, value=POWERS[case] * source(mesh.cellCenters[0].value))
    perfusion = CellVariable(mesh=mesh, value=w0)
    omega = np.zeros(n)
    dt = (EXPOSURE + COOLING) / steps
    on = CellVariable(mesh=mesh, value=1.0)
    equation = (TransientTerm(coeff=capacity) == DiffusionTerm(coeff=k) - ImplicitSourceTerm(coeff=perfusion)
                + perfusion * BODY_TEMPERATURE + q * on)
    for step in range(steps):
        t.updateOld()
        on.setValue(1.0 if (step + 0.5) * dt < EXPOSURE else 0.0)
        for _ in range(4):  # barridos: el riego depende de la temperatura que se está calculando
            if case == "fijo":
                perfusion.setValue(w0)
            else:
                alive = np.exp(-omega) if case == "coagulacion" else 1.0
                perfusion.setValue(w0 * vasodilation(t.value, np.full(n, most)) * alive)
            equation.sweep(var=t, dt=dt)
        if case == "coagulacion":
            hot = t.value > DAMAGE_FLOOR
            a, e = THERMAL[TISSUE].damage  # los del músculo, los mismos que usa wavesim
            omega += np.where(hot, a * np.exp(-e / (GAS_CONSTANT * (t.value + 273.15))), 0.0) * dt
        if abs((step + 1) * dt - EXPOSURE) < dt / 2:
            hottest = np.array(t.value)
    return np.array([hottest, t.value])


def compare(case: str, reference: np.ndarray) -> tuple[float, float, float]:
    """``(pico de wavesim, pico de FiPy, mayor diferencia de los dos perfiles)``; la diferencia, en % del aumento."""
    ours = wavesim_run(case)
    rise = max(float(reference.max() - BODY_TEMPERATURE), 1e-9)
    return float(ours.max()), float(reference.max()), 100 * float(np.abs(ours - reference).max()) / rise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=sorted(POWERS), help="un caso en vez de todos")
    ap.add_argument("--save", action="store_true", help="guarda los perfiles de FiPy para la suite")
    args = ap.parse_args()
    cases = [args.only] if args.only else sorted(POWERS)
    saved = {}
    print("| Caso | pico wavesim | pico FiPy | mayor diferencia |")  # el pico es el del instante de apagar
    print("|---|---|---|---|")
    for case in cases:
        reference = fipy_run(case)
        saved[case] = reference
        ours, theirs, error = compare(case, reference)
        print(f"| {case} | {ours:.2f} °C | {theirs:.2f} °C | {error:.2f} % del aumento |", flush=True)
    if args.save:
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(DATA / "fipy.npz", **saved)
        print(f"\nguardado en {DATA / 'fipy.npz'}")


if __name__ == "__main__":
    main()
