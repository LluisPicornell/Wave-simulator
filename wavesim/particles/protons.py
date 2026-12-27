"""Tablas de los protones: frenado, dispersión múltiple y reacciones nucleares.

Las reacciones salen de un ajuste a simulaciones propias con Geant4 (``wavesim/datasets/proton_nuclear.py``): secciones
por elemento y, para la inelástica, número, energía y ángulo de los protones que salen. Los fragmentos más pesados se
paran donde nacen, y los neutrones y los fotones nucleares se dan por escapados.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import stopping as st
from .atoms import MPC2, N_A, STOPPING_CONSTANT, Compound, atomic_data

DATA_FILE = Path(__file__).with_name("datos") / "protones.npz"
#: Por debajo (MeV) no se simulan reacciones: la barrera de Coulomb las frena y al protón le queda 0.05 cm de agua.
NUCLEAR_MIN = 6.0


@lru_cache(maxsize=1)
def nuclear_data() -> dict[str, np.ndarray]:
    with np.load(DATA_FILE) as d:
        return {k: d[k] for k in d.files}


def _by_energy(values: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """Interpola el último eje de ``values`` de la malla de ``nuclear_data`` a ``energy``, en su logaritmo."""
    grid = np.log(nuclear_data()["energy"])
    return np.apply_along_axis(lambda v: np.interp(np.log(energy), grid, v), -1, values)


def nuclear_cross_sections(material: Compound, energy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(inelástica, elástica con núcleos, elástica con hidrógeno)`` en cm²/g."""
    d = nuclear_data()
    weights = np.log(atomic_data()["weight"][d["z"] - 1])
    out = np.zeros((3, energy.size))
    for z, n in zip(material.z, material.n):
        if z == 1:
            out[2] += n * _by_energy(d["hydrogen"], energy)
            continue
        for row, name in enumerate(("inelastic", "elastic")):
            known = np.log(_by_energy(d[name], energy))
            x = np.log(atomic_data()["weight"][z - 1])
            if x > weights[-1]:  # más pesado que el calcio: crece como la superficie del núcleo
                value = known[-1] + (x - weights[-1]) * 2.0 / 3.0
            else:
                value = np.array([np.interp(x, weights, column) for column in known.T])
            out[row] += n * np.exp(value)
    return tuple(out * (energy > NUCLEAR_MIN))


def restricted_stopping(material: Compound, energy: np.ndarray, cut: float) -> tuple[np.ndarray, ...]:
    """``(frenado, electrones, varianza)``: pérdida en colisiones de menos de ``cut``, número de las mayores (cm²/g) y
    varianza de la primera (MeV² cm²/g)."""
    beta2, top = st.beta_squared(energy, MPC2), st.max_transfer(energy)
    k = STOPPING_CONSTANT * material.electrons_per_gram / N_A / beta2
    low = np.minimum(cut, top)
    lost = k * (np.log(top / low) - beta2 * (1.0 - low / top))
    number = k * (1.0 / low - 1.0 / top - beta2 / top * np.log(top / low))
    return st.proton_stopping(material, energy) - lost, number, k * (low - 0.5 * beta2 * low ** 2 / top)


# --------------------------------------------------------------------------
# Dispersión múltiple de ángulo pequeño
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _bessel() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(r, v, J0(r v))``."""
    r = 12.0 * np.linspace(0.0, 1.0, 300) ** 1.5
    v = np.linspace(0.0, 8.0, 1200)
    angle = (np.arange(64) + 0.5) * np.pi / 64
    total = np.zeros((r.size, v.size))
    for a in angle:
        total += np.cos(np.outer(r, v) * np.sin(a))
    return r, v, total / angle.size


def small_angle_scattering(collisions: float) -> tuple[np.ndarray, np.ndarray]:
    """``(t, p)``: densidad de ``t = μ / η`` tras muchas colisiones con apantallamiento ``η`` muy pequeño.

    Es el límite de ``goudsmit_saunderson`` para ángulos pequeños (Molière sin desarrollar en serie): la suma se vuelve
    una transformada de Bessel de ``exp(-n (1 - k K1(k)))``. Más allá de lo calculado queda la cola de una colisión.
    """
    r, v, j0 = _bessel()
    scale = np.sqrt(collisions * max(np.log(collisions), 1.0))  # reduce la anchura de cualquier n a la de v
    k = v / scale
    # 1 - k K1(k) por su serie, con k pequeño
    q = 0.25 * k ** 2
    with np.errstate(divide="ignore"):
        log = np.where(k > 0, np.log(np.maximum(0.5 * k, 1e-300)) + 0.5772156649015329, 0.0)
    absorbed = -2.0 * q * ((log - 0.5) + q / 2.0 * (log - 1.25) + q ** 2 / 12.0 * (log - 5.0 / 3.0))
    p = 0.5 * (j0 @ (v * np.exp(-collisions * absorbed))) * (v[1] - v[0]) / scale ** 2
    t = (r * scale) ** 2
    far = np.geomspace(t[-1] * 1.05, max(t[-1] * 1e5, 1e3), 100)
    joined = np.concatenate([t, far])
    single = collisions / (1.0 + joined) ** 2
    last = np.searchsorted(r, 9.0)
    ratio = p[last] / single[last]  # a esa distancia, algo más que una sola colisión
    tail = single * (1.0 + (ratio - 1.0) * t[last] / np.maximum(joined, t[last]))
    return joined, np.where(joined < t[last], np.maximum(np.concatenate([p, np.zeros(far.size)]), 0.0), tail)


def proton_angles(step: np.ndarray, energy: np.ndarray, material: Compound, quantiles: int) -> tuple:
    """``(a, tabla)`` como las de los electrones: desviación en un paso de fuerza ``step`` a cada energía."""
    transport, point, tail, size2 = st.proton_scattering(material, energy)
    lo, hi = np.full_like(energy, 1e-18), np.full_like(energy, 1.0)
    for _ in range(70):
        eta = np.sqrt(lo * hi)
        above = np.log1p(1.0 / eta) - 1.0 > point / tail
        lo, hi = np.where(above, eta, lo), np.where(above, hi, eta)
    collisions = np.maximum(0.5 * step / transport * tail / eta, 30.0)
    scale = 0.25 * step
    q = 1.0 - np.linspace(1.0, 0.0, quantiles) ** 2
    out = np.empty((energy.size, quantiles))
    momentum2 = (2.0 * st.momentum(energy, MPC2) / st.HBAR_C) ** 2
    for i, a in enumerate(scale):
        t, p = small_angle_scattering(collisions[i])
        mu = t * eta[i]
        inside = mu < 1.0
        mu, p = mu[inside], p[inside] * np.exp(-momentum2[i] * mu[inside] * size2[i] / 3.0)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(mu))])
        w = mu * (1.0 + a) / (mu + a)
        out[i] = np.interp(q, c / c[-1], w)
    return scale, out


def nuclear_products(energy: np.ndarray) -> dict[str, np.ndarray]:
    """Lo que sale de una reacción inelástica, por filas de ``energy``."""
    d = nuclear_data()
    return {"number": _by_energy(d["number"], energy), "local": _by_energy(d["local"], energy),
            "share": _by_energy(d["share"].T, energy).T, "forward": _by_energy(d["forward"].T, energy).T}


def elastic_angles(material: Compound, energy: np.ndarray) -> np.ndarray:
    """Cuantiles de ``sin(θ/2)`` en la dispersión elástica con los núcleos (no hidrógeno), por filas de ``energy``."""
    d = nuclear_data()
    heavy = material.z > 1
    if not heavy.any():
        return np.zeros((energy.size, d["elastic_angle"].shape[2]))
    mean = np.average(np.log(atomic_data()["weight"][material.z[heavy] - 1]), weights=material.n[heavy])
    known = _by_energy(np.moveaxis(d["elastic_angle"], 1, 2), energy)  # (elemento, cuantil, energía)
    x = np.log(atomic_data()["weight"][d["z"] - 1])
    return np.array([[np.interp(mean, x, column) for column in table.T] for table in known.transpose(1, 0, 2)]).T


def mean_nucleus(material: Compound) -> float:
    """Masa (MeV) del núcleo medio, sin contar el hidrógeno: reparte la energía del retroceso elástico."""
    heavy = material.z > 1
    if not heavy.any():
        return MPC2
    return float(np.average(atomic_data()["weight"][material.z[heavy] - 1], weights=material.n[heavy])) * 931.494
