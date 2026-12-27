"""Poderes de frenado y dispersión elástica de electrones, positrones y protones.

Todo por unidad de masa (MeV cm²/g o cm²/g).

- **Colisión de electrones y positrones**: Berger y Seltzer (ICRU 37), total o restringida a las pérdidas menores que un
  corte (Møller y Bhabha). El efecto densidad se resuelve con los osciladores de Sternheimer a partir de las capas de
  cada átomo, sin ajustes.
- **Radiación**: integral de los espectros de Seltzer y Berger.
- **Protones**: Bethe con efecto densidad y la corrección de capas de Barkas y Berger. Vale desde 1 MeV; por debajo un
  protón recorre menos de 0.03 mm de tejido y se da por parado.
- **Dispersión elástica**: Born con el factor de forma de cada átomo y la corrección de Mott, más la desviación en las
  colisiones con electrones.
"""

from __future__ import annotations

import numpy as np

from .atoms import (ALPHA, HC_ANGSTROM, MEC2, MPC2, N_A, R_E, STOPPING_CONSTANT, Compound, atomic_data, atomic_lookup,
                    remember)

HBAR_C = 197.3269804e-13  # MeV cm
PROTON_MIN = 1.0  # MeV


def beta_squared(energy, mass: float = MEC2):
    return energy * (energy + 2.0 * mass) / (energy + mass) ** 2


def momentum(energy, mass: float = MEC2):
    """``p c`` en MeV."""
    return np.sqrt(energy * (energy + 2.0 * mass))


# --------------------------------------------------------------------------
# Efecto densidad
# --------------------------------------------------------------------------
def _oscillators(material: Compound) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(f, ν̄², l²)``: fuerza, energía y energía de Lorentz de cada capa, en energías de plasma."""
    d = atomic_data()
    counts = d["shell_count"].astype(int)
    start = np.concatenate([[0], np.cumsum(counts)])
    metal = len(material.z) == 1  # sólo un elemento puro tiene electrones de conducción
    f, bound, free = [], [], []
    for z, share in zip(material.z, material.n * material.z / material.electrons_per_gram):
        cut = slice(start[z - 1], start[z])
        electrons = d["shell_electrons"][cut]  # el signo menos marca los de conducción
        f.append(share * np.abs(electrons) / np.abs(electrons).sum())
        bound.append(d["shell_energy"][cut] * 1e-6)
        free.append((electrons < 0) & metal)
    f, bound, free = (np.concatenate(a) for a in (f, bound, free))
    bound = np.where(free, 0.0, bound)
    plasma2 = 4.0 * np.pi * material.electrons_per_gram * material.density * R_E * HBAR_C ** 2

    def lorentz(scale):
        return np.where(free, f, (scale * bound) ** 2 / plasma2 + 2.0 / 3.0 * f)

    # factor común a todas las energías con el que los osciladores dan la energía media de excitación medida
    target = np.log(material.excitation ** 2 / plasma2)
    lo, hi = 1e-3, 1e3
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if (f * np.log(lorentz(mid))).sum() < target else (lo, mid)
    return f, (lo * bound) ** 2 / plasma2, lorentz(lo)


def density_effect(material: Compound, beta2: np.ndarray) -> np.ndarray:
    """``δ(β)`` de Sternheimer, Berger y Seltzer (1984)."""
    f, nu2, l2 = _oscillators(material)
    beta2 = np.asarray(beta2, float)
    need = 1.0 / beta2 - 1.0  # hay que resolver Σ f / (ν̄² + ℓ²) = 1/β² - 1
    lo, hi = np.full_like(beta2, 1e-12), np.full_like(beta2, 1e8)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        above = (f / (nu2 + mid[..., None])).sum(axis=-1) > need
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    delta = (f * np.log1p(lo[..., None] / l2)).sum(axis=-1) - lo * (1.0 - beta2)
    return np.maximum(np.where(lo > 1e-11, delta, 0.0), 0.0)


# --------------------------------------------------------------------------
# Electrones y positrones
# --------------------------------------------------------------------------
def collision_stopping(material: Compound, energy: np.ndarray, positron: bool = False,
                       cut: float | None = None) -> np.ndarray:
    """Pérdida por colisión. Con ``cut`` (MeV), sólo la de las colisiones que ceden menos que eso."""
    tau, beta2 = energy / MEC2, beta_squared(energy)
    top = 1.0 if positron else 0.5  # el electrón que sale con más energía es, por convenio, el primario
    d = np.full_like(energy, top) if cut is None else np.minimum(cut / energy, top)
    if positron:
        xi = 1.0 / (tau + 2.0)
        g = np.log(4.0 * d) - beta2 * (1.0 + (2.0 - xi ** 2) * d - (3.0 + xi ** 2) * xi * tau / 2.0 * d ** 2
                                       + (1.0 + xi * tau) * (xi * tau) ** 2 / 3.0 * d ** 3
                                       - (xi * tau) ** 3 / 4.0 * d ** 4)
    else:
        g = (-1.0 - beta2 + np.log(4.0 * (1.0 - d) * d) + 1.0 / (1.0 - d)
             + (1.0 - beta2) * ((tau * d) ** 2 / 2.0 + (2.0 * tau + 1.0) * np.log(1.0 - d)))
    bracket = 2.0 * np.log(energy / material.excitation) + np.log1p(tau / 2.0) + g
    bracket = bracket - density_effect(material, beta2)
    # por debajo de unos 5 keV en elementos pesados el logaritmo deja de valer
    return STOPPING_CONSTANT * material.electrons_per_gram / N_A / beta2 * np.maximum(bracket, 0.5)


@remember
def bremsstrahlung_spectrum(z: int, energy: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """``k dσ/dk`` (cm² por átomo) en ``energy[i]`` y ``k = kappa[i, j] energy[i]``."""
    d = atomic_data()
    table = np.array([np.interp(np.log(energy), np.log(d["brem_energy"]), column)
                      for column in d["brem"][z - 1].T]).T
    chi = np.array([np.interp(k, d["brem_kappa"], row) for k, row in zip(kappa, table)])
    return chi * (z ** 2 / beta_squared(energy))[:, None] * 1e-27


def radiative_stopping(material: Compound, energy: np.ndarray, cut: float | None = None) -> np.ndarray:
    """Pérdida por radiación; con ``cut`` (MeV), sólo la de los fotones de menos energía que eso."""
    top = np.ones_like(energy) if cut is None else np.minimum(cut / energy, 1.0)
    x, w = np.polynomial.legendre.leggauss(48)
    kappa = top[:, None] * 0.5 * (x + 1.0)
    total = sum(n * bremsstrahlung_spectrum(z, energy, kappa) for z, n in zip(material.z.tolist(), material.n))
    return energy * top * (total * 0.5 * w).sum(axis=1)


# --------------------------------------------------------------------------
# Protones
# --------------------------------------------------------------------------
def _shell_correction(energy: np.ndarray, excitation_ev: float) -> np.ndarray:
    """Corrección de capas de Barkas y Berger (1964), por átomo."""
    e = np.maximum(energy, 7.9)
    x = MPC2 ** 2 / momentum(e, MPC2) ** 2  # 1 / (βγ)²
    c = (0.422377 * x + 0.0304043 * x ** 2 - 0.00038106 * x ** 3) * 1e-6 * excitation_ev ** 2
    c = c + (3.850190 * x - 0.1667989 * x ** 2 + 0.00157955 * x ** 3) * 1e-9 * excitation_ev ** 3
    return c * np.where(energy < 7.9, np.log(energy / 0.6) / np.log(7.9 / 0.6), 1.0)


def proton_stopping(material: Compound, energy: np.ndarray) -> np.ndarray:
    """Poder de frenado electrónico de protones de 1 MeV o más."""
    e = np.maximum(energy, PROTON_MIN)
    beta2 = beta_squared(e, MPC2)
    gamma = 1.0 + e / MPC2
    transfer = max_transfer(e)
    bracket = 0.5 * np.log(2.0 * MEC2 * beta2 * gamma ** 2 * transfer / material.excitation ** 2) - beta2
    bracket = bracket - 0.5 * density_effect(material, beta2)
    free = atomic_data()["excitation"][material.z - 1]
    shells = sum(n * _shell_correction(e, i) for n, i in zip(material.n, free)) / material.electrons_per_gram
    return 2.0 * STOPPING_CONSTANT * material.electrons_per_gram / N_A / beta2 * (bracket - shells)


def max_transfer(energy):
    """Mayor energía que un protón puede dar a un electrón (MeV)."""
    gamma = 1.0 + energy / MPC2
    beta2 = beta_squared(energy, MPC2)
    ratio = MEC2 / MPC2
    return 2.0 * MEC2 * beta2 * gamma ** 2 / (1.0 + 2.0 * gamma * ratio + ratio ** 2)


# --------------------------------------------------------------------------
# Dispersión elástica
# --------------------------------------------------------------------------
def _collision(energy: np.ndarray, mass: float) -> tuple[np.ndarray, ...]:
    """``(s, peso, q, x, escala)`` para integrar en ``ln s``, con ``s = sin(θ/2)`` y ``q`` el momento transferido."""
    pc, beta2 = momentum(energy, mass), beta_squared(energy, mass)
    u = np.linspace(np.log(1e-7), 0.0, 400)
    s = np.exp(u)
    weight = np.gradient(u)
    weight[[0, -1]] *= 0.5
    q = 2.0 * pc[:, None] * s
    # 2π (e²/pβc)² ∫ (1 - cos θ) / (1 - cos θ)² d(cos θ), con d(cos θ) = 4 s² du y 1 - cos θ = 2 s²
    return s, weight, q, 0.5 * q / HC_ANGSTROM, 2.0 * np.pi * (R_E * MEC2) ** 2 / (pc ** 2 * beta2)


@remember
def _electron_moments(z: int, energy: np.ndarray, positron: bool, cut: float | None) -> tuple[np.ndarray, np.ndarray]:
    """``(∫ 2 μ dσ, ∫ 2 μ² dσ)`` por átomo."""
    s, weight, q, x, scale = _collision(energy, MEC2)
    beta = np.sqrt(beta_squared(energy))[:, None]
    with_electrons = q ** 2 < (2.0 * MEC2 * _most_given(energy, positron, cut))[:, None]
    sign = -1.0 if positron else 1.0
    spin = 1.0 - (beta * s) ** 2 + sign * np.pi * ALPHA * z * beta * s * (1.0 - s)
    both = (z - atomic_lookup(z, "form", x)) ** 2 * spin + atomic_lookup(z, "incoherent", x) * with_electrons
    return scale * (both * 2.0 * weight).sum(axis=1), scale * (both * 2.0 * weight * s ** 2).sum(axis=1)


def _most_given(energy: np.ndarray, positron: bool, cut: float | None) -> np.ndarray:
    """Mayor energía que cede a un electrón en una colisión blanda."""
    most = energy if positron else 0.5 * energy
    return most if cut is None else np.minimum(cut, most)


def scattering_power(material: Compound, energy: np.ndarray, positron: bool = False, cut: float | None = None,
                     step: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(transporte, segundo, cola)`` en cm²/g: las cifras que fijan la dispersión múltiple de un electrón.

    Con ``μ = (1 - cos θ) / 2``, ``transporte`` es ``∫ 2 μ dσ``, el inverso del recorrido libre de transporte;
    ``segundo`` es ``∫ 2 μ² dσ``, que mide los ángulos grandes, y ``cola`` es ``a`` en ``dσ = a / (2 μ²) dμ``, lo que
    queda de la sección de Rutherford lejos del apantallamiento. ``cut`` deja fuera las colisiones con electrones que
    ceden más energía, porque se simulan una a una.

    Las colisiones blandas con electrones sólo desvían ángulos muy pequeños: cuentan en la cola mientras lleguen a los
    de un paso, cuyo ``<1 - cos θ>`` es ``step``.
    """
    pc2 = momentum(energy) ** 2
    farthest = MEC2 * _most_given(energy, positron, cut) / (2.0 * pc2)  # μ de la mayor colisión con un electrón
    electrons_in_tail = farthest / (farthest + 0.5 * step)
    scale = _collision(energy, MEC2)[-1]
    transport, second, tail = (np.zeros_like(energy) for _ in range(3))
    for z, n in zip(material.z.tolist(), material.n):
        first, more = _electron_moments(z, energy, positron, cut)
        transport += n * first
        second += n * more
        tail += n * scale * z * (z + electrons_in_tail)
    return transport, second, tail


def _nuclear_radius2(z: int) -> float:
    """Cuadrado del radio cuadrático medio (cm²)."""
    return 0.6 * (1.2e-13 * atomic_data()["weight"][z - 1] ** (1.0 / 3.0)) ** 2


@remember
def _proton_moments(z: int, energy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``∫ 2 μ dσ`` por átomo, con el tamaño real del núcleo y con uno puntual."""
    _, weight, q, x, scale = _collision(energy, MPC2)
    nucleus = (z - atomic_lookup(z, "form", x)) ** 2
    cloud = atomic_lookup(z, "incoherent", x) * (q ** 2 < (2.0 * MEC2 * max_transfer(energy))[:, None])
    extended = nucleus * np.exp(-(q / HBAR_C) ** 2 * _nuclear_radius2(z) / 3.0)
    return tuple(scale * ((n + cloud) * 2.0 * weight).sum(axis=1) for n in (extended, nucleus))


def proton_scattering(material: Compound, energy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(transporte, puntual, cola, radio²)`` de un protón: las tres primeras en cm²/g y el radio nuclear en cm².

    ``puntual`` es la de transporte si los núcleos fueran puntos. El tamaño real corta los ángulos grandes con
    ``exp(-(q r / ħ)² / 3)``.
    """
    scale = _collision(energy, MPC2)[-1]
    transport, point, tail, size = (np.zeros_like(energy) for _ in range(4))
    for z, n in zip(material.z.tolist(), material.n):
        real, dot = _proton_moments(z, energy)
        transport += n * real
        point += n * dot
        tail += n * scale * z ** 2
        size += n * scale * z ** 2 * _nuclear_radius2(z)
    return transport, point, tail, size / tail
