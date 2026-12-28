"""Atenuación por proceso (fotoeléctrico, Compton, Rayleigh) y distribuciones angulares de los tejidos.

Los datos atómicos son los de ``particles.atoms`` (xraylib): los mismos del haz primario y del transporte en 3D.

- **Compton (incoherente)**: Klein-Nishina por la función de dispersión incoherente ``S(x, Z)`` de cada átomo
  (electrones ligados; corrige a baja energía y ángulo pequeño). No hay ensanchamiento Doppler: las energías
  salientes son las de Compton libre.
- **Rayleigh (coherente)**: ``r_e²/2 (1 + cos²θ) F(x, Z)²`` por átomo, con ``F`` el factor de forma. Se suma por átomos
  independientes (sin interferencia molecular).
- **Fotoeléctrico**: no se simula la fluorescencia, el fotón se absorbe en el sitio. Lleva sumada la creación de pares,
  que sólo cuenta por encima de 1 MeV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..particles.atoms import atomic_lookup, compound
from . import xray as xd

MEC2_KEV = 510.99895
HC_KEV_A = 12.398419843  # hc en keV·Å


def form_factor(x, z: int) -> np.ndarray:
    """``F(x, Z)``; ``x = sin(θ/2)/λ`` en 1/Å."""
    return atomic_lookup(z, "form", np.asarray(x, float))


def incoherent_function(x, z: int) -> np.ndarray:
    return atomic_lookup(z, "incoherent", np.asarray(x, float))


def process_attenuation(key: str, energy_kev) -> dict[str, np.ndarray]:
    """Coeficientes lineales (1/m) ``photoelectric``, ``incoherent``, ``coherent`` y ``total`` de un tejido.

    Los tejidos definidos como mezcla por volumen son la suma ponderada de sus componentes.
    """
    e = np.atleast_1d(np.asarray(energy_kev, float))
    if key in xd.VOLUME_MIXTURES:
        parts = [(f, process_attenuation(k, e)) for k, f in xd.VOLUME_MIXTURES[key]]
        return {n: sum(f * p[n] for f, p in parts) for n in ("photoelectric", "incoherent", "coherent", "total")}
    mass = xd.mass_attenuation(xd.COMPOSITION[key], e)
    scale = xd.DENSITY_G_CM3[key] * 100.0  # cm²/g · g/cm³ = 1/cm → 1/m
    return {"photoelectric": scale * (mass["photoelectric"] + mass["pair"]), "incoherent": scale * mass["compton"],
            "coherent": scale * mass["rayleigh"], "total": scale * mass["total"]}


def compton_s_over_z(key: str, x_grid: np.ndarray) -> np.ndarray:
    """``S(x)`` del material dividida por su número de electrones, para el rechazo en Compton."""
    material = compound(key)
    parts = [(n, int(z)) for n, z in zip(material.n, material.z)]
    return sum(n * incoherent_function(x_grid, z) for n, z in parts) / sum(n * z for n, z in parts)


def rayleigh_cdf(key: str, energy_kev: float, n_cos: int = 1024) -> np.ndarray:
    """CDF de ``cos θ`` (rejilla uniforme en [-1, 1]) de la dispersión coherente del tejido a esa energía."""
    material = compound(key)
    # Se integra en pasos ocho veces menores: hacia delante la densidad cae un 35 % en una sola celda de la rejilla
    c = np.linspace(-1.0, 1.0, 8 * (n_cos - 1) + 1)
    x = energy_kev / HC_KEV_A * np.sqrt(0.5 * (1.0 - c))
    pdf = (1.0 + c**2) * sum(n * form_factor(x, int(z)) ** 2 for n, z in zip(material.n, material.z))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]))])[::8]
    return cum / cum[-1]


@dataclass
class ProcessTables:
    """Tablas para el Monte Carlo: energías de 1 keV, coeficientes por material y distribuciones."""

    materials: list[str]
    energies_kev: np.ndarray  # rejilla uniforme (paso 1 keV)
    mu_pe: np.ndarray  # (n_mat, n_e) 1/m
    mu_coh: np.ndarray
    mu_inc: np.ndarray
    x_grid: np.ndarray  # 1/Å, uniforme
    s_over_z: np.ndarray  # (n_mat, n_x)
    ray_energies_kev: np.ndarray  # rejilla gruesa de energías del CDF de Rayleigh
    ray_cdf: np.ndarray  # (n_mat, n_ray_e, n_cos)

    @property
    def mu_total(self) -> np.ndarray:
        return self.mu_pe + self.mu_coh + self.mu_inc


def build_tables(materials: list[str], e_max_kev: float = 150.0, e_min_kev: float = 10.0,
                 ray_step_kev: float = 5.0) -> ProcessTables:
    """Calcula las tablas de ``materials`` entre ``e_min_kev`` y ``e_max_kev`` (<= 10 MeV; el Monte Carlo
    de este módulo se valida hasta 200 keV)."""
    e = np.arange(e_min_kev, np.ceil(e_max_kev) + 2.0, 1.0)
    procs = [process_attenuation(m, e) for m in materials]
    x_grid = np.linspace(0.0, 1.05 * e[-1] / HC_KEV_A, 2048)
    ray_e = np.arange(e_min_kev, e[-1] + ray_step_kev, ray_step_kev)
    return ProcessTables(
        list(materials), e,
        np.array([p["photoelectric"] for p in procs]), np.array([p["coherent"] for p in procs]),
        np.array([p["incoherent"] for p in procs]), x_grid,
        np.array([compton_s_over_z(m, x_grid) for m in materials]), ray_e,
        np.array([[rayleigh_cdf(m, ee) for ee in ray_e] for m in materials]),
    )
