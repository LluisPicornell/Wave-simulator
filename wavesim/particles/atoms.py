"""Datos atómicos y secciones eficaces por elemento y por material.

Unidades de todo el paquete ``particles``: MeV, cm y g. Los coeficientes de un material van en cm²/g (por la densidad de
cada celda dan 1/cm).

De dónde sale cada proceso (``datasets.atomic_data`` genera el archivo; licencias en ese módulo):

- **Fotoeléctrico**: xraylib hasta 0.79 MeV; por encima, la forma relativista de Sauter.
- **Compton**: Klein-Nishina por ``S(x, Z)``. **Rayleigh**: Thomson por ``F(x, Z)²``, con átomos independientes.
- **Pares**: Born sin apantallar (series de Maximon, 1968) en el núcleo y ajuste de Haug (1981) en los electrones, con
  las correcciones de apantallamiento y de Coulomb a alta energía. No tiene ningún parámetro ajustado.
- **Frenado**: espectros de Seltzer y Berger.
- **Elástica de electrones**: aproximación de Born con el mismo ``F(x, Z)`` y la corrección de Mott de McKinley y
  Feshbach.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, wraps
from pathlib import Path

import numpy as np

from ..materials import xray

DATA_FILE = Path(__file__).parent / "datos" / "atomos.npz"
N_ELEMENTS = 92
#: Energías cinéticas de todas las tablas (MeV): 1 keV a 300 MeV, a un 2.5 % una de otra.
ENERGY = np.geomspace(1e-3, 300.0, 512)

MEC2 = 0.51099895
MPC2 = 938.2720882
R_E = 2.8179403262e-13  # cm
ALPHA = 7.2973525693e-3
N_A = 6.02214076e23
HC_ANGSTROM = 12.398419843e-3  # hc en MeV·Å
#: 2π r_e² N_A m_e c² en MeV cm²/mol: la constante de los poderes de frenado.
STOPPING_CONSTANT = 2.0 * np.pi * R_E ** 2 * N_A * MEC2

#: Energía media de excitación (eV) de los elementos dentro de líquidos y sólidos compuestos (ICRU 37, tabla 5.1); el
#: resto, 1.13 veces la del elemento.
_BOUND_I = {1: 19.2, 6: 81.0, 7: 82.0, 8: 106.0, 9: 112.0, 17: 180.0}
#: Materiales con valor medido que manda sobre la suma por elementos (ICRU 90).
_MEASURED_I = {"water": 78.0, "air": 85.7}
_GASES = ("air",)


@lru_cache(maxsize=1)
def atomic_data() -> dict[str, np.ndarray]:
    with np.load(DATA_FILE) as f:
        return {k: f[k].astype(float) for k in f.files}


@dataclass(frozen=True)
class Compound:
    """Material como mezcla de elementos: ``z``, fracción en masa ``w`` y átomos por gramo ``n``."""

    key: str
    z: np.ndarray
    w: np.ndarray
    density: float  # g/cm³, la que entra en el efecto densidad

    @property
    def n(self) -> np.ndarray:
        return self.w * N_A / atomic_data()["weight"][self.z - 1]

    @property
    def electrons_per_gram(self) -> float:
        return float((self.n * self.z).sum())

    @property
    def excitation(self) -> float:
        """Energía media de excitación, en MeV."""
        if self.key in _MEASURED_I:
            return _MEASURED_I[self.key] * 1e-6
        free = atomic_data()["excitation"][self.z - 1]
        bound = np.array([_BOUND_I.get(int(z), 1.13 * i) for z, i in zip(self.z, free)])
        values = free if len(self.z) == 1 or self.key in _GASES else bound
        share = self.n * self.z
        return float(np.exp((share * np.log(values)).sum() / share.sum())) * 1e-6


def composition(key: str) -> tuple[dict[str, float], float]:
    """``({elemento: % en masa}, densidad en g/cm³)`` de un tejido del registro o un elemento."""
    if key == "air":
        return xray.COMPOSITION[key], 1.205e-3
    if key in xray.VOLUME_MIXTURES:
        parts = [(f, *composition(k)) for k, f in xray.VOLUME_MIXTURES[key]]
        rho = sum(f * d for f, _, d in parts)
        mixed: dict[str, float] = {}
        for f, comp, d in parts:
            total = sum(comp.values())
            for e, w in comp.items():
                mixed[e] = mixed.get(e, 0.0) + 100.0 * f * d / rho * w / total
        return mixed, rho
    if key in xray.COMPOSITION:
        return xray.COMPOSITION[key], xray.DENSITY_G_CM3[key]
    raise KeyError(f"'{key}' no tiene composición para el transporte de partículas")


def compound(key: str) -> Compound:
    comp, rho = composition(key)
    w = np.array(list(comp.values()))
    return Compound(key, np.array([xray.ATOMIC_NUMBER[e] for e in comp]), w / w.sum(), rho)


# --------------------------------------------------------------------------
# Fotones
# --------------------------------------------------------------------------
_MU, _MU_WEIGHT = np.polynomial.legendre.leggauss(64)


def _in_x(energy: np.ndarray, n: int = 220) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodos ``x = sin(θ/2)/λ`` logarítmicos de cada energía, ``1 - cos θ`` y pesos de ``d(cos θ)``."""
    top = energy / HC_ANGSTROM
    u = np.linspace(np.log(1e-4), 0.0, n)
    s = np.exp(u)[None, :]  # sin(θ/2)
    weight = np.gradient(u) * 4.0 * s ** 2  # d(cosθ) = 4 s² d(ln s)
    weight[:, [0, -1]] *= 0.5
    return top[:, None] * s, 2.0 * s ** 2, weight


def atomic_lookup(z: int, name: str, x: np.ndarray) -> np.ndarray:
    d = atomic_data()
    grid, row = d["x_grid"], d[name][z - 1]
    out = np.interp(np.log(np.maximum(x, 1e-12)), np.log(grid), row)
    if name == "form":
        out = np.exp(out)
        out = np.where(x < grid[0], z, out)
        return np.where(x > grid[-1], out * (grid[-1] / np.maximum(x, 1e-12)) ** 4, out)
    return np.where(x < grid[0], row[0] * (x / grid[0]) ** 2, out)


def remember(function):
    """Guarda lo que devuelve ``function`` según el valor de sus argumentos, arrays incluidos.

    Es para integrales por elemento: los tejidos del cuerpo comparten quince y cada uno las volvería a calcular.
    """
    known = {}

    @wraps(function)
    def wrapper(*args):
        key = tuple(a.tobytes() if isinstance(a, np.ndarray) else a for a in args)
        if key not in known:
            known[key] = function(*args)
        return known[key]

    return wrapper


@lru_cache(maxsize=N_ELEMENTS)
def photon_cross_sections(z: int) -> dict[str, np.ndarray]:
    """Secciones eficaces por átomo (cm²) en ``ENERGY``."""
    k = (ENERGY / MEC2)[:, None]
    x, one_minus, weight = _in_x(ENERGY)
    ratio = 1.0 / (1.0 + k * one_minus)
    sin2 = one_minus * (2.0 - one_minus)
    klein_nishina = 0.5 * R_E ** 2 * ratio ** 2 * (ratio + 1.0 / ratio - sin2)
    thomson = 0.5 * R_E ** 2 * (2.0 - sin2)
    return {
        "photoelectric": np.exp(atomic_data()["photo"][z - 1]),
        "compton": 2.0 * np.pi * (klein_nishina * atomic_lookup(z, "incoherent", x) * weight).sum(axis=1),
        "rayleigh": 2.0 * np.pi * (thomson * atomic_lookup(z, "form", x) ** 2 * weight).sum(axis=1),
        "pair": pair_cross_section(z, ENERGY),
    }


@lru_cache(maxsize=N_ELEMENTS)
def _per_gram(z: int) -> dict[str, np.ndarray]:
    """Lo de ``photon_cross_sections`` en cm²/g y en logaritmos, para interpolar."""
    per_gram = N_A / atomic_data()["weight"][z - 1]
    return {name: np.log(np.maximum(per_gram * p, 1e-300)) for name, p in photon_cross_sections(z).items()}


def element_attenuation(z: int, energy) -> dict[str, np.ndarray]:
    """Coeficientes másicos (cm²/g) de un elemento por proceso y su suma, ``total``, a cualquier ``energy`` (MeV)."""
    energy = np.asarray(energy, dtype=float)
    u, grid, logs = np.log(energy), np.log(ENERGY), _per_gram(z)
    out = {name: np.exp(np.interp(u, grid, p)) for name, p in logs.items()}
    edge, photo = atomic_data()["k_shell"][z - 1, 0], logs["photoelectric"]
    j = int(np.searchsorted(ENERGY, edge))
    if j > 1:  # en el tramo que contiene el borde K se prolonga lo que hay a cada lado
        k = np.where(energy < edge, j - 2, j)
        line = photo[k] + (u - grid[k]) * (photo[k + 1] - photo[k]) / (grid[k + 1] - grid[k])
        split = (energy > ENERGY[j - 1]) & (energy < ENERGY[j])
        out["photoelectric"] = np.where(split, np.exp(line), out["photoelectric"])
    out["total"] = sum(out.values())
    return out


def coulomb_correction(z: int) -> float:
    """``f(Z)`` de Davies, Bethe y Maximon."""
    a = (ALPHA * z) ** 2
    return a * (1.0 / (1.0 + a) + 0.20206 - 0.0369 * a + 0.0083 * a ** 2 - 0.002 * a ** 3)


def _born_pair(k: np.ndarray) -> np.ndarray:
    """Pares en el campo de una carga puntual, en ``α r_e² Z²`` (``k`` en m_e c²)."""
    k = np.maximum(k, 2.0 + 1e-9)
    e = (2.0 * k - 4.0) / (2.0 + k + 2.0 * np.sqrt(2.0 * k))
    low = 2.0 * np.pi / 3.0 * ((k - 2.0) / k) ** 3 * (
        1.0 + e / 2.0 + 23.0 / 40.0 * e ** 2 + 11.0 / 60.0 * e ** 3 + 29.0 / 960.0 * e ** 4)
    el = np.log(2.0 * k)
    t = 2.0 / k
    high = (28.0 / 9.0 * el - 218.0 / 27.0
            + t ** 2 * (6.0 * el - 3.5 + 2.0 / 3.0 * el ** 3 - el ** 2 - np.pi ** 2 / 3.0 * el + 2.0 * 1.2020569
                        + np.pi ** 2 / 6.0)
            - t ** 4 * (3.0 / 16.0 * el + 1.0 / 8.0) - t ** 6 * (29.0 / 2304.0 * el - 77.0 / 13824.0))
    return np.where(k < 4.0, low, high)


def _born_triplet(k: np.ndarray) -> np.ndarray:
    """Pares en el campo de un electrón libre, en ``α r_e²`` (ajuste de Haug, 1981)."""
    d, el = k - 4.0, np.log(2.0 * np.maximum(k, 1.0))
    steps = [
        d ** 2 * (5.6 + 20.4 * d - 10.9 * d ** 2 - 3.6 * d ** 3 + 7.4 * d ** 4) * 1e-3,
        0.582814 - 0.29842 * k + 0.04354 * k ** 2 - 0.0012977 * k ** 3,
        (3.1247 - 1.3394 * k + 0.14612 * k ** 2) / (1.0 + 0.4648 * k + 0.016683 * k ** 2),
        28.0 / 9.0 * el - 218.0 / 27.0 + (-4.0 / 3.0 * el ** 3 + 3.863 * el ** 2 - 11.0 * el + 27.9) / k,
    ]
    return np.select([k <= 4.0, k < 4.6, k < 6.0, k < 16.0], [np.zeros_like(k), *steps[:3]], steps[3])


def screening_length(z: int) -> float:
    """Radio de apantallamiento, en longitudes de Compton, que da ``ln(183 Z^-1/3)`` con apantallamiento completo."""
    return 183.0 * np.exp(-0.5) / z ** (1.0 / 3.0)


def screening_functions(b):
    """``g1`` y ``g2`` del campo exponencial (Tsai, 1974), sin el término ``4 ln R`` común a las dos."""
    b2 = b ** 2
    at = b * np.arctan(1.0 / b)
    bracket = 4.0 - 4.0 * at - 3.0 * np.log1p(1.0 / b2)
    common = -2.0 * np.log1p(b2)
    return 7.0 / 3.0 + common - 6.0 * at - b2 * bracket, 11.0 / 6.0 + common - 3.0 * at + 0.5 * b2 * bracket


def _screening_loss(k: np.ndarray, radius: float) -> np.ndarray:
    """Lo que el apantallamiento quita a la sección de una carga puntual, en ``α r_e²``.

    Es la diferencia, a alta energía, entre el campo desnudo y el exponencial, integrada en el reparto ``ε``.
    """
    edge = 1.0 / np.maximum(k, 2.0)[:, None]
    eps = edge + (1.0 - 2.0 * edge) * 0.5 * (_MU + 1.0)
    b = radius * 0.5 * edge / (eps * (1.0 - eps))
    g1, g2 = screening_functions(b)
    bare = -2.0 - 4.0 * np.log(b)  # el límite de las dos para b grande
    lost = 2.0 * (0.5 - eps) ** 2 * (bare - g1) + (bare - g2)
    return 2.0 / 3.0 * (lost * 0.5 * _MU_WEIGHT * (1.0 - 2.0 * edge)).sum(axis=1)


def pair_cross_section(z: int, energy: np.ndarray) -> np.ndarray:
    """Producción de pares en el núcleo y en los electrones (cm² por átomo)."""
    k = np.asarray(energy, float) / MEC2
    # la corrección de Coulomb de alta energía no vale cerca del umbral, donde es pequeña y cambia de signo
    coulomb = 28.0 / 9.0 * coulomb_correction(z) * np.clip(1.0 - 10.0 / k, 0.0, 1.0)
    nuclear = np.maximum(_born_pair(k) - _screening_loss(k, screening_length(z)) - coulomb, 0.0) * (k > 2.0)
    cloud = 1194.0 * np.exp(-0.5) / z ** (2.0 / 3.0)
    triplet = np.maximum(_born_triplet(k) - _screening_loss(k, cloud), 0.0) * (k > 4.0)
    return ALPHA * R_E ** 2 * (z ** 2 * nuclear + z * triplet)


def photon_coefficients(material: Compound) -> dict[str, np.ndarray]:
    """Coeficientes másicos (cm²/g) de cada proceso en ``ENERGY`` y su suma, ``total``."""
    parts = [(n, photon_cross_sections(int(z))) for z, n in zip(material.z, material.n)]
    out = {name: sum(n * p[name] for n, p in parts) for name in ("photoelectric", "compton", "rayleigh", "pair")}
    out["total"] = sum(out.values())
    return out
