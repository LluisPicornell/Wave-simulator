"""Tablas de transporte de los materiales de un cuerpo, listas para el núcleo de cálculo."""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import protons as pr
from . import stopping as st
from ._transport import njit
from .atoms import (ENERGY, MEC2, R_E, Compound, atomic_data, compound, photon_coefficients,
                    photon_cross_sections)

N_ANGLE, N_BREM, N_FLUOR = 128, 64, 4
#: Energías de las tablas de muestreo (una de cada cuatro de ``ENERGY``).
SAMPLING = ENERGY[::4]

#: Lo que recibe el núcleo. Las dos primeras dimensiones de los arrays de electrones son (material, carga), con 0 para
#: electrones y 1 para positrones; la última, la energía. Los de protones empiezan por ``p_``.
PhotonTables = namedtuple("PhotonTables", ["density", "majorant", "mu", "share", "x2", "form2", "x_log", "scatter",
                                           "fluor", "fluor_line"])
Tables = namedtuple("Tables", [
    *PhotonTables._fields,
    "loss", "spread", "hard", "hard_brem", "hard_ann", "transport", "range", "step", "angle_scale", "angle", "brem",
    "p_loss", "p_hard", "p_spread", "p_transport", "p_range", "p_step", "p_scale", "p_angle", "p_nuclear", "p_elastic",
    "p_mass", "p_number", "p_local", "p_share", "p_forward"])


@dataclass(frozen=True)
class Precision:
    """Lo que decide entre exactitud y tiempo.

    ``photon_cut`` y ``electron_cut`` (MeV): por debajo, la energía se deja donde está. Un electrón de 0.1 MeV recorre
    0.14 mm de agua. ``max_deflection``: desviación media ``<1 - cos θ>`` por paso condensado. ``max_loss``: fracción de
    la energía por paso. Reducir cualquiera de las dos acorta los pasos.
    """

    photon_cut: float = 0.01
    electron_cut: float = 0.1
    max_deflection: float = 0.1
    max_loss: float = 0.08

    def __post_init__(self):
        if self.photon_cut < 2.0 * ENERGY[0] or self.electron_cut < 5.0 * ENERGY[0]:
            raise ValueError("los cortes mínimos son 2 keV para fotones y 5 keV para electrones")
        if not 0 < self.max_deflection <= 0.5 or not 0 < self.max_loss <= 0.3:
            raise ValueError("max_deflection va de 0 a 0.5 y max_loss, de 0 a 0.3")


# --------------------------------------------------------------------------
# Colisiones que se simulan una a una
# --------------------------------------------------------------------------
def hard_collisions(material: Compound, energy: np.ndarray, cut: float, positron: bool) -> np.ndarray:
    """Colisiones con electrones que ceden más de ``cut`` (cm²/g): Møller o Bhabha."""
    tau, beta2 = energy / MEC2, st.beta_squared(energy)
    d = np.minimum(cut / energy, 1.0 if positron else 0.5)
    scale = 2.0 * np.pi * R_E ** 2 * MEC2 / energy * material.electrons_per_gram
    if positron:
        y = 1.0 / (tau + 2.0)
        z = 1.0 - 2.0 * y
        b1, b2, b3, b4 = 2.0 - y ** 2, z * (3.0 + y ** 2), z ** 2 + z ** 3, z ** 3
        total = ((1.0 / d - 1.0) / beta2 + b1 * np.log(d) + b2 * (1.0 - d) - b3 * (1.0 - d ** 2) / 2.0
                 + b4 * (1.0 - d ** 3) / 3.0)
    else:
        a, b = (tau / (tau + 1.0)) ** 2, (2.0 * tau + 1.0) / (tau + 1.0) ** 2
        total = (1.0 / d - 1.0 / (1.0 - d) + a * (0.5 - d) - b * np.log((1.0 - d) / d)) / beta2
    return scale * np.maximum(total, 0.0)


def soft_spread(material: Compound, energy: np.ndarray, cut: float, positron: bool) -> np.ndarray:
    """Varianza de lo que se pierde en las colisiones de menos de ``cut`` (MeV² cm²/g)."""
    tau, beta2 = energy / MEC2, st.beta_squared(energy)
    d = np.minimum(cut / energy, 1.0 if positron else 0.5)
    scale = 2.0 * np.pi * R_E ** 2 * MEC2 * energy * material.electrons_per_gram
    if positron:
        y = 1.0 / (tau + 2.0)
        z = 1.0 - 2.0 * y
        b1, b2, b3, b4 = 2.0 - y ** 2, z * (3.0 + y ** 2), z ** 2 + z ** 3, z ** 3
        return scale * (d / beta2 - b1 * d ** 2 / 2.0 + b2 * d ** 3 / 3.0 - b3 * d ** 4 / 4.0 + b4 * d ** 5 / 5.0)
    a, b = (tau / (tau + 1.0)) ** 2, (2.0 * tau + 1.0) / (tau + 1.0) ** 2
    exchange = 1.0 / (1.0 - d) + 2.0 * np.log(1.0 - d) - 1.0 + d
    return scale / beta2 * (d + exchange + a * d ** 3 / 3.0 + b * (np.log(1.0 - d) + d))


def annihilation(material: Compound, energy: np.ndarray) -> np.ndarray:
    """Aniquilación en vuelo (Heitler), en cm²/g."""
    g = 1.0 + energy / MEC2
    root = np.sqrt(g ** 2 - 1.0)
    per_electron = np.pi * R_E ** 2 / (g + 1.0) * (
        (g ** 2 + 4.0 * g + 1.0) / (g ** 2 - 1.0) * np.log(g + root) - (g + 3.0) / root)
    return per_electron * material.electrons_per_gram


def _brem_tables(material: Compound, cut: float) -> tuple[np.ndarray, np.ndarray]:
    """Sección de los fotones de más de ``cut`` y, por energía, los cuantiles de ``ln(k / cut) / ln(E / cut)``."""
    u = np.linspace(0.0, 1.0, 200)
    above = np.maximum(ENERGY, 1.001 * cut)
    kappa = np.exp(np.log(cut / above)[:, None] * (1.0 - u))
    p = sum(n * st.bremsstrahlung_spectrum(z, above, kappa) for z, n in zip(material.z.tolist(), material.n))
    c = np.cumsum(0.5 * (p[:, 1:] + p[:, :-1]), axis=1)
    total = np.where(ENERGY > above * 0.9999, c[:, -1] * (u[1] - u[0]) * np.log(above / cut), 0.0)
    q = np.linspace(0.0, 1.0, N_BREM)
    return total, np.array([np.interp(q, np.concatenate([[0.0], row]) / row[-1], u) for row in c[::4]])


# --------------------------------------------------------------------------
# Dispersión múltiple
# --------------------------------------------------------------------------
def _moments(eta: np.ndarray) -> tuple[np.ndarray, ...]:
    """``∫ μⁿ / (μ + η)² dμ`` de 0 a 1 para ``n`` = 0, 1, 2 y 3."""
    log = np.log1p(1.0 / eta)
    return (1.0 / (eta * (1.0 + eta)), log - 1.0 / (1.0 + eta), 1.0 - 2.0 * eta * log + eta / (1.0 + eta),
            0.5 - 2.0 * eta + 3.0 * eta ** 2 * log - eta ** 2 / (1.0 + eta))


def single_scattering(transport: np.ndarray, second: np.ndarray, tail: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(η, b)`` de la forma ``(1 - b μ) / (μ + η)²`` que reproduce esas tres cifras de ``scattering_power``.

    ``η`` es el apantallamiento y ``b``, lo que el espín quita a los ángulos grandes: a 1 MeV, casi todo hacia atrás.
    """
    b = np.zeros_like(tail)
    for _ in range(6):
        lo, hi = np.full_like(tail, 1e-14), np.full_like(tail, 10.0)
        for _ in range(60):
            eta = np.sqrt(lo * hi)
            _, m1, m2, m3 = _moments(eta)
            above = m1 - b * m2 > transport / tail
            lo, hi = np.where(above, eta, lo), np.where(above, hi, eta)
        b = np.clip((m2 - second / tail) / m3, -2.0, 1.0)
    return eta, b


@njit(cache=True)
def goudsmit_saunderson(eta: float, b: float, collisions: float, mu: np.ndarray) -> np.ndarray:
    """Densidad en ``μ = (1 - cos θ) / 2`` tras ``collisions`` colisiones de media.

    Es la suma exacta de Goudsmit y Saunderson para ``(1 - b μ) / (μ + η)²``, cuyos momentos de Legendre salen de las
    funciones de segunda especie ``Q_l(1 + 2 η)``. No incluye el ``exp(-n)`` que no ha chocado ninguna vez.
    """
    y, x = 1.0 + 2.0 * eta, 1.0 - 2.0 * mu
    log = np.log1p(1.0 / eta)
    q_old, q = 0.5 * log, 0.5 * y * log - 1.0  # Q0 y Q1
    p_old, p = np.ones_like(x), x
    zeta = np.arccosh(y)
    a2, a1 = (1.0 + b * eta) / (eta * (1.0 + eta)), 2.0 * b
    norm = a2 - a1 * q_old
    none = np.exp(-collisions)
    # la primera colisión se suma exacta y acelera la serie; el factor (2l + 1) normaliza la densidad en μ
    out = collisions * none * (1.0 - b * mu) / (mu + eta) ** 2 / norm + 1.0 - none * (1.0 + collisions)
    for order in range(1, 20000):
        g = (a2 * order * (q_old - y * q) - a1 * q) / norm
        term = np.exp(-collisions * (1.0 - g)) - none * (1.0 + collisions * g)
        out += (2 * order + 1) * term * p
        if (2 * order + 1) * abs(term) < 1e-7 or order * zeta > 12.0:
            break
        q_old, q = q, ((2 * order + 1) * y * q - order * q_old) / (order + 1)
        p_old, p = p, ((2 * order + 1) * x * p - order * p_old) / (order + 1)
    return np.maximum(out, 0.0)


def _angle_tables(step: np.ndarray, power: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Cuantiles de la desviación en un paso de fuerza ``step = <1 - cos θ>`` para cada energía de ``SAMPLING``.

    Se guardan en ``w = μ (1 + a) / (μ + a)``, donde la densidad es casi plana, y ``a`` va aparte. El cuantil ``t`` de
    la tabla corresponde a la probabilidad ``1 - (1 - t)²``.
    """
    eta, b = single_scattering(*power)
    m0, m1, m2, _ = _moments(eta)
    collisions = step * (m0 - b * m1) / (2.0 * (m1 - b * m2))
    scale = np.maximum(0.25 * step, eta)
    w = 1.0 - np.linspace(1.0, 0.0, 400) ** 1.5  # más puntos en la cola
    q = 1.0 - np.linspace(1.0, 0.0, N_ANGLE) ** 2
    out = np.empty((step.size, N_ANGLE))
    for i in range(step.size):
        a = scale[i]
        mu = a * w / (1.0 + a - w)
        p = goudsmit_saunderson(eta[i], b[i], collisions[i], mu) * a * (1.0 + a) / (1.0 + a - w) ** 2
        c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(w))])
        none = np.exp(-collisions[i])
        c = none + (1.0 - none) * c / c[-1]
        out[i] = np.where(q <= none, 0.0, np.interp(q, c, w))
    return scale, out


# --------------------------------------------------------------------------
# Montaje
# --------------------------------------------------------------------------
def _csda(energy: np.ndarray, loss: np.ndarray) -> np.ndarray:
    """Alcance (g/cm²) por integración de ``1 / S``; por debajo de la primera energía, ``E / S``."""
    u = np.log(energy)
    f = energy / loss
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(u))]) + 0.6 * f[0]


def _photon_tables(material: Compound, energy: np.ndarray) -> dict[str, np.ndarray]:
    mu = photon_coefficients(material)
    order = ("compton", "photoelectric", "rayleigh")
    share = np.cumsum([mu[k] / mu["total"] for k in order], axis=0)
    d = atomic_data()
    x = d["x_grid"]
    fine = np.geomspace(x[0], x[-1], 256)
    form2 = sum(n * np.exp(2.0 * np.interp(np.log(fine), np.log(x), d["form"][z - 1]))
                for z, n in zip(material.z, material.n))
    x2 = fine ** 2
    cumulative = np.concatenate([[form2[0] * x2[0]], form2[0] * x2[0] + np.cumsum(
        0.5 * (form2[1:] + form2[:-1]) * np.diff(x2))])
    scatter = sum(n * np.interp(np.log(fine), np.log(x), d["incoherent"][z - 1])
                  for z, n in zip(material.z, material.n)) / material.electrons_per_gram
    # elementos pesados: probabilidad de que un fotoeléctrico deje un hueco en la capa K y se vea su fluorescencia
    fluor, line = np.zeros((N_FLUOR, ENERGY.size)), np.zeros((N_FLUOR, 4))
    heavy = [i for i in np.argsort(-material.z) if material.z[i] >= 15][:N_FLUOR]
    for j, i in enumerate(heavy):
        z = int(material.z[i])
        edge, jump, width, alpha, beta, part = d["k_shell"][z - 1]
        if jump <= 1.0:
            continue
        own = material.n[i] * photon_cross_sections(z)["photoelectric"] / mu["photoelectric"]
        fluor[j] = own * (1.0 - 1.0 / jump) * width * (ENERGY > edge)
        line[j] = edge, alpha, beta, part
    return {"mu": mu["total"], "share": share, "x2": x2, "form2": cumulative, "scatter": np.clip(scatter, 0.0, 1.0),
            "fluor": np.cumsum(fluor, axis=0), "fluor_line": line, "x_log": np.log(fine)}


@lru_cache(maxsize=256)
def _material_tables(key: str, precision: Precision) -> dict[str, np.ndarray]:
    m, cut = compound(key), precision.electron_cut
    out = _photon_tables(m, ENERGY)
    photons, out["brem"] = _brem_tables(m, precision.photon_cut)
    radiated = st.radiative_stopping(m, ENERGY, precision.photon_cut)
    step = _step(precision)
    rows = []
    for positron in (False, True):
        loss = st.collision_stopping(m, ENERGY, positron, cut) + radiated
        gone = annihilation(m, ENERGY) if positron else np.zeros_like(ENERGY)
        power = st.scattering_power(m, ENERGY, positron=positron, cut=cut, step=np.interp(ENERGY, SAMPLING, step))
        scale, angle = _angle_tables(step, tuple(p[::4] for p in power))
        rows.append({"loss": loss, "hard": hard_collisions(m, ENERGY, cut, positron) + photons + gone,
                     "spread": soft_spread(m, ENERGY, cut, positron), "hard_brem": photons, "hard_ann": gone,
                     "transport": power[0], "range": _csda(ENERGY, loss), "angle_scale": scale, "angle": angle})
    out.update({name: np.array([row[name] for row in rows]) for name in rows[0]})
    out.update(_proton_tables(m, precision))
    return out


def _proton_tables(m: Compound, precision: Precision) -> dict[str, np.ndarray]:
    loss, hard, spread = pr.restricted_stopping(m, ENERGY, precision.electron_cut)
    scale, angle = pr.proton_angles(_proton_step(precision), SAMPLING, m, N_ANGLE)
    return {"p_loss": loss, "p_hard": hard, "p_spread": spread, "p_transport": st.proton_scattering(m, ENERGY)[0],
            "p_range": _csda(ENERGY, st.proton_stopping(m, ENERGY)), "p_scale": scale, "p_angle": angle,
            "p_nuclear": np.cumsum(pr.nuclear_cross_sections(m, ENERGY), axis=0),
            "p_elastic": pr.elastic_angles(m, SAMPLING), "p_mass": np.array(pr.mean_nucleus(m))}


@lru_cache(maxsize=8)
def _proton_step(precision: Precision) -> np.ndarray:
    """La de los protones: pasos más cortos, porque se desvían tan poco que la bisagra se notaría en un haz fino."""
    water = compound("water")
    energy = np.maximum(SAMPLING, st.PROTON_MIN)
    loss = 0.25 * precision.max_loss * energy
    return loss * st.proton_scattering(water, energy)[0] / st.proton_stopping(water, energy)


@lru_cache(maxsize=8)
def _step(precision: Precision) -> np.ndarray:
    """Fuerza de dispersión ``<1 - cos θ>`` de cada paso, para las energías de ``SAMPLING``.

    Es la misma en todos los materiales, la que conviene al agua: así un paso puede cruzar de uno a otro sin pararse.
    """
    water = compound("water")
    loss = st.collision_stopping(water, SAMPLING, cut=precision.electron_cut)
    transport = st.scattering_power(water, SAMPLING, cut=precision.electron_cut)[0]
    return np.minimum(precision.max_deflection, precision.max_loss * SAMPLING * transport / loss)


def photon_tables(keys: list[str]) -> PhotonTables:
    """Lo que necesita un cálculo sólo de fotones: se construye en centésimas de segundo y no en segundos."""
    parts = [_photon_tables(compound(k), ENERGY) for k in keys]
    joined = {name: np.array([part[name] for part in parts]) for name in parts[0]}
    rho = np.array([compound(k).density for k in keys])
    joined.update(density=rho, majorant=(joined["mu"] * rho[:, None]).max(axis=0), x2=parts[0]["x2"],
                  x_log=parts[0]["x_log"])
    return PhotonTables(**joined)


def build_tables(keys: list[str], density: np.ndarray | None = None, precision: Precision = Precision()) -> Tables:
    """Tablas de los materiales ``keys``. ``density`` (g/cm³): la de cada uno en el cuerpo, si no es la nominal."""
    rho = np.array([compound(k).density for k in keys]) if density is None else np.asarray(density, float)
    parts = [_material_tables(k, precision) for k in keys]
    joined = {name: np.array([part[name] for part in parts]) for name in parts[0]}
    joined.update(density=rho, majorant=(joined["mu"] * rho[:, None]).max(axis=0), step=_step(precision),
                  x2=parts[0]["x2"], x_log=parts[0]["x_log"], p_step=_proton_step(precision),
                  **{f"p_{name}": v for name, v in pr.nuclear_products(SAMPLING).items()})
    return Tables(**joined)
