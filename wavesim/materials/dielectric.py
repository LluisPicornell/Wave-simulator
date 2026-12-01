"""Propiedades dieléctricas de los tejidos (ondas de radio, microondas, ondas mm).

Modelo de Cole-Cole de 4 polos de Gabriel, Lau & Gabriel, "The dielectric
properties of biological tissues: III. Parametric models for the dielectric
spectrum of tissues", Phys. Med. Biol. 41, 2271 (1996):

    eps(w) = eps_inf + sum_n  d_eps_n / (1 + (j w tau_n)^(1 - alpha_n))  + sigma_i / (j w eps0)

Válido aproximadamente entre 10 Hz y 100 GHz. Por encima, la absorción la
domina el agua y se usa el modelo de doble Debye del agua (Kindt &
Schmuttenmaer 1996), escalado por una fracción de agua *efectiva* que se
calcula para que el modelo sea continuo en 100 GHz (ver ``water_fraction``).

Convención: ``eps = eps' - j eps''`` y conductividad efectiva
``sigma = w eps0 eps''`` (incluye las pérdidas dieléctricas).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
C0 = 299_792_458.0

PS, NS, US, MS = 1e-12, 1e-9, 1e-6, 1e-3


@dataclass(frozen=True)
class ColeCole:
    eps_inf: float
    poles: tuple[tuple[float, float, float], ...]  # (delta_eps, tau [s], alpha)
    sigma_ionic: float  # S/m

    def complex_permittivity(self, f_hz):
        w = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
        eps = np.full(w.shape, self.eps_inf, dtype=complex)
        for d_eps, tau, alpha in self.poles:
            eps = eps + d_eps / (1.0 + (1j * w * tau) ** (1.0 - alpha))
        with np.errstate(divide="ignore", invalid="ignore"):
            eps = eps + self.sigma_ionic / (1j * w * EPS0)
        return eps


# Parámetros de la tabla 1 de Gabriel et al. (1996c).
COLE_COLE: dict[str, ColeCole] = {
    "skin": ColeCole(4.0, ((32.0, 7.234 * PS, 0.0), (1100.0, 32.481 * NS, 0.20)), 0.0002),  # piel seca
    "fat": ColeCole(
        2.5,
        ((3.0, 7.958 * PS, 0.20), (15.0, 15.915 * NS, 0.10), (3.3e4, 159.155 * US, 0.05), (1e7, 7.958 * MS, 0.01)),
        0.010,
    ),
    "muscle": ColeCole(
        4.0,
        ((50.0, 7.234 * PS, 0.10), (7000.0, 353.678 * NS, 0.10), (1.2e6, 318.31 * US, 0.10), (2.5e7, 2.274 * MS, 0.0)),
        0.20,
    ),
    "blood": ColeCole(4.0, ((56.0, 8.377 * PS, 0.10), (5200.0, 132.629 * NS, 0.10)), 0.70),
    "cortical_bone": ColeCole(
        2.5,
        ((10.0, 13.263 * PS, 0.20), (180.0, 79.577 * NS, 0.20), (5e3, 159.155 * US, 0.20), (1e5, 15.915 * MS, 0.0)),
        0.020,
    ),
    "trabecular_bone": ColeCole(
        2.5,
        ((18.0, 13.263 * PS, 0.22), (300.0, 79.577 * NS, 0.25), (2e4, 159.155 * US, 0.20), (2e7, 15.915 * MS, 0.0)),
        0.070,
    ),
    "marrow": ColeCole(  # "bone marrow (not infiltrated)"
        2.5,
        ((3.0, 7.958 * PS, 0.20), (25.0, 15.915 * NS, 0.10), (5e3, 1591.549 * US, 0.10), (2e6, 15.915 * MS, 0.0)),
        0.0016,
    ),
    # "Tendon" de la tabla 1 de Gabriel et al. (1996c): ε' = 45.6 y σ = 0.76 S/m a
    # 1 GHz. Se usa para la fascia y el periostio, que son tejido conectivo denso
    # de composición parecida (colágeno tipo I y ~60-70 % de agua); es una
    # aproximación, no hay ajustes publicados para esos dos tejidos.
    "fascia": ColeCole(
        4.0,
        ((42.0, 12.243 * PS, 0.10), (60.0, 6.366 * NS, 0.10), (6e4, 318.31 * US, 0.22), (2e7, 1.326 * MS, 0.0)),
        0.25,
    ),
    # agua pura a 25 °C (Debye simple); conductividad de agua ligeramente mineralizada
    "water": ColeCole(5.2, ((73.2, 8.27 * PS, 0.0),), 0.005),
    "air": ColeCole(1.0, (), 0.0),
}

# Tejidos del cuerpo entero: parámetros de Cole-Cole de Gabriel, Lau & Gabriel (1996c). Verificados contra la
# copia de la tabla de IFAC-CNR (niremf.ifac.cnr.it, Appendix C) servida por el repositorio openSAHE (ver
# docs/validacion/tejidos_cuerpo.md, "Verificación frente a fuentes"): ε' y σ a 100 MHz y 1 GHz coinciden.
COLE_COLE.update({
    "brain_grey": ColeCole(  # "Brain (Grey Matter)"
        4.0,
        ((45.0, 7.958 * PS, 0.10), (400.0, 15.915 * NS, 0.15), (2e5, 106.157 * US, 0.22), (4.5e7, 5.305 * MS, 0.0)),
        0.020,
    ),
    "brain_white": ColeCole(  # "Brain (White Matter)"
        4.0,
        ((32.0, 7.958 * PS, 0.10), (100.0, 7.958 * NS, 0.10), (4e4, 53.052 * US, 0.30), (3.5e7, 7.958 * MS, 0.02)),
        0.020,
    ),
    "csf": ColeCole(4.0, ((65.0, 7.958 * PS, 0.10), (40.0, 1.592 * NS, 0.0)), 2.0),  # "Cerebro Spinal Fluid"
    "liver": ColeCole(
        4.0,
        ((39.0, 8.842 * PS, 0.10), (6000.0, 530.516 * NS, 0.20), (5e4, 22.736 * US, 0.20), (3e7, 15.915 * MS, 0.05)),
        0.020,
    ),
    "kidney": ColeCole(  # "Kidney" (verificado)
        4.0,
        ((47.0, 7.958 * PS, 0.10), (3500.0, 198.944 * NS, 0.22), (2.5e5, 79.577 * US, 0.22), (3e7, 4.547 * MS, 0.0)),
        0.050,
    ),
    "spleen": ColeCole(  # "Spleen" (verificado)
        4.0,
        ((48.0, 7.958 * PS, 0.10), (2500.0, 63.662 * NS, 0.15), (2e5, 265.258 * US, 0.25), (5e7, 6.366 * MS, 0.0)),
        0.030,
    ),
    "heart": ColeCole(  # "Heart"
        4.0,
        ((50.0, 7.958 * PS, 0.10), (1200.0, 159.155 * NS, 0.05), (4.5e5, 72.343 * US, 0.22), (2.5e7, 4.547 * MS, 0.0)),
        0.050,
    ),
    "lung": ColeCole(  # "Lung (Inflated)"
        2.5,
        ((18.0, 7.958 * PS, 0.10), (500.0, 63.660 * NS, 0.10), (2.5e5, 159.155 * US, 0.20), (4e7, 7.958 * MS, 0.0)),
        0.030,
    ),
    "stomach": ColeCole(  # "Stomach" (verificado)
        4.0,
        ((60.0, 7.958 * PS, 0.10), (2000.0, 79.577 * NS, 0.10), (1e5, 159.155 * US, 0.20), (4e7, 15.915 * MS, 0.0)),
        0.500,
    ),
    # "Small Intestine" (verificado: sigma = 2.2 S/m a 1 GHz coincide con la tabla)
    "intestine": ColeCole(
        4.0,
        ((50.0, 7.958 * PS, 0.10), (1e4, 159.155 * NS, 0.10), (5e5, 159.155 * US, 0.20), (4e7, 15.915 * MS, 0.0)),
        0.500,
    ),
    "cartilage": ColeCole(  # "Cartilage" (verificado)
        4.0,
        ((38.0, 13.263 * PS, 0.15), (2500.0, 144.686 * NS, 0.15), (1e5, 318.310 * US, 0.10), (4e7, 15.915 * MS, 0.0)),
        0.150,
    ),
    # Fila "Vitreous Humor" de Gabriel (verificada contra IFAC Appendix C): Debye de agua + polo de baja frecuencia.
    "vitreous": ColeCole(4.0, ((65.0, 7.234 * PS, 0.0), (30.0, 159.155 * NS, 0.10)), 1.5),
    "bladder": ColeCole(  # "Bladder" (verificado)
        2.5,
        ((16.0, 8.842 * PS, 0.10), (400.0, 159.155 * NS, 0.10), (1e5, 159.155 * US, 0.20), (1e7, 15.915 * MS, 0.0)),
        0.200,
    ),
    "lens": ColeCole(  # "Lens Cortex" (verificado)
        4.0,
        ((42.0, 7.958 * PS, 0.10), (1500.0, 79.577 * NS, 0.10), (2e5, 159.155 * US, 0.10), (4e7, 15.915 * MS, 0.0)),
        0.300,
    ),
    "nerve": ColeCole(  # "Nerve" (verificado)
        4.0,
        ((26.0, 7.958 * PS, 0.10), (500.0, 106.103 * NS, 0.15), (7e4, 15.915 * US, 0.20), (4e7, 15.915 * MS, 0.0)),
        0.006,
    ),
    "red_marrow": ColeCole(  # "Bone Marrow (Infiltrated)" (verificado)
        2.5,
        ((9.0, 14.469 * PS, 0.20), (80.0, 15.915 * NS, 0.10), (1e4, 1591.549 * US, 0.10), (2e6, 15.915 * MS, 0.10)),
        0.100,
    ),
})


# Tejidos que se modelan como mezcla lineal (por volumen) de permitividades.
# Es una aproximación simple; las reglas de mezcla rigurosas (Maxwell-Garnett,
# Bruggeman) dan valores algo distintos.
MIXTURES: dict[str, tuple[tuple[str, float], ...]] = {
    "hematoma": (("blood", 1.0),),
    "edema": (("marrow", 0.6), ("blood", 0.4)),
    "periosteum": (("fascia", 1.0),),
}

# Tejidos sin fila propia en Gabriel 1996: mezcla (por volumen) de tejidos que sí la tienen. Son sustitutos,
# no medidas.
#  - tendon: la fila "Tendon" de Gabriel es la que ya usa la fascia (ε' = 45.6, σ = 0.76 S/m a 1 GHz).
#  - disc: ~80 % agua en el núcleo y colágeno en el anillo: como el cartílago.
#  - tooth: esmalte y dentina como la cortical (matriz mineral con poca agua).
#  - fat_visceral: la misma grasa.
MIXTURES.update({
    "tendon": (("fascia", 1.0),),
    "disc": (("cartilage", 1.0),),
    "tooth": (("cortical_bone", 1.0),),
    "fat_visceral": (("fat", 1.0),),
    # cartílago del hueso en crecimiento: como el cartílago (sustituto, sin medida propia)
    "physis": (("cartilage", 1.0),),
    "epiphyseal_cartilage": (("cartilage", 1.0),),
})

GABRIEL_MAX_FREQ = 100e9


def water_double_debye(f_hz):
    """Permitividad del agua líquida a 25 °C, válida hasta ~2 THz.

    Kindt & Schmuttenmaer, J. Phys. Chem. 100, 10373 (1996).
    """
    w = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    eps_s, eps_2, eps_inf = 78.36, 4.93, 3.48
    tau1, tau2 = 8.24 * PS, 0.18 * PS
    return eps_inf + (eps_s - eps_2) / (1 + 1j * w * tau1) + (eps_2 - eps_inf) / (1 + 1j * w * tau2)


def _gabriel(key: str, f):
    """Permitividad de Gabriel (con mezclas) sin extrapolar al régimen del agua."""
    if key in MIXTURES:
        return sum(frac * _gabriel(k, f) for k, frac in MIXTURES[key])
    return COLE_COLE[key].complex_permittivity(f)


@lru_cache(maxsize=None)
def _high_frequency_terms(key: str) -> tuple[float, float]:
    """``(wf, dry)``: fracción de agua efectiva y permitividad seca real por encima de 100 GHz.

    Una tabla fija de fracciones de agua (Duck 1990) deja un salto de hasta 3x en
    la absorción al cambiar de modelo en 100 GHz (la grasa pasaba de 392 a
    1153 Np/m). En su lugar se exige continuidad en ``GABRIEL_MAX_FREQ``:

    * parte imaginaria: ``wf = Im eps_Gabriel / Im eps_agua``, recortada a [0, 1];
    * parte real: el resto del tejido se aproxima por un término seco real
      ``dry`` ajustado para que ``wf*Re eps_agua + (1-wf)*dry = Re eps_Gabriel``.
      Absorbe también la diferencia entre el Debye del tejido y el doble Debye del
      agua; no es un valor físico de la materia seca (cuando ``wf = 1`` no se puede
      ajustar y la parte real queda con el del agua).
    """
    eps_g = complex(_gabriel(key, GABRIEL_MAX_FREQ))
    eps_w = complex(water_double_debye(GABRIEL_MAX_FREQ))
    wf = float(np.clip(eps_g.imag / eps_w.imag, 0.0, 1.0))
    dry = (eps_g.real - wf * eps_w.real) / (1.0 - wf) if wf < 1.0 else 0.0
    return wf, dry


def water_fraction(key: str) -> float:
    """Fracción de agua efectiva del tejido, la que hace continua la absorción en 100 GHz."""
    return _high_frequency_terms(key)[0]


def complex_permittivity(key: str, f_hz):
    """Permitividad relativa compleja ``eps' - j eps''`` del tejido ``key``.

    Por debajo de 100 GHz usa Gabriel 1996. Por encima, la del agua escalada
    por la fracción de agua efectiva del tejido más un término seco real; ambos
    se calibran para que la permitividad sea continua en 100 GHz.
    """
    f = np.asarray(f_hz, dtype=float)
    eps = _gabriel(key, f)
    if np.any(f > GABRIEL_MAX_FREQ):
        wf, dry = _high_frequency_terms(key)
        high = wf * water_double_debye(f) + (1.0 - wf) * dry
        eps = np.where(f > GABRIEL_MAX_FREQ, high, eps)
    return eps


def permittivity_and_conductivity(key: str, f_hz: float) -> tuple[float, float]:
    """``(eps_r', sigma_eff [S/m])`` a la frecuencia dada."""
    eps = complex(complex_permittivity(key, f_hz))
    return eps.real, -eps.imag * 2.0 * np.pi * f_hz * EPS0


def wave_numbers(key: str, f_hz):
    """Constante de fase ``beta`` [rad/m] y atenuación de amplitud ``alpha`` [Np/m]
    de una onda plana en el tejido."""
    f = np.asarray(f_hz, dtype=float)
    k = 2.0 * np.pi * f / C0 * np.sqrt(complex_permittivity(key, f))
    # Con eps = eps' - j eps'', sqrt(eps) = n - j kappa → alpha = k0 * kappa
    return k.real, -k.imag


def penetration_depth(key: str, f_hz):
    """Profundidad a la que la *intensidad* cae a 1/e: ``1 / (2 alpha)`` en metros."""
    _, alpha = wave_numbers(key, f_hz)
    with np.errstate(divide="ignore"):
        return 1.0 / (2.0 * alpha)


def intrinsic_impedance(key: str, f_hz):
    return np.sqrt(MU0 / (EPS0 * complex_permittivity(key, f_hz)))
