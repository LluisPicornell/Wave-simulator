"""Propiedades acústicas y elásticas de los tejidos (ultrasonido).

Valores representativos a ~37 °C dentro de los rangos publicados en:
  - F. A. Duck, *Physical Properties of Tissue* (1990).
  - IT'IS Foundation Tissue Properties Database v4.1 (Hasgall et al., 2022).
  - T. D. Mast, "Empirical relationships between acoustic parameters in human
    soft tissues", ARLO 1, 37 (2000).
  - Velocidad de cizalla del hueso cortical: Bossy et al. (2004), Grimal et al.

La variabilidad entre personas es grande (±5 % en velocidad, ±50 % en
atenuación). El hueso trabecular se trata como medio efectivo homogéneo y sus
valores son especialmente inciertos.

Atenuación: ``alpha(f) = alpha0 * f[MHz]**y`` en dB/cm. Para el hueso se
supone el mismo factor de calidad Q para ondas P y S, lo que da
``alpha_s = alpha_p * c_p / c_s``.

Fascia y periostio (tejido conectivo denso, colágeno tipo I) son
**estimaciones**: no hay medidas directas a 37 °C de su velocidad y su
atenuación. Se toma la densidad del tejido conectivo de ICRU-44 (1120 kg/m³)
y una velocidad intermedia entre la piel (1615 m/s) y el tendón medido
perpendicular a las fibras (~1650-1700 m/s; a lo largo de ellas, ~1750 m/s,
Duck 1990), que es como la cruza el haz de una ecografía. La atenuación
(2.5 dB/(cm·MHz)) se pone entre la de la piel y la del tendón. Lo que las hace
ecogénicas en la imagen es el salto de impedancia con la grasa
(R ≈ 0.17) y su textura fibrosa (``SCATTER_STRENGTH``).

Verificación (dic. 2026, ``docs/validacion/verificacion_valores.md``): piel, grasa, músculo, sangre, médula,
cortical (atenuación), trabecular y cartílago caen dentro de los intervalos publicados (texto completo, resumen o
tablas secundarias). La cortical isótropa (3500 m/s) queda entre la velocidad radial medida (3022-3374 m/s ex vivo,
3200 in vivo) y la axial (~3950): un 6-9 % más rápida que la radial que recorre el haz de la ecografía; el tensor
``CORTICAL_STIFFNESS`` da 3221 / 4024 m/s, compatible con ambas. La densidad (1908) y la onda S (1800) de la cortical
coinciden con el fémur humano (1900 ± 70 kg/m³; S de 1717-1806 m/s; Espinoza Orías et al. 2009). Fascia, periostio,
edema, hematoma (salvo su atenuación) y fisis siguen sin verificar.

Los tejidos blandos tienen módulos de cizalla de kPa (ondas S de pocos m/s que
se atenúan en micras a frecuencias de MHz), así que se tratan como fluidos
(``c_s = 0``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DB_PER_NEPER = 20.0 / np.log(10.0)  # 8.686


@dataclass(frozen=True)
class AcousticProps:
    density: float  # kg/m^3
    c_p: float  # velocidad de onda longitudinal (P), m/s
    c_s: float = 0.0  # velocidad de onda de cizalla (S), m/s; 0 = fluido
    alpha_p: float = 0.0  # dB/(cm·MHz^y)
    alpha_s: float = 0.0  # dB/(cm·MHz^y)
    y: float = 1.0  # exponente de la ley de potencia

    @property
    def impedance(self) -> float:
        """Impedancia acústica Z = rho * c (Rayl = kg/(m²·s))."""
        return self.density * self.c_p

    def alpha_np_per_m(self, f_hz: float, shear: bool = False) -> float:
        """Atenuación de amplitud en Np/m a la frecuencia ``f_hz``."""
        a0 = self.alpha_s if shear else self.alpha_p
        return a0 * (f_hz / 1e6) ** self.y * 100.0 / DB_PER_NEPER


ACOUSTIC: dict[str, AcousticProps] = {
    # agua a ~22 °C (como gel de acoplamiento); atenuación ∝ f^2
    "water": AcousticProps(1000.0, 1500.0, 0.0, 0.0022, 0.0, 2.0),
    # el aire refleja prácticamente todo el ultrasonido (por eso se usa gel)
    "air": AcousticProps(1.2, 343.0, 0.0, 1.6, 0.0, 1.0),
    "skin": AcousticProps(1109.0, 1615.0, 0.0, 1.8, 0.0, 1.0),
    "fat": AcousticProps(911.0, 1450.0, 0.0, 0.6, 0.0, 1.0),
    "muscle": AcousticProps(1090.0, 1580.0, 0.0, 1.09, 0.0, 1.0),
    "blood": AcousticProps(1050.0, 1578.0, 0.0, 0.2, 0.0, 1.2),
    "cortical_bone": AcousticProps(1908.0, 3500.0, 1800.0, 5.0, 9.7, 1.0),
    "trabecular_bone": AcousticProps(1178.0, 2100.0, 1000.0, 15.0, 31.5, 1.0),
    # médula amarilla de la diáfisis: casi toda grasa
    "marrow": AcousticProps(980.0, 1450.0, 0.0, 0.6, 0.0, 1.0),
    # sangre coagulada en el foco de fractura
    "hematoma": AcousticProps(1060.0, 1580.0, 0.0, 0.3, 0.0, 1.2),
    # médula con más agua por el edema
    "edema": AcousticProps(1010.0, 1500.0, 0.0, 0.5, 0.0, 1.0),
    # tejido conectivo denso (estimación, ver arriba)
    "fascia": AcousticProps(1120.0, 1650.0, 0.0, 2.5, 0.0, 1.0),
    # capa fibrosa del periostio: como la fascia (estimación)
    "periosteum": AcousticProps(1120.0, 1650.0, 0.0, 2.5, 0.0, 1.0),
}

# ---------------------------------------------------------------------------
# Tejidos del cuerpo entero
# ---------------------------------------------------------------------------
# Fuentes: Duck (1990), IT'IS v4.1 (Hasgall et al. 2022) y ICRU 61 (1998), tal como los recordaba el autor;
# la base de datos y los libros NO eran accesibles al escribir esta tabla (sólo había red hacia PyPI), así
# que NINGUNA cifra de este bloque está verificada contra la fuente. Incertidumbre típica: ±3-5 % en
# densidad y velocidad P, ±50 % en la atenuación. Los marcados "est." son estimaciones por analogía con otro
# tejido (±10 % en velocidad, factor 2 en atenuación). Detalle en docs/validacion/tejidos_cuerpo.md.
ACOUSTIC.update({
    # PULMÓN INFLADO, el caso extremo. El aire de los alvéolos (Z = 4e-4 MRayl) hace que el haz se refleje
    # casi por completo en la pleura y que lo poco que entra se disperse y absorba en milímetros. Se trata
    # como medio efectivo homogéneo con los valores del pulmón inflado de IT'IS/Duck (rho = 394 kg/m³,
    # c = 599 m/s, Z = 0.24 MRayl, 41 dB/(cm·MHz)), no como aire (343 m/s, 1.2 kg/m³) ni con la c ~ 30-300
    # m/s de la mezcla ideal de Wood. Consecuencias: R = -0.76 músculo→pulmón (una cota INFERIOR de la
    # reflexión real, que con aire libre sería -0.9995) y 41 dB/cm/MHz de atenuación, que extingue el haz en
    # ~1 mm a 3 MHz. No desestabiliza el FDTD: c_p = 599 m/s es menor que la del resto de tejidos, así que
    # el paso de tiempo lo sigue fijando el más rápido (hueso o diente), y los mecanismos GSLS de pesos
    # grandes son estables (comprobado en tests/test_materials_body.py: 60 µs a 1 MHz sin NaN, estable).
    # Sí exige malla fina: a f0 con dx = lambda_agua/10 sólo hay 4 puntos por longitud de onda en el pulmón
    # (el solver avisa); la onda transmitida está tan atenuada que no importa para imagen, pero la
    # reflexión de la pleura es la que cuenta y esa se resuelve bien.
    "lung": AcousticProps(394.0, 599.0, 0.0, 41.0, 0.0, 1.0),
    # cerebro: Duck 1990 da 0.6-0.8 dB/(cm·MHz); el LCR se trata como agua con sales
    "brain_grey": AcousticProps(1045.0, 1560.0, 0.0, 0.6, 0.0, 1.0),
    "brain_white": AcousticProps(1041.0, 1550.0, 0.0, 0.8, 0.0, 1.0),
    "csf": AcousticProps(1007.0, 1504.0, 0.0, 0.0022, 0.0, 2.0),
    "liver": AcousticProps(1079.0, 1595.0, 0.0, 0.5, 0.0, 1.1),
    "kidney": AcousticProps(1050.0, 1558.0, 0.0, 1.0, 0.0, 1.0),
    "spleen": AcousticProps(1089.0, 1567.0, 0.0, 0.5, 0.0, 1.0),
    "heart": AcousticProps(1081.0, 1576.0, 0.0, 0.52, 0.0, 1.0),
    # est.: paredes musculares de órganos huecos, por analogía con el músculo y la piel
    "stomach": AcousticProps(1088.0, 1550.0, 0.0, 0.8, 0.0, 1.0),
    "intestine": AcousticProps(1030.0, 1550.0, 0.0, 0.8, 0.0, 1.0),
    "bladder": AcousticProps(1040.0, 1570.0, 0.0, 0.8, 0.0, 1.0),
    # Sólidos blandos con onda S (est.). La velocidad de cizalla a MHz no está medida de forma fiable: se
    # eligen valores plausibles (cientos de m/s, órdenes de magnitud por debajo del hueso) con el mismo Q
    # para P y S (alpha_s = alpha_p c_p / c_s, como el hueso), de modo que la onda S se extingue en décimas
    # de milímetro y casi no transporta energía. Con dx = lambda_agua/10 la onda S no está resuelta (el
    # solver avisa de los puntos por longitud de onda); para resolverla haría falta dx ~ 0.05 mm a 1 MHz.
    "cartilage": AcousticProps(1100.0, 1665.0, 400.0, 1.5, 1.5 * 1665.0 / 400.0, 1.0),
    # a lo largo de las fibras ~1750 m/s (Duck 1990, como se cita arriba para la fascia); atenuación est.
    "tendon": AcousticProps(1142.0, 1750.0, 500.0, 4.7, 4.7 * 1750.0 / 500.0, 1.0),
    "disc": AcousticProps(1100.0, 1620.0, 0.0, 1.5, 0.0, 1.0),
    "vitreous": AcousticProps(1005.0, 1532.0, 0.0, 0.1, 0.0, 1.0),
    "lens": AcousticProps(1100.0, 1640.0, 0.0, 2.0, 0.0, 1.0),
    # est.: dentina (~3600-3800 m/s) con algo de esmalte (~6000 m/s) como un solo tejido
    "tooth": AcousticProps(2200.0, 4000.0, 2000.0, 5.0, 5.0 * 4000.0 / 2000.0, 1.0),
    "nerve": AcousticProps(1075.0, 1600.0, 0.0, 1.5, 0.0, 1.0),
    # médula roja: ~40 % grasa y ~40 % agua (est., entre la médula amarilla y el edema)
    "red_marrow": AcousticProps(1030.0, 1500.0, 0.0, 0.8, 0.0, 1.0),
    # misma grasa que la subcutánea (la grasa de distintas localizaciones coincide en ~5 %)
    "fat_visceral": AcousticProps(911.0, 1450.0, 0.0, 0.6, 0.0, 1.0),
})

# ---------------------------------------------------------------------------
# Cartílago del hueso en crecimiento (fantomas pediátricos)
# ---------------------------------------------------------------------------
# Cartílago hialino articular: velocidad "típicamente 1630 m/s" en tejido normal y atenuación de 1-147 dB/mm
# entre 5 y 100 MHz (revisión de Nieminen et al., Crit Rev Biomed Eng 37:461, 2009; comprobado en el resumen de
# PubMed, PMID 20565380, dic. 2026).
# A 5 MHz, ~1 dB/mm = 10 dB/cm, es decir, ~2 dB/(cm·MHz). Cartílago bovino a 30 MHz: 1758 ± 107 m/s
# perpendicular a la superficie y 1617 ± 55 m/s paralelo (también vía búsqueda). La densidad (1100 kg/m³)
# es la del cartílago de ICRU 44 que ya usa la tabla de rayos X.
# - epiphyseal_cartilage: cartílago hialino de la epífisis sin osificar. Se toma 1630 m/s y 1.5 dB/(cm·MHz)
#   (atenuación: estimación por debajo del valor articular, que incluye frecuencias altas).
# - physis: cartílago de crecimiento, más celular e hidratado (columnas de condrocitos) e hipoecoico en la
#   ecografía. No se encontró una medida directa de su velocidad: 1600 m/s, 1080 kg/m³ y 1.0 dB/(cm·MHz)
#   son estimaciones (no verificado) entre el cartílago hialino y el agua.
# Los dos se tratan como fluidos (c_s = 0), a diferencia de "cartilage" (400 m/s, del atlas de cuerpo entero):
# su onda S a MHz se extingue en micras y, con c_s > 0, la malla del ecógrafo (λ/8 en agua) no la resolvería.
ACOUSTIC.update({
    "physis": AcousticProps(1080.0, 1600.0, 0.0, 1.0, 0.0, 1.0),
    "epiphyseal_cartilage": AcousticProps(1100.0, 1630.0, 0.0, 1.5, 0.0, 1.0),
})


# ---------------------------------------------------------------------------
# No linealidad acústica: parámetro B/A
# ---------------------------------------------------------------------------
# B/A es el cociente de los coeficientes de 2.º y 1.er orden del desarrollo de Taylor de la ecuación de estado
# p(rho) a entropía constante; el coeficiente de no linealidad de una onda plana es beta = 1 + B/(2A) (el 1 es
# la convección). Sólo se usa con ``ElasticSolver(nonlinear=True)`` y sólo en los fluidos (c_s = 0): en el
# hueso y demás sólidos la propagación sigue siendo lineal (su no linealidad elástica tiene otras constantes,
# de tercer orden, que no se modelan).
# Fuentes, comprobadas en búsquedas web (nov. 2026) sólo a través de revisiones que citan las tablas de
# F. A. Duck, "Nonlinear acoustics in diagnostic ultrasound", Ultrasound Med. Biol. 28:1 (2002), no en el
# original:
#   - agua: 4.96 a 20 °C y 5.38 a 40 °C (se toma 5.0, el agua del acoplamiento está a ~20-22 °C);
#   - sangre entera: 6.1 a 26 °C;
#   - tejido blando graso: 9.6-11.3 (se toma 10.0 para la grasa y la médula amarilla);
#   - hígado humano: 7.6 ± 0.8;
#   - tejidos blandos no grasos: 6.3-8.0 (Frizzell 1984: "la mayoría entre 7 y 8, salvo la grasa, ~11").
# Los demás son (no verificado): músculo 7.4 (valor citado a menudo, no encontrado en las revisiones
# consultadas) y, por analogía, 7.0 (centro del intervalo no graso) para los tejidos sin dato propio.
# Incertidumbre típica ±10 % y dependencia de la temperatura (~+0.02 /°C en el agua).
B_OVER_A: dict[str, float] = {
    "water": 5.0,
    "air": 0.4,  # gas ideal: B/A = gamma - 1 (teoría, Hamilton & Blackstock cap. 2)
    "csf": 5.0,  # como el agua (no verificado)
    "vitreous": 5.0,  # como el agua (no verificado)
    "blood": 6.1,
    "hematoma": 6.1,  # como la sangre (no verificado)
    "fat": 10.0,
    "fat_visceral": 10.0,
    "marrow": 10.0,  # médula amarilla, casi toda grasa (no verificado)
    "liver": 7.6,
    "muscle": 7.4,  # (no verificado)
    "edema": 6.0,  # médula con más agua: entre agua y tejido blando (no verificado)
    "red_marrow": 8.0,  # ~40 % grasa y ~40 % agua (no verificado)
}

#: Valor por defecto de los tejidos blandos sin dato propio (no verificado, centro del intervalo 6.3-8.0).
B_OVER_A_SOFT_DEFAULT = 7.0


def b_over_a(key: str) -> float:
    """Parámetro de no linealidad B/A del tejido ``key`` (por defecto el de los tejidos blandos no grasos)."""
    return B_OVER_A.get(key, B_OVER_A_SOFT_DEFAULT)


def nonlinearity_coefficient(key: str) -> float:
    """Coeficiente de no linealidad de onda plana ``beta = 1 + B/(2A)``."""
    return 1.0 + 0.5 * b_over_a(key)

@dataclass(frozen=True)
class TransverseIsotropy:
    """Rigideces (Pa) de un sólido transversalmente isótropo con el eje de simetría a lo largo del hueso.

    Notación de Voigt con 3 = eje del hueso y 1, 2 = plano transversal
    (radial y circunferencial): ``c_t = C11 = C22``, ``c_a = C33``,
    ``c_ta = C13 = C23``, ``g_a = C44 = C55`` (cizalla en los planos que
    contienen el eje) y ``g_t = C66 = (C11 - C12)/2`` (cizalla en el plano
    transversal).
    """

    c_t: float
    c_a: float
    c_ta: float
    g_a: float
    g_t: float

    def plane(self, view: str) -> tuple[float, float, float, float]:
        """``(C11, C33, C13, C55)`` en el plano del corte, con x lateral y z en profundidad.

        - ``"longitudinal"``: el eje del hueso va a lo largo de x y z es radial.
        - ``"cross_section"``: el corte es el plano de isotropía transversa,
          así que el medio es isótropo en el plano (``C13 = C11 - 2 C55``).
        """
        if view == "longitudinal":
            return self.c_a, self.c_t, self.c_ta, self.g_a
        if view == "cross_section":
            return self.c_t, self.c_t, self.c_t - 2.0 * self.g_t, self.g_t
        raise ValueError(f"corte desconocido '{view}' (use 'longitudinal' o 'cross_section')")


#: Cortical humana anisótropa (tibia): medidas ultrasónicas de Rho (Ultrasonics
#: 34:777, 1996) en 96 muestras de la tibia de 8 cadáveres, como las resume el
#: resumen de Hoffmeister et al. (Med Biol Eng Comput 38:333, 2000):
#: c11 = 19.5, c22 = 20.1, c33 = 30.9, c44 = 5.72, c55 = 5.17, c66 = 4.05 y
#: c23 = 12.5 GPa (verificado en el resumen; el texto completo no era
#: accesible). La tibia es casi transversalmente isótropa y se reduce a
#: 5 constantes: ``c_t`` = media de c11 y c22, ``g_a`` = media de c44 y c55 y
#: ``c_ta`` = c23 (**no verificado**: c13, el acoplamiento radial-axial que
#: usa el corte longitudinal, no aparecía en el resumen; se supone igual a
#: c23). C12 = c_t - 2·c66 = 11.7 GPa sale de la isotropía transversa. Como
#: comprobación, este tensor da los módulos de Young del resumen: 21.0 GPa
#: a lo largo del eje (publicado: 20.9) y 11.8 GPa perpendicular (11.8).
#: La densidad de las muestras no se pudo verificar: se usa la de la tabla
#: (1908 kg/m³), con la que salen ondas P de 4024 m/s axial y 3221 m/s radial
#: y ondas S de 1690 m/s (planos con el eje) y 1457 m/s (plano transversal),
#: frente a 3500 y 1800 m/s de la cortical isótropa.
CORTICAL_STIFFNESS = TransverseIsotropy(c_t=19.8e9, c_a=30.9e9, c_ta=12.5e9, g_a=5.445e9, g_t=4.05e9)


def acoustic(key: str) -> AcousticProps:
    return ACOUSTIC[key]


def reflection_coefficient(key1: str, key2: str) -> float:
    """Coeficiente de reflexión de presión a incidencia normal de 1 hacia 2."""
    z1, z2 = ACOUSTIC[key1].impedance, ACOUSTIC[key2].impedance
    return (z2 - z1) / (z2 + z1)


def intensity_transmission(key1: str, key2: str) -> float:
    """Fracción de intensidad transmitida a incidencia normal (1 - R²)."""
    z1, z2 = ACOUSTIC[key1].impedance, ACOUSTIC[key2].impedance
    return 4.0 * z1 * z2 / (z1 + z2) ** 2
