"""Propiedades acústicas y elásticas de los tejidos (ultrasonido).

Valores representativos a ~37 °C dentro de los rangos publicados en:
  - F. A. Duck, *Physical Properties of Tissue* (1990).
  - IT'IS Foundation Tissue Properties Database v4.1 (Hasgall et al., 2022).
  - T. D. Mast, "Empirical relationships between acoustic parameters in human
    soft tissues", ARLO 1, 37 (2000).
  - Velocidad de cizalla del hueso cortical: Bossy et al. (2004), Grimal et al.

Los órganos del cuerpo entero (de ``lung`` en adelante) llevan la densidad de IT'IS, en su mayoría comprobada en la
tabla de PMC8097345. La velocidad y la atenuación están contrastadas con las medidas ex vivo de Fernandes et al.
(Bioengineering 12:946, 2025) en hígado, riñón, corazón, cartílago y encéfalo, de donde salen también sus B/A y la
atenuación del riñón; la tabla entera está en ``docs/validacion/propiedades.md``. Las de pulmón, bazo, páncreas, diente,
orina, bilis y nervio, de Duck e IT'IS, se han comparado con la base de IT'IS v5.0 (doi 10.13099/VIP21000-05-0): la
densidad y la velocidad coinciden a menos de un 1 %, salvo en la bilis (1010 kg/m³ aquí y 928 ± 99 allí) y en el diente.
El diente es una mezcla de 70 % de dentina y 30 % de esmalte, que con los valores de IT'IS de cada uno da 4196 m/s y 5.1
dB/(cm·MHz). La atenuación del pulmón (41, de Duck) es el doble de la de IT'IS (20). Las del contenido digestivo y la
glándula siguen siendo estimaciones: IT'IS no tiene velocidad medida para el tiroides. El pulmón inflado es un fluido
lento que refleja casi todo: el modelo no resuelve los alveolos.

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

El callo blando toma los valores del cartílago hialino: tampoco hay medidas directas del callo fibrocartilaginoso
humano.

Los tejidos blandos tienen módulos de cizalla de kPa (ondas S de pocos m/s que
se atenúan en micras a frecuencias de MHz), así que se tratan como fluidos
(``c_s = 0``).

No linealidad: ``b_over_a`` es el parámetro B/A, el segundo término de la
relación entre presión y densidad. Valores:

  - Piel 7.9, músculo 7.5, grasa 10 y sangre 6.1: tabla 1 de Conti et al. (Med
    Phys 53:e70520, 2026), que los toma de la bibliografía. Fernandes et al.
    (Bioengineering 12:946, 2025) miden ex vivo 7.2 ± 0.9 en piel, 6.6 a 7.6
    en músculo y 10.8 ± 1.5 en grasa.
  - Fascia y periostio 7.1 (tendón 7.05, ligamento 7.21) y callo blando 8.1
    (cartílago 8.12): medidas de Fernandes et al.
  - Agua 5.0: 4.96 a 20 °C (Hamilton et al., Ultrason Imaging 45:22, 2023).
  - Aire 0.4: gas ideal, B/A = γ - 1.
  - Médula amarilla 10 (como la grasa, que es casi todo lo que contiene),
    hematoma 6.1 (como la sangre) y edema 7 (entre el agua y la grasa) son
    **estimaciones**.
  - El hueso no lleva valor: el solver lo trata como lineal. Su no linealidad
    es de otro tipo (con histéresis, ligada a las microfisuras) y los B/A que se
    le miden dispersan mucho (13 en cortical y 81 ± 21 en trabecular en
    Fernandes et al.).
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
    b_over_a: float | None = None  # parámetro de no linealidad B/A; None = se trata como lineal

    @property
    def impedance(self) -> float:
        """Impedancia acústica Z = rho * c (Rayl = kg/(m²·s))."""
        return self.density * self.c_p

    @property
    def beta(self) -> float:
        """Coeficiente de no linealidad ``1 + B/2A`` (0 si el material se trata como lineal)."""
        return 0.0 if self.b_over_a is None else 1.0 + self.b_over_a / 2.0

    def alpha_np_per_m(self, f_hz: float, shear: bool = False) -> float:
        """Atenuación de amplitud en Np/m a la frecuencia ``f_hz``."""
        a0 = self.alpha_s if shear else self.alpha_p
        return a0 * (f_hz / 1e6) ** self.y * 100.0 / DB_PER_NEPER


ACOUSTIC: dict[str, AcousticProps] = {
    # agua a ~22 °C (como gel de acoplamiento); atenuación ∝ f^2
    "water": AcousticProps(1000.0, 1500.0, 0.0, 0.0022, 0.0, 2.0, 5.0),
    # el aire refleja prácticamente todo el ultrasonido (por eso se usa gel)
    "air": AcousticProps(1.2, 343.0, 0.0, 1.6, 0.0, 1.0, 0.4),
    "skin": AcousticProps(1109.0, 1615.0, 0.0, 1.8, 0.0, 1.0, 7.9),
    "fat": AcousticProps(911.0, 1450.0, 0.0, 0.6, 0.0, 1.0, 10.0),
    "muscle": AcousticProps(1090.0, 1580.0, 0.0, 1.09, 0.0, 1.0, 7.5),
    "blood": AcousticProps(1050.0, 1578.0, 0.0, 0.2, 0.0, 1.2, 6.1),
    "cortical_bone": AcousticProps(1908.0, 3500.0, 1800.0, 5.0, 9.7, 1.0),
    "trabecular_bone": AcousticProps(1178.0, 2100.0, 1000.0, 15.0, 31.5, 1.0),
    # médula amarilla de la diáfisis: casi toda grasa
    "marrow": AcousticProps(980.0, 1450.0, 0.0, 0.6, 0.0, 1.0, 10.0),
    # sangre coagulada en el foco de fractura
    "hematoma": AcousticProps(1060.0, 1580.0, 0.0, 0.3, 0.0, 1.2, 6.1),
    # médula con más agua por el edema
    "edema": AcousticProps(1010.0, 1500.0, 0.0, 0.5, 0.0, 1.0, 7.0),
    # tejido conectivo denso (estimación, ver arriba)
    "fascia": AcousticProps(1120.0, 1650.0, 0.0, 2.5, 0.0, 1.0, 7.1),
    # capa fibrosa del periostio: como la fascia (estimación)
    "periosteum": AcousticProps(1120.0, 1650.0, 0.0, 2.5, 0.0, 1.0, 7.1),
    # callo blando: como el cartílago (estimación); su cizalla (~MPa) da ondas S de ~30 m/s, así que es un fluido
    "soft_callus": AcousticProps(1100.0, 1640.0, 0.0, 5.0, 0.0, 1.0, 8.1),
    # órganos (ver arriba)
    "lung": AcousticProps(394.0, 949.0, 0.0, 41.0, 0.0, 0.6),
    "liver": AcousticProps(1079.0, 1586.0, 0.0, 0.5, 0.0, 1.05, 7.5),
    "kidney": AcousticProps(1066.0, 1554.0, 0.0, 0.51, 0.0, 1.0, 7.0),
    "spleen": AcousticProps(1089.0, 1567.0, 0.0, 0.4, 0.0, 1.3, 7.8),
    "pancreas": AcousticProps(1087.0, 1591.0, 0.0, 0.9, 0.0, 1.0, 6.8),
    "heart": AcousticProps(1081.0, 1561.0, 0.0, 0.52, 0.0, 1.0, 7.2),
    "gut_wall": AcousticProps(1045.0, 1550.0, 0.0, 0.8, 0.0, 1.0, 7.0),
    "gut_content": AcousticProps(1040.0, 1520.0, 0.0, 0.5, 0.0, 1.0, 6.0),
    "gray_matter": AcousticProps(1045.0, 1540.0, 0.0, 0.6, 0.0, 1.3, 7.2),
    "white_matter": AcousticProps(1041.0, 1552.0, 0.0, 0.85, 0.0, 1.2, 7.5),
    "csf": AcousticProps(1007.0, 1505.0, 0.0, 0.0022, 0.0, 2.0, 5.0),
    "cartilage": AcousticProps(1100.0, 1640.0, 0.0, 5.0, 0.0, 1.0, 8.1),
    # promedio de dentina (~3800 m/s) y esmalte (~5800 m/s)
    "tooth": AcousticProps(2180.0, 4200.0, 2200.0, 5.1, 9.7, 1.0),
    "vitreous": AcousticProps(1005.0, 1532.0, 0.0, 0.01, 0.0, 1.0, 5.2),
    "lens": AcousticProps(1076.0, 1637.0, 0.0, 1.38, 0.0, 1.0, 7.0),
    "urine": AcousticProps(1024.0, 1552.0, 0.0, 0.0022, 0.0, 2.0, 6.1),
    "bile": AcousticProps(1010.0, 1589.0, 0.0, 0.03, 0.0, 1.5, 6.1),
    "gland": AcousticProps(1050.0, 1570.0, 0.0, 0.6, 0.0, 1.1, 7.0),
    "nerve": AcousticProps(1075.0, 1630.0, 0.0, 1.0, 0.0, 1.0, 7.0),
}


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
#: ``c_ta`` = c23 (c13, el acoplamiento radial-axial que usa el corte
#: longitudinal, no aparecía en el resumen; se supone igual a c23, con lo que
#: c13/c11 = 0.63, dentro del intervalo 0.2-0.7 de Bochud et al. 2017,
#: PMC5335564). C12 = c_t - 2·c66 = 11.7 GPa sale de la isotropía transversa. Como
#: comprobación, este tensor da los módulos de Young del resumen: 21.0 GPa
#: a lo largo del eje (publicado: 20.9) y 11.8 GPa perpendicular (11.8).
#: La densidad es la de la tabla (1908 kg/m³; Bochud et al. dan 1830-2010),
#: con la que salen ondas P de 4024 m/s axial y 3221 m/s radial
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
