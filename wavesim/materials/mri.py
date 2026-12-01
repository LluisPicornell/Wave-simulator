"""Parámetros de resonancia magnética de los tejidos: PD, T1, T2 (y T2*).

Fuentes (valores in vivo, aproximados):
  - Músculo y grasa: Gold et al., AJR 183, 343 (2004), y de Bazelaire et al.,
    Radiology 230, 652 (2004).
  - Sangre: Stanisz et al., MRM 54, 507 (2005).
  - Hueso cortical: estudios UTE (Du & Bydder 2013): T2* ≈ 0.3-0.5 ms, por eso
    sale negro en secuencias convencionales.
  - Médula amarilla de la diáfisis ≈ grasa.
  - Edema y hematoma: valores representativos; en la realidad dependen mucho
    del tiempo de evolución (el hematoma cambia de señal en días).
  - Fascia y periostio: estimación a partir del tendón y el ligamento, cuyo
    agua ligada al colágeno tiene T2 de 1-10 ms (Du & Bydder 2013; Gold et
    al. 2004): salen oscuros en todas las secuencias convencionales y se ven
    en UTE.

PD es la densidad protónica relativa al agua. Los tiempos están en ms a 1.5 T
y 3 T; para otros campos se interpola en escala log-log.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MRIProps:
    pd: float
    t1: tuple[float, float]  # (1.5 T, 3 T) en ms
    t2: tuple[float, float]  # (1.5 T, 3 T) en ms
    t2_prime_15: float = 40.0  # desfase por inhomogeneidad (T2') a 1.5 T, ms; ∝ 1/B0

    def at_field(self, b0: float) -> tuple[float, float, float, float]:
        """``(PD, T1, T2, T2*)`` en ms al campo ``b0`` (teslas)."""
        t1 = _loglog(b0, self.t1)
        t2 = _loglog(b0, self.t2)
        t2p = self.t2_prime_15 * 1.5 / b0
        t2s = 1.0 / (1.0 / t2 + 1.0 / t2p)
        return self.pd, t1, t2, t2s


def _loglog(b0: float, pair: tuple[float, float]) -> float:
    (v15, v30) = pair
    slope = np.log(v30 / v15) / np.log(3.0 / 1.5)
    return float(v15 * (b0 / 1.5) ** slope)


MRI: dict[str, MRIProps] = {
    "water": MRIProps(1.0, (3000.0, 3200.0), (2000.0, 1800.0)),
    "air": MRIProps(0.0, (1.0, 1.0), (1.0, 1.0)),
    "skin": MRIProps(0.7, (700.0, 850.0), (35.0, 30.0)),
    "fat": MRIProps(0.9, (343.0, 382.0), (58.0, 68.0)),
    "muscle": MRIProps(0.8, (1130.0, 1420.0), (35.0, 32.0)),
    "blood": MRIProps(0.85, (1441.0, 1932.0), (290.0, 275.0)),
    "cortical_bone": MRIProps(0.15, (200.0, 250.0), (0.5, 0.4), t2_prime_15=1.0),
    "trabecular_bone": MRIProps(0.7, (370.0, 400.0), (40.0, 38.0), t2_prime_15=8.0),
    "marrow": MRIProps(0.9, (370.0, 400.0), (55.0, 60.0)),
    "hematoma": MRIProps(0.85, (1000.0, 1300.0), (100.0, 80.0)),
    "edema": MRIProps(0.95, (1000.0, 1300.0), (90.0, 80.0)),
    "fascia": MRIProps(0.6, (700.0, 800.0), (12.0, 10.0), t2_prime_15=10.0),
    "periosteum": MRIProps(0.6, (800.0, 900.0), (15.0, 12.0), t2_prime_15=10.0),
}

# Tejidos del cuerpo entero (T1, T2 en ms a 1.5 T y 3 T; PD relativa al agua). Fuentes: Stanisz et al. 2005
# (cerebro, corazón, cartílago, nervio; valores contrastados con la copia que usa dcmri/lib.py y con una tabla
# de revisión de PMC3958261), de Bazelaire et al. 2004 (hígado y bazo a 1.5 y 3 T, riñón a 3 T; contrastados
# con PubMed y arXiv 2306.02011), Gold et al. 2004 (cartílago, tendón), Wansapura et al. 1999. Verificación
# fila a fila en docs/validacion/tejidos_cuerpo.md. La dispersión entre estudios y personas es de ±10-20 % en
# T1 y T2. Marcados "est.": por analogía o rango típico, ±30 % o peor, NO verificados. T2' de los tejidos con
# grandes diferencias de susceptibilidad (pulmón, diente) es corto (T2* de ~1-2 ms en el pulmón a 1.5 T).
MRI.update({
    "lung": MRIProps(0.25, (1100.0, 1200.0), (40.0, 35.0), t2_prime_15=2.0),  # est.; pd depende de la insuflación
    "brain_grey": MRIProps(0.80, (1100.0, 1820.0), (95.0, 99.0)),
    "brain_white": MRIProps(0.70, (884.0, 1084.0), (72.0, 69.0)),
    "csf": MRIProps(1.0, (4000.0, 4300.0), (2000.0, 1900.0)),
    "liver": MRIProps(0.80, (586.0, 809.0), (46.0, 34.0)),
    "kidney": MRIProps(0.85, (1190.0, 1350.0), (87.0, 76.0)),  # media de corteza y médula; est. el T2
    "spleen": MRIProps(0.85, (1057.0, 1328.0), (79.0, 61.0)),
    "heart": MRIProps(0.80, (1030.0, 1471.0), (40.0, 47.0)),
    "stomach": MRIProps(0.80, (1100.0, 1400.0), (45.0, 40.0)),  # est.: pared muscular
    "intestine": MRIProps(0.80, (900.0, 1250.0), (60.0, 50.0)),  # est.
    "bladder": MRIProps(0.85, (1000.0, 1300.0), (80.0, 60.0)),  # est.: pared, sin orina
    "cartilage": MRIProps(0.75, (1024.0, 1168.0), (42.0, 27.0)),
    "tendon": MRIProps(0.60, (600.0, 690.0), (7.0, 5.0), t2_prime_15=5.0),  # est.; T2 corto como la fascia
    "disc": MRIProps(0.85, (1000.0, 1250.0), (85.0, 75.0)),  # est.: núcleo pulposo hidratado
    "vitreous": MRIProps(0.98, (3900.0, 4000.0), (1000.0, 900.0)),  # est.: casi agua
    "lens": MRIProps(0.70, (800.0, 1000.0), (35.0, 30.0)),  # est.
    "tooth": MRIProps(0.10, (200.0, 250.0), (0.4, 0.3), t2_prime_15=0.5),  # est.: sólo se ve con UTE o ZTE
    "nerve": MRIProps(0.70, (800.0, 1000.0), (70.0, 78.0)),  # T1: médula espinal/n. óptico; T2 3 T Stanisz
    "red_marrow": MRIProps(0.70, (550.0, 600.0), (50.0, 45.0), t2_prime_15=10.0),  # est.
    "fat_visceral": MRIProps(0.90, (343.0, 382.0), (58.0, 68.0)),
    # cartílago del hueso en crecimiento (est.): la epífisis como el cartílago; la fisis, más hidratada,
    # con T2 algo más largo (es hiperintensa en secuencias de agua)
    "physis": MRIProps(0.80, (1100.0, 1300.0), (55.0, 45.0)),
    "epiphyseal_cartilage": MRIProps(0.75, (1024.0, 1168.0), (42.0, 27.0)),
})


# --------------------------------------------------------------------------
# Datos para el simulador de Bloch espacial (``wavesim.mri.spatial``)
# --------------------------------------------------------------------------
#: Razón giromagnética del protón entre 2π (Hz/T), CODATA 2018.
GAMMA_BAR = 42.577478518e6

#: Fracción de la señal que procede de protones de grasa (saturación grasa,
#: desplazamiento químico y susceptibilidad). Fascia y periostio: algo de
#: grasa entre las láminas de colágeno (estimación).
FAT_FRACTION: dict[str, float] = {
    "fat": 0.95, "marrow": 0.85, "trabecular_bone": 0.6, "edema": 0.4, "skin": 0.1, "muscle": 0.03,
    "fascia": 0.05, "periosteum": 0.02,
    # cuerpo entero (est.): la médula roja tiene ~40 % de grasa y el resto de órganos casi nada
    "fat_visceral": 0.95, "red_marrow": 0.4,
}

#: Espectro de la grasa: (desplazamiento respecto al agua en ppm, amplitud relativa).
#: Un pico: el metileno (-CH2-)n a -3.4 ppm, el modelo de los libros de texto.
#: Seis picos: los valores por defecto del ISMRM Fat-Water Toolbox (código de
#: Hernando et al., comprobado en sus copias públicas de GitHub), que proceden
#: del espectro in vivo de Hamilton et al., NMR Biomed 24:784 (2011); que la
#: tabla sea exactamente la de ese artículo no se pudo verificar (PubMed no era
#: accesible). Las amplitudes suman 0.999 y se normalizan al usarlas.
FAT_PEAKS: dict[str, tuple[tuple[float, float], ...]] = {
    "single": ((-3.4, 1.0),),
    "multipeak": ((-3.80, 0.087), (-3.40, 0.693), (-2.60, 0.128), (-1.94, 0.004), (-0.39, 0.039), (0.60, 0.048)),
}


def blood_susceptibility(saturation: float, hct: float = 0.42) -> float:
    """Susceptibilidad volumétrica SI de la sangre (ppm) con saturación de O2 ``saturation``.

    Fórmula de Spees et al., MRM 45:533 (2001): ``Δχ_do = 4π·0.264 ppm``
    por unidad de hematocrito entre glóbulos rojos desoxigenados y
    oxigenados, ``χ = 4π {[0.264 (1 - Y) - 0.736] Hct - 0.722 (1 - Hct)}``.
    """
    return 4.0 * np.pi * ((0.264 * (1.0 - saturation) - 0.736) * hct - 0.722 * (1.0 - hct))


#: Susceptibilidad del agua y del aire (SI, ppm): Schenck, Med Phys 23:815 (1996);
#: el aire es paramagnético por el oxígeno (+0.358 ppm a 20 °C).
CHI_WATER = -9.05
CHI_AIR = 0.36
#: Hueso cortical bovino: -0.90e-6 (cgs) = -11.3 ppm SI (Hopkins & Wehrli, MRM 37:494, 1997).
CHI_CORTICAL = -11.3
#: Lípido: 0.61 ppm más paramagnético que el agua (Karampinos et al., MRM 2012).
CHI_LIPID = CHI_WATER + 0.61


def _soft_chi(key: str) -> float:
    """Tejido blando como mezcla de agua y lípido según su fracción grasa.

    Las diferencias entre tejidos blandos acuosos son de 0.01-0.1 ppm (cifra
    de la literatura de mapas de susceptibilidad, QSM), despreciables aquí
    frente a las de la grasa (0.6 ppm), el hueso (2.3 ppm) y el aire (9.4 ppm).
    """
    ff = FAT_FRACTION.get(key, 0.0)
    return (1.0 - ff) * CHI_WATER + ff * CHI_LIPID


#: Susceptibilidad magnética volumétrica (SI, ppm) por tejido. El hueso
#: trabecular es la mezcla lineal de un 20 % de matriz cortical y un 80 % de
#: médula (la BV/TV de ``materials.porous``). La sangre de los vasos es una
#: mezcla arteriovenosa (Y = 0.8); el hematoma, hiperagudo (oxihemoglobina,
#: Y = 0.95), coherente con el T2 largo de la tabla: en fase aguda
#: (desoxihemoglobina, días 1-3) sería ``blood_susceptibility(0)`` ≈ -7.8 ppm.
SUSCEPTIBILITY_PPM: dict[str, float] = {
    "water": CHI_WATER,
    "air": CHI_AIR,
    "skin": _soft_chi("skin"),
    "fat": _soft_chi("fat"),
    "muscle": _soft_chi("muscle"),
    "blood": blood_susceptibility(0.8),
    "cortical_bone": CHI_CORTICAL,
    "trabecular_bone": 0.2 * CHI_CORTICAL + 0.8 * _soft_chi("marrow"),
    "marrow": _soft_chi("marrow"),
    "hematoma": blood_susceptibility(0.95),
    "edema": _soft_chi("edema"),
    "fascia": _soft_chi("fascia"),
    "periosteum": _soft_chi("periosteum"),
}
# Cuerpo entero. Pulmón inflado: mezcla ~25 % de tejido (agua) y ~75 % de aire (est.; Schenck 1996 da ~-2 ppm
# para el pulmón inflado). Diente: como la cortical (esmalte y dentina son hueso-like; est.). El resto de
# tejidos blandos son agua con una pizca de lípido: las diferencias son < 0.1 ppm (ver ``_soft_chi``).
SUSCEPTIBILITY_PPM.update({
    "lung": 0.25 * CHI_WATER + 0.75 * CHI_AIR,
    "tooth": CHI_CORTICAL,
    "red_marrow": _soft_chi("red_marrow"),
    "fat_visceral": _soft_chi("fat_visceral"),
    **{k: _soft_chi(k) for k in (
        "brain_grey", "brain_white", "csf", "liver", "kidney", "spleen", "heart", "stomach", "intestine",
        "bladder", "cartilage", "tendon", "disc", "vitreous", "lens", "nerve", "physis", "epiphyseal_cartilage")},
})
