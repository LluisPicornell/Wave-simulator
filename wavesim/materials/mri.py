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

  - Órganos del cuerpo entero: sustancia gris y blanca, corazón y médula espinal de Stanisz et al. (2005); hígado,
    riñón (media de corteza y médula), bazo, páncreas y próstata (aquí glándula) de de Bazelaire et al. (2004), leídos
    en los artículos abiertos que los recogen (``docs/validacion/propiedades.md``). El resto (pulmón, pared y contenido
    digestivo, diente, cristalino, vítreo, bilis) son valores representativos.
  - Difusión más allá de un ADC (perfusión, curtosis y dirección de las fibras): ``docs/validacion/propiedades.md``.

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
    adc: float = 1.0  # coeficiente de difusión aparente, en 1e-3 mm²/s, a la temperatura del cuerpo
    ivim: tuple[float, float] = (0.0, 0.0)  # perfusión de los capilares: (fracción f, D* en 1e-3 mm²/s)
    kurtosis: float = 0.0  # curtosis media de la difusión, K (sin unidades)
    along: float = 1.0  # difusión a lo largo de las fibras entre la media; a través queda (3 - along) / 2

    def diffusion_left(self, b: float, model: str = "simple", gradient: str = "mean") -> float:
        """Fracción de la señal que queda con un peso de difusión ``b`` (s/mm²).

        ``gradient``: hacia dónde va respecto a las fibras: ``"mean"`` (la media de tres direcciones perpendiculares,
        la imagen que da un equipo), ``"along"`` (a lo largo) o ``"across"`` (a través).

        ``model``: ``"simple"`` es ``exp(-b·ADC)``. ``"full"`` añade la perfusión (IVIM, Le Bihan et al., Radiology
        168:497, 1988) y la curtosis (Jensen et al., MRM 53:1432, 2005):
        ``f·exp(-b·D*) + (1 - f)·exp(-b·D + b²·D²·K/6)``, con ``D`` elegida para que el ADC medido entre b = 0 y 1000
        siga siendo el de la tabla. El término de la curtosis sólo vale hasta ``b = 3/(D·K)``; de ahí en adelante se
        deja fijo.
        """
        ways = {"mean": 1.0, "along": self.along, "across": 0.5 * (3.0 - self.along)}
        if gradient not in ways or model not in ("simple", "full"):
            raise ValueError(f"difusión desconocida: model={model!r}, gradient={gradient!r}")
        adc, u = self.adc * ways[gradient], b * 1e-3  # u en ms/µm²: u·ADC no tiene unidades
        if model == "simple":
            return float(np.exp(-u * adc))
        f, fast = self.ivim
        k = self.kurtosis
        seen = adc + np.log1p(-f)  # lo que tiene que dar el tejido solo, sin la sangre, en b = 1000
        d = 3.0 / k * (1.0 - np.sqrt(1.0 - 2.0 * k * seen / 3.0)) if k else seen
        v = min(u, 3.0 / (d * k)) if k else u
        return float(f * np.exp(-u * fast) + (1.0 - f) * np.exp(-v * d + (v * d) ** 2 * k / 6.0))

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
    "water": MRIProps(1.0, (3000.0, 3200.0), (2000.0, 1800.0), adc=3.0),
    "air": MRIProps(0.0, (1.0, 1.0), (1.0, 1.0), adc=0.0),
    "skin": MRIProps(0.7, (700.0, 850.0), (35.0, 30.0), adc=1.0),
    "fat": MRIProps(0.9, (343.0, 382.0), (58.0, 68.0), adc=0.25),
    "muscle": MRIProps(0.8, (1130.0, 1420.0), (35.0, 32.0), adc=1.4, ivim=(0.06, 20.0), along=1.29),
    "blood": MRIProps(0.85, (1441.0, 1932.0), (290.0, 275.0), adc=1.7),
    "cortical_bone": MRIProps(0.15, (200.0, 250.0), (0.5, 0.4), t2_prime_15=1.0, adc=0.1),
    "trabecular_bone": MRIProps(0.7, (370.0, 400.0), (40.0, 38.0), t2_prime_15=8.0, adc=0.5),
    "marrow": MRIProps(0.9, (370.0, 400.0), (55.0, 60.0), adc=0.3),
    "hematoma": MRIProps(0.85, (1000.0, 1300.0), (100.0, 80.0), adc=0.8),
    "edema": MRIProps(0.95, (1000.0, 1300.0), (90.0, 80.0), adc=1.6),
    "fascia": MRIProps(0.6, (700.0, 800.0), (12.0, 10.0), t2_prime_15=10.0, adc=1.0),
    "periosteum": MRIProps(0.6, (800.0, 900.0), (15.0, 12.0), t2_prime_15=10.0, adc=1.0),
    # callo blando: cartílago articular (Gold et al., AJR 183:343, 2004)
    "soft_callus": MRIProps(0.8, (1066.0, 1240.0), (42.0, 37.0), adc=1.3),
    # pulmón: poca agua y T2* de 1-2 ms por las paredes de los alveolos
    "lung": MRIProps(0.25, (1200.0, 1300.0), (40.0, 35.0), t2_prime_15=1.8, adc=1.5),
    "liver": MRIProps(0.8, (586.0, 809.0), (46.0, 34.0), adc=1.28, ivim=(0.27, 105.0)),
    "kidney": MRIProps(0.85, (1189.0, 1344.0), (86.0, 78.0), adc=1.94, ivim=(0.30, 52.0)),
    "spleen": MRIProps(0.85, (1057.0, 1328.0), (79.0, 61.0), adc=0.85, ivim=(0.13, 70.0)),
    "pancreas": MRIProps(0.8, (584.0, 725.0), (46.0, 43.0), adc=1.6, ivim=(0.26, 78.0)),
    "heart": MRIProps(0.8, (1030.0, 1471.0), (40.0, 47.0), adc=1.5),
    "gut_wall": MRIProps(0.8, (1000.0, 1300.0), (50.0, 45.0), adc=1.3),
    "gut_content": MRIProps(0.8, (900.0, 1100.0), (80.0, 70.0), t2_prime_15=10.0, adc=2.5),
    "gray_matter": MRIProps(0.82, (1124.0, 1820.0), (95.0, 99.0), t2_prime_15=150.0, adc=0.85, ivim=(0.047, 17.0),
                            kurtosis=0.7),
    "white_matter": MRIProps(0.70, (884.0, 1084.0), (72.0, 69.0), t2_prime_15=150.0, adc=0.7, ivim=(0.045, 15.0),
                             kurtosis=1.05),
    "csf": MRIProps(1.0, (4000.0, 4200.0), (2000.0, 1800.0), t2_prime_15=300.0, adc=3.2),
    "cartilage": MRIProps(0.8, (1066.0, 1240.0), (42.0, 37.0), adc=1.3),
    "tooth": MRIProps(0.1, (200.0, 250.0), (0.3, 0.25), t2_prime_15=1.0, adc=0.1),
    "vitreous": MRIProps(1.0, (3500.0, 4000.0), (1500.0, 1300.0), t2_prime_15=300.0, adc=3.0),
    "lens": MRIProps(0.65, (1000.0, 1200.0), (30.0, 27.0), adc=1.0),
    "urine": MRIProps(1.0, (3500.0, 4000.0), (1800.0, 1600.0), t2_prime_15=300.0, adc=3.0),
    "bile": MRIProps(0.95, (2000.0, 2400.0), (600.0, 500.0), t2_prime_15=200.0, adc=2.5),
    "gland": MRIProps(0.85, (1317.0, 1597.0), (88.0, 74.0), adc=1.7),
    "nerve": MRIProps(0.75, (745.0, 993.0), (74.0, 78.0), adc=1.1),
}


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
    "fascia": 0.05, "periosteum": 0.02, "soft_callus": 0.02, "liver": 0.03, "pancreas": 0.06,
}

#: Espectro de la grasa: (desplazamiento respecto al agua en ppm, amplitud relativa).
#: Un pico: el metileno (-CH2-)n a -3.4 ppm, el modelo de los libros de texto.
#: Seis picos: los valores por defecto del ISMRM Fat-Water Toolbox (código de
#: Hernando et al., comprobado en sus copias públicas de GitHub), que proceden
#: del espectro in vivo de Hamilton et al., NMR Biomed 24:784 (2011). Las
#: amplitudes suman 0.999 y se normalizan al usarlas.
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


#: Diferencia (ppm) con un tejido acuoso cualquiera, por el hierro o la mielina, en los que está bien medida: encéfalo,
#: de la tabla 1 de Marques et al. (MRM 2021, PMC8048665), e hígado, 0.17-0.23 respecto al músculo (PMC10952412).
CHI_OFFSET = {"gray_matter": 0.020, "white_matter": -0.030, "csf": 0.019, "liver": 0.20}


def _soft_chi(key: str) -> float:
    """Tejido blando como mezcla de agua y lípido según su fracción grasa, más ``CHI_OFFSET``.

    En los demás órganos las medidas (0.07-0.2 ppm, con un error parecido) no permiten distinguirlos del músculo. Es
    poco frente a la grasa (0.6 ppm), el hueso (2.3 ppm) y el aire (9.4 ppm).
    """
    ff = FAT_FRACTION.get(key, 0.0)
    return (1.0 - ff) * CHI_WATER + ff * CHI_LIPID + CHI_OFFSET.get(key, 0.0)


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
    "soft_callus": _soft_chi("soft_callus"),
    # pulmón inflado: 3/8 de tejido y 5/8 de aire en volumen (394 kg/m³ frente a 1050)
    "lung": 0.375 * CHI_WATER + 0.625 * CHI_AIR,
    "tooth": CHI_CORTICAL,
    **{k: _soft_chi(k) for k in ("liver", "kidney", "spleen", "pancreas", "heart", "gut_wall", "gut_content",
                                 "gray_matter", "white_matter", "csf", "cartilage", "vitreous", "lens", "urine",
                                 "bile", "gland", "nerve")},
}
