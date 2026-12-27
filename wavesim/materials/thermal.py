"""Propiedades térmicas de los tejidos.

Fuentes:

- Conductividad, calor específico y riego de piel, grasa, músculo, sangre, hueso cortical y trabecular, tendón
  (aquí fascia y periostio) y cartílago (aquí callo blando): base de datos de la IT'IS Foundation, tal como la recoge
  la tabla II de Carluccio et al., IEEE Trans. Biomed. Eng. 60:1735 (2013), doi 10.1109/TBME.2013.2241764
  (PMC4040531).
- Agua: Ablation of cervical facet joints…, Int. J. Hyperthermia (2025), doi 10.1080/02656736.2025.2500487
  (PMC12237260), tabla 3.
- Órganos del cuerpo entero: la misma base de IT'IS, tal como la recogen la tabla de PMC8097345 (corazón, riñón, hígado,
  pulmón, páncreas, bazo y estómago, que se usa para toda la pared digestiva) y la de Carluccio et al. (sustancia gris y
  blanca, líquido cefalorraquídeo, cartílago, nervio y humor vítreo). El riego del tiroides (glándula) sale de la
  tabla 5 de PMC10624254 y el cristalino, de la tabla 5 de PMC10334839. El diente, la orina, la bilis y la conductividad
  y el calor específico del tiroides son también de IT'IS, pero no se han encontrado en ninguna tabla abierta con la que
  contrastarlos. El contenido digestivo es agua con sólidos y sin riego (estimación).
- Estimaciones: la médula amarilla usa los valores de la grasa, de la que está hecha en su mayor parte; la médula con
  edema, los de la médula roja (0.28 W/m/K, 2666 J/kg/K, 135 ml/min/kg; doi 10.3390/cancers15061672, PMC10046348),
  que tiene más agua y más riego; y el hematoma, los de la sangre sin riego, porque está parada.

El riego es el de reposo a temperatura normal. En la realidad se multiplica varias veces en la piel y el músculo
cuando se calientan, así que los aumentos calculados tienden a pecar por exceso.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThermalProps:
    conductivity: float  # W/(m·K)
    heat_capacity: float  # J/(kg·K)
    perfusion: float  # ml de sangre por minuto y kg de tejido


THERMAL: dict[str, ThermalProps] = {
    "water": ThermalProps(0.60, 4178.0, 0.0),
    "air": ThermalProps(0.0, 1004.0, 0.0),  # aísla: el calor sale por la superficie, ver ``thermal.simulate_heating``
    "skin": ThermalProps(0.37, 3391.0, 106.0),
    "fat": ThermalProps(0.21, 2348.0, 33.0),
    "muscle": ThermalProps(0.49, 3421.0, 39.0),
    "blood": ThermalProps(0.52, 3617.0, 10000.0),
    "cortical_bone": ThermalProps(0.32, 1313.0, 10.0),
    "trabecular_bone": ThermalProps(0.31, 2274.0, 30.0),
    "marrow": ThermalProps(0.21, 2348.0, 33.0),
    "hematoma": ThermalProps(0.52, 3617.0, 0.0),
    "edema": ThermalProps(0.28, 2666.0, 135.0),
    "fascia": ThermalProps(0.47, 3432.0, 29.0),
    "periosteum": ThermalProps(0.47, 3432.0, 29.0),
    "soft_callus": ThermalProps(0.49, 3568.0, 35.0),
    "lung": ThermalProps(0.39, 3886.0, 401.0),
    "liver": ThermalProps(0.52, 3540.0, 860.0),
    "kidney": ThermalProps(0.53, 3763.0, 3795.0),
    "spleen": ThermalProps(0.53, 3596.0, 1557.0),
    "pancreas": ThermalProps(0.51, 3164.0, 767.0),
    "heart": ThermalProps(0.56, 3686.0, 1026.0),
    "gut_wall": ThermalProps(0.53, 3690.0, 460.0),
    "gut_content": ThermalProps(0.56, 3900.0, 0.0),
    "gray_matter": ThermalProps(0.55, 3696.0, 763.0),
    "white_matter": ThermalProps(0.48, 3583.0, 213.0),
    "csf": ThermalProps(0.57, 4096.0, 0.0),
    "cartilage": ThermalProps(0.49, 3568.0, 35.0),
    "tooth": ThermalProps(0.59, 1255.0, 0.0),
    "vitreous": ThermalProps(0.59, 4047.0, 0.0),
    "lens": ThermalProps(0.40, 3000.0, 0.0),
    "urine": ThermalProps(0.56, 4178.0, 0.0),
    "bile": ThermalProps(0.58, 4037.0, 0.0),
    "gland": ThermalProps(0.52, 3609.0, 5624.0),
    "nerve": ThermalProps(0.49, 3613.0, 160.0),
}
