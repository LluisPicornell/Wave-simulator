"""Propiedades térmicas de los tejidos.

Fuentes:

- Conductividad, calor específico y riego de piel, grasa, músculo, sangre, hueso cortical y trabecular, tendón
  (aquí fascia y periostio) y cartílago (aquí callo blando): base de datos de la IT'IS Foundation, tal como la recoge
  la tabla II de Carluccio et al., IEEE Trans. Biomed. Eng. 60:1735 (2013), doi 10.1109/TBME.2013.2241764
  (PMC4040531).
- Agua: Ablation of cervical facet joints…, Int. J. Hyperthermia (2025), doi 10.1080/02656736.2025.2500487
  (PMC12237260), tabla 3.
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
}
