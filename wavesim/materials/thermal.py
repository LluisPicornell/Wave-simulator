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
  tabla 5 de PMC10624254 y el cristalino, de la tabla 5 de PMC10334839. Todas se han comparado además con la propia
  base de IT'IS v5.0 (doi 10.13099/VIP21000-05-0, agosto de 2025; ``docs/validacion/propiedades.md``): la conductividad,
  el calor específico y el riego coinciden a menos de un 1.1 %, salvo el cristalino (un 8 y un 4 % menos aquí) y el
  riego del músculo (39 aquí, 37 allí). El pulmón sigue la v5.0, que cambió su riego (antes sólo bronquial, 401; ahora
  con el gasto cardíaco y la circulación pulmonar, 5688) y la conductividad del pulmón inflado (de 0.39 a 0.18). El
  contenido digestivo es agua con sólidos y sin riego (estimación).
- Médula amarilla: la de IT'IS (0.19 W/m/K, 2065 J/kg/K, 30 ml/min/kg; un solo estudio), un 9-12 % por debajo de los
  de la grasa con los que se estimaba antes.
- Estimaciones: la médula con edema usa los de la médula roja (0.28 W/m/K, 2666 J/kg/K, 135 ml/min/kg; los de IT'IS y
  doi 10.3390/cancers15061672, PMC10046348), que tiene más agua y más riego; y el hematoma, los de la sangre sin riego,
  porque está parada.

El riego de la tabla es el de reposo a temperatura normal. ``vasodilation`` dice cuántas veces llega a multiplicarse
cuando el tejido se calienta (``wavesim.thermal``). Los valores salen de medidas:

- Piel 8 y músculo esquelético 4: calentando localmente la pantorrilla, el riego de la piel pasa de 0.7 a 5.5 y el del
  músculo de 1.4 a 2.3 ml/(100 g·min) con sólo 4 °C más de temperatura muscular (doi 10.1152/japplphysiol.00269.2011,
  PMC3174790). El músculo llega a 4 por los aumentos de 3.5-4 veces que recoge la revisión de Rossmann y Haemmerich
  (doi 10.1615/CritRevBiomedEng.2015012486, PMC4859435) en próstata canina entre 41 y 43 °C.
- Encéfalo 2.5: de 2 a 3 veces en cerebro canino entre 42 y 49 °C, en la misma revisión.
- Grasa 2, y 2 también por defecto en las vísceras y los demás tejidos blandos: la revisión da subidas moderadas y la
  grasa responde poco.
- Hueso y médula: 1, sin respuesta medida. En lo que no tiene riego el valor da igual.

Son aproximaciones de orden de magnitud: la respuesta real cambia con la persona y con lo que ya se haya calentado.

La coagulación sigue la integral de Arrhenius ``Ω = ∫ A exp(−E/RT) dt``. ``damage`` da ``(A en 1/s, E en J/mol)``; sin
él, los del hígado, que son los más usados en la ablación. Sólo hay valores propios donde un artículo abierto los da
para ese tejido:

- Hígado, ``A = 7.39·10³⁹``, ``E = 2.577·10⁵`` (doi 10.1038/s41598-022-13420-w, PMC9166745).
- Piel, ``3.1·10⁹⁸`` y ``6.28·10⁵``: los de Henriques y Moritz (1947) para la quemadura, tal como los usan PMC3190595
  y PMC8698268. En exposiciones muy cortas (láser) los ajustes más recientes dan menos tiempo para el mismo daño
  (``8.8·10⁸²`` y ``5.24·10⁵``, Jean et al. 2013, en la tabla de PMC8300848).
- Músculo, ``2.94·10³⁹`` y ``2.596·10⁵``: la revisión de Pearce (Crit. Rev. Biomed. Eng. 2010, doi
  10.1615/CritRevBiomedEng.v38.i1.20), tal como la usan PMC9968112 y PMC13581297.
- Grasa, ``4.43·10¹⁶`` y ``1.30·10⁵``: un solo artículo de modelado de ablación por microondas (Servin et al., Front.
  Physiol. 2022, PMC8850958, que los toma de otro modelo suyo), sin medida propia detrás que se haya podido contrastar.
  La grasa tarda con ellos horas en coagularse a 50 °C: **es el valor menos firme de la tabla**.

No hay valores abiertos para el encéfalo (dos conjuntos publicados difieren de 1 a 6 veces a 50 °C y al revés a 60 °C),
el corazón (que se modela con dos pasos, no con uno), el riñón ni el hueso: esos siguen con los del hígado.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThermalProps:
    conductivity: float  # W/(m·K)
    heat_capacity: float  # J/(kg·K)
    perfusion: float  # ml de sangre por minuto y kg de tejido
    vasodilation: float = 2.0  # cuántas veces se multiplica el riego cuando el tejido se calienta (ver arriba)
    water: float | None = None  # fracción de agua en masa; None la estima del calor específico (``water_fraction``)
    damage: tuple[float, float] | None = None  # (A en 1/s, E en J/mol) de la coagulación; None, los del hígado


def water_fraction(props: ThermalProps) -> float:
    """Agua del tejido, para el calor que se lleva al hervir.

    Los tejidos de la tabla la traen de IT'IS v5.0 (la del pulmón, repartida sobre su densidad de pulmón inflado). Si
    el tejido no la trae (el contenido digestivo y los de ``materials.custom``), se estima del calor específico
    repartiéndolo entre agua (4178) y materia seca (1550 J/(kg·K), el valor típico de proteína y grasa). Esa estimación
    da 0.71 en músculo y 0.76 en hígado, frente a los 0.76 de IT'IS en los dos; en la grasa sale alta (0.30 frente a
    0.24) y en el hueso cortical, nula (0.18 en IT'IS).
    """
    if props.water is not None:
        return props.water
    return min(max((props.heat_capacity - 1550.0) / (4178.0 - 1550.0), 0.0), 1.0)


#: Arrhenius de la coagulación del hígado (``damage`` vacío).
LIVER_DAMAGE = (7.39e39, 2.577e5)

THERMAL: dict[str, ThermalProps] = {
    "water": ThermalProps(0.60, 4178.0, 0.0),
    "air": ThermalProps(0.0, 1004.0, 0.0),  # aísla: el calor sale por la superficie, ver ``thermal.simulate_heating``
    "skin": ThermalProps(0.37, 3391.0, 106.0, 8.0, damage=(3.1e98, 6.28e5), water=0.652),
    "fat": ThermalProps(0.21, 2348.0, 33.0, damage=(4.43e16, 1.30e5), water=0.244),
    "muscle": ThermalProps(0.49, 3421.0, 39.0, 4.0, damage=(2.94e39, 2.596e5), water=0.762),
    "blood": ThermalProps(0.52, 3617.0, 10000.0, water=0.804),
    "cortical_bone": ThermalProps(0.32, 1313.0, 10.0, 1.0, water=0.176),
    "trabecular_bone": ThermalProps(0.31, 2274.0, 30.0, 1.0, water=0.407),
    "marrow": ThermalProps(0.19, 2065.0, 30.0, 1.0, water=0.153),
    "hematoma": ThermalProps(0.52, 3617.0, 0.0, water=0.804),
    "edema": ThermalProps(0.28, 2666.0, 135.0, water=0.408),
    "fascia": ThermalProps(0.47, 3432.0, 29.0, water=0.601),
    "periosteum": ThermalProps(0.47, 3432.0, 29.0, water=0.601),
    "soft_callus": ThermalProps(0.49, 3568.0, 35.0, water=0.718),
    "lung": ThermalProps(0.18, 3886.0, 5688.0, water=0.69),  # agua: 27.2 % del volumen de un pulmón de 394 kg/m³
    "liver": ThermalProps(0.52, 3540.0, 860.0, water=0.763),
    "kidney": ThermalProps(0.53, 3763.0, 3795.0, water=0.817),
    "spleen": ThermalProps(0.53, 3596.0, 1557.0, water=0.793),
    "pancreas": ThermalProps(0.51, 3164.0, 767.0, water=0.732),
    "heart": ThermalProps(0.56, 3686.0, 1026.0, water=0.795),
    "gut_wall": ThermalProps(0.53, 3690.0, 460.0, water=0.785),
    "gut_content": ThermalProps(0.56, 3900.0, 0.0),
    "gray_matter": ThermalProps(0.55, 3696.0, 763.0, 2.5, water=0.816),
    "white_matter": ThermalProps(0.48, 3583.0, 213.0, 2.5, water=0.695),
    "csf": ThermalProps(0.57, 4096.0, 0.0, water=0.994),
    "cartilage": ThermalProps(0.49, 3568.0, 35.0, water=0.718),
    "tooth": ThermalProps(0.59, 1255.0, 0.0, water=0.099),
    "vitreous": ThermalProps(0.59, 4047.0, 0.0, water=0.989),
    "lens": ThermalProps(0.40, 3000.0, 0.0, water=0.66),
    "urine": ThermalProps(0.56, 4178.0, 0.0, water=0.963),
    "bile": ThermalProps(0.58, 4037.0, 0.0, water=0.89),
    "gland": ThermalProps(0.52, 3609.0, 5624.0, water=0.764),
    "nerve": ThermalProps(0.49, 3613.0, 160.0, water=0.78),
}
