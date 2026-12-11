"""Fantomas pediátricos: extremidades de niños de 0.5 a 16 años y sus fracturas típicas.

El hueso del niño no es un hueso adulto pequeño. Lo que cambia con la edad y
se modela aquí (fuentes, cifras y qué está verificado en
``docs/validacion/pediatrico.md``):

- **Tamaño**: grosores de partes blandas y diámetro del hueso escalados con la
  talla relativa al adulto (``size_factor``); la cortical crece más deprisa
  que el diámetro (``cortex ∝ talla^1.5``, estimación) y la grasa subcutánea
  es relativamente menor.
- **Calidad ósea**: matriz menos mineralizada (``mineralization``, que usa el
  medio efectivo de ``materials.porous``) y cortical más porosa en el modo
  realista (``porosity_scale``).
- **Médula roja** en la diáfisis del niño pequeño (``marrow_tissue``; amarilla desde ~5.5 años).
- **Periostio** grueso (0.5-2 mm según la edad) y poco adherido: el hematoma
  subperióstico lo despega y eleva.
- **Extremo del hueso** (``Physis``): metáfisis trabecular y ensanchada con
  cortical fina, fisis (cartílago de crecimiento, hipoecoica y ondulada) abierta
  hasta su edad de cierre, y epífisis cartilaginosa con un núcleo de
  osificación secundario que aparece a una edad dada y crece hasta ocuparla casi
  entera.

Presets (anatomía adulta equivalente que se escala con la edad):
``radio_distal_pediatrico`` (la fractura infantil más frecuente),
``tibia_distal_pediatrica`` y ``tibia_proximal_pediatrica``.

Fracturas pediátricas (``PEDIATRIC_FRACTURE_KINDS``, en ``random_pediatric_fracture``):
rodete (*torus*), tallo verde, deformación plástica, Salter-Harris I-V, fractura
del niño que empieza a andar (*toddler*) y hematoma subperióstico.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .limb import PRESETS, Fracture, LimbSpec, Physis, RingFracture

# --------------------------------------------------------------------------
# Tablas por edad
# --------------------------------------------------------------------------
#: Talla (cm) en el percentil 50 por edad (años): OMS (0-5 años) y CDC 2000 (2-20 años), valores
#: recordados de las tablas publicadas, NO verificados contra la fuente (±2 cm).
_HEIGHT_AGE = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0)
_HEIGHT = {
    "M": (50.0, 67.6, 75.7, 87.1, 102.9, 115.5, 127.3, 138.4, 149.6, 163.2, 173.4, 176.1, 176.8),
    "F": (49.1, 65.7, 74.0, 85.7, 102.7, 115.1, 126.6, 138.6, 151.2, 159.8, 162.5, 163.1, 163.3),
}

#: Grosor del periostio (mm) por edad: "grueso en el niño y más fino con la edad" (Dumitriu et al.,
#: Pediatr Radiol 52:1392, 2022; Moraux et al., J Ultrasound Med 2019; cualitativo, sin cifras). Adulto:
#: ~0.1 mm en total (capa cambial de 23-29 µm) en fémur y tibia de donantes de 68-99 años (Moore, Milz y
#: Knothe Tate, J Anat 224:142, 2014; resumen). Ninguna cifra pediátrica encontrada (la neoformación ósea
#: subperióstica fisiológica del lactante, ≤ 1.8 mm en radiografías, no es el periostio). Interpolación
#: lineal entre 2 mm y 0.2 mm: ESTIMACIÓN.
_PERIOSTEUM_AGE = (0.5, 2.0, 6.0, 10.0, 14.0, 18.0)
_PERIOSTEUM_MM = (2.0, 1.6, 1.1, 0.8, 0.5, 0.2)

#: Grosor de la fisis (mm) por edad: ESTIMACIÓN que adelgaza hacia el cierre. Contraste: la anchura
#: ecográfica de la fisis (hueco entre metáfisis y epífisis osificadas, es decir, fisis más el cartílago
#: hasta el núcleo) en niños sanos es de 2.7 mm en el radio distal (IC 95 % 2.4-3.0; 0-12 años;
#: Ng, Martin y Lewiss, Crit Ultrasound J 4(S1):A17, 2012) y 3.2 ± 0.9 mm en el radio y 3.9 ± 0.9 en
#: la tibia distal (95 niños, sin diferencias por edad ni sexo; Pediatr Emerg Care 30:871, 2014), ambos
#: verificados (resumen). En el fantoma, fisis + ``nucleus_gap`` = 3.7 mm a los 2 años, 3.0 a los 6 y
#: 2.1 a los 12: del orden medido, con una tendencia con la edad que esos estudios no ven.
_PHYSIS_AGE = (0.5, 5.0, 10.0, 13.0, 16.0)
_PHYSIS_MM = (2.5, 2.0, 1.6, 1.2, 1.0)

#: Mineralización de la matriz relativa al adulto. Fratzl-Zelman et al. (Bone, 2009, PMID 19268565;
#: resumen vía búsqueda): en niños sanos de 1.5-23 años el calcio medio de la matriz es un 5.6 %
#: menor que en el adulto y no depende de la edad → 0.944. Lactante (0.92) y subida puberal hasta
#: el adulto a los 18 años: ESTIMACIÓN.
_MINERAL_AGE = (0.5, 2.0, 12.0, 18.0)
_MINERAL = (0.92, 0.944, 0.944, 1.0)

#: Factor de la porosidad cortical del modo realista (5 % en el adulto joven). HAL hal-01468858 (2017,
#: peroné, resumen): la fracción de volumen de poros de niños de 13 ± 4 años no difiere de la de
#: adultos de 75 ± 13, cuya cortical es más porosa que la del adulto joven. Valores: ESTIMACIÓN.
_POROSITY_AGE = (0.5, 6.0, 13.0, 18.0)
_POROSITY = (2.5, 2.2, 2.0, 1.0)


#: Médula de la diáfisis: roja (hematopoyética) en el lactante y amarilla (grasa) en el adulto. La conversión
#: empieza en la diáfisis: grasa visible en la RM del fémur desde los 3 meses y habitual (heterogénea) a los
#: 12 (estudio de RM del fémur de 81 niños; resumen vía búsqueda, Radiology 1993), amarilla homogénea hacia los 10 años
#: según los datos anteriores que ese estudio cita. La metáfisis conserva médula roja más tiempo (aquí es
#: trabecular y no cambia). Fracción roja de la diáfisis: 1 hasta 1 año, 0 a los 10 (interpolación lineal,
#: ESTIMACIÓN); el fantoma pinta la médula de un solo tejido, roja mientras la fracción supera 0.5.
_RED_MARROW_AGE = (1.0, 10.0)


def red_marrow_fraction(age: float) -> float:
    """Fracción de médula roja en la diáfisis a esa edad (estimación, ver ``_RED_MARROW_AGE``)."""
    return float(np.interp(age, _RED_MARROW_AGE, (1.0, 0.0)))


def marrow_tissue(age: float) -> str:
    """Tejido de la cavidad medular del niño: ``"red_marrow"`` mientras predomina la roja, si no ``"marrow"``."""
    return "red_marrow" if red_marrow_fraction(age) > 0.5 else "marrow"


def size_factor(age: float, sex: str = "F") -> float:
    """Talla a esa edad relativa a la talla adulta (1 a los ~18-20 años)."""
    h = _HEIGHT[sex.upper()[0]]
    return float(np.interp(age, _HEIGHT_AGE, h) / h[-1])


def periosteum_thickness(age: float) -> float:
    """Grosor del periostio (m) a esa edad (estimación, ver ``_PERIOSTEUM_MM``)."""
    return float(np.interp(age, _PERIOSTEUM_AGE, _PERIOSTEUM_MM)) * 1e-3


def physis_thickness(age: float) -> float:
    """Grosor de la fisis abierta (m) a esa edad (estimación, ver ``_PHYSIS_MM``)."""
    return float(np.interp(age, _PHYSIS_AGE, _PHYSIS_MM)) * 1e-3


def mineralization(age: float) -> float:
    """Mineralización relativa de la matriz ósea (1 = adulto)."""
    return float(np.interp(age, _MINERAL_AGE, _MINERAL))


def porosity_scale(age: float) -> float:
    """Factor de la porosidad cortical del modo realista respecto al adulto joven."""
    return float(np.interp(age, _POROSITY_AGE, _POROSITY))


# --------------------------------------------------------------------------
# Huesos
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class GrowingBone:
    """Anatomía adulta equivalente de una zona y las edades de su núcleo de osificación y su fisis.

    ``spec``: capas del adulto en esa zona (se escalan con la edad). ``side``:
    lado de la epífisis (+1 = x mayores). ``epiphysis``, ``metaphysis`` y
    ``flare``: longitud de la epífisis y de la metáfisis y ensanchamiento del
    hueso del adulto equivalente (m). ``appears`` y ``closes``: edad (años) a
    la que aparece el núcleo de osificación secundario y a la que se cierra la
    fisis, por sexo ``{"F": ..., "M": ...}``.
    """

    spec: LimbSpec
    side: int
    epiphysis: float
    metaphysis: float
    flare: float
    appears: dict
    closes: dict


#: Fuentes de las edades (búsqueda web, nov. 2026; resúmenes y revisiones, no los originales):
#: - radio distal: núcleo visible a los 5-17 meses en niñas y 6-22 en niños (revisión citada en la
#:   búsqueda); cierre ~15 años en niñas y ~17 en niños (resumen de la POSNA y RM de 22 mujeres:
#:   15-18 años, en menos de un año). VERIFICADO (rango).
#: - tibia distal: núcleo hacia los 6 meses ("durante el primer año"); cierre a los 12-17 años en
#:   niñas y 15-20 en niños ("completo a los 14-15", con la RM algo más tarde). VERIFICADO (rango).
#: - tibia proximal: núcleo presente al nacer o poco después (NO VERIFICADO, libros de texto de
#:   anatomía); cierre a los 15.9 años (niñas) y 16.9 (niños) de media en una serie de RM de rodilla
#:   de 99 niños de 4-18 años («How to predict the dimensions of anterior cruciate ligament in children
#:   based on MRI?», Medicine 2023; PMC10637532), que cita estudios previos con cierres más tempranos
#:   y el más joven a los 12 años: VERIFICADO (resumen). Antes: 15.5 / 17.5, de memoria.
#: Grosores del adulto equivalente: estimaciones de anatomía ecográfica (dorso del radio distal con
#: los tendones extensores como "músculo"; cara anteromedial de la tibia, subcutánea).
GROWING_BONES: dict[str, GrowingBone] = {
    "radio_distal_pediatrico": GrowingBone(
        LimbSpec(name="radio_distal_pediatrico", skin=1.3e-3, fat=2.5e-3, muscle=2e-3, cortex=2e-3, medulla=10e-3,
                 muscle_far=12e-3, fat_far=3e-3),
        side=1, epiphysis=12e-3, metaphysis=14e-3, flare=1.5e-3,
        appears={"F": 0.9, "M": 1.2}, closes={"F": 15.0, "M": 17.0}),
    "tibia_distal_pediatrica": GrowingBone(
        LimbSpec(name="tibia_distal_pediatrica", skin=1.5e-3, fat=3e-3, muscle=0.0, cortex=3e-3, medulla=16e-3,
                 muscle_far=15e-3),
        side=1, epiphysis=12e-3, metaphysis=18e-3, flare=2e-3,
        appears={"F": 0.5, "M": 0.6}, closes={"F": 14.5, "M": 16.5}),
    "tibia_proximal_pediatrica": GrowingBone(
        LimbSpec(name="tibia_proximal_pediatrica", skin=1.5e-3, fat=4e-3, muscle=0.0, cortex=2e-3, medulla=30e-3,
                 muscle_far=28e-3),
        side=-1, epiphysis=20e-3, metaphysis=22e-3, flare=2.5e-3,
        appears={"F": 0.0, "M": 0.0}, closes={"F": 15.9, "M": 16.9}),
}
PEDIATRIC_PRESETS = tuple(GROWING_BONES)

#: Preset pediátrico que corresponde a cada preset adulto (para mezclar adultos y niños en un dataset).
PEDIATRIC_EQUIVALENT = {"antebrazo": "radio_distal_pediatrico", "tibia": "tibia_distal_pediatrica",
                        "tibia_metafisis": "tibia_proximal_pediatrica"}


def nucleus_size(age: float, appears: float, closes: float) -> float:
    """Tamaño relativo del núcleo de osificación: 0 antes de aparecer, ~0.25 al aparecer, 0.92 al cerrar.

    Crecimiento sublineal (más rápido al principio): ESTIMACIÓN de la forma de las curvas de
    maduración de los atlas de edad ósea.
    """
    if age < appears:
        return 0.0
    u = np.clip((age - appears) / max(closes - 1.0 - appears, 0.5), 0.0, 1.0)
    return float(0.25 + 0.67 * u**0.8)


def pediatric_spec(preset: str, age: float, sex: str = "F", physis_position: float | None = None,
                   phase: float = 0.0) -> LimbSpec:
    """Corte longitudinal de un niño de ``age`` años y sexo ``sex`` ("F" o "M") en la zona ``preset``.

    Escalas respecto al adulto equivalente (``GROWING_BONES``), con ``s =
    size_factor(age, sex)``: diámetro del hueso, epífisis y metáfisis ∝ s;
    cortical ∝ s^1.5; músculo ∝ s^1.2; piel ∝ 0.6 + 0.4 s; grasa ∝ 0.8 s^0.5
    (todo estimaciones, ver el docstring del módulo). Con la fisis ya cerrada
    (``age`` mayor que la edad de cierre) el extremo es adulto: sin fisis.
    ``physis_position``: x (m) de la fisis (por defecto, 4 mm hacia el lado
    de la epífisis).
    """
    g = GROWING_BONES[preset]
    sex = sex.upper()[0]
    s = size_factor(age, sex)
    a = g.spec
    far = a.cortex if a.far_cortex is None else a.far_cortex
    outer = a.cortex + a.medulla + far
    near_c, far_c = a.cortex * s**1.5, far * s**1.5
    medulla = max(outer * s - near_c - far_c, 1e-3)

    def opt(v, k):
        return None if v is None else v * k

    fat_k, skin_k = 0.8 * np.sqrt(s), 0.6 + 0.4 * s
    physis = None
    if age < g.closes[sex]:
        physis = Physis(
            position=g.side * 4e-3 if physis_position is None else physis_position, side=g.side,
            thickness=physis_thickness(age), undulation=float(np.interp(age, (0.5, 16.0), (0.2e-3, 0.6e-3))),
            undulation_length=float(np.interp(age, (0.5, 16.0), (3e-3, 5e-3))), epiphysis_length=g.epiphysis * s,
            nucleus=nucleus_size(age, g.appears[sex], g.closes[sex]), nucleus_rim=0.2e-3 + 0.2e-3 * s,
            nucleus_gap=float(np.interp(age, (0.5, 16.0), (1.5e-3, 0.5e-3))), metaphysis_length=g.metaphysis * s,
            flare=g.flare * s, phase=phase)
    return replace(
        a, skin=a.skin * skin_k, fat=a.fat * fat_k, muscle=a.muscle * s**1.2, cortex=near_c, medulla=medulla,
        far_cortex=None if a.far_cortex is None else far_c, muscle_far=a.muscle_far * s**1.2,
        fat_far=opt(a.fat_far, fat_k), skin_far=opt(a.skin_far, skin_k), trabecular=0.0, body="nino",
        periosteum=periosteum_thickness(age), physis=physis, mineralization=mineralization(age),
        porosity_scale=porosity_scale(age), age=float(age), sex=sex, vessels=(), medullary=marrow_tissue(age),
    )


def random_pediatric_spec(rng: np.random.Generator, preset: str = "radio_distal_pediatrico",
                          age_range: tuple[float, float] = (0.5, 16.0), sex: str | None = None,
                          jitter: float = 0.1, physis_range: tuple[float, float] = (1e-3, 5.5e-3)) -> LimbSpec:
    """Niño al azar: edad uniforme en ``age_range``, sexo al azar y variación individual de cada grosor.

    La fisis se coloca a ``physis_range`` (m) del centro, del lado de la
    epífisis, para que la fisis y la metáfisis caigan en la imagen.
    """
    age = float(rng.uniform(*age_range))
    sex = sex or str(rng.choice(["F", "M"]))
    side = GROWING_BONES[preset].side
    spec = pediatric_spec(preset, age, sex, physis_position=side * float(rng.uniform(*physis_range)),
                          phase=float(rng.uniform(0.0, 2 * np.pi)))

    def jit(v: float) -> float:
        return float(v * rng.uniform(1.0 - jitter, 1.0 + jitter))

    physis = spec.physis
    if physis is not None:
        physis = replace(physis, thickness=jit(physis.thickness), epiphysis_length=jit(physis.epiphysis_length),
                         nucleus=float(np.clip(jit(physis.nucleus), 0.0, 0.95)) if physis.nucleus > 0 else 0.0)
    return replace(spec, skin=jit(spec.skin), fat=jit(spec.fat), muscle=jit(spec.muscle), cortex=jit(spec.cortex),
                   medulla=jit(spec.medulla), muscle_far=jit(spec.muscle_far), bone_tilt_deg=float(rng.normal(0, 2)),
                   periosteum=jit(spec.periosteum), physis=physis)


PRESETS.update({name: pediatric_spec(name, 8.0, "F") for name in GROWING_BONES})


# --------------------------------------------------------------------------
# Fracturas pediátricas
# --------------------------------------------------------------------------
SALTER_HARRIS_KINDS = tuple(f"salter_harris_{k}" for k in range(1, 6))
#: Fracturas propias del hueso en crecimiento (las del adulto siguen en ``FRACTURE_KINDS``).
PEDIATRIC_FRACTURE_KINDS = ("rodete", "tallo_verde", "deformacion_plastica", *SALTER_HARRIS_KINDS,
                            "nino_que_empieza_a_andar", "hematoma_subperiostico")
#: Tipos que necesitan una fisis abierta en el fantoma.
PHYSIS_FRACTURE_KINDS = SALTER_HARRIS_KINDS


def random_pediatric_fracture(rng: np.random.Generator, kind: str | None = None, physis: Physis | None = None,
                              x_range: float = 8e-3,
                              kinds: Sequence[str] = PEDIATRIC_FRACTURE_KINDS) -> Fracture:
    """Fractura pediátrica aleatoria; con ``physis`` se coloca respecto a la fisis del fantoma.

    Rangos (estimaciones a partir de las descripciones clínicas; ver docs/validacion/pediatrico.md):

    - rodete: abombamiento de 0.5-2 mm en 3-8 mm de cortical, a 3-12 mm de la
      fisis en la metáfisis, sin grieta.
    - tallo_verde: arqueamiento de 0.5-2.5 mm (cuerda 25-50 mm) con grieta de
      0.1-0.4 mm en la cortical convexa (cercana o lejana); la cóncava, intacta.
    - deformacion_plastica: arqueamiento de 0.8-3 mm (cuerda 30-60 mm), sin grieta.
    - salter_harris_1..5: en la fisis (necesitan ``physis``); ensanchamiento,
      desplazamiento de la epífisis y trazos según el tipo (ver
      ``limb._apply_salter_harris``); el 70 % con hematoma subperióstico de 0.5-2.5 mm.
    - nino_que_empieza_a_andar: grieta espiroidea (oblicua 35-60° en el corte)
      de 0.05-0.2 mm, no desplazada, en la diáfisis distal (8-25 mm de la fisis).
    - hematoma_subperiostico: periostio elevado 1-4 mm por un hematoma de
      8-20 mm sobre una fisura cortical oculta (0.05-0.15 mm, 20-50 % de la cortical).
    """
    kind = kind or str(rng.choice(kinds))
    u = rng.uniform

    def metaphysis_x(lo: float, hi: float) -> float:
        if physis is None:
            return float(u(-x_range, x_range))
        return float(np.clip(physis.position - physis.side * u(lo, hi), -x_range, x_range))

    base = Fracture(kind=kind, angle_deg=float(rng.normal(0, 8)), gap=float(u(0.1e-3, 0.4e-3)),
                    roughness=float(u(0.03e-3, 0.1e-3)), hematoma_thickness=float(u(0.3e-3, 1.2e-3)),
                    hematoma_length=float(u(4e-3, 10e-3)), edema_length=0.0, min_gap_cells=1.0)
    if kind == "rodete":
        return replace(base, position=metaphysis_x(3e-3, 12e-3), gap=0.0, hematoma_thickness=0.0,
                       buckle=float(u(0.5e-3, 2e-3)), buckle_length=float(u(3e-3, 8e-3)))
    if kind == "tallo_verde":
        bow = float(rng.choice([-1, 1]) * u(0.5e-3, 2.5e-3))
        span = (0.0, float(u(0.8, 1.6))) if bow > 0 else (float(u(1.4, 2.2)), 3.0)
        return replace(base, position=metaphysis_x(8e-3, 20e-3), bow=bow, bow_length=float(u(25e-3, 50e-3)),
                       span=span, angle_deg=float(rng.normal(0, 10)))
    if kind == "deformacion_plastica":
        return replace(base, position=metaphysis_x(10e-3, 25e-3), gap=0.0, hematoma_thickness=0.0,
                       bow=float(rng.choice([-1, 1]) * u(0.8e-3, 3e-3)), bow_length=float(u(30e-3, 60e-3)))
    if kind in SALTER_HARRIS_KINDS:
        if physis is None:
            raise ValueError(f"'{kind}' necesita la fisis del fantoma (argumento physis)")
        n = int(kind[-1])
        sign = float(rng.choice([-1, 1]))
        widening = {1: u(0.5e-3, 2e-3), 2: u(0.2e-3, 1e-3), 3: u(0.0, 0.6e-3), 4: u(0.0, 0.6e-3),
                    5: -u(0.3, 0.6) * physis.thickness}[n]
        shift = {1: u(0.0, 1.5e-3), 2: u(0.5e-3, 3e-3), 3: u(0.3e-3, 2e-3), 4: u(0.3e-3, 2e-3), 5: 0.0}[n]
        sub = float(u(0.5e-3, 2.5e-3)) if rng.random() < 0.7 and n != 5 else 0.0
        return replace(base, position=physis.position, salter_harris=n, physis_widening=float(widening),
                       epiphysis_shift=sign * float(shift), sh_entry=float(u(0.3, 0.8)),
                       sh_extent=float(u(4e-3, 12e-3) if n == 2 else u(4e-3, 10e-3)),
                       sh_near=bool(rng.random() < 0.5), gap=float(u(0.15e-3, 0.5e-3)), hematoma_thickness=0.0,
                       subperiosteal=sub, hematoma_length=float(u(6e-3, 14e-3)))
    if kind == "nino_que_empieza_a_andar":
        sub = float(u(0.3e-3, 1e-3)) if rng.random() < 0.5 else 0.0
        return replace(base, position=metaphysis_x(8e-3, 25e-3),
                       angle_deg=float(rng.choice([-1, 1]) * u(35, 60)), gap=float(u(0.05e-3, 0.2e-3)),
                       hematoma_thickness=float(u(0.2e-3, 0.8e-3)), subperiosteal=sub)
    if kind == "hematoma_subperiostico":
        return replace(base, position=metaphysis_x(2e-3, 15e-3), span=(0.0, float(u(0.2, 0.5))),
                       gap=float(u(0.05e-3, 0.15e-3)), angle_deg=float(rng.normal(0, 10)), hematoma_thickness=0.0,
                       subperiosteal=float(u(1e-3, 4e-3)), hematoma_length=float(u(8e-3, 20e-3)))
    raise ValueError(f"Tipo de fractura pediátrica desconocido '{kind}'; usa uno de {PEDIATRIC_FRACTURE_KINDS}")


#: Fracturas pediátricas con versión en el corte transversal (``random_pediatric_ring_fracture``). Las de
#: Salter-Harris no la tienen: el corte transversal es un plano perpendicular al eje del hueso y la fisis, un
#: disco de 1-2.5 mm en ese mismo plano; el corte o no la toca o cae dentro del cartílago (sin cortical), y
#: ninguno de los dos casos se puede dibujar con la sección de anillos de ``cross_section_limb``. La
#: deformación plástica (un arco de 3-6 cm a lo largo del eje) no cambia nada local en una sección.
RING_PEDIATRIC_KINDS = ("rodete", "tallo_verde", "nino_que_empieza_a_andar", "hematoma_subperiostico")


def random_pediatric_ring_fracture(rng: np.random.Generator, kind: str | None = None,
                                   kinds: Sequence[str] = RING_PEDIATRIC_KINDS, bone_index: int = 0) -> RingFracture:
    """Fractura pediátrica del corte transversal (rangos de ``random_pediatric_fracture`` llevados a la sección).

    - rodete: la cortical se abomba 0.5-2 mm hacia fuera en un arco de 60-180° (la sección pasa por el
      abombamiento, que no siempre rodea todo el hueso); sin grieta.
    - tallo_verde: grieta de 0.1-0.4 mm en la cortical convexa: la que mira a la sonda (±45°) la mitad de las
      veces y la lejana (180 ± 45°) la otra mitad.
    - nino_que_empieza_a_andar: la grieta espiroidea cortada de través, de 0.05-0.2 mm, a ±45°.
    - hematoma_subperiostico: periostio elevado 1-4 mm en un arco de 60-150° sobre una fisura oculta
      (0.05-0.15 mm, 20-50 % de la cortical).
    """
    kind = kind or str(rng.choice(kinds))
    u = rng.uniform
    base = RingFracture(kind=kind, angle_deg=float(u(-45, 45)), gap=float(u(0.1e-3, 0.4e-3)),
                        roughness=float(u(0.03e-3, 0.1e-3)), hematoma_thickness=float(u(0.3e-3, 1.2e-3)),
                        hematoma_length=float(u(4e-3, 10e-3)), edema_length=0.0, bone_index=bone_index,
                        min_gap_cells=1.0)
    if kind == "rodete":
        return replace(base, gap=0.0, hematoma_thickness=0.0, buckle=float(u(0.5e-3, 2e-3)),
                       arc_deg=float(u(60.0, 180.0)))
    if kind == "tallo_verde":
        return replace(base, angle_deg=base.angle_deg + (0.0 if rng.random() < 0.5 else 180.0))
    if kind == "nino_que_empieza_a_andar":
        return replace(base, gap=float(u(0.05e-3, 0.2e-3)), hematoma_thickness=float(u(0.2e-3, 0.8e-3)))
    if kind == "hematoma_subperiostico":
        return replace(base, span=(0.0, float(u(0.2, 0.5))), gap=float(u(0.05e-3, 0.15e-3)), hematoma_thickness=0.0,
                       subperiosteal=float(u(1e-3, 4e-3)), arc_deg=float(u(60.0, 150.0)))
    raise ValueError(f"'{kind}' no tiene versión transversal; usa uno de {RING_PEDIATRIC_KINDS}")


def fracture_kinds_for(spec: LimbSpec, kinds: Sequence[str]) -> tuple[str, ...]:
    """Tipos de ``kinds`` posibles en ``spec``: sin fisis abierta no hay Salter-Harris, y la fractura del
    niño que empieza a andar es de la tibia distal de 9 meses a 4 años."""
    out = []
    for k in kinds:
        if k in PHYSIS_FRACTURE_KINDS and spec.physis is None:
            continue
        if k == "nino_que_empieza_a_andar" and not (spec.name.startswith("tibia_distal")
                                                     and spec.age is not None and 0.75 <= spec.age <= 4.0):
            continue
        out.append(k)
    return tuple(out)


__all__ = [
    "GrowingBone", "GROWING_BONES", "PEDIATRIC_PRESETS", "PEDIATRIC_EQUIVALENT", "SALTER_HARRIS_KINDS",
    "PEDIATRIC_FRACTURE_KINDS", "PHYSIS_FRACTURE_KINDS", "size_factor", "periosteum_thickness", "physis_thickness",
    "mineralization", "porosity_scale", "red_marrow_fraction", "marrow_tissue", "nucleus_size", "pediatric_spec",
    "random_pediatric_spec",
    "random_pediatric_fracture", "fracture_kinds_for", "RING_PEDIATRIC_KINDS", "random_pediatric_ring_fracture",
]
