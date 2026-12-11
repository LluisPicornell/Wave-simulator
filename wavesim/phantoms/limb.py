"""Generadores de fantomas de extremidades humanas con o sin fractura.

Dos tipos de corte 2D:

- **Longitudinal** (a lo largo del eje del hueso): capas apiladas en
  profundidad (piel, grasa, músculo, cortical, médula, cortical, músculo,
  grasa, piel). Es el plano en el que se explora una fractura con ecografía:
  la fractura aparece como una interrupción o un escalón de la cortical.
- **Transversal** (sección axial): anillos concéntricos con uno o varios
  huesos (tibia y peroné, radio y cúbito, fémur). Es el plano típico de TAC
  y resonancia.

La geometría se define en coordenadas continuas y se rasteriza a la ``dx``
pedida, de modo que la misma semilla produce la misma anatomía a cualquier
resolución (por ejemplo, fina para ultrasonido y más gruesa para RM).

Además de las fracturas que abren la cortical que mira a la sonda (las que
ve bien la ecografía), hay fracturas **internas** que no rompen esa
superficie: intracorticales, de la cortical lejana, contusión ósea
trabecular y fracturas por estrés (ver ``Fracture``). Los **tipos de cuerpo**
(``BODY_TYPES``) escalan los grosores de piel, grasa, músculo y hueso, y la
calidad ósea (porosidad cortical, BV/TV) del modo realista.

El parámetro ``realism`` de ``longitudinal_limb`` y ``cross_section_limb``
añade la microestructura ósea y las estructuras del tejido blando (ver
``realism.py``). Con su valor por defecto (``None`` o ``"basico"``) el fantoma
es exactamente el de siempre.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np

from ..core.grid import Grid2D
from .mimics import Mimic, RingMimic, mimic_offsets, paint_mimics, paint_ring_mimics, ring_mimic_offsets
from .phantom import TISSUE_INDEX, Phantom
from .realism import (
    PoreSet, RealismSpec, SoftTissueStructure, band_coverage, dither, parallel_septa_coverage, resolve_realism,
    sample_layer_pores, stream, trabecular_network, wall_coverage,
)
from .roughness import RoughProfile, SumProfile

# La médula roja sólo aparece en los niños (``pediatric.red_marrow``); en el adulto no hay ninguna celda suya,
# así que añadirla aquí no cambia nada.
BONE_TISSUES = ("cortical_bone", "trabecular_bone", "marrow", "red_marrow")
SOFT_TISSUES = ("muscle", "fat", "skin")
MEDULLARY_TISSUES = ("marrow", "trabecular_bone", "red_marrow")
#: Partes blandas que pueden ocupar un hematoma, una reacción perióstica o un
#: vaso. Fascia y periostio sólo existen en el modo realista, así que en el
#: básico la lista equivale a músculo y grasa.
_DISPLACEABLE = ("muscle", "fat", "fascia", "periosteum")

#: Radio de las bolsas de edema intertrabecular de la contusión ósea (m). Del
#: orden de la separación entre trabéculas (0.5-1 mm): el edema ocupa los
#: espacios medulares sin destruir el armazón trabecular.
EDEMA_POCKET_RADIUS = 0.4e-3


# --------------------------------------------------------------------------
# Especificaciones
# --------------------------------------------------------------------------
@dataclass
class Fracture:
    """Fractura en un corte longitudinal.

    ``kind``: etiqueta descriptiva ("transversal", "oblicua", "fisura",
    "conminuta", "incompleta", "desplazada"). La geometría la definen los
    parámetros numéricos:

    - ``position``: coordenada x (m) del centro de la grieta.
    - ``angle_deg``: inclinación de la grieta respecto a la perpendicular al eje
      del hueso (0 = transversal).
    - ``gap``: anchura de la grieta (m), rellena de hematoma.
    - ``displacement``: escalón del fragmento distal (m, positivo = más profundo).
    - ``depth_fraction``: fracción del grosor del hueso que atraviesa la grieta
      desde la cortical cercana (1 = fractura completa).
    - ``roughness``: rugosidad (rms, m) de la superficie de fractura.
    - ``hematoma_thickness`` / ``hematoma_length``: hematoma perióstico.
    - ``edema_length``: extensión del edema de médula alrededor del foco.
    - ``extra_cracks``: grietas adicionales ``(desplazamiento_x, ángulo)`` para
      fracturas conminutas.

    Fracturas internas (los valores por defecto reproducen exactamente las
    fracturas anteriores, que siempre empiezan en la cortical cercana):

    - ``span``: tramo ``(ζ0, ζ1)`` que ocupa la grieta en la coordenada de
      capas del hueso ζ, que vale 0 en el periostio cercano, 1 en el endostio
      cercano, 2 en el endostio lejano y 3 en el periostio lejano (lineal
      dentro de cada capa y siguiendo la rugosidad local). Si se da, sustituye
      a ``depth_fraction``. Ejemplos: ``(0.2, 0.8)`` grieta intracortical que
      no llega ni al periostio ni al endostio; ``(0.3, 1.0)`` intracortical
      abierta a la médula; ``(2.0, 3.0)`` sólo la cortical lejana.
    - ``min_gap_cells``: anchura mínima de la grieta en celdas. 0 dibuja la
      anchura física exacta (una grieta más fina que ``dx`` queda punteada o
      desaparece); 1 garantiza una línea continua de al menos una celda, que
      es lo más fino que la malla puede representar (sobrestima la anchura,
      pero conserva el desacoplo de la cizalla a través de la grieta).
    - ``gap = 0`` significa que no hay grieta principal (contusión ósea).
    - ``edema_depth``: si se da, el edema es una semielipse que entra en la
      médula desde el endostio más próximo a la grieta, con esta profundidad
      (m) y anchura ``edema_length``. ``None`` = elipse centrada en la médula.
    - ``edema_fraction``: fracción del hueso trabecular de la zona de edema
      que pasa a edema (bolsas de ``EDEMA_POCKET_RADIUS``). 1 = todo (como
      antes); en una contusión ósea real el armazón trabecular sigue ahí y
      sólo cambia el contenido de los espacios medulares. La médula amarilla
      (sin trabéculas) se convierte siempre entera.
    - ``microcracks``, ``microcrack_length``, ``microcrack_gap``:
      microfracturas trabeculares (segmentos rellenos de sangre) dentro de la
      zona de edema, sólo en la médula: es la "contusión ósea" (*bone
      bruise*) que no rompe la cortical. En una diáfisis con médula amarilla
      no hay trabéculas: la misma geometría representa focos hemorrágicos.
    - ``periosteal_reaction`` / ``endosteal_reaction``: grosor máximo (m) de
      la reacción perióstica (hueso nuevo inmaduro, modelado como trabecular,
      con un ribete de edema perióstico) o endóstica (engrosamiento
      esclerótico hacia la médula, modelado como cortical), típicas de la
      fractura por estrés. ``reaction_length``: su extensión axial. Se ponen
      en el lado (cercano o lejano) donde está la grieta.

    El hematoma perióstico sólo se forma en las superficies que la grieta
    atraviesa: una grieta intracortical no lo tiene.

    Fracturas pediátricas (ver ``wavesim.phantoms.pediatric``; con sus valores
    por defecto no cambian nada):

    - ``buckle`` / ``buckle_length``: fractura en rodete (*torus*): las dos
      corticales se abomban hacia fuera ``buckle`` metros en un tramo de
      ``buckle_length`` centrado en ``position``, sin grieta.
    - ``bow`` / ``bow_length``: arqueamiento del hueso entero (deformación
      plástica; con grieta, tallo verde): flecha ``bow`` (m; positiva = convexo
      hacia la sonda) de un arco parabólico de cuerda ``bow_length``.
    - ``salter_harris`` (1-5): fractura de la fisis (necesita ``LimbSpec.physis``):
      ``physis_widening`` ensancha (o, negativo, comprime) la fisis;
      ``epiphysis_shift`` desplaza en profundidad el fragmento epifisario;
      ``sh_entry`` es la profundidad relativa (0 = superficie cercana del hueso,
      1 = lejana) a la que el trazo de los tipos II-IV cruza la fisis y
      ``sh_extent`` (m) lo que se aleja de ella; ``sh_near`` pone el fragmento
      metafisario (II) o epifisario (III) del lado de la sonda.
    - ``subperiosteal``: grosor máximo (m) de un hematoma subperióstico de
      longitud ``hematoma_length`` que despega y eleva el periostio (en el
      niño está poco adherido) sobre la superficie cercana del hueso.
    """

    kind: str = "transversal"
    position: float = 0.0
    angle_deg: float = 0.0
    gap: float = 0.4e-3
    displacement: float = 0.0
    depth_fraction: float = 1.0
    roughness: float = 0.08e-3
    hematoma_thickness: float = 1.2e-3
    hematoma_length: float = 10e-3
    edema_length: float = 14e-3
    extra_cracks: tuple[tuple[float, float], ...] = ()
    span: tuple[float, float] | None = None
    min_gap_cells: float = 0.0
    edema_depth: float | None = None
    edema_fraction: float = 1.0
    microcracks: int = 0
    microcrack_length: float = 1.5e-3
    microcrack_gap: float = 0.08e-3
    periosteal_reaction: float = 0.0
    endosteal_reaction: float = 0.0
    reaction_length: float = 15e-3
    buckle: float = 0.0
    buckle_length: float = 6e-3
    bow: float = 0.0
    bow_length: float = 40e-3
    salter_harris: int = 0
    physis_widening: float = 0.0
    epiphysis_shift: float = 0.0
    sh_entry: float = 0.5
    sh_extent: float = 6e-3
    sh_near: bool = True
    subperiosteal: float = 0.0

    @property
    def far_side(self) -> bool:
        """True si la grieta está en la cortical lejana (la que no mira a la sonda)."""
        return self.span is not None and 0.5 * (self.span[0] + self.span[1]) > 1.5

    @property
    def opens_near_surface(self) -> bool:
        """True si la grieta llega al periostio cercano (visible para la ecografía de reflexión)."""
        if self.gap <= 0:
            return False
        return self.span[0] <= 0.0 if self.span is not None else True


@dataclass
class Physis:
    """Extremo de un hueso en crecimiento en el corte longitudinal: metáfisis, fisis y epífisis.

    - ``position``: x (m) del centro de la fisis; ``side`` = +1 si la epífisis
      queda a la derecha (x mayores), -1 a la izquierda.
    - ``thickness``: grosor de la fisis (cartílago de crecimiento) a lo largo
      del eje del hueso; ``undulation`` / ``undulation_length``: amplitud y
      periodo de su ondulación (la fisis no es plana).
    - ``epiphysis_length``: longitud de la epífisis desde la fisis hasta la
      superficie articular (más allá, partes blandas de la articulación).
    - ``nucleus``: tamaño relativo del núcleo de osificación secundario
      (0 = epífisis sólo cartilaginosa, lactante; ~0.9 = casi toda osificada).
      Es una elipse de hueso trabecular con un ribete cortical de ``nucleus_rim``,
      separada de la fisis por ``nucleus_gap`` de cartílago.
    - ``metaphysis_length``: tramo de la metáfisis junto a la fisis en el que
      la médula pasa a hueso trabecular, la cortical se adelgaza hasta
      ``1 - metaphysis_thinning`` de su grosor y el hueso se ensancha
      ``flare`` por cada lado.
    - ``phase``: fase de la ondulación (variación entre individuos).
    """

    position: float = 5e-3
    side: int = 1
    thickness: float = 1.5e-3
    undulation: float = 0.4e-3
    undulation_length: float = 4e-3
    epiphysis_length: float = 12e-3
    nucleus: float = 0.6
    nucleus_rim: float = 0.3e-3
    nucleus_gap: float = 1e-3
    metaphysis_length: float = 12e-3
    metaphysis_thinning: float = 0.5
    flare: float = 1.0e-3
    phase: float = 0.0


@dataclass
class LimbSpec:
    """Capas de un corte longitudinal de extremidad (grosores en metros).

    Las rugosidades son pares ``(rms, longitud_de_correlación)``.
    ``vessels`` son vasos sanguíneos ``(x, profundidad_bajo_la_piel, radio)``.
    ``trabecular``: grosor de hueso trabecular que tapiza cada endostio por
    dentro de la médula (0 en la diáfisis; grande en la metáfisis, donde la
    cavidad medular está llena de trabéculas). ``body``: tipo de cuerpo con el
    que se escaló el preset (ver ``with_body_type``).
    """

    name: str = "tibia"
    standoff: float = 3e-3  # gel/agua entre la sonda y la piel
    skin: float = 1.5e-3
    fat: float = 3e-3
    muscle: float = 0.0
    cortex: float = 4e-3
    medulla: float = 14e-3
    far_cortex: float | None = None
    muscle_far: float = 22e-3
    fat_far: float | None = None
    skin_far: float | None = None
    medullary: str = "marrow"
    background: str = "water"
    bone_tilt_deg: float = 0.0
    skin_rough: tuple[float, float] = (40e-6, 1.0e-3)
    soft_rough: tuple[float, float] = (0.3e-3, 5e-3)
    periosteal_rough: tuple[float, float] = (25e-6, 0.4e-3)
    endosteal_rough: tuple[float, float] = (0.25e-3, 1.5e-3)
    vessels: tuple[tuple[float, float, float], ...] = ()
    trabecular: float = 0.0
    body: str = "normal"
    # Niño (``wavesim.phantoms.pediatric``); los valores por defecto son el adulto de siempre.
    periosteum: float = 0.0  # grosor explícito del periostio (m); 0 = el del modo realista (o ninguno)
    physis: Physis | None = None
    mineralization: float = 1.0  # mineralización relativa de la matriz ósea (ver ``materials.porous``)
    porosity_scale: float = 1.0  # factor de la porosidad cortical del modo realista
    age: float | None = None  # años (sólo informativo)
    sex: str | None = None

    def layers(self) -> list[tuple[str, float]]:
        return [
            ("skin", self.skin),
            ("fat", self.fat),
            ("muscle", self.muscle),
            ("cortical_bone", self.cortex),
            (self.medullary, self.medulla),
            ("cortical_bone", self.cortex if self.far_cortex is None else self.far_cortex),
            ("muscle", self.muscle_far),
            ("fat", self.fat if self.fat_far is None else self.fat_far),
            ("skin", self.skin if self.skin_far is None else self.skin_far),
        ]

    @property
    def thickness(self) -> float:
        return sum(t for _, t in self.layers())


PRESETS: dict[str, LimbSpec] = {
    # Cara anteromedial de la tibia: el hueso está justo bajo la piel.
    "tibia": LimbSpec(name="tibia", vessels=((8e-3, 34e-3, 1.5e-3),)),
    # Radio distal (antebrazo).
    "antebrazo": LimbSpec(
        name="antebrazo", fat=4e-3, muscle=6e-3, cortex=2.5e-3, medulla=7e-3, muscle_far=18e-3,
        vessels=((-6e-3, 6e-3, 1.2e-3),),
    ),
    # Fémur (muslo): hueso profundo, mucho músculo y grasa.
    "muslo": LimbSpec(
        name="muslo", skin=2e-3, fat=10e-3, muscle=30e-3, cortex=6e-3, medulla=14e-3, muscle_far=45e-3,
        vessels=((5e-3, 70e-3, 3e-3),),
    ),
    # Metáfisis proximal de la tibia (unos 3-5 cm bajo la meseta tibial), donde
    # se producen las contusiones óseas y muchas fracturas ocultas: cortical
    # fina (1-2 mm) y cavidad medular de unos 35 mm (anteroposterior) llena de
    # hueso trabecular, con algo de médula en el centro. Por detrás, poplíteo y
    # gemelos. Grosores aproximados (anatomía de TAC/RM de rodilla).
    "tibia_metafisis": LimbSpec(
        name="tibia_metafisis", fat=4e-3, cortex=1.5e-3, medulla=34e-3, trabecular=13e-3, muscle_far=28e-3,
        vessels=((6e-3, 48e-3, 2e-3),),
    ),
}


# --------------------------------------------------------------------------
# Tipos de cuerpo
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BodyType:
    """Escalas de grosor respecto al adulto de peso normal de los presets.

    - ``skin``, ``fat``, ``muscle``: multiplican el grosor de la piel, la
      grasa subcutánea y el músculo (en el corte transversal, el grosor del
      compartimento muscular alrededor de los huesos).
    - ``cortex``: multiplica el grosor de la cortical.
    - ``bone``: multiplica el diámetro exterior del hueso (periostio). La
      médula ocupa lo que queda: con ``cortex < 1`` y ``bone ≈ 1`` la
      cortical se adelgaza por dentro (resorción endóstica), como en la
      osteoporosis.

    Calidad ósea (sólo la usa el modo realista, ver ``RealismSpec.scaled``):

    - ``porosity`` y ``pore_size``: multiplican la porosidad cortical y el
      diámetro de los canales.
    - ``trabecularization``: fracción interna del grosor cortical que pasa a
      ser trabecular (se suma a la del ``RealismSpec``).
    - ``bvtv``: multiplica la BV/TV de la red trabecular.
    - ``pore_fill``: relleno de los poros corticales (``None`` = el del
      ``RealismSpec``).
    """

    name: str = "normal"
    skin: float = 1.0
    fat: float = 1.0
    muscle: float = 1.0
    cortex: float = 1.0
    bone: float = 1.0
    porosity: float = 1.0
    pore_size: float = 1.0
    trabecularization: float = 0.0
    bvtv: float = 1.0
    pore_fill: str | None = None


#: Tipos de cuerpo con nombre. Los factores son estimaciones a partir de
#: rangos publicados; la variabilidad entre personas, sexos y zonas es grande
#: y los valores concretos son aproximados (orden de ±30 % en cada factor):
#:
#: - Grasa subcutánea (ecografía estandarizada: Störchle et al., Ultrasound
#:   Med Biol 43:427, 2017; Müller et al., Br J Sports Med 50:45, 2016): en
#:   muslo y pantorrilla, ~1-4 mm en deportistas y personas delgadas, ~4-15 mm
#:   en adultos de peso normal (las mujeres, 1.5-2 veces más que los varones)
#:   y ~15-40 mm en la obesidad. De ahí 0.45 (delgado), 1.7 (sobrepeso, IMC
#:   25-30) y 3 (obeso, IMC 30-40). Sobre la cara anteromedial de la tibia la
#:   grasa es más fina que en el muslo; se aplica el mismo factor.
#: - Músculo (espesor muscular por ecografía: Abe et al., J Sports Sci Med
#:   10:145, 2011, 1507 adultos de 20 a 95 años): el muslo anterior pierde
#:   ~25-35 % entre los 20 y los 70-80 años y la pierna posterior ~10-20 %
#:   (sarcopenia) → 0.7. Deportistas de fuerza o velocidad: +20-40 % → 1.35.
#:   En la obesidad la masa muscular de las piernas es algo mayor (soportan
#:   más peso): +5-15 % (valor incierto) → 1.1.
#: - Piel (ecografía de alta frecuencia, p. ej. Laurent et al., Vaccine
#:   25:6423, 2007): 1-2 mm en las extremidades; la dermis se adelgaza ~20 %
#:   en la vejez y es algo más gruesa con IMC alto (~+10-15 %, incierto).
#: - Hueso (QCT poblacional: Riggs et al., J Bone Miner Res 19:1945, 2004):
#:   entre los 20 y los 90 años la cortical pierde ~25-35 % de grosor en las
#:   mujeres por resorción endóstica, mientras el diámetro exterior crece algo
#:   (~3-5 %, aposición perióstica). Para una osteoporosis se toma 0.6 (algo
#:   más que la media de la edad). Deportistas de impacto (Haapasalo et al.,
#:   Bone 27:351, 2000; Nikander et al., J Bone Miner Res 20:520, 2005): área
#:   cortical +10-25 % → grosor 1.15 y diámetro 1.05.
#:
#: - Calidad ósea del anciano osteoporótico (sólo en el modo realista): la
#:   porosidad cortical pasa del 5 % a ~18 % (rango 10-30 %: Bousson et al.,
#:   J Bone Miner Res 16:1308, 2001; Granke et al., Bone 49:1020, 2011),
#:   sobre todo porque los poros se agrandan (diámetro ×1.8: Thomas, Feik &
#:   Clement, J Anat 209:219, 2006); el cuarto interno de la cortical se
#:   trabeculariza (Zebaze et al., Lancet 375:1729, 2010) y las cavidades se
#:   suponen llenas de médula grasa; la BV/TV trabecular baja un 40 % (de
#:   0.20 a 0.12, valores típicos de la tibia proximal osteoporótica; Ding et
#:   al., J Orthop Res 20:615, 2002).
#:
#: No se modela: la infiltración grasa del músculo en ancianos y obesos.
BODY_TYPES: dict[str, BodyType] = {
    b.name: b
    for b in [
        BodyType("delgado", skin=0.9, fat=0.45, muscle=0.85, cortex=0.95, bone=0.97),
        BodyType("normal"),
        BodyType("sobrepeso", skin=1.05, fat=1.7, muscle=1.05, cortex=1.0, bone=1.02),
        BodyType("obeso", skin=1.15, fat=3.0, muscle=1.1, cortex=1.05, bone=1.03),
        BodyType("musculoso", skin=1.0, fat=0.6, muscle=1.35, cortex=1.15, bone=1.05),
        BodyType("anciano_osteoporotico", skin=0.8, fat=0.9, muscle=0.7, cortex=0.6, bone=1.03, porosity=3.6,
                 pore_size=1.8, trabecularization=0.25, bvtv=0.6, pore_fill="marrow"),
    ]
}

#: Médula mínima que se conserva al escalar el hueso (m), para que una
#: cortical muy engrosada no cierre la cavidad medular.
_MIN_MEDULLA = 0.5e-3


def _body(body: str | BodyType) -> BodyType:
    return BODY_TYPES[body] if isinstance(body, str) else body


def _realism_for(realism: str | RealismSpec | None, body: str | BodyType | None, spec_body: str) -> RealismSpec | None:
    """El ``RealismSpec`` pedido ajustado a la calidad ósea del tipo de cuerpo (``None`` = básico)."""
    real = resolve_realism(realism)
    if real is None:
        return None
    b = _body(body) if body is not None else BODY_TYPES.get(spec_body, BODY_TYPES["normal"])
    return real.scaled(b.porosity, b.pore_size, b.trabecularization, b.bvtv, b.pore_fill)


def with_body_type(spec: str | LimbSpec | CrossSectionSpec, body: str | BodyType) -> LimbSpec | CrossSectionSpec:
    """Escala un corte (longitudinal o transversal) al tipo de cuerpo ``body``.

    Las escalas se aplican sobre el ``spec`` dado, que se supone de un adulto
    normal (como los presets). Los vasos se recolocan para que sigan dentro
    del mismo tejido.
    """
    if isinstance(spec, str):
        spec = PRESETS[spec]
    b = _body(body)
    if isinstance(spec, CrossSectionSpec):
        return _cross_with_body(spec, b)
    near, far = spec.cortex, spec.cortex if spec.far_cortex is None else spec.far_cortex
    # médula = diámetro exterior escalado − corticales escaladas, escrito como incremento
    # para que el tipo "normal" (factores 1) reproduzca el preset bit a bit
    medulla = spec.medulla + (b.bone - 1.0) * (near + spec.medulla + far) + (1.0 - b.cortex) * (near + far)
    medulla = max(medulla, _MIN_MEDULLA)
    near, far = near * b.cortex, far * b.cortex

    def scaled(v: float | None, k: float) -> float | None:
        return None if v is None else v * k

    new = replace(
        spec, skin=spec.skin * b.skin, fat=spec.fat * b.fat, muscle=spec.muscle * b.muscle, cortex=near,
        medulla=medulla, far_cortex=None if spec.far_cortex is None else far,
        muscle_far=spec.muscle_far * b.muscle, fat_far=scaled(spec.fat_far, b.fat),
        skin_far=scaled(spec.skin_far, b.skin), trabecular=min(spec.trabecular, 0.5 * medulla), body=b.name,
    )
    return replace(new, vessels=_remap_vessels(spec, new))


def random_body_type(rng: np.random.Generator, names: Sequence[str] | None = None,
                     spread: float = 0.1) -> BodyType:
    """Tipo de cuerpo al azar entre ``names`` (todos por defecto) con variación continua.

    Cada factor se multiplica por un término log-normal de desviación
    ``spread`` (≈10 %), para que dos "obesos" no tengan exactamente los mismos
    grosores. El nombre se conserva como etiqueta.
    """
    names = tuple(names) if names is not None else tuple(BODY_TYPES)
    b = BODY_TYPES[str(rng.choice(names))]
    k = np.exp(rng.normal(0.0, spread, 5))
    return replace(b, skin=b.skin * k[0], fat=b.fat * k[1], muscle=b.muscle * k[2], cortex=b.cortex * k[3],
                   bone=b.bone * (1.0 + 0.3 * (k[4] - 1.0)))


# --------------------------------------------------------------------------
# Corte longitudinal
# --------------------------------------------------------------------------
def _interface_roughness(spec: LimbSpec) -> list[tuple[float, float]]:
    s, f, p, e = spec.skin_rough, spec.soft_rough, spec.periosteal_rough, spec.endosteal_rough
    small_skin = (s[0] * 0.5, s[1])
    # interfaces: piel sup., piel/grasa, grasa/músculo, músculo/hueso, cortical/médula,
    # médula/cortical, hueso/músculo, músculo/grasa, grasa/piel, piel inf.
    return [s, small_skin, f, p, e, e, p, f, small_skin, s]


def _stack_labels(Z: np.ndarray, zs: np.ndarray, tissues: list[str], background: str) -> np.ndarray:
    """Etiqueta cada celda según cuántas interfaces tiene por encima."""
    count = np.zeros(Z.shape, dtype=np.int16)
    for zk in zs:
        count += Z >= zk[None, :]
    lut = np.array([TISSUE_INDEX[background]] + [TISSUE_INDEX[t] for t in tissues] + [TISSUE_INDEX[background]],
                   dtype=np.int16)
    return lut[count]


def _limb_labels(Z: np.ndarray, zs: np.ndarray, tissues: list[str], spec: LimbSpec,
                 soft: _LongitudinalSoft | None = None, X: np.ndarray | None = None,
                 physis: Physis | None = None) -> np.ndarray:
    """Etiquetas de las capas más el hueso trabecular que tapiza los endostios (y el tejido blando realista).

    Con ``spec.physis`` (o ``physis``, que la sustituye) dibuja además la metáfisis, la fisis y la epífisis
    (necesita ``X``); con ``spec.periosteum > 0``, un periostio de ese grosor.
    """
    labels = _stack_labels(Z, zs, tissues, spec.background)
    if spec.trabecular > 0:
        med = labels == TISSUE_INDEX[spec.medullary]
        lining = (Z < zs[4][None, :] + spec.trabecular) | (Z >= zs[5][None, :] - spec.trabecular)
        labels[med & lining] = TISSUE_INDEX["trabecular_bone"]
    physis = physis or spec.physis
    if physis is not None:
        _paint_growth(labels, X, Z, zs, physis)
    if soft is not None:
        soft.apply(labels, Z, zs)
    elif spec.periosteum > 0:
        _paint_periosteum(labels, Z, zs, spec.periosteum)
    return labels


# --------------------------------------------------------------------------
# Hueso en crecimiento: metáfisis, fisis y epífisis (fantomas pediátricos)
# --------------------------------------------------------------------------
def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _growth_offsets(ph: Physis, xq: np.ndarray, out: np.ndarray) -> None:
    """Ensanchamiento del hueso y adelgazamiento de la cortical hacia la fisis (modifica ``out``).

    El peso vale 0 en la diáfisis y 1 desde la fisis, con una transición suave a lo largo de la metáfisis.
    """
    w = _smoothstep((ph.side * (xq - ph.position) + ph.metaphysis_length) / ph.metaphysis_length)
    near, far = out[4] - out[3], out[6] - out[5]
    out[3] -= ph.flare * w
    out[6] += ph.flare * w
    keep = 1.0 - ph.metaphysis_thinning * w
    out[4] = out[3] + near * keep
    out[5] = out[6] - far * keep


def _soft_clamp(out: np.ndarray) -> None:
    """Si el hueso sube (ensanchamiento, abombamiento), las partes blandas de encima se comprimen."""
    for k in (2, 1):
        out[k] = np.minimum(out[k], out[k + 1])


def _physis_coordinate(X: np.ndarray, Z: np.ndarray, ph: Physis) -> np.ndarray:
    """Distancia (m) a lo largo del eje del hueso desde el centro de la fisis ondulada (> 0 hacia la epífisis)."""
    wave = ph.undulation * np.sin(2.0 * np.pi * Z / ph.undulation_length + ph.phase)
    return ph.side * (X - ph.position - wave)


def _bone_frame(Z: np.ndarray, zs: np.ndarray):
    """Centro, semiespesor y profundidad relativa (0 periostio cercano, 1 lejano) del hueso en cada celda."""
    top, bottom = zs[3][None, :], zs[6][None, :]
    half = np.maximum(0.5 * (bottom - top), 1e-6)
    return 0.5 * (top + bottom), half, (Z - top) / (2.0 * half)


def _paint_growth(labels: np.ndarray, X: np.ndarray, Z: np.ndarray, zs: np.ndarray, ph: Physis) -> None:
    """Metáfisis trabecular, fisis, epífisis cartilaginosa con su núcleo de osificación y extremo articular."""
    t = TISSUE_INDEX
    s = _physis_coordinate(X, Z, ph)
    zc, half, rel = _bone_frame(Z, zs)
    bone = (rel >= 0.0) & (rel <= 1.0) & np.isin(labels, [t[k] for k in BONE_TISSUES])
    q = (Z - zc) / half
    # Metáfisis: la cavidad medular junto a la fisis está llena de trabéculas (frente en cúpula)
    meta = bone & np.isin(labels, [t["marrow"], t["red_marrow"]]) & (s > -ph.metaphysis_length * (1.0 - 0.3 * q**2))
    labels[meta] = t["trabecular_bone"]
    half_t = 0.5 * ph.thickness
    labels[bone & (np.abs(s) <= half_t)] = t["physis"]
    epi = bone & (s > half_t)
    labels[epi] = t["epiphyseal_cartilage"]
    # Extremo articular redondeado; más allá, partes blandas de la articulación
    d = s - half_t
    radius = min(float(np.median(half)), 0.5 * ph.epiphysis_length)
    reach = ph.epiphysis_length - radius * (1.0 - np.sqrt(np.clip(1.0 - q**2, 0.0, 1.0)))
    labels[epi & (d > reach)] = t["muscle"]
    if ph.nucleus <= 0:
        return
    cap = max(1e-3, 0.1 * ph.epiphysis_length)
    avail = max(ph.epiphysis_length - ph.nucleus_gap - cap, 0.0)
    a = 0.5 * ph.nucleus * avail
    xn = ph.position + ph.side * (half_t + ph.nucleus_gap + 0.5 * avail)
    col = int(np.argmin(np.abs(X[0] - xn)))
    zc_n, half_n = float(zc[0, col]), float(half[0, col])
    b = ph.nucleus * max(half_n - cap, 0.0)
    if a <= 0 or b <= 0:
        return
    r = ((X - xn) / a) ** 2 + ((Z - zc_n) / b) ** 2
    inner = ((X - xn) / max(a - ph.nucleus_rim, 1e-6)) ** 2 + ((Z - zc_n) / max(b - ph.nucleus_rim, 1e-6)) ** 2
    region = epi & (d <= reach)
    labels[region & (r <= 1.0)] = t["cortical_bone"]
    labels[region & (inner <= 1.0)] = t["trabecular_bone"]


def _paint_periosteum(labels: np.ndarray, Z: np.ndarray, zs: np.ndarray, thickness: float) -> None:
    """Periostio explícito del modo básico: bandas de ``thickness`` sobre las dos superficies del hueso."""
    soft = np.isin(labels, [TISSUE_INDEX[k] for k in ("muscle", "fat", "fascia")])
    near = (Z >= zs[3][None, :] - thickness) & (Z < zs[3][None, :])
    far = (Z >= zs[6][None, :]) & (Z < zs[6][None, :] + thickness)
    labels[soft & (near | far)] = TISSUE_INDEX["periosteum"]


def _bone_offsets(fr: Fracture, xq: np.ndarray) -> np.ndarray | None:
    """Desplazamiento en profundidad de las 4 interfaces del hueso por un rodete o un arqueamiento."""
    if fr.buckle <= 0 and fr.bow == 0:
        return None
    off = np.zeros((4, xq.size))
    if fr.buckle > 0:
        u = np.abs(xq - fr.position) / (0.5 * fr.buckle_length)
        bump = fr.buckle * np.clip(1.0 - u, 0.0, 1.0)
        off[0:2] -= bump  # la cortical cercana se abomba hacia la sonda
        off[2:4] += bump  # y la lejana hacia el otro lado (el rodete rodea el hueso)
    if fr.bow != 0:
        u = (xq - fr.position) / (0.5 * fr.bow_length)
        off -= fr.bow * np.clip(1.0 - u**2, 0.0, None)[None, :]
    return off


class _LongitudinalSoft:
    """Fascias, septos y periostio de un corte longitudinal.

    La geometría que no depende de las capas (septos del músculo y de la
    grasa, ondulación de la fascia superficial, campo de *dithering*) se
    calcula una vez; ``apply`` la recorta a las capas de un juego de
    interfaces, de modo que el fragmento desplazado de una fractura lleva su
    periostio con él.
    """

    def __init__(self, soft: SoftTissueStructure, grid: Grid2D, X: np.ndarray, Z: np.ndarray, seed: int):
        self.soft, self.dx = soft, grid.dx
        self.u = stream(seed, "dither").random(grid.shape)
        theta = np.radians(soft.pennation_deg)
        rng = stream(seed, "septa")
        px, pz = X.ravel(), Z.ravel()
        self.muscle_near = parallel_septa_coverage(px, pz, theta, soft.perimysium_spacing, soft.perimysium_thickness,
                                                   grid.dx, rng).reshape(grid.shape)
        self.muscle_far = parallel_septa_coverage(px, pz, -theta, soft.perimysium_spacing, soft.perimysium_thickness,
                                                  grid.dx, rng).reshape(grid.shape)
        # Lobulillos algo más altos que anchos: los septos de la grasa (retinacula
        # cutis) van de la piel a la fascia, casi perpendiculares a ella.
        self.lobules = wall_coverage(px, pz, soft.fat_lobule_size, soft.fat_septum_thickness, grid.dx,
                                     stream(seed, "lobules"), stretch=1.3, angle=np.pi / 2,
                                     removed=0.3).reshape(grid.shape)
        frng = stream(seed, "fascia")
        s = grid.x - grid.x0
        self.wave_near = RoughProfile(grid.width, 0.25e-3, 4e-3, frng)(s)
        self.wave_far = RoughProfile(grid.width, 0.25e-3, 4e-3, frng)(s)

    def _band(self, Z, center, thickness):
        return dither(band_coverage(Z - center[None, :], 0.5 * thickness, self.dx), self.u)

    def apply(self, labels: np.ndarray, Z: np.ndarray, zs: np.ndarray) -> None:
        soft, t = self.soft, TISSUE_INDEX
        fat, mus, fas, per = t["fat"], t["muscle"], t["fascia"], t["periosteum"]
        labels[(labels == fat) & dither(self.lobules, self.u)] = fas
        near = Z < zs[3][None, :]
        septa = np.where(near, self.muscle_near, self.muscle_far)
        labels[(labels == mus) & dither(septa, self.u)] = fas
        f = soft.superficial_fascia_depth
        for center in (zs[1] + f * (zs[2] - zs[1]) + self.wave_near, zs[8] - f * (zs[8] - zs[7]) + self.wave_far):
            labels[(labels == fat) & self._band(Z, center, soft.superficial_fascia)] = fas
        for center in (zs[2] - 0.5 * soft.deep_fascia, zs[7] + 0.5 * soft.deep_fascia):
            labels[(labels == fat) & self._band(Z, center, soft.deep_fascia)] = fas
        displaceable = np.isin(labels, [fat, mus, fas])
        for center in (zs[3] - 0.5 * soft.periosteum, zs[6] + 0.5 * soft.periosteum):
            labels[displaceable & self._band(Z, center, soft.periosteum)] = per


def _layer_coordinate(Z: np.ndarray, zs: np.ndarray) -> np.ndarray:
    """Coordenada de capas del hueso ζ (ver ``Fracture.span``) en cada celda."""

    def frac(a, b):
        return (Z - a[None, :]) / np.maximum(b - a, 1e-9)[None, :]

    z4, z5 = zs[4][None, :], zs[5][None, :]
    return np.where(Z < z4, frac(zs[3], zs[4]), np.where(Z < z5, 1.0 + frac(zs[4], zs[5]), 2.0 + frac(zs[5], zs[6])))


def _monotonic(zs: np.ndarray, thicknesses: list[float]) -> np.ndarray:
    zs = zs.copy()
    # Capas de grosor nominal cero desaparecen por completo
    for k in range(len(thicknesses) - 1, -1, -1):
        if thicknesses[k] <= 0:
            zs[k] = zs[k + 1]
    for k in range(1, len(zs)):
        zs[k] = np.maximum(zs[k], zs[k - 1])
    return zs


def longitudinal_limb(
    preset: str | LimbSpec = "tibia",
    fracture: Fracture | None = None,
    width: float = 40e-3,
    dx: float = 0.1e-3,
    depth: float | None = None,
    seed: int = 0,
    bottom_margin: float = 3e-3,
    body: str | BodyType | None = None,
    realism: str | RealismSpec | None = None,
    mimics: Sequence[Mimic] = (),
) -> Phantom:
    """Corte longitudinal de una extremidad, centrado en x = 0.

    El eje del hueso es horizontal (x) y la sonda estaría arriba (z = 0).
    ``depth`` por defecto abarca la extremidad completa más un margen.
    ``body``: tipo de cuerpo (nombre de ``BODY_TYPES`` o ``BodyType``) que
    escala los grosores del preset.
    ``realism``: ``None`` o ``"basico"`` (por defecto, el fantoma de
    siempre), ``"realista"`` o un ``RealismSpec``: porosidad cortical, red
    trabecular, rugosidad multiescala y fascias, septos y periostio. La
    microestructura ósea se ajusta al tipo de cuerpo (porosidad del anciano
    osteoporótico). Usa subflujos aleatorios propios: la anatomía de capas y
    la fractura son las mismas que en el modo básico con la misma semilla.
    ``mimics``: imitadores de fractura (``mimics.Mimic``: foramen nutricio, callos, inserción), con su
    máscara en ``masks["mimic"]`` y sus parámetros en ``meta["mimics"]``. Usan sus propios números
    aleatorios: el resto del fantoma no cambia, y sin imitadores es exactamente el de siempre.
    """
    spec = PRESETS[preset] if isinstance(preset, str) else preset
    if body is not None:
        spec = with_body_type(spec, body)
    real = _realism_for(realism, body, spec.body)
    if real is not None and spec.porosity_scale != 1.0:
        real = real.scaled(spec.porosity_scale)
    if real is not None and real.soft is not None and spec.periosteum > 0:
        real = replace(real, soft=replace(real.soft, periosteum=spec.periosteum))
    rng = np.random.default_rng(seed)
    layers = spec.layers()
    tissues = [t for t, _ in layers]
    thick = [t for _, t in layers]
    if depth is None:
        depth = spec.standoff + spec.thickness + bottom_margin
    grid = Grid2D.from_size(width, depth, dx, x0=-width / 2)
    x, z = grid.x, grid.z
    X, Z = np.meshgrid(x, z)

    nominal = spec.standoff + np.concatenate([[0.0], np.cumsum(thick)])
    profiles = [RoughProfile(width, rms, cl, rng) for rms, cl in _interface_roughness(spec)]
    rough_rng = stream(seed, "roughness") if real is not None else None
    if real is not None and real.roughness is not None:
        for k, kind in ((3, "periosteal"), (4, "endosteal"), (5, "endosteal"), (6, "periosteal")):
            profiles[k] = SumProfile(profiles[k], real.roughness.profile(kind, width, rough_rng))
    tilt = np.tan(np.radians(spec.bone_tilt_deg))

    def interfaces(xq: np.ndarray, with_mimics: bool = True) -> np.ndarray:
        """Profundidad de las 10 interfaces en las abscisas ``xq`` (independiente de la malla)."""
        out = np.array([nominal[k] + profiles[k](xq - grid.x0) for k in range(len(nominal))])
        out[3:7] += tilt * xq[None, :]  # interfaces que pertenecen al hueso
        deform = _bone_offsets(fracture, xq) if fracture is not None else None
        if spec.physis is not None:
            _growth_offsets(spec.physis, xq, out)
        if deform is not None:
            out[3:7] += deform
        shape = mimic_offsets(mimics, xq) if mimics and with_mimics else None
        if shape is not None:
            out[3:5] += shape  # callo remodelado o inserción: periostio y endostio cercanos
        if spec.physis is not None or deform is not None or shape is not None:
            _soft_clamp(out)
        return _monotonic(out, thick)

    zs = interfaces(x)
    soft = _LongitudinalSoft(real.soft, grid, X, Z, seed) if real is not None and real.soft is not None else None
    labels = _limb_labels(Z, zs, tissues, spec, soft, X)
    healthy_labels = labels.copy() if real is not None else None
    masks = {k: np.zeros(grid.shape, dtype=bool) for k in ("fracture", "hematoma", "edema")}

    shift = None
    if fracture is not None:
        micro = None
        if real is not None and real.roughness is not None:
            def micro(length):
                return real.roughness.profile("fracture", length, rough_rng, scale=fracture.roughness)
        labels, shift = _apply_longitudinal_fracture(grid, X, Z, zs, thick, tissues, spec, fracture, labels, masks,
                                                     rng, soft, micro)

    if mimics:
        periosteum = spec.periosteum or (real.soft.periosteum if real is not None and real.soft is not None
                                         else 0.15e-3)
        paint_mimics(mimics, X, Z, zs, interfaces(x, with_mimics=False), labels, masks, periosteum)
    _add_vessels(labels, X, Z, nominal[0], spec.vessels)
    porosity, micro_info = None, None
    if real is not None:
        porosity, micro_info = _longitudinal_bone(real, grid, X, Z, labels, healthy_labels, masks, interfaces, tilt,
                                                  shift, seed)
    het = np.random.default_rng(seed + 7919).standard_normal(grid.shape).astype(np.float32)
    meta = {
        "view": "longitudinal",
        "preset": spec.name,
        "spec": asdict(spec),
        "fracture": asdict(fracture) if fracture is not None else None,
        "seed": seed,
        "label": int(fracture is not None),
        "body_type": spec.body,
        "bone_top_depth": float(np.interp(0.0, x, zs[3])),
        "bone_bottom_depth": float(np.interp(0.0, x, zs[6])),
        "skin_depth": float(np.interp(0.0, x, zs[0])),
    }
    if spec.age is not None or spec.physis is not None:
        meta.update(age=spec.age, sex=spec.sex, mineralization=spec.mineralization,
                    physis_x=None if spec.physis is None else spec.physis.position)
    if mimics:
        meta["mimics"] = [asdict(m) for m in mimics]
    if real is None:
        return Phantom(grid, labels, masks, het, meta, mineralization=spec.mineralization)
    meta["realism"] = asdict(real)
    meta["microstructure"] = micro_info
    fill = real.cortical.fill if real.cortical is not None else "blood"
    return Phantom(grid, labels, masks, het, meta, porosity, fill, spec.mineralization)


def _longitudinal_bone(real: RealismSpec, grid: Grid2D, X, Z, labels, healthy_labels, masks, interfaces, tilt: float,
                       shift: np.ndarray | None, seed: int) -> tuple[np.ndarray, dict]:
    """Mapa de porosidad: poros corticales y red trabecular (ver ``realism.py``).

    Las celdas sin microestructura quedan a ``NaN`` (propiedades de la tabla);
    sin ninguna, el mapa es ``None``.

    ``shift`` es el desplazamiento en profundidad de cada celda respecto a la
    geometría sana (el fragmento distal de una fractura desplazada): poros y
    trabéculas se mueven con su fragmento.
    """
    porosity = np.full(grid.shape, np.nan, dtype=np.float32)
    info: dict = {}
    cort = labels == TISSUE_INDEX["cortical_bone"]
    if real.cortical is not None and cort.any():
        rng = stream(seed, "pores")
        pores = PoreSet()
        x_range = (grid.x0 - grid.dx / 2, grid.x0 + grid.width - grid.dx / 2)

        def to_xz(s_, d_):
            return (s_, d_), np.ones_like(s_)

        for outer, inner in ((3, 4), (6, 5)):
            pores.extend(sample_layer_pores(real.cortical, rng, lambda s_, k=outer: interfaces(s_)[k],
                                            lambda s_, k=inner: interfaces(s_)[k], x_range, to_xz,
                                            float(np.arctan(tilt)), real.cortical.canal_aspect))
        phi, n_explicit = pores.rasterize(grid, real.resolve_cells)
        if shift is not None:
            for dz in np.unique(shift[shift != 0]):
                phi_d, _ = pores.shifted(float(dz)).rasterize(grid, real.resolve_cells)
                phi = np.where(shift == dz, phi_d, phi)
        porosity[cort] = phi[cort]
        info.update(cortical_porosity=float(porosity[cort].mean()), pores=int(pores.x.size),
                    explicit_pores=n_explicit)
    _trabecular_into(real, grid, X, Z, labels, healthy_labels, masks, shift, seed, porosity, info)
    return (porosity if np.isfinite(porosity).any() else None), info


def _trabecular_into(real: RealismSpec, grid: Grid2D, X, Z, labels, healthy_labels, masks, shift, seed: int,
                     porosity: np.ndarray, info: dict) -> None:
    """Red trabecular en las celdas de hueso trabecular (escribe ``porosity`` e ``info``).

    Con la red dibujada explícitamente, las trabéculas atraviesan el edema de
    una contusión: las celdas de edema que eran hueso trabecular en el
    fantoma sano y caen sobre una trabécula vuelven a ser hueso (el edema
    ocupa los espacios medulares, no el armazón).
    """
    trab_idx = TISSUE_INDEX["trabecular_bone"]
    trab = labels == trab_idx
    if real.trabecular is None or not trab.any():
        return
    explicit = real.trabecular.thickness >= real.resolve_cells * grid.dx
    region = trab.copy()
    restore = np.zeros(grid.shape, dtype=bool)
    if explicit:
        restore = (healthy_labels == trab_idx) & (labels == TISSUE_INDEX["edema"])
        region |= restore
    dz = shift[region] if shift is not None else 0.0
    res = trabecular_network(X[region], Z[region] - dz, real.trabecular, grid.dx, stream(seed, "trabecular"),
                             real.resolve_cells)
    porosity[region] = res.porosity
    struts = np.zeros(grid.shape, dtype=bool)
    struts[region] = res.porosity < 0.5
    labels[struts & restore] = trab_idx
    masks["edema"] &= ~(struts & restore)
    info.update(bvtv=res.bvtv, trabecular_thickness=res.thickness,
                trabecular_separation=res.thickness * (1.0 / max(res.bvtv, 1e-9) - 1.0),
                trabecular_explicit=res.explicit)


def _apply_longitudinal_fracture(grid, X, Z, zs, thick, tissues, spec, fr: Fracture, labels, masks, rng,
                                 soft: _LongitudinalSoft | None = None, micro=None):
    """Aplica la fractura; devuelve las etiquetas y el desplazamiento en profundidad de cada celda.

    ``micro(longitud)`` añade la rugosidad fina de la superficie de fractura
    (modo realista) sin consumir números del generador ``rng``.
    """
    if fr.salter_harris:
        out, shift = _apply_salter_harris(grid, X, Z, zs, thick, tissues, spec, fr, labels, masks, soft)
    else:
        out, shift = _apply_crack(grid, X, Z, zs, thick, tissues, spec, fr, labels, masks, rng, soft, micro)
    if fr.gap <= 0 and fr.microcracks == 0 and (fr.buckle > 0 or fr.bow != 0):
        _label_deformation(X, Z, zs, fr, out, masks)
    if fr.subperiosteal > 0 and fr.hematoma_length > 0:
        _subperiosteal_hematoma(X, Z, zs, fr, out, masks, spec.periosteum or 0.15e-3)
    return out, shift


def _label_deformation(X, Z, zs, fr: Fracture, out, masks) -> None:
    """Máscara de un rodete o una deformación plástica (sin grieta).

    Es una convención (no hay una línea de fractura que marcar): en el rodete,
    la cortical cercana y la lejana a lo largo del abombamiento
    (``buckle_length``); en la deformación plástica, la cortical convexa (la
    que trabaja a tracción: la cercana si ``bow > 0``) en el 30 % central del
    arco (``0.3 bow_length``), donde la flecha es máxima.
    """
    zeta = _layer_coordinate(Z, zs)
    if fr.buckle > 0:
        half = 0.5 * fr.buckle_length
        cortex = (zeta <= 1.0) | (zeta >= 2.0)
    else:
        half = 0.15 * fr.bow_length
        cortex = (zeta <= 1.0) if fr.bow > 0 else (zeta >= 2.0)
    zone = (np.abs(X - fr.position) <= half) & cortex & (out == TISSUE_INDEX["cortical_bone"])
    masks["fracture"] |= zone


def _subperiosteal_hematoma(X, Z, zs, fr: Fracture, out, masks, periosteum: float) -> None:
    """Hematoma subperióstico: lente de sangre entre el hueso y el periostio, que queda elevado encima."""
    top = zs[3][None, :]
    u = (X - fr.position) / (0.5 * fr.hematoma_length)
    h = fr.subperiosteal * np.sqrt(np.clip(1.0 - u**2, 0.0, None))
    soft = np.isin(out, [TISSUE_INDEX[t] for t in _DISPLACEABLE])
    lens = soft & (h > 0) & (Z < top) & (Z >= top - h)
    out[lens] = TISSUE_INDEX["hematoma"]
    masks["hematoma"] |= lens
    cover = (h > 0) & (Z < top - h) & (Z >= top - h - periosteum)
    cover &= np.isin(out, [TISSUE_INDEX[t] for t in ("muscle", "fat", "fascia")])
    out[cover] = TISSUE_INDEX["periosteum"]


def _segment_distance(X, Z, p0, p1) -> np.ndarray:
    """Distancia de cada celda al segmento ``p0``-``p1``."""
    (x0, z0), (x1, z1) = p0, p1
    dx_, dz_ = x1 - x0, z1 - z0
    t = np.clip(((X - x0) * dx_ + (Z - z0) * dz_) / max(dx_**2 + dz_**2, 1e-18), 0.0, 1.0)
    return np.hypot(X - (x0 + t * dx_), Z - (z0 + t * dz_))


def _apply_salter_harris(grid, X, Z, zs, thick, tissues, spec, fr: Fracture, labels, masks, soft):
    """Fractura de la fisis (Salter-Harris I-V) en el corte longitudinal.

    - I: la fisis se ensancha (``physis_widening``, relleno de hematoma) y la
      epífisis se desliza (``epiphysis_shift``).
    - II: además, un trazo sale de la fisis (a la profundidad ``sh_entry``) por
      la metáfisis hasta la cortical (cercana si ``sh_near``) a ``sh_extent``
      de la fisis; el fragmento metafisario (Thurston Holland) va con la epífisis.
    - III: el trazo cruza la epífisis desde la fisis hasta la superficie
      articular a la profundidad ``sh_entry``; sólo se desplaza la parte
      cercana (``sh_near``) o lejana de la epífisis.
    - IV: un trazo oblicuo atraviesa metáfisis, fisis y epífisis; se desplaza
      lo que queda por encima de él.
    - V: compresión: la fisis se estrecha (``physis_widening < 0``), sin trazo.

    Máscara de la fractura: el trazo más la parte de la fisis por la que pasa
    la separación (toda la fisis en I, II y V; la del fragmento en III; ±1.5 mm
    alrededor del cruce en IV). La fisis sana no se etiqueta nunca.
    """
    ph = spec.physis
    if ph is None:
        raise ValueError("Una fractura de Salter-Harris necesita un hueso con fisis (LimbSpec.physis)")
    kind = int(fr.salter_harris)
    wide = replace(ph, thickness=max(ph.thickness + fr.physis_widening, 0.2e-3))
    base = _limb_labels(Z, zs, tissues, spec, soft, X, physis=wide)
    s = _physis_coordinate(X, Z, wide)
    _, _, rel = _bone_frame(Z, zs)
    in_bone = (rel >= 0.0) & (rel <= 1.0)
    half_w, half_0 = 0.5 * wide.thickness, 0.5 * ph.thickness
    half_gap = 0.5 * max(fr.gap, fr.min_gap_cells * grid.dx)
    x = grid.x
    xp, side = ph.position, ph.side

    def depth_at(xq, r):
        top, bottom = np.interp(xq, x, zs[3]), np.interp(xq, x, zs[6])
        return float(top + r * (bottom - top))

    z_entry = depth_at(xp, fr.sh_entry)
    crack = np.zeros(grid.shape, dtype=bool)
    sep_zone = np.ones(grid.shape, dtype=bool)  # parte de la fisis por la que pasa la separación
    if kind == 1 or kind == 5:
        frag = s > 0
    elif kind == 2:
        x1 = xp - side * fr.sh_extent
        p0, p1 = (xp - side * half_w, z_entry), (x1, depth_at(x1, 0.0 if fr.sh_near else 1.0))
        crack = (_segment_distance(X, Z, p0, p1) <= half_gap) & in_bone & (s < 0)
        lam = np.clip((side * (X - xp) + fr.sh_extent) / max(fr.sh_extent - half_w, 1e-6), 0.0, 1.0)
        z_line = p1[1] + lam * (p0[1] - p1[1])
        beyond = (Z < z_line) if fr.sh_near else (Z > z_line)
        frag = (s > 0) | ((s < 0) & (side * (X - xp) > -fr.sh_extent) & beyond & in_bone)
    elif kind == 3:
        p0 = (xp + side * half_w, z_entry)
        p1 = (xp + side * (half_w + ph.epiphysis_length), z_entry)
        crack = (_segment_distance(X, Z, p0, p1) <= half_gap) & in_bone & (s > 0)
        part = (Z < z_entry) if fr.sh_near else (Z > z_entry)
        frag = (s > 0) & part
        sep_zone = part
    elif kind == 4:
        x0 = xp - side * fr.sh_extent
        p0 = (x0, depth_at(x0, 0.0))
        slope = (z_entry - p0[1]) / (xp - x0)
        x1 = xp + side * (half_w + ph.epiphysis_length)
        p1 = (x1, z_entry + slope * (x1 - xp))
        crack = (_segment_distance(X, Z, p0, p1) <= half_gap) & in_bone
        z_line = z_entry + slope * (X - xp)
        frag = (side * (X - xp) > -fr.sh_extent) & (Z < z_line)
        sep_zone = np.abs(Z - z_entry) <= 1.5e-3
    else:
        raise ValueError(f"Salter-Harris {kind} no existe (1-5)")
    out = base
    shift = None
    if fr.epiphysis_shift != 0.0 and kind != 5:
        zs_d = zs.copy()
        zs_d[3:7] += fr.epiphysis_shift
        zs_d = _monotonic(zs_d, thick)
        moved = _limb_labels(Z, zs_d, tissues, spec, soft, X, physis=wide)
        out = np.where(frag, moved, base)
        shift = np.where(frag, fr.epiphysis_shift, 0.0)
    hem = TISSUE_INDEX["hematoma"]
    # La fisis del fragmento desplazado se mueve con él: la máscara sigue al tejido, no a la banda sin desplazar.
    band = (np.abs(s) <= half_w) & (out == TISSUE_INDEX["physis"])
    gap_cells = band & (np.abs(s) > half_0) if fr.physis_widening > 0 else np.zeros_like(crack)
    out[gap_cells | crack] = hem
    masks["hematoma"] |= gap_cells | crack
    masks["fracture"] |= crack | (band & sep_zone)
    return out, shift


def _apply_crack(grid, X, Z, zs, thick, tissues, spec, fr: Fracture, labels, masks, rng, soft, micro):
    """Grieta, edema, reacciones, microfracturas y hematoma perióstico (las fracturas de siempre)."""
    x = grid.x
    xc = fr.position
    z_top = float(np.interp(xc, x, zs[3]))
    z_bottom = float(np.interp(xc, x, zs[6]))
    zc = 0.5 * (z_top + z_bottom)
    theta = np.radians(fr.angle_deg)
    crack_len = 2.0 * (z_bottom - z_top) + 10e-3
    crack_profile = RoughProfile(crack_len, fr.roughness, max(fr.gap, 0.3e-3), rng)
    if micro is not None:
        crack_profile = SumProfile(crack_profile, micro(crack_len))

    def signed_distance(xc_, theta_):
        along = (X - xc_) * np.sin(theta_) + (Z - zc) * np.cos(theta_)
        across = (X - xc_) * np.cos(theta_) - (Z - zc) * np.sin(theta_)
        return across - crack_profile(along + crack_len / 2)

    dist = signed_distance(xc, theta)

    # Escalón: el fragmento distal (dist > 0) se desplaza en profundidad
    if fr.displacement != 0.0:
        zs_d = zs.copy()
        zs_d[3:7] += fr.displacement
        zs_d = _monotonic(zs_d, thick)
        labels_d = _limb_labels(Z, zs_d, tissues, spec, soft, X)
    else:
        zs_d, labels_d = zs, labels

    bone_idx = [TISSUE_INDEX[t] for t in BONE_TISSUES]
    cort = TISSUE_INDEX["cortical_bone"]
    bone_any = np.isin(labels, bone_idx) | np.isin(labels_d, bone_idx)
    cortical_any = (labels == cort) | (labels_d == cort)
    if fr.span is None:
        depth_ok = Z <= z_top + fr.depth_fraction * (z_bottom - z_top) + max(fr.displacement, 0.0)
    else:
        zeta = np.where(dist > 0, _layer_coordinate(Z, zs_d), _layer_coordinate(Z, zs))
        depth_ok = (zeta >= fr.span[0]) & (zeta <= fr.span[1])
    out = np.where(dist > 0, labels_d, labels)

    crack = np.zeros(grid.shape, dtype=bool)
    if fr.gap > 0:
        half_gap = 0.5 * max(fr.gap, fr.min_gap_cells * grid.dx)
        crack = (np.abs(dist) <= half_gap) & bone_any & depth_ok
        for off, ang in fr.extra_cracks:
            d2 = signed_distance(xc + off, np.radians(ang))
            crack |= (np.abs(d2) <= half_gap) & bone_any & depth_ok

    # Edema en la médula alrededor del foco (antes de abrir la grieta). Sin
    # ``edema_depth`` ocupa todo el grosor de la médula; con él, entra en la
    # médula desde el endostio más próximo a la grieta.
    far = fr.far_side
    z_endo = float(np.interp(xc, x, zs[5 if far else 4]))
    if fr.edema_depth is None:
        z_med = 0.5 * (float(np.interp(xc, x, zs[4])) + float(np.interp(xc, x, zs[5])))
        zone_geom = ((xc, z_med), (fr.edema_length / 2, max(0.5 * (z_bottom - z_top), 1e-4)), 0)
    else:
        zone_geom = ((xc, z_endo), (fr.edema_length / 2, fr.edema_depth), -1 if far else 1)
    zone = np.zeros(grid.shape, dtype=bool)
    if fr.edema_length > 0:
        zone = _in_ellipse(X, Z, *zone_geom[:2]) & np.isin(out, [TISSUE_INDEX[t] for t in MEDULLARY_TISSUES])
        edema = zone
        if fr.edema_fraction < 1.0:
            pockets = _edema_pockets(X, Z, *zone_geom, fr.edema_fraction, rng)
            edema = zone & ((out != TISSUE_INDEX["trabecular_bone"]) | pockets)
        out[edema] = TISSUE_INDEX["edema"]
        masks["edema"] |= edema

    _add_reactions(X, Z, out, masks, fr, xc, z_bottom if far else z_top, z_endo)

    hem_idx = TISSUE_INDEX["hematoma"]
    out[crack] = hem_idx
    masks["fracture"] |= crack & cortical_any
    masks["hematoma"] |= crack

    # Microfracturas trabeculares: sólo dentro de la médula, sin tocar la cortical
    if fr.microcracks > 0 and zone.any():
        zeta0 = _layer_coordinate(Z, zs)
        inside = np.isin(out, [TISSUE_INDEX[t] for t in (*MEDULLARY_TISSUES, "edema")]) & (zeta0 > 1) & (zeta0 < 2)
        micro = _microcracks(X, Z, *zone_geom, fr, grid.dx, rng) & inside
        out[micro] = hem_idx
        masks["fracture"] |= micro
        masks["hematoma"] |= micro

    # Hematoma perióstico en las superficies que la grieta atraviesa
    if fr.gap > 0 and fr.hematoma_thickness > 0 and fr.hematoma_length > 0:
        displaceable = np.isin(out, [TISSUE_INDEX[t] for t in _DISPLACEABLE])
        if fr.span is None:
            surfaces = [z_top] + ([z_bottom] if fr.depth_fraction >= 1.0 else [])
        else:
            surfaces = ([z_top] if fr.span[0] <= 0 else []) + ([z_bottom] if fr.span[1] >= 3 else [])
        for zsurf in surfaces:
            ell = ((X - xc) / (fr.hematoma_length / 2)) ** 2 + ((Z - zsurf) / fr.hematoma_thickness) ** 2 <= 1.0
            hem = ell & displaceable
            out[hem] = hem_idx
            masks["hematoma"] |= hem
    shift = np.where(dist > 0, fr.displacement, 0.0) if fr.displacement != 0.0 else None
    return out, shift


def _in_ellipse(X, Z, center, semi) -> np.ndarray:
    (cx, cz), (ax, az) = center, semi
    return ((X - cx) / ax) ** 2 + ((Z - cz) / az) ** 2 <= 1.0


def _sample_in_ellipse(rng, n: int, center, semi, direction: int) -> tuple[np.ndarray, np.ndarray]:
    """Puntos uniformes en la elipse (``direction`` = 0) o en su mitad z > cz (+1) o z < cz (-1).

    Se muestrea en coordenadas continuas para que la geometría no dependa de la malla.
    """
    r = np.sqrt(rng.uniform(0.0, 1.0, n))
    phi = rng.uniform(0.0, np.pi if direction else 2 * np.pi, n)
    (cx, cz), (ax, az) = center, semi
    return cx + ax * r * np.cos(phi), cz + (direction or 1) * az * r * np.sin(phi)


def _edema_pockets(X, Z, center, semi, direction, fraction: float, rng) -> np.ndarray:
    """Bolsas circulares de edema que cubren en promedio ``fraction`` de la zona.

    Modelo booleano de Poisson: con ``n`` discos de radio r repartidos al azar
    en un área A, la fracción cubierta es 1 - exp(-n·π·r²/A); así los solapes
    no reducen la fracción pedida.
    """
    out = np.zeros(X.shape, dtype=bool)
    if fraction <= 0:
        return out
    r = EDEMA_POCKET_RADIUS
    area = np.pi * semi[0] * semi[1] * (0.5 if direction else 1.0)
    n = int(round(-np.log1p(-min(fraction, 0.99)) * area / (np.pi * r**2)))
    for px, pz in zip(*_sample_in_ellipse(rng, n, center, semi, direction)):
        out |= (X - px) ** 2 + (Z - pz) ** 2 <= r**2
    return out


def _microcracks(X, Z, center, semi, direction, fr, dx: float, rng) -> np.ndarray:
    """Segmentos finos de orientación aleatoria con centro dentro de la zona de edema."""
    out = np.zeros(X.shape, dtype=bool)
    half_w = 0.5 * max(fr.microcrack_gap, fr.min_gap_cells * dx)
    cxs, czs = _sample_in_ellipse(rng, fr.microcracks, center, semi, direction)
    angles = rng.uniform(0.0, np.pi, fr.microcracks)
    lengths = fr.microcrack_length * rng.uniform(0.5, 1.5, fr.microcracks)
    for cx, cz, a, length in zip(cxs, czs, angles, lengths):
        along = (X - cx) * np.cos(a) + (Z - cz) * np.sin(a)
        across = (Z - cz) * np.cos(a) - (X - cx) * np.sin(a)
        out |= (np.abs(along) <= length / 2) & (np.abs(across) <= half_w)
    return out


def _add_reactions(X, Z, out, masks, fr, xc: float, z_periosteum: float, z_endosteum: float) -> None:
    """Reacción perióstica (hueso nuevo + edema perióstico) y endóstica (esclerosis)."""
    half_len = fr.reaction_length / 2
    if fr.endosteal_reaction > 0:
        med = np.isin(out, [TISSUE_INDEX[t] for t in (*MEDULLARY_TISSUES, "edema")])
        lens = med & _in_ellipse(X, Z, (xc, z_endosteum), (half_len, fr.endosteal_reaction))
        out[lens] = TISSUE_INDEX["cortical_bone"]
        masks["edema"] &= ~lens
    if fr.periosteal_reaction > 0:
        soft_idx = [TISSUE_INDEX[t] for t in _DISPLACEABLE]
        lens = np.isin(out, soft_idx) & _in_ellipse(X, Z, (xc, z_periosteum), (half_len, fr.periosteal_reaction))
        out[lens] = TISSUE_INDEX["trabecular_bone"]
        # Ribete de edema perióstico de ~0.5 mm alrededor del hueso nuevo
        rim = np.isin(out, soft_idx) & _in_ellipse(X, Z, (xc, z_periosteum),
                                                   (half_len + 2e-3, fr.periosteal_reaction + 0.5e-3))
        out[rim] = TISSUE_INDEX["edema"]
        masks["edema"] |= rim


def _add_vessels(labels, X, Z, skin_z, vessels):
    soft = np.isin(labels, [TISSUE_INDEX[t] for t in _DISPLACEABLE])
    for vx, vdepth, r in vessels:
        inside = (X - vx) ** 2 + (Z - (skin_z + vdepth)) ** 2 <= r**2
        labels[inside & soft] = TISSUE_INDEX["blood"]


# --------------------------------------------------------------------------
# Corte transversal
# --------------------------------------------------------------------------
@dataclass
class BoneSpec:
    center: tuple[float, float]  # (x, z) respecto al centro de la extremidad (m)
    outer_radius: float
    cortex: float
    medullary: str = "marrow"


@dataclass
class CrossSectionSpec:
    name: str
    radius: float  # radio exterior de la piel
    skin: float = 1.5e-3
    fat: float = 5e-3
    bones: tuple[BoneSpec, ...] = ()
    vessels: tuple[tuple[float, float, float], ...] = ()  # (x, z, radio) respecto al centro
    background: str = "water"
    skin_rough: tuple[float, float] = (40e-6, 1.0e-3)
    soft_rough: tuple[float, float] = (0.4e-3, 6e-3)
    periosteal_rough: tuple[float, float] = (25e-6, 0.4e-3)
    endosteal_rough: tuple[float, float] = (0.3e-3, 2e-3)
    body: str = "normal"


def _cross_with_body(spec: CrossSectionSpec, b: BodyType) -> CrossSectionSpec:
    """Tipo de cuerpo en el corte transversal.

    El músculo es el compartimento entre la grasa y los huesos: su grosor
    (radio exterior del músculo menos el radio equivalente de los huesos) se
    escala con ``b.muscle``. Cada hueso conserva su posición relativa dentro
    del compartimento, de modo que una tibia subcutánea sigue bajo la piel y
    lo que crece o mengua es el músculo de detrás.
    """
    r_m = spec.radius - spec.skin - spec.fat
    r_core = float(np.sqrt(sum(bn.outer_radius**2 for bn in spec.bones)))
    r_m_new = r_core * b.bone + b.muscle * (r_m - r_core)
    bones = []
    for bn in spec.bones:
        ro = bn.outer_radius * b.bone
        free = r_m - bn.outer_radius
        k = (r_m_new - ro) / free if free > 0 else r_m_new / r_m
        bones.append(replace(bn, center=(bn.center[0] * k, bn.center[1] * k), outer_radius=ro,
                             cortex=min(bn.cortex * b.cortex, ro - _MIN_MEDULLA)))
    s = r_m_new / r_m
    skin, fat = spec.skin * b.skin, spec.fat * b.fat
    return replace(spec, radius=r_m_new + fat + skin, skin=skin, fat=fat, bones=tuple(bones),
                   vessels=tuple((vx * s, vz * s, r) for vx, vz, r in spec.vessels), body=b.name)


@dataclass
class RingFracture:
    """Fractura en un corte transversal: grieta radial a través de la cortical.

    ``angle_deg`` es la dirección de la grieta desde el centro del hueso
    (0 = hacia arriba, hacia la sonda; positivo en sentido horario; 180 = la
    cortical lejana, en la sombra acústica).

    Fracturas internas (los valores por defecto reproducen las anteriores):

    - ``span``: tramo ``(u0, u1)`` de la cortical que ocupa la grieta, en
      fracción del grosor cortical desde el periostio (0) hacia el endostio
      (1). ``None`` = todo el grosor.
    - ``gap = 0``: sin grieta principal (contusión ósea).
    - ``min_gap_cells``, ``edema_fraction``, ``microcracks``,
      ``microcrack_length``, ``microcrack_gap``, ``periosteal_reaction``,
      ``endosteal_reaction``, ``reaction_length``: como en ``Fracture``. El
      edema (y las microfracturas) ocupan un disco de diámetro
      ``edema_length`` junto al endostio, en la dirección de la grieta.
    """

    kind: str = "longitudinal/espiroidea"
    angle_deg: float = 0.0
    gap: float = 0.4e-3
    roughness: float = 0.08e-3
    hematoma_thickness: float = 1.2e-3
    hematoma_length: float = 8e-3
    edema_length: float = 8e-3
    bone_index: int = 0
    span: tuple[float, float] | None = None
    min_gap_cells: float = 0.0
    edema_fraction: float = 1.0
    microcracks: int = 0
    microcrack_length: float = 1.5e-3
    microcrack_gap: float = 0.08e-3
    periosteal_reaction: float = 0.0
    endosteal_reaction: float = 0.0
    reaction_length: float = 12e-3
    # Fracturas pediátricas en el corte transversal (``pediatric.random_pediatric_ring_fracture``); 0 = ninguna
    buckle: float = 0.0  # rodete: la cortical se abomba hacia fuera en el arco ``arc_deg``
    subperiosteal: float = 0.0  # hematoma subperióstico que eleva el periostio en el arco ``arc_deg``
    arc_deg: float = 90.0


CROSS_PRESETS: dict[str, CrossSectionSpec] = {
    "pierna": CrossSectionSpec(
        name="pierna", radius=45e-3, fat=5e-3,
        bones=(BoneSpec((-3e-3, -28e-3), 11e-3, 4e-3), BoneSpec((20e-3, 8e-3), 7e-3, 2e-3)),
        vessels=((2e-3, 5e-3, 2e-3), (-10e-3, 10e-3, 1.5e-3)),
    ),
    "antebrazo": CrossSectionSpec(
        name="antebrazo", radius=30e-3, fat=4e-3,
        bones=(BoneSpec((-12e-3, 0.0), 7e-3, 2.5e-3), BoneSpec((12e-3, 3e-3), 6e-3, 2.5e-3)),
        vessels=((-14e-3, -14e-3, 1.2e-3), (8e-3, -16e-3, 1.2e-3)),
    ),
    "muslo": CrossSectionSpec(
        name="muslo", radius=75e-3, skin=2e-3, fat=12e-3,
        bones=(BoneSpec((0.0, 5e-3), 14e-3, 6e-3),),
        vessels=((-20e-3, 20e-3, 4e-3),),
    ),
}


#: Alargamiento de los canales corticales en el corte transversal: corren casi
#: perpendiculares al plano y salen como círculos algo achatados.
CROSS_CANAL_ASPECT = 1.3


def cross_section_limb(
    preset: str | CrossSectionSpec = "pierna",
    fracture: RingFracture | None = None,
    dx: float = 0.2e-3,
    margin: float = 5e-3,
    seed: int = 0,
    body: str | BodyType | None = None,
    realism: str | RealismSpec | None = None,
    mimics: Sequence[RingMimic] = (),
) -> Phantom:
    """Sección axial de una extremidad centrada en (0, 0).

    ``body``: tipo de cuerpo (nombre de ``BODY_TYPES`` o ``BodyType``).
    ``realism``: como en ``longitudinal_limb``. En este corte los canales
    corticales salen casi circulares y el perimisio forma polígonos.
    ``mimics``: imitadores de fractura (``mimics.RingMimic``), con su máscara en ``masks["mimic"]`` y sus
    parámetros en ``meta["mimics"]``; sin imitadores (y sin rodete ni hematoma subperióstico en la fractura)
    el fantoma es exactamente el de siempre.
    """
    spec = CROSS_PRESETS[preset] if isinstance(preset, str) else preset
    if body is not None:
        spec = with_body_type(spec, body)
    real = _realism_for(realism, body, spec.body)
    rng = np.random.default_rng(seed)
    size = 2 * (spec.radius + margin)
    grid = Grid2D.from_size(size, size, dx, x0=-size / 2, z0=-size / 2)
    X, Z = grid.meshgrid()
    R = np.hypot(X, Z)
    TH = np.arctan2(X, -Z)  # 0 = hacia arriba (-z)

    circ = 2 * np.pi * spec.radius
    h_skin = RoughProfile(circ, *spec.skin_rough, rng, periodic=True)
    h_fat = RoughProfile(circ, *spec.soft_rough, rng, periodic=True)
    h_mus = RoughProfile(circ, *spec.soft_rough, rng, periodic=True)
    arc = TH * spec.radius
    r_skin = spec.radius + h_skin(arc)
    r_fat = r_skin - spec.skin - 0.5 * h_skin(arc) + 0.2 * h_fat(arc)
    r_mus = spec.radius - spec.skin - spec.fat + h_mus(arc)

    labels = np.full(grid.shape, TISSUE_INDEX[spec.background], dtype=np.int16)
    labels[R <= r_skin] = TISSUE_INDEX["skin"]
    labels[R <= r_fat] = TISSUE_INDEX["fat"]
    labels[R <= r_mus] = TISSUE_INDEX["muscle"]

    rough_rng = stream(seed, "roughness") if real is not None else None
    fine_rough = real is not None and real.roughness is not None
    bone_geom, shape_geom = [], []
    for i, b in enumerate(spec.bones):
        bx, bz = b.center
        rb = np.hypot(X - bx, Z - bz)
        thb = np.arctan2(X - bx, -(Z - bz))
        cb = 2 * np.pi * b.outer_radius
        h_out = RoughProfile(cb, *spec.periosteal_rough, rng, periodic=True)
        h_in = RoughProfile(cb, *spec.endosteal_rough, rng, periodic=True)
        if fine_rough:
            h_out = SumProfile(h_out, real.roughness.profile("periosteal", cb, rough_rng, periodic=True))
            h_in = SumProfile(h_in, real.roughness.profile("endosteal", cb, rough_rng, periodic=True))
        shape = _ring_shape(fracture, mimics, i, b.outer_radius)
        if shape is None:
            r_out = b.outer_radius + h_out(thb * b.outer_radius)
            r_in = np.maximum(b.outer_radius - b.cortex + h_in(thb * b.outer_radius), 0.3e-3)
            r_lift = r_out
            shape_geom.append((rb, thb, r_out, r_out, r_in, r_in, r_lift))
        else:
            # Imitadores de forma, rodete y hematoma subperióstico: se desplazan las interfaces del hueso
            # (los poros corticales y el periostio las siguen); ``r_lift`` añade el collar o el hematoma que
            # levanta el periostio
            d_out, d_in, lift = shape
            r_out0 = b.outer_radius + h_out(thb * b.outer_radius)
            r_in0 = np.maximum(b.outer_radius - b.cortex + h_in(thb * b.outer_radius), 0.3e-3)
            h_out = SumProfile(h_out, _AngleOffset(d_out, b.outer_radius))
            h_in = SumProfile(h_in, _AngleOffset(d_in, b.outer_radius))
            r_out = b.outer_radius + h_out(thb * b.outer_radius)
            r_in = np.maximum(np.minimum(b.outer_radius - b.cortex + h_in(thb * b.outer_radius), r_out - 0.2e-3),
                              0.3e-3)
            r_lift = r_out + lift(thb)
            shape_geom.append((rb, thb, r_out0, r_out, r_in0, r_in, r_lift))
        labels[rb <= r_lift] = TISSUE_INDEX["cortical_bone"]
        labels[rb <= r_in] = TISSUE_INDEX[b.medullary]
        bone_geom.append((b, h_out, h_in, rb, r_lift))

    if real is not None and real.soft is not None:
        _cross_soft(real.soft, spec, grid, X, Z, R, TH, labels, r_fat, r_mus, bone_geom, seed)
    soft = np.isin(labels, [TISSUE_INDEX[t] for t in _DISPLACEABLE])
    for vx, vz, r in spec.vessels:
        labels[((X - vx) ** 2 + (Z - vz) ** 2 <= r**2) & soft] = TISSUE_INDEX["blood"]

    masks = {k: np.zeros(grid.shape, dtype=bool) for k in ("fracture", "hematoma", "edema")}
    if fracture is not None and (fracture.buckle > 0 or fracture.subperiosteal > 0):
        _ring_pediatric(fracture, spec.bones[fracture.bone_index], shape_geom[fracture.bone_index], labels, masks)
    healthy_labels = labels.copy() if real is not None else None
    if fracture is not None:
        micro = None
        if fine_rough:
            def micro(length):
                return real.roughness.profile("fracture", length, rough_rng, scale=fracture.roughness)
        _apply_ring_fracture(X, Z, spec, fracture, labels, masks, rng, dx, micro)
    if mimics:
        paint_ring_mimics(mimics, X, Z, spec.bones, shape_geom, labels, masks)

    porosity, micro_info = None, None
    if real is not None:
        porosity, micro_info = _cross_bone(real, grid, X, Z, labels, healthy_labels, masks, bone_geom, seed)
    het = np.random.default_rng(seed + 7919).standard_normal(grid.shape).astype(np.float32)
    meta = {
        "view": "cross_section",
        "preset": spec.name,
        "spec": asdict(spec),
        "fracture": asdict(fracture) if fracture is not None else None,
        "seed": seed,
        "label": int(fracture is not None),
        "body_type": spec.body,
    }
    if mimics:
        meta["mimics"] = [asdict(m) for m in mimics]
    if real is None:
        return Phantom(grid, labels, masks, het, meta)
    meta["realism"] = asdict(real)
    meta["microstructure"] = micro_info
    fill = real.cortical.fill if real.cortical is not None else "blood"
    return Phantom(grid, labels, masks, het, meta, porosity, fill)


class _AngleOffset:
    """Perfil de un desplazamiento dado en función del ángulo, llamado con la longitud de arco ``s = θ·r0``."""

    def __init__(self, fn, r0: float):
        self.fn, self.r0 = fn, r0

    def __call__(self, s) -> np.ndarray:
        return self.fn(np.asarray(s, dtype=float) / self.r0)


def _ring_shape(fracture: RingFracture | None, mimics: Sequence[RingMimic], bone_index: int, radius: float):
    """Desplazamientos ``(d_out, d_in, lift)`` (funciones del ángulo) del hueso ``bone_index`` por los
    imitadores de forma, el rodete y el hematoma subperióstico; ``None`` si no hay ninguno."""
    mim = ring_mimic_offsets(mimics, bone_index, radius) if mimics else None
    fr = fracture if (fracture is not None and fracture.bone_index == bone_index
                      and (fracture.buckle > 0 or fracture.subperiosteal > 0)) else None
    if mim is None and fr is None:
        return None

    def weight(th):
        u = ((th - np.radians(fr.angle_deg) + np.pi) % (2 * np.pi) - np.pi) / np.radians(0.5 * fr.arc_deg)
        return np.where(np.abs(u) < 1.0, np.cos(0.5 * np.pi * np.clip(u, -1.0, 1.0)) ** 2, 0.0)

    def d_out(th):
        out = mim[0](th) if mim else np.zeros_like(th, dtype=float)
        return out + fr.buckle * weight(th) if fr is not None and fr.buckle > 0 else out

    def d_in(th):
        out = mim[1](th) if mim else np.zeros_like(th, dtype=float)
        # El rodete abomba toda la cortical hacia fuera (periostio y endostio)
        return out + fr.buckle * weight(th) if fr is not None and fr.buckle > 0 else out

    def lift(th):
        out = mim[2](th) if mim else np.zeros_like(th, dtype=float)
        return out + fr.subperiosteal * weight(th) if fr is not None and fr.subperiosteal > 0 else out

    return d_out, d_in, lift


def _ring_pediatric(fr: RingFracture, b: BoneSpec, geom, labels, masks) -> None:
    """Rodete y hematoma subperióstico del corte transversal (la forma ya está en ``geom``).

    Rodete: la máscara es la cortical abombada (más de 0.1 ``buckle`` de desplazamiento), como en el corte
    longitudinal. Hematoma subperióstico: lo que levanta el periostio (de ``r_out`` a ``r_lift``) pasa a ser
    hematoma (máscara ``hematoma``; la fisura oculta la dibuja ``_apply_ring_fracture`` con su ``span``).
    """
    rb, th, r_out0, r_out, r_in0, r_in, r_lift = geom
    cort = labels == TISSUE_INDEX["cortical_bone"]
    if fr.buckle > 0:
        bulged = cort & (r_out - r_out0 > 0.1 * fr.buckle) & (rb >= r_in) & (rb <= r_out)
        masks["fracture"] |= bulged
    if fr.subperiosteal > 0:
        hem = cort & (rb > r_out) & (rb <= r_lift)
        labels[hem] = TISSUE_INDEX["hematoma"]
        masks["hematoma"] |= hem


def _cross_soft(soft: SoftTissueStructure, spec: CrossSectionSpec, grid: Grid2D, X, Z, R, TH, labels, r_fat, r_mus,
                bone_geom, seed: int) -> None:
    """Fascias, septos y periostio del corte transversal.

    Los fascículos musculares y los lobulillos grasos se cortan de través:
    su perimisio y sus septos forman una red de polígonos (paredes de
    Voronoi). Fascia superficial, fascia profunda y periostio son anillos que
    siguen la rugosidad de su interfaz.
    """
    t = TISSUE_INDEX
    fat, mus, fas, per = t["fat"], t["muscle"], t["fascia"], t["periosteum"]
    dx = grid.dx
    u = stream(seed, "dither").random(grid.shape)
    for tissue, size, thickness, name, removed in (
        (fat, soft.fat_lobule_size, soft.fat_septum_thickness, "lobules", 0.3),
        (mus, soft.perimysium_spacing, soft.perimysium_thickness, "septa", 0.2),
    ):
        m = labels == tissue
        cov = wall_coverage(X[m], Z[m], size, thickness, dx, stream(seed, name), removed=removed)
        labels[m] = np.where(cov > u[m], fas, tissue)
    wave = RoughProfile(2 * np.pi * spec.radius, 0.25e-3, 4e-3, stream(seed, "fascia"), periodic=True)(TH * spec.radius)
    r_sf = r_fat - soft.superficial_fascia_depth * (r_fat - r_mus) + wave
    labels[(labels == fat) & dither(band_coverage(R - r_sf, 0.5 * soft.superficial_fascia, dx), u)] = fas
    deep = band_coverage(R - (r_mus + 0.5 * soft.deep_fascia), 0.5 * soft.deep_fascia, dx)
    labels[(labels == fat) & dither(deep, u)] = fas
    displaceable = np.isin(labels, [fat, mus, fas])
    for _, _, _, rb, r_out in bone_geom:
        band = band_coverage(rb - (r_out + 0.5 * soft.periosteum), 0.5 * soft.periosteum, dx)
        labels[displaceable & dither(band, u)] = per


def _cross_bone(real: RealismSpec, grid: Grid2D, X, Z, labels, healthy_labels, masks, bone_geom,
                seed: int) -> tuple[np.ndarray, dict]:
    """Mapa de porosidad del corte transversal: canales en cada anillo cortical y red trabecular."""
    porosity = np.full(grid.shape, np.nan, dtype=np.float32)
    info: dict = {}
    cort = labels == TISSUE_INDEX["cortical_bone"]
    if real.cortical is not None and cort.any():
        rng = stream(seed, "pores")
        pores = PoreSet()
        for b, h_out, h_in, _, _ in bone_geom:
            r0, (bx, bz) = b.outer_radius, b.center

            def outer(th, h=h_out, r0=r0):
                return r0 + h(th * r0)

            def inner(th, h=h_in, r0=r0, c=b.cortex):
                return np.maximum(r0 - c + h(th * r0), 0.3e-3)

            def to_xz(th, r, bx=bx, bz=bz):
                return (bx + r * np.sin(th), bz - r * np.cos(th)), r

            pores.extend(sample_layer_pores(real.cortical, rng, outer, inner, (-np.pi, np.pi), to_xz, 0.0,
                                            CROSS_CANAL_ASPECT, oriented=False))
        phi, n_explicit = pores.rasterize(grid, real.resolve_cells)
        porosity[cort] = phi[cort]
        info.update(cortical_porosity=float(porosity[cort].mean()), pores=int(pores.x.size),
                    explicit_pores=n_explicit)
    _trabecular_into(real, grid, X, Z, labels, healthy_labels, masks, None, seed, porosity, info)
    return (porosity if np.isfinite(porosity).any() else None), info


def _tangent_ellipse(X, Z, point, normal, semi) -> np.ndarray:
    """Elipse con el semieje ``semi[0]`` tangente a la superficie y ``semi[1]`` según la normal."""
    (px, pz), (ux, uz) = point, normal
    t_ = (X - px) * uz - (Z - pz) * ux
    n_ = (X - px) * ux + (Z - pz) * uz
    return (t_ / semi[0]) ** 2 + (n_ / semi[1]) ** 2 <= 1.0


def _apply_ring_fracture(X, Z, spec: CrossSectionSpec, fr: RingFracture, labels, masks, rng, dx: float, micro=None):
    b = spec.bones[fr.bone_index]
    bx, bz = b.center
    phi = np.radians(fr.angle_deg)
    ux, uz = np.sin(phi), -np.cos(phi)  # dirección de la grieta
    along = (X - bx) * ux + (Z - bz) * uz
    across = (X - bx) * uz - (Z - bz) * ux
    prof = RoughProfile(2 * b.outer_radius, fr.roughness, max(fr.gap, 0.3e-3), rng)
    if micro is not None:
        prof = SumProfile(prof, micro(2 * b.outer_radius))
    dist = across - prof(along + b.outer_radius)
    cort = labels == TISSUE_INDEX["cortical_bone"]
    rb = np.hypot(X - bx, Z - bz)
    near_bone = rb <= b.outer_radius + 1e-3
    crack = np.zeros(X.shape, dtype=bool)
    if fr.gap > 0:
        crack = (np.abs(dist) <= 0.5 * max(fr.gap, fr.min_gap_cells * dx)) & (along > 0) & cort & near_bone
        if fr.span is not None:
            u = (b.outer_radius - rb) / b.cortex
            crack &= (u >= fr.span[0]) & (u <= fr.span[1])

    # Edema en la médula junto al punto donde la grieta atraviesa el endostio
    ex, ez = bx + ux * (b.outer_radius - b.cortex), bz + uz * (b.outer_radius - b.cortex)
    med = np.isin(labels, [TISSUE_INDEX[t] for t in MEDULLARY_TISSUES])
    zone = med & (np.hypot(X - ex, Z - ez) <= fr.edema_length / 2)
    edema = zone
    if fr.edema_fraction < 1.0:
        semi = (fr.edema_length / 2, fr.edema_length / 2)
        pockets = _edema_pockets(X, Z, (ex, ez), semi, 0, fr.edema_fraction, rng)
        edema = zone & ((labels != TISSUE_INDEX["trabecular_bone"]) | pockets)
    labels[edema] = TISSUE_INDEX["edema"]
    masks["edema"] |= edema

    px, pz = bx + ux * b.outer_radius, bz + uz * b.outer_radius
    soft_idx = [TISSUE_INDEX[t] for t in _DISPLACEABLE]
    if fr.endosteal_reaction > 0:
        med_now = np.isin(labels, [TISSUE_INDEX[t] for t in (*MEDULLARY_TISSUES, "edema")])
        lens = med_now & _tangent_ellipse(X, Z, (ex, ez), (ux, uz), (fr.reaction_length / 2, fr.endosteal_reaction))
        labels[lens] = TISSUE_INDEX["cortical_bone"]
        masks["edema"] &= ~lens
    if fr.periosteal_reaction > 0:
        lens = np.isin(labels, soft_idx) & _tangent_ellipse(X, Z, (px, pz), (ux, uz),
                                                            (fr.reaction_length / 2, fr.periosteal_reaction))
        labels[lens] = TISSUE_INDEX["trabecular_bone"]
        rim = np.isin(labels, soft_idx) & _tangent_ellipse(
            X, Z, (px, pz), (ux, uz), (fr.reaction_length / 2 + 2e-3, fr.periosteal_reaction + 0.5e-3))
        labels[rim] = TISSUE_INDEX["edema"]
        masks["edema"] |= rim

    labels[crack] = TISSUE_INDEX["hematoma"]
    masks["fracture"] |= crack
    masks["hematoma"] |= crack

    if fr.microcracks > 0 and zone.any():
        inside = np.isin(labels, [TISSUE_INDEX[t] for t in (*MEDULLARY_TISSUES, "edema")])
        inside &= rb < b.outer_radius - 0.5 * b.cortex
        semi = (fr.edema_length / 2, fr.edema_length / 2)
        micro = _microcracks(X, Z, (ex, ez), semi, 0, fr, dx, rng) & inside
        labels[micro] = TISSUE_INDEX["hematoma"]
        masks["fracture"] |= micro
        masks["hematoma"] |= micro

    # Hematoma perióstico en la salida de la grieta, si la grieta llega al periostio
    reaches_periosteum = fr.span is None or fr.span[0] <= 0
    if fr.gap > 0 and reaches_periosteum and fr.hematoma_thickness > 0 and fr.hematoma_length > 0:
        soft = np.isin(labels, soft_idx)
        hem = soft & _tangent_ellipse(X, Z, (px, pz), (ux, uz), (fr.hematoma_length / 2, fr.hematoma_thickness))
        labels[hem] = TISSUE_INDEX["hematoma"]
        masks["hematoma"] |= hem


# --------------------------------------------------------------------------
# Fracturas aleatorias (para datasets)
# --------------------------------------------------------------------------
#: Fracturas que abren la cortical cercana (la que mira a la sonda).
CORTICAL_FRACTURE_KINDS = ("transversal", "oblicua", "fisura", "conminuta", "incompleta", "desplazada")
#: Fracturas internas, que no rompen la superficie del hueso que ve la
#: ecografía de reflexión (salvo la variante perióstica de la de estrés, cuya
#: reacción sí asoma a la superficie).
INTERNAL_FRACTURE_KINDS = ("intracortical", "cortical_lejana", "contusion_osea", "estres")
FRACTURE_KINDS = CORTICAL_FRACTURE_KINDS + INTERNAL_FRACTURE_KINDS
RING_FRACTURE_KINDS = ("longitudinal/espiroidea",) + INTERNAL_FRACTURE_KINDS


def random_fracture(rng: np.random.Generator, kind: str | None = None, x_range: float = 8e-3,
                    kinds: Sequence[str] = FRACTURE_KINDS) -> Fracture:
    """Fractura longitudinal aleatoria de un tipo dado (o al azar entre ``kinds``).

    Con ``kinds=CORTICAL_FRACTURE_KINDS`` se obtienen exactamente las mismas
    fracturas que antes de añadir las internas (misma semilla). Rangos de las
    internas:

    - intracortical: grieta de 0.08-0.3 mm desde el 15-45 % del grosor
      cortical hasta el endostio (la mitad de las veces, con edema de médula)
      o hasta el 50-90 % (cerrada, sin edema). Sin hematoma perióstico.
    - cortical_lejana: grieta de 0.15-0.6 mm desde el endostio lejano (o
      desde dentro de la cortical) hasta el periostio lejano, con su hematoma
      y edema junto al endostio lejano.
    - contusion_osea: 6-15 microfracturas de 0.4-3.8 mm y 0.05-0.12 mm de
      ancho en una zona subcortical de 8-25 × 4-10 mm (tamaños típicos de las
      contusiones óseas en RM), con un 15-35 % de edema intertrabecular. Sin
      grieta cortical ni hematoma.
    - estres: grieta capilar de 0.05-0.15 mm, transversal, que nace en el
      periostio y llega al 20-50 % de la cortical (con reacción perióstica de
      0.5-2 mm) o nace en el endostio y llega hasta el 50-80 % del grosor
      desde el periostio (con reacción endóstica de 0.5-2 mm); reacción de
      10-30 mm de longitud y edema de médula (grados 2-4 de Fredericson).

    Los tipos pediátricos (``pediatric.PEDIATRIC_FRACTURE_KINDS``) se delegan
    en ``pediatric.random_pediatric_fracture`` (sin fisis: los de Salter-Harris
    necesitan llamarla con la fisis del fantoma).
    """
    kind = kind or str(rng.choice(kinds))
    from .pediatric import PEDIATRIC_FRACTURE_KINDS, random_pediatric_fracture
    if kind in PEDIATRIC_FRACTURE_KINDS:
        return random_pediatric_fracture(rng, kind, x_range=x_range)
    base = Fracture(
        kind=kind,
        position=float(rng.uniform(-x_range, x_range)),
        angle_deg=float(rng.normal(0, 8)),
        gap=float(rng.uniform(0.25e-3, 0.8e-3)),
        roughness=float(rng.uniform(0.03e-3, 0.15e-3)),
        hematoma_thickness=float(rng.uniform(0.5e-3, 2e-3)),
        hematoma_length=float(rng.uniform(5e-3, 14e-3)),
        edema_length=float(rng.uniform(6e-3, 20e-3)),
    )
    if kind == "oblicua":
        return replace(base, angle_deg=float(rng.choice([-1, 1]) * rng.uniform(25, 50)))
    if kind == "fisura":
        return replace(base, gap=float(rng.uniform(0.05e-3, 0.2e-3)), hematoma_thickness=0.3e-3,
                       hematoma_length=4e-3, depth_fraction=float(rng.uniform(0.15, 0.4)))
    if kind == "incompleta":
        return replace(base, depth_fraction=float(rng.uniform(0.15, 0.6)))
    if kind == "desplazada":
        return replace(base, displacement=float(rng.choice([-1, 1]) * rng.uniform(0.8e-3, 3e-3)))
    if kind == "conminuta":
        extra = tuple((float(rng.uniform(-4e-3, 4e-3)), float(rng.uniform(-50, 50)))
                      for _ in range(int(rng.integers(1, 4))))
        return replace(base, extra_cracks=extra)
    if kind in INTERNAL_FRACTURE_KINDS:
        return _internal_fracture(rng, base)
    return base


def _internal_fracture(rng: np.random.Generator, base: Fracture) -> Fracture:
    """Parámetros de las fracturas internas (ver ``random_fracture``)."""
    u = rng.uniform
    if base.kind == "intracortical":
        z0 = float(u(0.15, 0.45))
        opens_medulla = bool(rng.random() < 0.5)
        z1 = 1.0 if opens_medulla else float(u(z0 + 0.25, 0.9))
        return replace(base, span=(z0, z1), gap=float(u(0.08e-3, 0.3e-3)), angle_deg=float(rng.normal(0, 15)),
                       min_gap_cells=1.0, hematoma_thickness=0.0,
                       edema_length=float(u(4e-3, 12e-3)) if opens_medulla else 0.0, edema_depth=float(u(2e-3, 5e-3)))
    if base.kind == "cortical_lejana":
        return replace(base, span=(float(u(2.0, 2.5)), 3.0), gap=float(u(0.15e-3, 0.6e-3)), min_gap_cells=1.0,
                       edema_depth=float(u(3e-3, 6e-3)))
    if base.kind == "contusion_osea":
        return replace(base, gap=0.0, hematoma_thickness=0.0, min_gap_cells=1.0,
                       microcracks=int(rng.integers(6, 16)), microcrack_length=float(u(0.8e-3, 2.5e-3)),
                       microcrack_gap=float(u(0.05e-3, 0.12e-3)), edema_length=float(u(8e-3, 25e-3)),
                       edema_depth=float(u(4e-3, 10e-3)), edema_fraction=float(u(0.15, 0.35)))
    # estrés
    periosteal = bool(rng.random() < 0.5)
    common = {"gap": float(u(0.05e-3, 0.15e-3)), "min_gap_cells": 1.0, "angle_deg": float(rng.normal(0, 5)),
              "hematoma_thickness": 0.0, "reaction_length": float(u(10e-3, 30e-3)),
              "edema_length": float(u(10e-3, 30e-3)), "edema_depth": float(u(3e-3, 8e-3))}
    thickness = float(u(0.5e-3, 2e-3))
    if periosteal:
        return replace(base, span=(0.0, float(u(0.2, 0.5))), periosteal_reaction=thickness, **common)
    return replace(base, span=(float(u(0.5, 0.8)), 1.0), endosteal_reaction=thickness, **common)


def random_ring_fracture(rng: np.random.Generator, kind: str | None = None,
                         kinds: Sequence[str] = RING_FRACTURE_KINDS, bone_index: int = 0) -> RingFracture:
    """Fractura aleatoria para el corte transversal (mismos rangos que ``random_fracture``)."""
    kind = kind or str(rng.choice(kinds))
    u = rng.uniform
    base = RingFracture(kind=kind, angle_deg=float(u(-45, 45)), gap=float(u(0.25e-3, 0.8e-3)),
                        roughness=float(u(0.03e-3, 0.15e-3)), hematoma_thickness=float(u(0.5e-3, 2e-3)),
                        hematoma_length=float(u(5e-3, 12e-3)), edema_length=float(u(4e-3, 12e-3)),
                        bone_index=bone_index)
    if kind == "cortical_lejana":
        return replace(base, angle_deg=180.0 + float(u(-45, 45)), min_gap_cells=1.0)
    if kind == "intracortical":
        u0 = float(u(0.15, 0.45))
        opens_medulla = bool(rng.random() < 0.5)
        return replace(base, span=(u0, 1.0 if opens_medulla else float(u(u0 + 0.25, 0.9))),
                       gap=float(u(0.08e-3, 0.3e-3)), min_gap_cells=1.0, hematoma_thickness=0.0,
                       edema_length=base.edema_length if opens_medulla else 0.0)
    if kind == "contusion_osea":
        return replace(base, gap=0.0, hematoma_thickness=0.0, min_gap_cells=1.0,
                       microcracks=int(rng.integers(4, 11)), microcrack_length=float(u(0.8e-3, 2.5e-3)),
                       microcrack_gap=float(u(0.05e-3, 0.12e-3)), edema_fraction=float(u(0.15, 0.35)))
    if kind == "estres":
        thickness = float(u(0.5e-3, 2e-3))
        common = {"gap": float(u(0.05e-3, 0.15e-3)), "min_gap_cells": 1.0, "hematoma_thickness": 0.0,
                  "reaction_length": float(u(8e-3, 20e-3))}
        if rng.random() < 0.5:
            return replace(base, span=(0.0, float(u(0.2, 0.5))), periosteal_reaction=thickness, **common)
        return replace(base, span=(float(u(0.5, 0.8)), 1.0), endosteal_reaction=thickness, **common)
    return base


def _remap_vessels(old: LimbSpec, new: LimbSpec) -> tuple[tuple[float, float, float], ...]:
    """Recoloca los vasos para que conserven su posición relativa dentro de su capa."""
    c_old = np.concatenate([[0.0], np.cumsum([t for _, t in old.layers()])])
    c_new = np.concatenate([[0.0], np.cumsum([t for _, t in new.layers()])])
    return tuple((vx, float(np.interp(vd, c_old, c_new)), r) for vx, vd, r in old.vessels)


def random_limb_spec(rng: np.random.Generator, preset: str = "tibia",
                     body: str | BodyType | Sequence[str] | None = None, jitter: float = 0.1) -> LimbSpec:
    """Anatomía aleatoria: un tipo de cuerpo más la variación individual de cada capa.

    - ``body``: ``None`` (cualquiera de ``BODY_TYPES``), un nombre, una lista
      de nombres entre los que elegir o un ``BodyType`` concreto. Los tipos
      con nombre llevan además una variación continua (``random_body_type``).
    - ``jitter``: variación uniforme ±``jitter`` de cada grosor por separado
      (asimetrías individuales, sobre la variación del tipo de cuerpo).
    """
    if isinstance(body, BodyType):
        b = body
    else:
        b = random_body_type(rng, [body] if isinstance(body, str) else body)
    spec = with_body_type(PRESETS[preset], b)

    def jit(v: float) -> float:
        return float(v * rng.uniform(1.0 - jitter, 1.0 + jitter))

    medulla = jit(spec.medulla)
    out = replace(
        spec,
        skin=jit(spec.skin), fat=jit(spec.fat), muscle=jit(spec.muscle), cortex=jit(spec.cortex),
        medulla=medulla, muscle_far=jit(spec.muscle_far), bone_tilt_deg=float(rng.normal(0, 2)),
        trabecular=min(spec.trabecular, 0.5 * medulla),
    )
    return replace(out, vessels=_remap_vessels(spec, out))
