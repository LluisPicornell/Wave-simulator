# Negativos difíciles y vista transversal

Medidas de `benchmarks/hard_negatives.py` (`--n 2`, 4 núcleos, ~75 min en total). Ecografía del generador de
datasets: 3 MHz, ondas planas (-8, 0, 8)°, modo realista, **sin ruido**, imagen de 24 mm. Método, como en
[../dataset.md](../dataset.md) y [pediatrico.md](pediatrico.md): Δ = RMS de |dB(caso) − dB(gemelo sano)| en la ROI
de la máscara (ampliada ±2 mm en x y ±1.5 mm en z) menos el mismo RMS fuera de ella. Gemelo = misma anatomía y
semilla sin el imitador o sin la fractura. Un cambio local se considera visible desde ~4 dB (umbral del criterio del
adulto; la fluctuación del speckle en dB es ~5.6 dB).

## Imitadores de fractura

Geometría en `wavesim/phantoms/mimics.py`; colocación con `draw_mimic(..., fit_view=True)`, como en el dataset (al menos
`min(max(2 mm, núcleo), 2 × núcleo)` de la máscara dentro de la imagen; en el niño, tamaño escalado con la edad y del
lado de la diáfisis, lejos de la fisis). Adulto: tibia, cuerpo normal.
Niño: radio distal de 2-13 años. Referencia: fracturas reales en la misma población.

Medido con `benchmarks/hard_negatives.py --n 6 --parte imitadores` (resultados en
`benchmarks/data/visibilidad/negativos.jsonl`): seis pacientes por población, cada uno con todos los casos y un
gemelo sano; colocación con `draw_mimic(..., fit_view=True)` como en el dataset. Medidas como en
[pediatrico.md](pediatrico.md#visibilidad-en-ecografía-medida): ROI (máscara) y registrada (ventanas con el gemelo
desplazado), sin ruido y con el ruido de canal calibrado. Mediana (mín. a máx.) en dB, n = 6:

| Caso | Adulto: ROI | Adulto: registrada | Adulto: reg. con ruido | Niño: ROI | Niño: registrada | Niño: reg. con ruido |
|---|---|---|---|---|---|---|
| foramen nutricio | 4.6 (2.8 a 6.2) | 7.0 (4.5 a 9.6) | 4.0 (1.9 a 6.6) | 3.4 (2.5 a 4.4) | 5.5 (5.0 a 6.3) | 3.4 (1.7 a 6.1) |
| callo remodelado | 7.8 (5.6 a 9.9) | 7.4 (5.2 a 9.5) | 5.9 (2.8 a 8.7) | 5.6 (4.4 a 6.6) | 5.5 (4.6 a 6.5) | 2.9 (1.4 a 4.3) |
| inserción tendinosa | 5.7 (4.1 a 7.7) | 6.8 (4.2 a 9.2) | 5.3 (4.1 a 6.0) | 3.6 (2.9 a 4.1) | 4.9 (3.0 a 6.5) | 3.0 (1.9 a 4.6) |
| callo en consolidación sin línea | 4.9 (3.2 a 6.1) | 7.4 (5.8 a 8.4) | 5.8 (2.7 a 8.3) | 4.3 (2.6 a 5.4) | 5.4 (3.5 a 7.6) | 3.0 (2.3 a 3.8) |
| callo en consolidación con línea | 5.3 (4.5 a 6.1) | 7.2 (6.7 a 7.9) | 5.7 (3.2 a 7.9) | 4.4 (3.4 a 5.1) | 5.3 (4.2 a 6.1) | 3.4 (2.1 a 4.8) |
| **fisis normal** (niño; de [pediatrico.md](pediatrico.md)) | — | — | — | **9.8 (6.8 a 12.6)** | 7.1 (5.7 a 8.5) | 6.1 (5.0 a 7.2) |
| fractura: fisura (referencia) | 3.2 (2.8 a 3.6) | 4.6 (4.1 a 5.1) | 1.9 (1.1 a 2.6) | 2.1 (1.5 a 2.8) | 4.3 (2.4 a 5.9) | 2.6 (1.6 a 3.7) |
| fractura: transversal (referencia) | 6.1 (4.7 a 8.2) | 7.7 (5.2 a 9.7) | 5.3 (1.4 a 9.9) | 3.3 (2.4 a 5.4) | 5.2 (3.1 a 7.7) | 2.8 (1.2 a 4.3) |

Suelo con ruido de la registrada (dos exploraciones del gemelo sano): 0.9-3.7 dB en el adulto, 1.5-4.7 dB en el niño.

La fila del foramen se midió con la inclinación anterior (45-70°). Con la corregida (70-85°, dic. 2026) el foramen
cambia la imagen +0.5 a +0.9 dB más (n = 3 por población): ver [verificacion_valores.md](verificacion_valores.md#medidas).

- Los imitadores cambian la imagen **tanto o más que las fracturas reales**: adulto, imitadores 4.2-9.6 dB
  registrada (30/30 ≥ 4 dB) frente a 4.1-9.7 dB las fracturas; niño, 3.0-7.6 dB (28/30 ≥ 4 dB) frente a 2.4-7.7
  dB. Un detector no puede separarlos por «cuánto cambia la cortical»: tiene que aprender la forma (canal liso y
  oblicuo sin escalón ni hematoma, bulto fusiforme, espículas, collar con línea). Son negativos difíciles en el
  sentido pedido.
- **Colocación corregida**: con `fit_view=True` el callo y la inserción del niño se escalan con el tamaño del niño
  y al menos `min(max(2 mm, núcleo), 2 × núcleo)` de su máscara cae en la imagen (fracción de la máscara en la
  imagen, medida en 200 sorteos: niño 0.26 → 0.61, adulto 0.38 → 0.60; [dataset.md](../dataset.md)). Con la
  colocación anterior el callo en consolidación del niño daba −0.1-0.9 dB (casi fuera de la imagen); ahora 2.6-5.4
  dB ROI.
- El callo en consolidación **sin línea** ya no es casi invisible (antes 0.9-3.2 dB, n = 2): bien colocado da 4.9 /
  4.3 dB ROI, poco menos que con la línea residual.
- Con ruido todo baja 1.5-3 dB; en el niño los imitadores quedan cerca del suelo (2.9-3.4 dB de mediana).
- Acuerdo del criterio de las fracturas de referencia con la registrada ≥ 4 dB: 12/12 adulto, 10/12 niño (ROI:
  6/12 y 1/10: la ROI infravalora las fisuras finas, 2-3.6 dB). En el niño, 2 de las 6 fisuras de referencia caen
  fuera de la imagen (sorteo de este benchmark; el dataset vuelve a sortear).
- Seis pacientes por población, una anatomía (tibia del adulto, radio distal del niño), 3 MHz.

![Imitadores](../img/negativos_imitadores.png)

*Fila superior: fantomas (tibia de adulto) con cada imitador; fila inferior: ecografías, con la máscara del imitador
en cian y Δ frente a la tibia sana.*

![Foramen frente a fractura](../img/negativos_foramen_vs_fractura.png)

*El mismo hueso sano, con un foramen nutricio (negativo) y con una fractura oblicua (positivo).*

### Etiquetado

`label` es siempre «fractura aguda». Los imitadores tienen `label = 0` y su propia máscara (`mask_mimic`), que nunca
entra en `mask`. El callo en consolidación es una fractura en reparación: `healing = 1` (si está en la imagen) para
quien prefiera etiquetarlo como positivo (`label | healing`). `hard_negative = 1` marca las muestras con
`label = 0` y un imitador o la fisis normal en la imagen. Los imitadores aparecen también en muestras con fractura
(con la misma distribución de posiciones), para que su presencia no sea un atajo.

### Valores de la literatura

Fuentes consultadas sólo a través de los resúmenes de un buscador web (dic. 2026; PubMed, PMC, Springer, Europe PMC,
OpenAlex y Semantic Scholar bloqueados desde esta red). Modelo frente a lo encontrado:

| Parámetro | Modelo | Literatura | Estado |
|---|---|---|---|
| Diámetro del foramen nutricio | 0.4-1.2 mm | tibia: diámetro máximo medio 0.6 mm (izq.) y 0.7 mm (dcha.) en 60 tibias (artículo no identificado); 72 % de los forámenes admiten agujas de 18-20 G (0.9-1.3 mm de diámetro exterior); mediana 1.65 mm en 105 tibias secas (estudio turco, 2026); perro: 0.75-1.25 mm | rango compatible; verificado (resumen) sólo el orden de magnitud |
| Inclinación del canal | **70-85°** respecto a la perpendicular a la cortical (hasta dic. 2026: 45-70°) | canal tibial de 37 ± 12 mm (hombres) y 31 ± 13 mm (mujeres) entre sus dos orificios en 106 pacientes (Almansour et al., J Clin Med 9:1135, 2020, PMC7230153) y de 51 ± 9 mm a lo largo del eje en tibias con un foramen (Li et al., Biomed Res Int 2015:171672, PMC4692976); con una cortical de 4-7 mm (supuesta) da 70-85° | **verificado (texto completo)**; corregido, efecto medido en [verificacion_valores.md](verificacion_valores.md) |
| Altura del callo | remodelado 0.5-2 mm; en consolidación 1-4 mm | la ecografía detecta el callo desde ~6 semanas y se mide en mm (ensayos en curso, sin valores publicados); un modelo de elementos finitos usa callos de 3-6 mm de grosor (arXiv:1808.04458, modelo, no medida) | no verificado |
| Espículas de la entesis | 0.3-1 mm | los entesofitos son frecuentes en sanos (10-87 % según la entesis y la definición) pero no se encontró su tamaño | no verificado |

El hueso inmaduro del callo se modela como trabecular (igual que la reacción perióstica de las fracturas por estrés) y
el fibrocartílago de la línea residual como el cartílago epifisario (fluido); el tendón, como la fascia (colágeno
denso, fluido): el cartílago y el tendón del atlas tienen onda S de 400-500 m/s que la malla del ecógrafo no resuelve.

## Vista transversal

Sección generada con `cross_spec_from_limb` y recortada bajo la sonda (`transverse_phantom`). Medido con
`benchmarks/hard_negatives.py --n 6 --parte transversal` (resultados en `benchmarks/data/visibilidad/transversal.jsonl`):
seis adultos (tibia, cuerpo normal) y seis niños (radio distal de 4-13 años; tibia distal de 0.8-3.8 años para la
fractura del niño que empieza a andar), cada uno con todos los casos y un gemelo sano; grietas radiales
(`RingFracture`) a varios ángulos desde la vertical, fracturas internas, fracturas pediátricas e imitadores
(`draw_ring_mimic`, como en el dataset). Medidas como en [pediatrico.md](pediatrico.md#visibilidad-en-ecografía-medida).
Mediana (mín. a máx.) en dB, n = 6:

| Caso | ROI | registrada | registrada con ruido | ≥ 4 dB (ROI / reg.) | criterio (`fracture_visible`) |
|---|---|---|---|---|---|
| **adulto** | | | | | |
| grieta radial a 0° | 5.5 (4.3 a 7.2) | 6.1 (4.6 a 7.7) | 4.5 (2.3 a 7.3) | 6 / 6 | 6/6 visibles |
| grieta radial a 30° | 4.4 (3.7 a 5.4) | 6.6 (5.4 a 7.8) | 2.5 (1.2 a 4.5) | 4 / 6 | 6/6 |
| grieta radial a 45° | 4.7 (4.2 a 5.4) | 6.3 (5.9 a 6.7) | 1.7 (1.4 a 2.0) | 6 / 6 | 6/6 |
| grieta radial a 60° | 3.2 (2.6 a 3.7) | 3.5 (3.0 a 3.9) | 1.3 (0.9 a 1.7) | 0 / 0 | 0/6 |
| grieta radial a 75° | 1.3 (0.5 a 1.7) | 1.2 (0.7 a 1.5) | 1.4 (1.1 a 1.7) | 0 / 0 | 0/6 |
| intracortical | 2.4 (1.6 a 3.5) | 3.8 (3.0 a 5.1) | 1.4 (0.9 a 2.1) | 0 / 2 | 0/6 |
| contusión ósea | 0.2 (0.1 a 0.3) | 0.4 (0.4 a 0.5) | 1.4 (0.9 a 2.0) | 0 / 0 | 0/6 |
| estrés (perióstico o endóstico) | 3.9 (1.6 a 6.5) | 4.6 (3.6 a 5.8) | 3.0 (1.1 a 6.6) | 3 / 4 | 3/6 |
| imitador: foramen nutricio | 2.8 (1.9 a 3.3) | 4.3 (2.7 a 5.5) | 1.3 (0.9 a 1.7) | 0 / 4 | negativo |
| imitador: callo remodelado | 4.9 (4.1 a 6.2) | 5.5 (4.1 a 6.8) | 4.0 (1.6 a 6.4) | 6 / 6 | negativo |
| imitador: inserción tendinosa | 3.7 (2.8 a 4.9) | 4.6 (3.7 a 5.5) | 2.9 (0.9 a 5.6) | 2 / 5 | negativo |
| imitador: callo en consolidación sin línea | 5.4 (3.4 a 6.5) | 6.3 (4.8 a 7.6) | 5.5 (3.8 a 7.2) | 5 / 6 | negativo (`healing`) |
| imitador: callo en consolidación con línea | 5.0 (4.2 a 5.7) | 6.1 (4.9 a 7.0) | 4.8 (3.5 a 6.9) | 6 / 6 | negativo (`healing`) |
| **niño** | | | | | |
| rodete (0.9-1.9 mm) | 5.5 (4.8 a 5.8) | 5.8 (4.7 a 7.7) | 4.7 (2.6 a 8.2) | 6 / 6 | 6/6 |
| tallo verde, grieta cercana | 3.2 (1.9 a 4.4) | 4.1 (2.7 a 5.1) | 1.7 (1.2 a 2.3) | 1 / 3 | 6/6 |
| tallo verde, grieta lejana | 1.2 (0.3 a 3.0) | 1.7 (0.6 a 4.4) | 1.6 (1.0 a 2.2) | 0 / 1 | 0/6 |
| hematoma subperióstico (1.1-3.9 mm) | 4.2 (3.4 a 5.2) | 7.2 (3.4 a 13.6) | 3.4 (1.2 a 8.1) | 3 / 5 | 4/6 (6/6 con el umbral de 1 mm) |
| niño que empieza a andar (grieta 0.09-0.19 mm) | 3.5 (2.5 a 4.8) | 4.5 (3.5 a 5.7) | 1.4 (0.9 a 2.0) | 1 / 5 | 4/6 |
| grieta radial ±45° (referencia) | 4.0 (3.1 a 4.9) | 4.1 (3.7 a 5.1) | 2.0 (1.1 a 3.1) | 3 / 3 | 6/6 |
| imitador: foramen nutricio | 3.0 (1.9 a 4.0) | 4.7 (3.7 a 5.4) | 1.8 (1.3 a 2.4) | 0 / 5 | negativo |
| imitador: callo remodelado | 4.3 (3.5 a 5.3) | 4.6 (3.6 a 6.3) | 3.4 (1.8 a 5.3) | 5 / 4 | negativo |
| imitador: inserción tendinosa | 3.6 (2.9 a 4.6) | 3.8 (3.3 a 4.2) | 2.7 (1.9 a 4.2) | 1 / 2 | negativo |
| imitador: callo en consolidación sin línea | 5.2 (3.9 a 6.5) | 6.5 (4.1 a 8.2) | 5.8 (3.0 a 9.4) | 5 / 6 | negativo (`healing`) |
| imitador: callo en consolidación con línea | 5.0 (4.2 a 5.6) | 6.2 (4.2 a 8.0) | 4.6 (2.7 a 7.0) | 6 / 6 | negativo (`healing`) |

Suelo con ruido de la registrada: 0.8-2.4 dB (umbral con ruido, percentil 95: 1.9 dB adulto, 2.4 dB niño).

| Acuerdo del criterio | ROI ≥ 4 dB | registrada ≥ 4 dB | ROI con ruido (≥ p95) | registrada con ruido (≥ p95) |
|---|---|---|---|---|
| adulto | 44/48 | **45/48** | 40/48 | 39/48 |
| niño (umbral del hematoma de 1 mm) | 22/36 | **27/36** | 19/36 | 21/36 |

- La grieta radial pierde contraste al alejarse de la vertical: la superficie del hueso en su salida se inclina y el
  eco especular ya no vuelve a la sonda. El criterio (visible hasta 50°, `_MAX_RING_ANGLE`) se confirma con n = 6:
  0-45° dan 4.6-7.8 dB registrada y 60-75° 0.7-3.9 dB. Con ruido sólo la de 0° queda claramente sobre el suelo;
  a 30-45° caen a 1.2-4.5 dB.
- **Imitadores en el corte transversal** (nuevo): cambian la imagen como las grietas visibles (registrada 2.7-8.2
  dB; el callo en consolidación es el que más, como en el longitudinal). Se colocan a menos de 35° de la vertical
  (`RING_MIMIC_MAX_ANGLE`) y al menos 2 mm de arco lejos de la fractura.
- **Fracturas pediátricas en el corte transversal** (nuevo): rodete, tallo verde (grieta cercana o lejana), hematoma
  subperióstico y niño que empieza a andar (`RING_PEDIATRIC_KINDS`). El rodete se ve siempre (4.7-7.7 dB); el tallo
  verde con la grieta cercana y la grieta de referencia del niño quedan en el límite (2.7-5.1 dB: radio pequeño y
  grietas de 0.14-0.37 mm), como las fisuras finas del adulto. **Salter-Harris y la deformación plástica no tienen
  corte transversal**: el plano de la fisis es perpendicular al hueso (un corte transversal por la fisis es todo
  cartílago o todo hueso, sin trazo que dibujar en la sección) y el arco de la deformación plástica es a lo largo del
  eje, invisible en una sección.
- Desacuerdos que quedan: estrés del adulto (3/6 visibles, 4/6 ≥ 4 dB: las de reacción en el límite de 0.5 mm) y el
  tallo verde cercano del niño (3/6). No se ajusta el criterio: con n = 6 no hay un umbral que mejore el acuerdo sin
  romper el del longitudinal.

![Vista transversal de la pierna](../img/transversal_pierna.png)

![Vista transversal del antebrazo](../img/transversal_antebrazo.png)

*Fantoma recortado bajo la sonda, ecografía del gemelo sano y de una grieta radial a 20° (máscara en rojo).*
