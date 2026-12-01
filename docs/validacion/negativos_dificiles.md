# Negativos difíciles y vista transversal

Medidas de `benchmarks/hard_negatives.py` (`--n 2`, 4 núcleos, ~75 min en total). Ecografía del generador de
datasets: 3 MHz, ondas planas (-8, 0, 8)°, modo realista, **sin ruido**, imagen de 24 mm. Método, como en
[../dataset.md](../dataset.md) y [pediatrico.md](pediatrico.md): Δ = RMS de |dB(caso) − dB(gemelo sano)| en la ROI
de la máscara (ampliada ±2 mm en x y ±1.5 mm en z) menos el mismo RMS fuera de ella. Gemelo = misma anatomía y
semilla sin el imitador o sin la fractura. Un cambio local se considera visible desde ~4 dB (umbral del criterio del
adulto; la fluctuación del speckle en dB es ~5.6 dB).

## Imitadores de fractura

Geometría en `wavesim/phantoms/mimics.py`; colocación con `draw_mimic`, como en el dataset (al menos 2 mm de la
máscara dentro de la imagen; en el niño, del lado de la diáfisis, lejos de la fisis). Adulto: tibia, cuerpo normal.
Niño: radio distal de 2-13 años. Referencia: fracturas reales en la misma población.

| Caso | Adulto: Δ (dB) | Niño: Δ (dB) | Parámetros (adulto / niño) |
|---|---|---|---|
| foramen nutricio | 2.9 / 4.9 | 3.3 / 6.6 | Ø 0.71 / 0.95 mm, 63° / 58° — Ø 0.50 / 1.10 mm, 60° / 57° |
| callo remodelado | 3.8 / 7.0 | 4.3 / 2.2 | +2.0 mm en 18 mm, centro fuera de la imagen / +1.0 mm en 17 mm — +0.9 / +1.6 mm |
| inserción tendinosa | 6.7 / 6.2 | 2.2 / 8.0 | espículas ≤ 0.3 / 0.8 mm — ≤ 0.5 / 0.4 mm |
| callo en consolidación sin línea | 3.0 / 3.2 | 0.9 / −0.1 | collar 1.2 / 2.5 mm — 3.6 / 1.5 mm, casi fuera de la imagen |
| callo en consolidación con línea | 6.2 / 3.7 | 4.5 / 4.9 | línea 0.18 / 0.14 mm — 0.28 / 0.29 mm |
| **fisis normal** (niño; de [pediatrico.md](pediatrico.md)) | — | **10.3 / 8.7** | frente al mismo niño sin fisis |
| fractura: fisura (referencia) | 4.1 / 3.8 | 2.0 / fuera de la imagen | grieta 0.14 / 0.11 mm — 0.18 / 0.06 mm |
| fractura: transversal (referencia) | 5.1 / 7.1 | fuera de la imagen / 2.7 | grieta 0.76 / 0.67 mm — 0.57 / 0.73 mm |

Resumen (n = 2 por caso y población; 20 pares de imitadores, 8 de fracturas):

- Los imitadores cambian la imagen **tanto como las fracturas reales**: adulto, imitadores 2.9-7.0 dB (media 4.8;
  5/10 ≥ 4 dB) frente a fracturas 3.8-7.1 dB (media 5.0); niño, imitadores −0.1-8.0 dB (media 3.7; 5/10 ≥ 4 dB),
  fisis normal 8.7-10.3 dB. Un detector no puede separarlos por «cuánto cambia la cortical»: tiene que aprender la
  forma (canal liso y oblicuo sin escalón ni hematoma, bulto fusiforme, espículas, collar con línea). Son negativos
  difíciles en el sentido pedido.
- El callo en consolidación **sin línea** cambia poco la imagen en la ROI (0.9-3.2 dB): el hueso inmaduro es poco
  ecogénico frente a la cortical que tiene debajo, y en el niño el sorteo lo deja casi fuera de la imagen (debe ir del
  lado de la diáfisis). Con la línea residual sube a 3.7-6.2 dB, como una fisura.
- Las dos fracturas de referencia del niño que salen «fuera de la imagen» son del sorteo de este benchmark
  (`random_fracture` con la anchura completa); el dataset vuelve a sortear una fractura que no cae bajo la sonda.
- Muestra pequeña, sin ruido, una anatomía por población: las cifras son una guía de orden de magnitud.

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

### Valores sin verificar

Diámetro del foramen (0.4-1.2 mm), su inclinación (45-70° respecto a la perpendicular a la cortical), alturas y
longitudes del callo (0.5-2 mm / 1-4 mm en 10-25 mm) y de las espículas de la inserción (0.3-1 mm) son órdenes de
magnitud estimados (los estudios de forámenes en hueso seco hablan de 0.5-1.5 mm; no se ha comprobado la fuente). El
hueso inmaduro del callo se modela como trabecular (igual que la reacción perióstica de las fracturas por estrés) y
el fibrocartílago de la línea residual como el cartílago epifisario (fluido); el tendón, como la fascia (colágeno
denso, fluido): el cartílago y el tendón del atlas tienen onda S de 400-500 m/s que la malla del ecógrafo no resuelve.

## Vista transversal

Tibia (pierna) de un adulto normal, sección generada con `cross_spec_from_limb` y recortada bajo la sonda
(`transverse_phantom`). Grietas radiales (`RingFracture`) a varios ángulos desde la vertical y fracturas internas.

| Caso | Δ (dB), n = 2 | Criterio final (`fracture_visible`) |
|---|---|---|
| grieta radial a 0° | 8.8 / 4.3 | visible |
| grieta radial a 30° | 5.6 / 4.4 | visible |
| grieta radial a 45° | 3.8 / 4.8 | visible |
| grieta radial a 60° | 2.4 / 3.2 | invisible |
| grieta radial a 75° | 0.9 / 1.1 | invisible |
| intracortical | 2.9 / 2.3 | invisible |
| contusión ósea | 0.4 / 0.5 | invisible |
| estrés perióstico (reacción 1.6 mm) | 4.9 | visible |
| estrés endóstico (reacción 1.5 mm) | 0.5 | invisible |

La grieta radial pierde contraste al alejarse de la vertical: la superficie del hueso en su salida se inclina y el eco
especular ya no vuelve a la sonda. Criterio: visible hasta 50° (`_MAX_RING_ANGLE`; la primera versión, con 60°,
coincidía en 13/16; con 50°, **15/16** coinciden con Δ ≥ 4 dB; falla una grieta a 45° de 3.8 dB). El sorteo de
`random_ring_fracture` pone las grietas a ±45°, así que todas las grietas radiales del dataset son visibles; las
internas siguen la misma regla que en el corte longitudinal. Muestra pequeña, sin ruido, una sola anatomía.

![Vista transversal de la pierna](../img/transversal_pierna.png)

![Vista transversal del antebrazo](../img/transversal_antebrazo.png)

*Fantoma recortado bajo la sonda, ecografía del gemelo sano y de una grieta radial a 20° (máscara en rojo).*
