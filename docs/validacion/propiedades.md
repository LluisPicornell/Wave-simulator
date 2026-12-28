# Propiedades de los tejidos frente a lo publicado

Las tablas de `wavesim.materials` vienen de recopilaciones clásicas (Gabriel, Duck, ICRU-44, IT'IS, Jacques) que en
buena parte se transcribieron sin tenerlas delante. Aquí se comparan con medidas leídas en artículos de acceso abierto.
Las tablas las escribe `PYTHONPATH=$PWD python benchmarks/propiedades.py`, y `tests/test_materials.py` comprueba que
ningún valor se salga de lo que difieren entre sí las medidas.

## Qué cambió al compararlas

- **Riñón**: la atenuación del ultrasonido era el doble de la medida (1.0 dB/cm a 1 MHz; ahora 0.51).
- **B/A** de hígado, riñón, corazón y encéfalo: hasta un 10 % de diferencia; ahora, los valores medidos.
- **Cristalino y humor vítreo**: velocidad, atenuación y propiedades térmicas de una revisión de tejidos del ojo.
- **Luz**: todos los tejidos compartían un índice de 1.4 y una anisotropía de 0.9. Ahora cada uno lleva los suyos.
- **Resonancia**: la sustancia gris, la blanca, el líquido cefalorraquídeo y el hígado tienen su propia
  susceptibilidad magnética, no la del agua.

## Dónde las medidas no se ponen de acuerdo

- **Atenuación en la piel**: 1.1 dB/cm a 1 MHz en Fernandes et al.; aquí 1.8. Depende mucho de la zona y de la hidratación.
- **Músculo en resonancia**: a 3 T se publica un T1 de 898 ms (de Bazelaire), 1412 (Stanisz, ex vivo) y 1420 (Gold, el
  que se usa), y un T2 de 29, 50 y 32 ms.
- **Cortical**: la velocidad de esta tabla (3500 m/s) es la media entre la axial y la radial; Fernandes et al. miden 3194
  sin decir la dirección. Con `anisotropic_bone` son 4024 y 3221.
- **Cristalino en microondas**: el de aquí es la corteza (permitividad 49.0 a 297 MHz); PMC10624254 usa 38.4, que parece el
  núcleo.
- **Susceptibilidad de los órganos del abdomen**: 0.07-0.18 ppm con un error de 0.05-0.18. No se distingue del músculo.
  En el riñón, 17 adultos sanos dan 0.04 ± 0.07 ppm el derecho y −0.06 ± 0.19 el izquierdo
  ([PMC8492554](https://pmc.ncbi.nlm.nih.gov/articles/PMC8492554/)), así que se queda como el agua.

## Qué sigue sin contrastar

- Acústica de pulmón, bazo, páncreas, diente, orina, bilis y nervio.
- Térmica de diente, orina, bilis y tiroides (salvo su riego).
- Composición de diente, cristalino, orina, bilis y tiroides para los rayos X.
- Absorción y dispersión de la luz: salen de la composición de cada tejido, y entre personas y estudios varían un factor
  de dos.
- Las estimaciones declaradas: fascia, periostio, callo, hematoma, edema y contenido digestivo.
- Difusión: sólo se han contrastado siete tejidos (tabla al final); los demás `adc` son estimaciones.

### Difusión más allá de un ADC

Lo usa `modelo_difusion: completo` de la resonancia (`ivim`, `kurtosis` y `along` en `materials/mri.py`). La
difusividad del tejido se deduce de modo que el ADC entre 0 y 1000 siga siendo el de la tabla de arriba.

| Tejido | Sangre `f` | `D*` (1e-3 mm²/s) | Curtosis | Fuente |
|---|---|---|---|---|
| `muscle` en reposo | 6 % | 20 | | [PMC8841570](https://pmc.ncbi.nlm.nih.gov/articles/PMC8841570/) |
| `liver` | 27 % | 105 | | Barbieri et al. |
| `kidney` | 30 % | 52 | | Barbieri et al., media de corteza y médula |
| `spleen` | 13 % | 70 | | Barbieri et al. |
| `pancreas` | 26 % | 78 | | Barbieri et al. |
| `gray_matter` | 4.7 % | 17 | 0.7 | [PMC7553810](https://pmc.ncbi.nlm.nih.gov/articles/PMC7553810/), [PMC3596978](https://pmc.ncbi.nlm.nih.gov/articles/PMC3596978/) |
| `white_matter` | 4.5 % | 15 | 1.05 | [PMC7553810](https://pmc.ncbi.nlm.nih.gov/articles/PMC7553810/), [PMC3596978](https://pmc.ncbi.nlm.nih.gov/articles/PMC3596978/) |

Barbieri et al., Magn Reson Med (2019), [arXiv:1903.00095](https://arxiv.org/abs/1903.00095): los valores del abdomen
están leídos de la gráfica de su figura 3 (1.5 T), así que son aproximados. La curtosis de la sustancia gris es la de
los núcleos profundos; la de la corteza no viene en esa tabla.

En el músculo, los tres autovalores del tensor en la pantorrilla en reposo
([PMC6424658](https://pmc.ncbi.nlm.nih.gov/articles/PMC6424658/)) dan que a lo largo de las fibras difunde 1.29 veces
la media (`along`), y a través de ellas 0.855.

## Impedancia de contacto de los electrodos

[PMC5249181](https://pmc.ncbi.nlm.nih.gov/articles/PMC5249181/) mide electrodos de 1 cm² sobre la piel: unos 100 kΩ por
debajo de 1 kHz, 500 Ω a 10 kHz y 100 Ω a 1 MHz. Por área son 0.05 Ω·m² a 10 kHz y 0.01 a partir de 100 kHz, del orden de
los 0.003-0.03 Ω·m² con los que se probó la [impedancia](eit.md).

## Tablas

### Velocidad del sonido (m/s)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `skin` | 1615 | 1655 | -2.4 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `fat` | 1450 | 1462 | -0.8 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `muscle` | 1580 | 1562 | +1.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `cortical_bone` | 3500 | 3194 | +9.6 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `liver` | 1586 | 1540 | +3.0 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `liver` | 1586 | 1586 | +0.0 % | [PMC12862921](https://pmc.ncbi.nlm.nih.gov/articles/PMC12862921/) |
| `heart` | 1561 | 1586 | -1.6 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `kidney` | 1554 | 1557 | -0.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `cartilage` | 1640 | 1651 | -0.7 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `gray_matter` | 1540 | 1562 | -1.4 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `white_matter` | 1552 | 1538 | +0.9 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `vitreous` | 1532 | 1532 | +0.0 % | [PMC10334839](https://pmc.ncbi.nlm.nih.gov/articles/PMC10334839/) |
| `lens` | 1637 | 1637 | +0.0 % | [PMC10334839](https://pmc.ncbi.nlm.nih.gov/articles/PMC10334839/) |

### Atenuación del ultrasonido a 1 MHz (dB/cm)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `skin` | 1.8 | 1.096 | +64.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `fat` | 0.6 | 0.726 | -17.4 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `muscle` | 1.09 | 1.15 | -5.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `cortical_bone` | 5 | 6.779 | -26.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `liver` | 0.5 | 0.592 | -15.5 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `heart` | 0.52 | 0.549 | -5.3 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `kidney` | 0.51 | 0.512 | -0.4 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `cartilage` | 5 | 4.336 | +15.3 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `gray_matter` | 0.6 | 0.851 | -29.5 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `white_matter` | 0.85 | 0.886 | -4.1 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `lens` | 1.38 | 1.38 | +0.0 % | [PMC10334839](https://pmc.ncbi.nlm.nih.gov/articles/PMC10334839/) |

### No linealidad B/A

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `liver` | 7.5 | 7.465 | +0.5 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `kidney` | 7 | 7.045 | -0.6 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `cartilage` | 8.1 | 8.118 | -0.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `gray_matter` | 7.2 | 7.216 | -0.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `white_matter` | 7.5 | 7.476 | +0.3 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `heart` | 7.2 | 7.188 | +0.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |

### Índice de refracción

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `skin` | 1.4 | 1.42 | -0.020 | [PMC12322598](https://pmc.ncbi.nlm.nih.gov/articles/PMC12322598/) |
| `fat` | 1.444 | 1.44 | +0.004 | [PMC9824266](https://pmc.ncbi.nlm.nih.gov/articles/PMC9824266/) |
| `muscle` | 1.377 | 1.37 | +0.006 | [PMC9824266](https://pmc.ncbi.nlm.nih.gov/articles/PMC9824266/) |
| `liver` | 1.388 | 1.378 | +0.010 | [PMC4906272](https://pmc.ncbi.nlm.nih.gov/articles/PMC4906272/) |
| `blood` | 1.36 | 1.36 | +0.000 | [PMC7443711](https://pmc.ncbi.nlm.nih.gov/articles/PMC7443711/) |
| `cortical_bone` | 1.56 | 1.56 | +0.000 | [PMC11563932](https://pmc.ncbi.nlm.nih.gov/articles/PMC11563932/) |
| `lung` | 1.36 | 1.36 | +0.000 | [PMC11563932](https://pmc.ncbi.nlm.nih.gov/articles/PMC11563932/) |

### Anisotropía g

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `muscle` | 0.93 | 0.93 | +0.000 | [PMC9847892](https://pmc.ncbi.nlm.nih.gov/articles/PMC9847892/) |
| `blood` | 0.98 | 0.98 | +0.000 | [PMC12322598](https://pmc.ncbi.nlm.nih.gov/articles/PMC12322598/) |
| `cortical_bone` | 0.92 | 0.92 | +0.000 | [PMC9824266](https://pmc.ncbi.nlm.nih.gov/articles/PMC9824266/) |
| `white_matter` | 0.85 | 0.85 | +0.000 | [PMC9270691](https://pmc.ncbi.nlm.nih.gov/articles/PMC9270691/) |

### T1 a 1.5 T (ms)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `liver` | 586 | 586 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `spleen` | 1057 | 1057 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `kidney` | 1189 | 1189 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `muscle` | 1130 | 1008 | +12.1 % | [PMC3958261](https://pmc.ncbi.nlm.nih.gov/articles/PMC3958261/) |

### T2 a 1.5 T (ms)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `liver` | 46 | 46 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `spleen` | 79 | 79 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `kidney` | 86 | 86 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `muscle` | 35 | 44 | -20.5 % | [PMC3958261](https://pmc.ncbi.nlm.nih.gov/articles/PMC3958261/) |

### T1 a 3 T (ms)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `liver` | 809 | 809 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `spleen` | 1328 | 1328 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `kidney` | 1344 | 1343 | +0.1 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `muscle` | 1420 | 1412 | +0.6 % | [PMC3958261](https://pmc.ncbi.nlm.nih.gov/articles/PMC3958261/) |
| `blood` | 1932 | 1932 | +0.0 % | [PMC9097953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9097953/) |
| `cartilage` | 1240 | 1240 | +0.0 % | [PMC9097953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9097953/) |
| `cortical_bone` | 250 | 223 | +12.1 % | [PMC9097953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9097953/) |
| `pancreas` | 725 | 725 | +0.0 % | [PMC9097953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9097953/) |
| `gland` | 1597 | 1597 | +0.0 % | [PMC9097953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9097953/) |

### T2 a 3 T (ms)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `liver` | 34 | 34 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `spleen` | 61 | 61 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `kidney` | 78 | 78 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `muscle` | 32 | 50 | -36.0 % | [PMC3958261](https://pmc.ncbi.nlm.nih.gov/articles/PMC3958261/) |
| `blood` | 275 | 275 | +0.0 % | [PMC9097953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9097953/) |
| `cartilage` | 37 | 36.9 | +0.3 % | [PMC9097953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9097953/) |
| `pancreas` | 43 | 43 | +0.0 % | [PMC9097953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9097953/) |
| `gland` | 74 | 74 | +0.0 % | [PMC9097953](https://pmc.ncbi.nlm.nih.gov/articles/PMC9097953/) |

### Susceptibilidad respecto al agua (ppm)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `gray_matter` | 0.02 | 0.02 | -0.000 | [PMC8048665](https://pmc.ncbi.nlm.nih.gov/articles/PMC8048665/) |
| `white_matter` | -0.03 | -0.03 | +0.000 | [PMC8048665](https://pmc.ncbi.nlm.nih.gov/articles/PMC8048665/) |
| `csf` | 0.019 | 0.019 | +0.000 | [PMC8048665](https://pmc.ncbi.nlm.nih.gov/articles/PMC8048665/) |
| `blood` | 0.1819 | 0.19 | -0.008 | [PMC8048665](https://pmc.ncbi.nlm.nih.gov/articles/PMC8048665/) |
| `cortical_bone` | -2.25 | -2.1 | -0.150 | [PMC8048665](https://pmc.ncbi.nlm.nih.gov/articles/PMC8048665/) |
| `fat` | 0.5795 | 0.65 | -0.071 | [PMC10952412](https://pmc.ncbi.nlm.nih.gov/articles/PMC10952412/) |
| `liver` | 0.2183 | 0.2 | +0.018 | [PMC10952412](https://pmc.ncbi.nlm.nih.gov/articles/PMC10952412/) |

### Permitividad a 297 MHz

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `bile` | 74.97 | 74.97 | +0.0 % | [PMC10624254](https://pmc.ncbi.nlm.nih.gov/articles/PMC10624254/) |
| `vitreous` | 69.02 | 69.02 | -0.0 % | [PMC10624254](https://pmc.ncbi.nlm.nih.gov/articles/PMC10624254/) |
| `nerve` | 36.97 | 37 | -0.1 % | [PMC10624254](https://pmc.ncbi.nlm.nih.gov/articles/PMC10624254/) |

### Riego (ml/min/kg)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `gland` | 5624 | 5616 | +0.1 % | [PMC10624254](https://pmc.ncbi.nlm.nih.gov/articles/PMC10624254/) |

### Conductividad térmica (W/m/K)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `vitreous` | 0.59 | 0.6 | -1.7 % | [PMC10334839](https://pmc.ncbi.nlm.nih.gov/articles/PMC10334839/) |
| `lens` | 0.4 | 0.4 | +0.0 % | [PMC10334839](https://pmc.ncbi.nlm.nih.gov/articles/PMC10334839/) |

### Coeficiente de difusión aparente (1e-3 mm²/s)

Es el `adc` de `wavesim/materials/mri.py`, a la temperatura del cuerpo, y lo usan la secuencia DWI y el mapa de ADC
([difusión](rm.md#h-difusión)).

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `liver` | 1.28 | 1.28 | +0.0 % | [PMC4731347](https://pmc.ncbi.nlm.nih.gov/articles/PMC4731347/) |
| `kidney` | 1.94 | 1.94 | +0.0 % | [PMC4731347](https://pmc.ncbi.nlm.nih.gov/articles/PMC4731347/) |
| `pancreas` | 1.60 | 1.60 | +0.0 % | [PMC4731347](https://pmc.ncbi.nlm.nih.gov/articles/PMC4731347/) |
| `spleen` | 0.85 | 0.85 | +0.0 % | [PMC4731347](https://pmc.ncbi.nlm.nih.gov/articles/PMC4731347/) |
| `white_matter` | 0.70 | 0.70 | +0.0 % | [AJNR 23:1586](https://www.ajnr.org/content/23/9/1586) |
| `gray_matter` | 0.85 | 0.75-0.89 | dentro | [AJNR 23:1586](https://www.ajnr.org/content/23/9/1586) |
| `csf` | 3.20 | 3.36 | -4.8 % | [AJNR 23:1586](https://www.ajnr.org/content/23/9/1586) |

La revisión de [PMC4731347](https://pmc.ncbi.nlm.nih.gov/articles/PMC4731347/) reúne los ADC publicados de órganos sanos
fuera del cráneo; de ahí salen hígado, riñón, páncreas y bazo. Los del cerebro son los de Helenius et al. (AJNR 23:1586,
2002), que mide 0.89 en la sustancia gris cortical, 0.75 en la profunda y 3.36 en el líquido de los ventrículos; se usa
0.85 para `gray_matter`, entre las dos materias grises, y 3.20 para `csf`, entre ese 3.36 y el 3.0 del agua libre a 37 °C.
El músculo (1.40) se apoya en el margen de 1.3-1.5 que se publica para el esquelético en reposo, y el resto de tejidos son
estimaciones: hueso cortical y diente casi no difunden (0.10), la grasa y la médula poco (0.25-0.30), el edema y la sangre
se acercan al agua (1.6-1.7) y los líquidos libres (orina, humor vítreo) van con el agua.
