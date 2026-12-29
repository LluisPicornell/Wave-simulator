# Propiedades de los tejidos frente a lo publicado

Las tablas de `wavesim.materials` vienen de recopilaciones clásicas (Gabriel, Duck, ICRU-44, IT'IS, Jacques) que en
buena parte se transcribieron sin tenerlas delante. Aquí se comparan con medidas leídas en artículos de acceso abierto.
Las tablas las escribe `PYTHONPATH=$PWD python benchmarks/propiedades.py`, y `tests/test_materials.py` comprueba que
ningún valor se salga de lo que difieren entre sí las medidas.

Además, la versión 5.0 de la base de datos de IT'IS y los espectros de [OMLC](https://omlc.org/spectra) se descargaron de sus
webs y se compararon con las tablas, tejido a tejido. Ninguno de los dos conjuntos de datos va en el repositorio (no se ha
comprobado su licencia): para repetirlo, se baja la v5.0 de la base de IT'IS de
https://itis.swiss/virtual-population/tissue-properties/downloads/database-v5-0 y se extrae el zip, y
`PYTHONPATH=$PWD python benchmarks/contraste_itis.py CARPETA` imprime la comparación entera. Los espectros de la luz
(`wavesim/materials/datos/espectros.npz`, 6.5 kB) los genera `benchmarks/espectros_omlc.py CARPETA` con los archivos de
OMLC (hemoglobina, agua de Hale, Pope y Segelstein, y grasa de van Veen), aclarados hasta un 3 %.

## Qué cambió al compararlas

- **Riñón**: la atenuación del ultrasonido era el doble de la medida (1.0 dB/cm a 1 MHz; ahora 0.51).
- **B/A** de hígado, riñón, corazón y encéfalo: hasta un 10 % de diferencia; ahora, los valores medidos.
- **Cristalino y humor vítreo**: velocidad, atenuación y propiedades térmicas de una revisión de tejidos del ojo.
- **Luz**: todos los tejidos compartían un índice de 1.4 y una anisotropía de 0.9. Ahora cada uno lleva los suyos.
- **Resonancia**: la sustancia gris, la blanca, el líquido cefalorraquídeo y el hígado tienen su propia
  susceptibilidad magnética, no la del agua.
- **Espectros de absorción de la luz**: las tablas de hemoglobina, agua y lípido estaban transcritas a mano y se
  apartaban de las de OMLC ([sección de abajo](#espectros-de-la-luz-frente-a-omlc)). Ahora son las de OMLC, y la
  melanina, la ley de Jacques de esa misma web (la anterior era un 25 % más baja a 500 nm). La absorción de los tejidos
  cambia, entre 405 y 1550 nm, una mediana de -4.5 % (a 405 nm) a +10 % (a 1550 nm), y en cada
  tejido entre -25 % (el hematoma a 1064 nm) y +20 % (la piel a 650 nm); a 800 nm casi nada, salvo la piel (+16 %, por
  la melanina). En el UV cambia hasta un 55 %.
- **Térmica del pulmón y la médula amarilla**: la v5.0 de IT'IS (agosto de 2025) cambió el riego del pulmón, que ahora
  cuenta el gasto cardíaco y la circulación pulmonar (5688 ml/min/kg; antes sólo la bronquial, 401), y la conductividad
  del pulmón inflado (0.18 W/m/K; antes 0.39). La médula amarilla, que se estimaba con los valores de la grasa, usa los
  de IT'IS: 0.19 W/m/K, 2065 J/kg/K y 30 ml/min/kg (un 9 a un 12 % por debajo de la grasa; un solo estudio).
- **Agua de los tejidos**, la que se lleva la ebullición: era una estimación a partir del calor específico y ahora es
  la medida de IT'IS (en masa). Cambia más en la grasa (0.30 a 0.24), el músculo (0.71 a 0.76), el páncreas (0.61 a 0.73),
  la médula amarilla (0.30 a 0.15), el hueso cortical (0 a 0.18), el diente (0 a 0.10) y el cristalino (0.55 a 0.66). El
  pulmón (0.69) es el 27.2 % del volumen que da IT'IS (Iyer et al. 2024) repartido sobre los 394 kg/m³ del pulmón inflado.
- **Diente y orina**: la atenuación del diente baja de 10 a 5.1 dB/(cm·MHz), que es la mezcla de un 70 % de dentina
  (4.4) y un 30 % de esmalte (6.8) con los valores de IT'IS, y el B/A de la orina sube de 5.5 a 6.1.

## Frente a la base de IT'IS v5.0

Hasgall et al., *IT'IS Database for thermal and electromagnetic parameters of biological tissues*, versión 5.0 del
21/08/2025 ([doi 10.13099/VIP21000-05-0](https://doi.org/10.13099/VIP21000-05-0)). Es la fuente de la que salen casi todas
las tablas térmicas y la densidad, y se comparó con ella el valor medio de cada tejido (hasta 29 tejidos de wavesim con
equivalente en la base; el estómago hace de pared digestiva y el cartílago, de callo blando; la médula roja, del edema
en lo térmico):

| Magnitud | Tejidos | Dentro de 1 % | de 2 % | de 5 % | de 10 % | Fuera de 10 % |
|---|---|---|---|---|---|---|
| Densidad | 28 | 25 | 26 | 27 | 28 | 0 |
| Velocidad del sonido | 28 | 20 | 21 | 24 | 28 | 0 |
| Atenuación a 1 MHz | 28 | 1 | 1 | 3 | 7 | 21, ver abajo |
| B/A | 10 | 4 | 5 | 8 | 10 | 0 |
| Conductividad térmica | 29 | 27 | 28 | 28 | 29 | 0 |
| Calor específico | 29 | 28 | 28 | 29 | 29 | 0 |
| Riego | 22 | 21 | 21 | 21 | 22 | 0 |
| Agua | 29 | 28 | 28 | 28 | 28 | 1 (el pulmón) |
| T1 a 1.5 T | 13 | 3 | 6 | 6 | 7 | 6, ver abajo |
| T2 a 1.5 T | 12 | 2 | 2 | 5 | 5 | 7 |
| T1 a 3 T | 12 | 3 | 4 | 6 | 9 | 3 |
| T2 a 3 T | 12 | 5 | 5 | 5 | 6 | 6 |

(No salen los tejidos que la base no tiene en cada magnitud: casi todos en B/A y varios en T1 y T2. En el agua, el
pulmón sale distinto porque IT'IS lo da en volumen.) Lo que queda por encima de un 2 % en la densidad, la acústica y la
térmica son diferencias de fuentes y no de transcripción: la velocidad de la médula amarilla (1450 aquí, 1372 allí, un
estudio), de la fascia (1650 y 1750; la de aquí es una estimación declarada) y del diente (4200 y 4566); la densidad
de la pared digestiva (1045 y 1088 del estómago) y de la bilis (1010 y 928 ± 99); el B/A del músculo, el hígado, el
riñón, el bazo y el corazón (de +2.4 a +6.6 % y -5.9 %); y el cristalino y el riego del músculo
(ver [abajo](#dónde-las-medidas-no-se-ponen-de-acuerdo)). Donde wavesim y IT'IS más se apartan es en la atenuación y
en la resonancia.

**Composición para los rayos X.** La base la da en fracciones de átomos; pasada a masa, la del diente, la orina y la
bilis coincide con la de wavesim a una décima de punto por elemento, y el coeficiente de atenuación másico a menos de un
0.2 %. El cristalino de wavesim lleva el doble de azufre (0.3 % de la masa frente a 0.15), fósforo, sodio y cloro (0.1
frente a 0.05) que el de IT'IS, y el tiroides, un 0.1 % de potasio que IT'IS no pone. Con la composición de IT'IS el
coeficiente de atenuación másico baja un 2.0 % (cristalino) y un 1.3 % (tiroides) a 20 keV, un 1.2 % y un 0.8 % a 30 keV
y menos de un 0.2 % desde 60 keV.

## Dónde las medidas no se ponen de acuerdo

- **Atenuación en la piel**: 1.1 dB/cm a 1 MHz en Fernandes et al.; aquí 1.8. Depende mucho de la zona y de la hidratación.
- **Músculo en resonancia**: a 3 T se publica un T1 de 898 ms (de Bazelaire), 1412 (Stanisz, ex vivo) y 1420 (Gold, el
  que se usa), y un T2 de 29, 50 y 32 ms.
- **Cortical**: la velocidad de esta tabla (3500 m/s) es la media entre la axial y la radial; Fernandes et al. miden 3194
  sin decir la dirección. Con `anisotropic_bone` son 4024 y 3221.
- **Cristalino en microondas**: el de aquí es la corteza (permitividad 49.0 a 297 MHz); PMC10624254 usa 38.4, que parece el
  núcleo.
- **Atenuación frente a IT'IS**: IT'IS sale por debajo en el músculo (0.62 dB/cm a 1 MHz; aquí 1.09 y Fernandes et al.
  1.15), la grasa (0.38 y 0.6), el hueso trabecular (4.1 y 15), el cartílago (0.04; aquí 5.0 y Fernandes et al. 4.3), la
  sustancia gris (0.10; aquí 0.6 y Fernandes et al. 0.85) y el cristalino (0.058 y 1.38 de PMC10334839), y en el pulmón
  (20 y 41 de Duck). No se cambian: aquí se siguen las medidas ex vivo de Fernandes et al. y las de Duck, y no se ha
  promediado con IT'IS.
- **Resonancia frente a IT'IS**: el T1 del músculo es un 15 % mayor aquí a 1.5 y 3 T (1130 y 1420 ms; 981 y 1233 en
  IT'IS); el del hígado a 1.5 T, un 11 % menor (586 y 46 ms de T1 y T2; 662 y 57); el T1 de las sustancias gris y blanca
  a 3 T, un 27 y un 25 % mayor (las de Stanisz et al., 1820 y 1084 ms; la media de IT'IS es 1433 y 867); el T2 de la
  sangre a 1.5 T, 290 ms frente a 172, y los de la médula amarilla, 55 y 60 ms frente a 165 y 133 (un solo estudio).
  IT'IS promedia entre 3 y 8 estudios en el músculo, el hígado y las sustancias gris y blanca, que no se ponen de
  acuerdo entre sí; no se cambian.
- **Térmica del cristalino y riego del músculo**: 0.40 W/m/K y 3000 J/kg/K aquí (PMC10334839) y 0.433 y 3133 en IT'IS; riego
  de 39 aquí y 36.7 en IT'IS.
- **Velocidad en los tejidos sin medida**: IT'IS pone 1500 m/s por defecto en la bilis, el tiroides, el estómago y la
  sustancia gris. Aquí 1589, 1570, 1550 y 1540 (Fernandes et al. miden 1562 en la sustancia gris).
- **Susceptibilidad de los órganos del abdomen**: 0.07-0.18 ppm con un error de 0.05-0.18. No se distingue del músculo.
  En el riñón, 17 adultos sanos dan 0.04 ± 0.07 ppm el derecho y −0.06 ± 0.19 el izquierdo
  ([PMC8492554](https://pmc.ncbi.nlm.nih.gov/articles/PMC8492554/)), así que se queda como el agua.

## Qué sigue sin contrastar

- Acústica: la velocidad de la bilis y del tiroides (IT'IS no tiene medida), el B/A del pulmón, el páncreas, el diente,
  el nervio y el tiroides (tampoco), y la atenuación del pulmón y del cristalino, que se aparta de IT'IS por un factor 2
  y 24.
- Térmica del diente, la orina, la bilis y el nervio: sólo hay un estudio (IT'IS).
- Absorción de la luz: la de la hemoglobina, el agua y el lípido es la de OMLC, pero el lípido de 1100 a 2000 nm son
  puntos aproximados (OMLC no llega); el UV de la sangre y los tejidos, y la melanina (su concentración varía diez veces
  de una persona a otra). La dispersión (a, b) y la composición de cada tejido son representativas, y entre personas y
  estudios varían un factor de dos.
- Resonancia: IT'IS no tiene T1 ni T2 de la piel, la grasa, el hueso, la fascia, el pulmón, el riñón, la pared del
  tubo digestivo, el cristalino, el humor vítreo ni la bilis, así que siguen con los valores representativos (también el
  edema y el hematoma, que dependen de cuánto hace que se produjeron).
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

## Espectros de la luz frente a OMLC

Las tablas de absorción de la hemoglobina, el agua y el lípido estaban transcritas a mano, para unas pocas longitudes de
onda. Se compararon con las de [OMLC](https://omlc.org/spectra): el coeficiente de extinción de HbO2 y Hb de S. Prahl
(250 a 1000 nm cada 2 nm), el agua de Hale y Querry (por debajo de 380 nm), Pope y Fry (380 a 700) y Segelstein (por encima,
hasta 300 µm) y la grasa de van Veen et al. (429 a 1098 nm). Error de las tablas anteriores frente a ellas (mediana y
máximo sobre todos los puntos de la banda):

| Espectro | Banda (nm) | Antes | Ahora |
|---|---|---|---|
| HbO2 | 250-400 | 24 %, máx. 46 % | 0 |
| HbO2 | 400-600 | 3.5 %, máx. 18 % | 0 |
| HbO2 | 600-700 | 11 %, máx. 23 % | 0 |
| Hb | 250-400 | 16 %, máx. 55 % | 0 |
| Hb | 400-600 | 1.9 %, máx. 57 % (en 454 nm) | 0 |
| Hb | 700-1000 | 5.6 %, máx. 107 % (en 1000 nm) | 0 |
| Agua | 200-380 | 46 %, máx. 87 % | 0.5 % máx. |
| Agua | 380-700 | 9.4 %, máx. 69 % | 2.6 % máx. |
| Agua | 700-1400 | 4 a 10 %, máx. 58 % | 2.9 % máx. |
| Agua | 1400-3000 | 8 a 28 %, máx. 112 % | 2.9 % máx. |
| Agua | 3000-300000 | 7 a 24 %, máx. 176 % | 3.0 % máx. |
| Lípido | 429-700 | 22 %, máx. 50 % | 3.0 % máx. |
| Lípido | 700-1000 | 38 a 97 %, máx. 350 % | 3.0 % máx. |
| Lípido | 1000-1100 | 42 %, máx. 122 % | 3.0 % máx. |

Ahora la hemoglobina es la tabla entera (376 puntos), y el agua y el lípido, una versión aclarada (192 y 71 puntos) de la de
OMLC cuya interpolación logarítmica no se aparta más de un 3 % de ninguno de los puntos originales (`tests/test_materials.py`
comprueba valores de las tres a longitudes de onda que ellas tabulan). Dos reservas: por debajo de 380 nm el agua de Hale y
Querry absorbe unas 9 veces más que la de Pope y Fry en 380 nm, y por encima de 1100 nm OMLC no tiene lípido (se quedan los
puntos aproximados de antes); ninguna de las dos cambia el resultado, porque ahí absorben otras moléculas.

## Impedancia de contacto de los electrodos

[PMC5249181](https://pmc.ncbi.nlm.nih.gov/articles/PMC5249181/) mide electrodos de 1 cm² sobre la piel: unos 100 kΩ por
debajo de 1 kHz, 500 Ω a 10 kHz y 100 Ω a 1 MHz. Por área son 0.05 Ω·m² a 10 kHz y 0.01 a partir de 100 kHz, del orden de
los 0.003-0.03 Ω·m² con los que se probó la [impedancia](eit.md).

## Tablas

### Densidad (kg/m³)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `lung` | 394 | 394 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `spleen` | 1089 | 1089 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `pancreas` | 1087 | 1086 | +0.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `tooth` | 2180 | 2180 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `urine` | 1024 | 1024 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 1075 | 1075 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `bile` | 1010 | 928 | +8.8 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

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
| `lung` | 949 | 949.3 | -0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `spleen` | 1567 | 1568 | -0.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `pancreas` | 1591 | 1591 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `urine` | 1552 | 1538 | +0.9 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 1630 | 1630 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `tooth` | 4200 | 4566 | -8.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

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
| `spleen` | 0.4 | 0.3798 | +5.3 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `pancreas` | 0.9 | 0.8295 | +8.5 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 1 | 1.15 | -13.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `urine` | 0.0022 | 0.006132 | -64.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `bile` | 0.03 | 0.02215 | +35.4 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `tooth` | 5.1 | 5.598 | -8.9 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gland` | 0.6 | 1.346 | -55.4 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

### No linealidad B/A

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `liver` | 7.5 | 7.465 | +0.5 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `kidney` | 7 | 7.045 | -0.6 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `cartilage` | 8.1 | 8.118 | -0.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `gray_matter` | 7.2 | 7.216 | -0.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `white_matter` | 7.5 | 7.476 | +0.3 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `heart` | 7.2 | 7.188 | +0.2 % | [PMC12467887](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467887/) |
| `spleen` | 7.8 | 7.617 | +2.4 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `urine` | 6.1 | 6.14 | -0.7 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `bile` | 6.1 | 6 | +1.7 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `liver` | 7.5 | 7.282 | +3.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `heart` | 7.2 | 6.756 | +6.6 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `kidney` | 7 | 7.436 | -5.9 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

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
| `blood` | 1441 | 1415 | +1.8 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `heart` | 1030 | 1026 | +0.4 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 745 | 709 | +5.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cartilage` | 1066 | 1046 | +1.9 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

### T2 a 1.5 T (ms)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `liver` | 46 | 46 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `spleen` | 79 | 79 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `kidney` | 86 | 86 | +0.0 % | [PMC7567885](https://pmc.ncbi.nlm.nih.gov/articles/PMC7567885/) |
| `muscle` | 35 | 44 | -20.5 % | [PMC3958261](https://pmc.ncbi.nlm.nih.gov/articles/PMC3958261/) |
| `heart` | 40 | 42 | -4.8 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 74 | 77 | -3.9 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cartilage` | 42 | 37.34 | +12.5 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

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
| `blood` | 1932 | 1954 | -1.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `heart` | 1471 | 1355 | +8.6 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 993 | 1083 | -8.3 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cartilage` | 1240 | 1201 | +3.2 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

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
| `heart` | 47 | 47 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 78 | 78 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cartilage` | 37 | 44.02 | -15.9 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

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
| `skin` | 106 | 106.4 | -0.4 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `fat` | 33 | 32.71 | +0.9 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `blood` | 1e+04 | 1e+04 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cortical_bone` | 10 | 10 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `trabecular_bone` | 30 | 30 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `marrow` | 30 | 30 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `edema` | 135 | 135 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `fascia` | 29 | 29 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `soft_callus` | 35 | 35 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `lung` | 5688 | 5688 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `liver` | 860 | 860.5 | -0.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `kidney` | 3795 | 3795 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `spleen` | 1557 | 1557 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `pancreas` | 767 | 767.5 | -0.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `heart` | 1026 | 1026 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gut_wall` | 460 | 460.3 | -0.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gray_matter` | 763 | 763.7 | -0.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `white_matter` | 213 | 212.3 | +0.3 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `csf` | 0 | 0 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cartilage` | 35 | 35 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `tooth` | 0 | 0 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `vitreous` | 0 | 0 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `urine` | 0 | 0 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `bile` | 0 | 0 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gland` | 5624 | 5624 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 160 | 160.3 | -0.2 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

### Conductividad térmica (W/m/K)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `vitreous` | 0.59 | 0.6 | -1.7 % | [PMC10334839](https://pmc.ncbi.nlm.nih.gov/articles/PMC10334839/) |
| `lens` | 0.4 | 0.4 | +0.0 % | [PMC10334839](https://pmc.ncbi.nlm.nih.gov/articles/PMC10334839/) |
| `skin` | 0.37 | 0.3722 | -0.6 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `fat` | 0.21 | 0.2114 | -0.7 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `muscle` | 0.49 | 0.495 | -1.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `blood` | 0.52 | 0.5169 | +0.6 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cortical_bone` | 0.32 | 0.32 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `trabecular_bone` | 0.31 | 0.3125 | -0.8 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `marrow` | 0.19 | 0.1921 | -1.1 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `edema` | 0.28 | 0.279 | +0.4 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `fascia` | 0.47 | 0.469 | +0.2 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `soft_callus` | 0.49 | 0.487 | +0.6 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `lung` | 0.18 | 0.1795 | +0.3 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `liver` | 0.52 | 0.5191 | +0.2 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `kidney` | 0.53 | 0.5346 | -0.9 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `spleen` | 0.53 | 0.5343 | -0.8 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `pancreas` | 0.51 | 0.5119 | -0.4 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `heart` | 0.56 | 0.5576 | +0.4 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gut_wall` | 0.53 | 0.5252 | +0.9 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gray_matter` | 0.55 | 0.547 | +0.5 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `white_matter` | 0.48 | 0.481 | -0.2 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `csf` | 0.57 | 0.5733 | -0.6 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cartilage` | 0.49 | 0.487 | +0.6 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `tooth` | 0.59 | 0.59 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `vitreous` | 0.59 | 0.5946 | -0.8 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `urine` | 0.56 | 0.56 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `bile` | 0.58 | 0.5833 | -0.6 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gland` | 0.52 | 0.5185 | +0.3 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 0.49 | 0.49 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

### Calor específico (J/kg/K)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `skin` | 3391 | 3390 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `fat` | 2348 | 2348 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `muscle` | 3421 | 3421 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `blood` | 3617 | 3617 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cortical_bone` | 1313 | 1313 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `trabecular_bone` | 2274 | 2274 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `marrow` | 2065 | 2065 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `edema` | 2666 | 2666 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `fascia` | 3432 | 3432 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `soft_callus` | 3568 | 3568 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `lung` | 3886 | 3886 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `liver` | 3540 | 3540 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `kidney` | 3763 | 3763 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `spleen` | 3596 | 3596 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `pancreas` | 3164 | 3164 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `heart` | 3686 | 3686 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gut_wall` | 3690 | 3690 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gray_matter` | 3696 | 3696 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `white_matter` | 3583 | 3583 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `csf` | 4096 | 4096 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cartilage` | 3568 | 3568 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `tooth` | 1255 | 1255 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `vitreous` | 4047 | 4047 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `urine` | 4178 | 4178 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `bile` | 4037 | 4037 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gland` | 3609 | 3609 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 3613 | 3613 | +0.0 % | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

### Agua (fracción de la masa)

| Tejido | wavesim | Publicado | Diferencia | Fuente |
|---|---|---|---|---|
| `skin` | 0.652 | 0.6519 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `fat` | 0.244 | 0.2441 | -0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `muscle` | 0.762 | 0.7621 | -0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `blood` | 0.804 | 0.8043 | -0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cortical_bone` | 0.176 | 0.1762 | -0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `trabecular_bone` | 0.407 | 0.4075 | -0.001 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `marrow` | 0.153 | 0.153 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `edema` | 0.408 | 0.408 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `fascia` | 0.601 | 0.6012 | -0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `soft_callus` | 0.718 | 0.7177 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `liver` | 0.763 | 0.7633 | -0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `kidney` | 0.817 | 0.8173 | -0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `spleen` | 0.793 | 0.7934 | -0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `pancreas` | 0.732 | 0.7318 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `heart` | 0.795 | 0.7947 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gut_wall` | 0.785 | 0.7854 | -0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gray_matter` | 0.816 | 0.8155 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `white_matter` | 0.695 | 0.6949 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `csf` | 0.994 | 0.9937 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `cartilage` | 0.718 | 0.7177 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `tooth` | 0.099 | 0.09892 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `vitreous` | 0.989 | 0.9889 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `urine` | 0.963 | 0.963 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `bile` | 0.89 | 0.8895 | +0.001 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `gland` | 0.764 | 0.7636 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |
| `nerve` | 0.78 | 0.78 | +0.000 | [IT'IS 5.0](https://doi.org/10.13099/VIP21000-05-0) |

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
