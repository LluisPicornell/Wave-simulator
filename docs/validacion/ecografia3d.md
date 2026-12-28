# Ecografía en volumen

`wavesim/ultrasound/matrix.py`, y `ecografia_3d` en el lenguaje. Una sonda matricial, con los elementos en cuadrícula, se
apoya en la piel de un `cuerpo_3d` o de un tramo de extremidad, emite una onda que ilumina todo el volumen y reconstruye
la imagen en tres dimensiones. La propagación es la elástica completa de [elastico3d](elastico3d.md): ondas
longitudinales y transversales, atenuación y ecos múltiples.

- **Emisión.** Ondas planas, rectas o inclinadas; una divergente que abre una pirámide; haces con foco, o apertura
  sintética, en la que se emite desde varios puntos de la sonda, uno tras otro. Con varias se suman las imágenes complejas
  (Provost et al., Phys Med Biol 59:L1, 2014). Cada emisión es una simulación. Un haz con foco sólo da imagen en el doble
  cono que ilumina, y junto al foco se cuenta con que su frente pasa casi plano, como en un haz gaussiano.
- **Sonda.** Los elementos empujan como un pistón y escuchan la presión media de su superficie. No oyen mientras emiten.
- **Imagen.** Retardar y sumar (`das`), con factor de coherencia (`cf`) o multiplicando por parejas (`dmas`). Cada vóxel
  usa un cuadrado de elementos de lado z/1.5, con ventana de Hann. Como en un ecógrafo, la profundidad sale de suponer
  1540 m/s en todas partes; los contornos y los tejidos se enseñan ya llevados a esa profundidad aparente.
- **Moteado.** La densidad de cada celda se mueve al azar según el tejido, con un nivel que no depende de la malla y que
  crece con la frecuencia como el del tejido real.

Las pruebas están en `tests/test_ecografia3d.py` y `tests/test_lang_ecografia3d.py`.

## Un punto en agua

A 11 mm de una sonda de 32 × 24 elementos a 1.5 MHz (`benchmarks/ecografia3d_validation.py --parte punto`). El punto ideal
son los mismos retardos sobre ecos calculados con la distancia exacta. Anchuras a −6 dB de amplitud:

| Emisión | Formador | Error de posición (mm) | Anchura en x, y, z (mm) | De un punto ideal (mm) |
|---|---|---|---|---|
| plana | das | 0.00 | 2.86 / 2.86 / 0.84 | 2.76 / 2.76 / 0.79 |
| plana | cf | 0.00 | 1.23 / 1.20 / 0.84 | 1.18 / 1.15 / 0.78 |
| plana | dmas | 0.00 | 2.06 / 2.06 / 0.84 | 1.98 / 1.98 / 0.78 |
| plana a 15° | das | 0.00 | 2.63 / 2.87 / 0.87 | 2.54 / 2.75 / 0.80 |
| cinco planas (0, ±8°) | das | 0.00 | 2.32 / 2.33 / 0.83 | 2.26 / 2.26 / 0.79 |
| divergente desde 12 mm | das | 0.05 | 2.88 / 2.88 / 0.80 | 2.76 / 2.76 / 0.79 |
| con foco en el punto | das | 0.05 | 0.65 / 0.95 / 0.83 | 0.65 / 0.95 / 0.79 |
| con foco 3 mm más hondo | das | 0.05 | 2.55 / 2.42 / 0.81 | 2.53 / 2.41 / 0.83 |
| sintética, 4 × 4 | das | 0.05 | 0.99 / 1.16 / 0.84 | 0.85 / 1.09 / 0.82 |

De lado, hasta un 4 % más ancho que el ideal, salvo la sintética, que lo es un 6-16 %; en profundidad, entre un 2 % menos y
un 9 % más. Un haz con foco es el más fino, pero sólo en su foco: 3 mm antes ya es casi como una onda plana. La sintética
da una mancha 2.5-3 veces más estrecha que la onda plana sin tener que elegir una profundidad, con 16 simulaciones.

## Nivel del moteado

Una celda distinta dispersa lo que dice la aproximación de Born, menos lo que promedia la malla entre vecinas: a menos de
un 2 % (`test_a_cell_scatters_as_born_says`). Con todas las celdas al azar, el coeficiente de retrodispersión medido por
comparación con un punto conocido, como en el laboratorio (`--parte moteado`):

| Celdas por onda | Medido / Born | Media / desviación de la envolvente |
|---|---|---|
| 8 | 1.010 ± 0.038 | 1.89 |
| 11 | 1.006 ± 0.040 | 1.99 |

Son seis realizaciones de cada una, con su error típico. En un moteado desarrollado, la envolvente tiene una media de 1.91
desviaciones.

Frente a tejidos de verdad, a 3 MHz y en cm⁻¹ sr⁻¹:

| Tejido | Modelo | Publicado |
|---|---|---|
| Hígado sano | 5.4·10⁻⁴ | (2.9 ± 1.8)·10⁻⁴ (Wear 1995) y 5·10⁻⁴ (Lu 1999), citados en [PMC3640816](https://pmc.ncbi.nlm.nih.gov/articles/PMC3640816) |
| Grasa | 6.2·10⁻⁴ | 9.2·10⁻⁴, del ajuste (0.6 ± 0.25)·10⁻⁴·f^2.49 de Nasief 2015, [PMC4618705](https://pmc.ncbi.nlm.nih.gov/articles/PMC4618705) |

Celdas independientes dispersarían con f⁴, porque son mucho menores que la onda. El tejido real tiene grumos de tamaño
parecido a ella y crece más despacio, así que el ruido de las celdas se filtra para que el espectro sea el de cada tejido:

| Tejido | Exponente | De dónde sale |
|---|---|---|
| Hígado, riñón | 1.6, 2.1 | en personas ([Wear 1995](https://doi.org/10.1121/1.413372)) |
| Grasa (y médula ósea) | 2.5 | en personas ([Nasief 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4618705)) |
| Corazón | 2.4 | en perros, de 2.2 a 2.6 ([Wear 1989](https://doi.org/10.1121/1.398465)) |
| Músculo | 1.8 | en ratas, de 1.5 a 2 ([Topp y O'Brien 2000](https://doi.org/10.1121/1.428282)) |
| Sangre (y hematoma) | 4 | partículas sueltas ([Kuo y Shung 1994](https://doi.org/10.1109/10.277268)) |
| Hueso | 3 | cilindros largos ([Wear 1999](https://pmc.ncbi.nlm.nih.gov/articles/PMC8215534)) |
| Los demás | 2 | supuesto |

En los ecos de la simulación completa, entre 1 y 2 MHz, sale 1.75 donde se pide 1.6 y 2.60 donde se pide 2.5
(`--parte moteado`). Cerca de la mitad de la diferencia es que la ley se aplana a frecuencias muy bajas.

Lo hace hacia los 0.25 MHz, porque los grumos no crecen sin límite. No se ha encontrado un nivel absoluto comparable para
el músculo.

## Frente a k-Wave

Una sonda de 12 × 12 elementos emite una onda plana inclinada en las dos direcciones, a 1.5 MHz, sobre un líquido con un 1 %
de moteado y una bola un 6 % más rápida y un 8 % más densa. `benchmarks/cross_ecografia3d.py` resuelve la misma escena con
k-Wave 0.6.2, que usa otro método (derivadas espectrales en un fluido). Con 8 celdas por onda y sólo los ecos:

| | |
|---|---|
| Correlación de los 144 canales, muestra a muestra | 0.9956 |
| Valor eficaz de los ecos, k-Wave y wavesim | 157.9 y 158.7 Pa |
| Diferencia muestra a muestra | 9.4 % |
| Diferencia de la imagen a más de 3 mm | 2.9 % |
| En los vóxeles a menos de 30 dB del máximo, en el 95 % | ≤ 1.2 dB |

Antes de comparar se ajusta un desfase común, que sale de 4 ns (un 0.6 % del periodo). No se ha separado qué parte de la
diferencia es de la malla y cuál de la forma de promediar la densidad entre celdas.

## La capa absorbente

En una tibia, que cruza los bordes de lo simulado, la imagen se ha comparado con la de un dominio 24 celdas más ancho por cada
lado (16 × 16 elementos a 1.2 MHz). La diferencia queda 48, 32 y 27 dB por debajo del máximo a 2-6, 6-10 y 10-15 mm de
profundidad. Con la capa clásica, que con hueso dentro acaba amplificando la onda, sale lo mismo a menos de 0.3 dB; por eso
donde hay hueso se usa siempre la estable ([estabilidad](estabilidad.md)).

## Imagen armónica

Con `armonico`, la sonda emite a su frecuencia y escucha al doble, donde sólo está lo que genera el propio tejido. Cada
emisión se simula dos veces, con el pulso y con su inverso, y al sumar los ecos se va la fundamental. En un bloque de
músculo sobre grasa, `tests/test_nonlinear.py` comprueba que el eco está centrado en el doble de la frecuencia emitida, que
crece con el cuadrado de la presión y que la interfaz sale a su profundidad. La propagación no lineal está contrastada con
k-Wave en un haz ([no_lineal](no_lineal.md)); la imagen armónica entera no se ha comparado con otro programa.

La malla resuelve la frecuencia que se escucha. En el cuello, hasta 25 mm y con 16 × 16 elementos, emitir a 0.75 MHz tarda
dos minutos y medio.

## Coste

Con 4 núcleos, una emisión de 32 × 40 elementos a 1.5 MHz hasta 32 mm, en el cuello, tarda 2 minutos y gasta unos 2 GB. La
tibia del ejemplo, a 1.2 MHz y hasta 15 mm, 70 segundos: con hueso, cada celda cuesta el doble y el paso de tiempo es la
mitad. El tiempo crece con la cuarta potencia de la frecuencia. El procesador y OpenCL dan los mismos canales
(`tests/test_gpu.py`), pero sólo se ha probado con OpenCL en un procesador, no en una tarjeta gráfica.

## Límites

- **La frecuencia.** Las sondas de verdad trabajan a varios megahercios. A 1.5 MHz la mancha mide 2-3 mm: se ven el hueso,
  las capas y una rotura de milímetros, no una fisura.
- La no linealidad, con `armonico`, es la de los tejidos blandos y no resuelve choques ([no_lineal](no_lineal.md)).
- El barrido con foco línea a línea de un volumen entero pide una simulación por haz, y serían cientos. Se puede, pero sale
  mejor la apertura sintética.
- La cortical es isótropa. En el tronco no hay respiración ni latido.
- El atlas del cuerpo tiene celdas de 2 mm. Los contornos se suavizan al afinar, pero lo que mida menos no está.
- Sin comparar con medidas de una sonda real.
