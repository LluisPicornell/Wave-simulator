# Ecografía en volumen

`wavesim/ultrasound/matrix.py`, y `ecografia_3d` en el lenguaje. Una sonda matricial, con los elementos en cuadrícula, se
apoya en la piel de un `cuerpo_3d` o de un tramo de extremidad, emite una onda que ilumina todo el volumen y reconstruye
la imagen en tres dimensiones. La propagación es la elástica completa de [elastico3d](elastico3d.md): ondas
longitudinales y transversales, atenuación y ecos múltiples.

- **Emisión.** Ondas planas, rectas o inclinadas, o una divergente que abre una pirámide. Con varias se suman las
  imágenes complejas (Provost et al., Phys Med Biol 59:L1, 2014). Cada emisión es una simulación.
- **Sonda.** Los elementos empujan como un pistón y escuchan la presión media de su superficie. No oyen mientras emiten.
- **Imagen.** Retardar y sumar (`das`), con factor de coherencia (`cf`) o multiplicando por parejas (`dmas`). Cada vóxel
  usa un cuadrado de elementos de lado z/1.5, con ventana de Hann. Como en un ecógrafo, la profundidad sale de suponer
  1540 m/s en todas partes; los contornos y los tejidos se enseñan ya llevados a esa profundidad aparente.
- **Moteado.** La densidad de cada celda se mueve al azar según el tejido, con un nivel que no depende de la malla.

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

De lado, entre un 3 y un 4 % más ancho que el ideal; en profundidad, entre un 1 y un 9 %.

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

El modelo crece con f⁴, porque sus dispersores son celdas mucho menores que la onda. El tejido real tiene grumos de
tamaño parecido a ella y crece más despacio. Respecto a lo que se ve a 3 MHz, el fondo sale demasiado oscuro a frecuencias
bajas y demasiado claro a las altas. No se ha encontrado un dato comparable para el músculo.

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
lado. La diferencia queda 65, 53 y 43 dB por debajo del máximo a 2-6, 6-10 y 10-15 mm de profundidad; el tercer tramo está
ya detrás del hueso, donde el eco medio es de −24 dB. La capa clásica con hueso dentro acaba amplificando la onda: aquí no se
ha visto en 6000 pasos (130 µs), pero sí en otros casos hacia los 300 µs. Por eso, si hay hueso y se escucha más de 100 µs
(unos 7 cm), se cambia a la M-PML, que refleja hasta 11 dB más.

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
- El moteado tiene la ley de frecuencia que se dice arriba.
- La no linealidad, con `armonico`, es la de los tejidos blandos y no resuelve choques ([no_lineal](no_lineal.md)).
- Sólo ondas planas y divergentes. El barrido con foco línea a línea y la apertura sintética piden una simulación por
  emisión, y serían cientos.
- La cortical es isótropa. En el tronco no hay respiración ni latido.
- El atlas del cuerpo tiene celdas de 2 mm. Los contornos se suavizan al afinar, pero lo que mida menos no está.
- Sin comparar con medidas de una sonda real.
