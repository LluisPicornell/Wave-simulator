# Ultrasonido focalizado en 3D

`wavesim.ultrasound.focused` y, en el lenguaje, `onda_3d` con su `transductor`.

El solver elástico 3D ([elastico3d](elastico3d.md)) emite una onda continua hasta que el campo deja de cambiar y se mide
la amplitud, la fase y la potencia absorbida en cada celda. Aquí se compara con soluciones exactas.
`tests/test_focused.py` repite casos más pequeños en cada ejecución de la suite.

## En agua

El campo de un cuenco que emite con velocidad uniforme es la integral de Rayleigh, y en su centro de curvatura vale
`p0·k·h`, con `h` lo que sobresale el borde (O'Neil, 1949). `Transducer.in_water` calcula la integral, y en ese punto da
lo mismo que la fórmula con un 0.1 % de diferencia.

Cuenco de 20 mm de diámetro y 20 mm de radio a 500 kHz. Diferencia en el eje, entre 12 y 25 mm:

| celdas por longitud de onda | presión, respecto al máximo | fase | calor frente a `2αI` |
|---|---|---|---|
| 6 | ≤ 0.4 % | ≤ 1.4° | +1.3 % |
| 8 (la automática) | ≤ 0.3 % | ≤ 0.3° | +0.8 % |
| 12 | ≤ 0.2 % | ≤ 0.2° | +0.4 % |

En onda continua hay una sola frecuencia, y las derivadas usan los dos pesos que menos fallan hasta la onda más corta del
medio (`elastic3d.tone_stencil`). Con el cuenco girado respecto a la malla sale igual: 0.6 % en el eje y 0.9 % en el plano
focal. Por eso la superficie se reparte entre las celdas de alrededor (`focused.tone_weights`), en vez de marcar las
celdas que toca.

En hígado y en músculo, con 8 y 12 celdas por longitud de onda, el calor es `2αI` con menos de un 1 % de diferencia.

## A través de hueso

Placa de hueso cortical de 4 mm en agua, a 12 mm de un cuenco de 30 mm de diámetro y 30 mm de radio, a 500 kHz. La
solución exacta descompone el campo del cuenco en ondas planas y resuelve cada una en la placa, con sus ondas
longitudinales y transversales y su atenuación. En el eje, detrás de la placa (19 a 40 mm):

| celda | presión, respecto al máximo | fase |
|---|---|---|
| 0.33 mm (9 por longitud de onda) | ≤ 0.7 % | ≤ 3° |
| 0.25 mm (12 por longitud de onda) | ≤ 0.3 % | ≤ 2° |

El banco de pruebas internacional de ultrasonido transcraneal está en [su página](cruzada_transcraneal.md): wavesim
difiere de k-Wave entre un 1 y un 3 % con capas planas, un 7 % con capas curvas y un 17 % con un trozo de cráneo real. Allí
los modelos sólo llevan ondas de compresión. Aquí van también las transversales, que cuentan cuando el haz entra
inclinado.

## Superficies que cortan la malla

Un hueso curvo o inclinado se dibuja en la malla como una escalera, y con 6 u 8 celdas por longitud de onda eso cambia lo
que deja pasar. `onda_3d` busca las celdas por las que pasa el borde de un tejido (`CutCells`), mira en 27 puntos de cada una
qué hay y le da un material intermedio: se suman las compresibilidades, se promedia la densidad en cada cara y la cizalla
es la del hueso si ocupa al menos la mitad.

Placa de hueso cortical inclinada respecto a la malla, el mismo cuenco de 20 mm a 500 kHz y 6 celdas por longitud de onda.
Error máximo de la presión en el eje, detrás de la placa:

| grosor | dirección del haz | en escalera | con celdas cortadas |
|---|---|---|---|
| 4 mm | (0.3, 0.2, 1) | 62 % | 9 % |
| 4 mm | (0.45, 0.1, 1) | 43 % | 19 % |
| 4.35 mm | (0.15, 0.25, 1) | 29 % | 4 % |
| 5 mm | (0.3, 0.2, 1) | 19 % | 5 % |
| 6.5 mm | (0.3, 0.2, 1) | 61 % | 5 % |

Con una placa alineada con la malla y de un número exacto de celdas no hay nada que mezclar, y la mezcla empeoraría el
resultado. Por eso los fantomas que se construyen a mano no la llevan: hay que dársela en `Phantom3D.cut`. No está
disponible con hueso anisótropo ni en pulsos.

## A través del cráneo

Cráneo del cuerpo entero, transductor de 64 mm de diámetro y de radio en la sien izquierda, a 250 kHz, apuntando 30 mm a
la izquierda del centro (x = 1655, y = 30, z = 165 mm). No hay solución exacta; esto comprueba que el cálculo está
asentado.

- **Espera.** La automática es el doble de lo que tarda la onda en llegar a la esquina más lejana de la malla. Aquí son
  121 µs. Con 400 µs la presión en los tejidos blandos cambia un 1.7 % del máximo como mucho, y un 0.4 % en media
  cuadrática.
- **Capa absorbente.** Con la CPML clásica, el cráneo que la atraviesa amplifica la onda ×6 cada 30 µs: a los 220 µs no
  se ve y a los 300 µs el foco ha cambiado un 12 % (medido con los contornos sin suavizar). Por eso en el
  hueso se usa la M-PML ([estabilidad](estabilidad.md)), con la que el campo decae al apagar la fuente.
- **Cuánto cambia el hueso.** En el punto elegido la presión baja de 898 kPa en agua a 283 kPa detrás del cráneo. Los
  ecos reparten el foco en varios máximos parecidos: uno de 290 kPa a 4 mm del punto elegido y otro de 299 kPa a 20 mm,
  más cerca del hueso. Con el transductor dividido en 128 elementos y `corregir: verdadero`, que ajusta la fase de cada
  uno con una simulación al revés desde el foco, son 317 kPa en el punto elegido y el máximo, de 322 kPa, queda a 3 mm.
- **Cuánto cambian las celdas cortadas.** Con el cráneo en escalera salen 237 kPa en el punto elegido y 252 kPa en el
  máximo.

## Límites

- **Lineal.** No hay armónicos. En agua empiezan a contar por encima de unos megapascales en el foco.
- **Onda continua.** El resultado es el régimen estacionario. En un pulso corto hay menos interferencia entre el haz y
  sus ecos.
- **El transductor no refleja**: las ondas que vuelven del hueso lo atraviesan. Uno real devuelve una parte.
- **Hueso homogéneo**: cortical, trabecular y médula tienen cada uno una velocidad fija. En una persona cambian de un
  punto a otro, y con ellas el foco. La absorción se toma igual a la atenuación, que incluye dispersión: el calor en el
  hueso sale mayor que el real.
- La anatomía está en celdas de 2 mm, y el espesor del cráneo, que decide cuánto pasa, tiene esa precisión.
- Sin comparar con medidas. Con otros programas, sólo en el banco transcraneal y con todos los tejidos como fluidos.
