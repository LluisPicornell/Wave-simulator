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
| 6 | ≤ 1.5 % | ≤ 6.4° | +1.3 % |
| 8 (la automática) | ≤ 0.9 % | ≤ 8.1° | +0.8 % |
| 12 | ≤ 0.3 % | ≤ 5.2° | +0.4 % |

El error de fase viene sobre todo de la dispersión numérica: en estas mallas la onda viaja entre un 0.12 y un 0.24 % más
deprisa. La relación de dispersión del esquema predice 3.5°, 7.3° y 5.3° a 25 mm de la fuente. Con el cuenco girado
respecto a la malla sale igual: 1.0 % en el eje y 1.7 % en el plano focal. Por eso la superficie se reparte entre las
celdas de alrededor con pesos cúbicos, en vez de marcar las celdas que toca.

En hígado y en músculo, con 8 y 12 celdas por longitud de onda, el calor es `2αI` con menos de un 1 % de diferencia.

## A través de hueso

Placa de hueso cortical de 4 mm en agua, a 12 mm de un cuenco de 30 mm de diámetro y 30 mm de radio, a 500 kHz. La
solución exacta descompone el campo del cuenco en ondas planas y resuelve cada una en la placa, con sus ondas
longitudinales y transversales y su atenuación. En el eje, detrás de la placa (19 a 40 mm):

| celda | presión, respecto al máximo | fase |
|---|---|---|
| 0.33 mm (9 por longitud de onda) | ≤ 1.2 % | ≤ 4° |
| 0.25 mm (12 por longitud de onda) | ≤ 0.5 % | ≤ 1° |

Para situarlo: en la comparación internacional de once programas de ultrasonido transcraneal, la diferencia mediana
entre ellos en la presión del foco es de hasta un 10 % ([Aubry y otros, 2022](https://doi.org/10.1121/10.0013426)). Allí
los modelos sólo llevan ondas de compresión; aquí van también las transversales, que cuentan cuando el haz entra
inclinado.

## A través del cráneo

Cráneo del cuerpo entero, transductor de 64 mm de diámetro y de radio en la sien izquierda, a 250 kHz, apuntando 30 mm a
la izquierda del centro (x = 1655, y = 30, z = 165 mm). No hay solución exacta; esto comprueba que el cálculo está
asentado.

- **Espera.** La automática es lo que tarda la onda en llegar a la esquina más lejana de la malla, y un tercio más.
  Aquí son 80 µs. Con 300 µs la presión en los tejidos blandos cambia un 1.2 % del máximo como mucho, y un 0.3 % en
  media cuadrática.
- **Capa absorbente.** Con la CPML clásica, el cráneo que la atraviesa amplifica la onda ×6 cada 30 µs: a los 220 µs no
  se ve y a los 300 µs el foco ha cambiado un 12 % (medido con los contornos sin suavizar). `simulate_focused` usa la
  M-PML ([estabilidad](estabilidad.md)), con la que el campo decae al apagar la fuente.
- **Cuánto cambia el hueso.** El foco baja de 898 kPa en agua a 236 kPa detrás del cráneo, y el máximo se aparta 20 mm del
  punto elegido. Con el transductor dividido en 128 elementos y `corregir: verdadero`, que ajusta la fase de cada uno
  con una simulación al revés desde el foco, son 282 kPa y 0.7 mm.

## Límites

- **Lineal.** No hay armónicos. En agua empiezan a contar por encima de unos megapascales en el foco.
- **Onda continua.** El resultado es el régimen estacionario. En un pulso corto hay menos interferencia entre el haz y
  sus ecos.
- **El transductor no refleja**: las ondas que vuelven del hueso lo atraviesan. Uno real devuelve una parte.
- **Hueso homogéneo**: cortical, trabecular y médula tienen cada uno una velocidad fija. En una persona cambian de un
  punto a otro, y con ellas el foco. La absorción se toma igual a la atenuación, que incluye dispersión: el calor en el
  hueso sale mayor que el real.
- La anatomía está en celdas de 2 mm, y el espesor del cráneo, que decide cuánto pasa, tiene esa precisión.
- Sin comparar con medidas ni con otro programa.
