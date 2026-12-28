# Microondas y ondas de radio en tres dimensiones

`wavesim/em/maxwell3d.py` y `wavesim/em/sar.py`, y `microondas_3d` en el lenguaje. Calcula el campo dentro de un
`cuerpo_3d` o de un tramo de extremidad, y cuánta potencia absorbe cada tejido, con una onda que llega de lejos o con una
antena cerca de la piel. Son las ecuaciones de Maxwell completas, en una malla de Yee y a una frecuencia.

- **Tejidos.** La permitividad y la conductividad de Gabriel a la frecuencia de trabajo. Cada arista de la malla lleva la
  media de las cuatro celdas que la tocan.
- **Onda plana.** Entra por las caras de una caja que rodea al cuerpo. Se inyecta la que cumple las ecuaciones de la
  malla, no las del continuo, y por eso en el vacío no se escapa nada por las caras.
- **Antenas.** Un hilo de metal perfecto con una fuente de 50 Ω en el centro (`tipo: dipolo`), o una espira cuadrada
  con la fuente en un punto de ella (`tipo: espira`), que es la forma de las bobinas de resonancia y de los lectores
  sin contacto. Los resultados se dan por la potencia que entrega la antena, no por la que tendría disponible la
  fuente. La espira de 30 mm de lado metida en un hueco dentro de músculo entrega lo mismo que se absorbe (0.07 %), y
  en el vacío su impedancia sale casi inductiva pura (3 + 459j Ω a 915 MHz), como corresponde a una espira pequeña.
- **SAR en 10 g.** Un cubo que crece alrededor de cada celda hasta contener 10 g y con un 10 % de aire como mucho, según
  IEEE C95.3 e IEC/IEEE 62704-1. Los límites que enseña `exposicion` son los de la ICNIRP para el público: 0.08 W/kg de
  media en el cuerpo, 2 W/kg en 10 g de cabeza y tronco, y 4 W/kg en brazos y piernas.

Las pruebas están en `tests/test_maxwell3d.py` y `tests/test_lang_microondas3d.py`.

## Frente a soluciones exactas

Una onda plana en el vacío conserva 1 V/m en toda la caja, también si va oblicua. Un dipolo encerrado en músculo entrega
lo mismo que se absorbe, a menos de un 0.3 %, aunque esté muy desadaptado.

Una esfera de músculo frente a la serie de Mie, que ahora está en `em/analytic.py` (`mie_sphere`):

| Frecuencia, radio | Celda | Celdas de radio | Potencia absorbida | Campo en el interior |
|---|---|---|---|---|
| 900 MHz, 50 mm | 5 mm | 10 | +17 % | 14 % |
| | 4 mm | 12 | +12 % | 7.6 % |
| | 2.5 mm | 20 | +6.9 % | 5.0 % |
| 2450 MHz, 40 mm | 2 mm | 20 | +13 % | 15 % |
| | 1 mm | 40 | +4.5 % | 4.5 % |
| 100 MHz, 50 mm | 5 mm | 10 | +12 % | 5.4 % |

El error es de la superficie en escalera: baja en proporción a la celda y no depende de la capa absorbente ni del aire
que la separa del cuerpo. Se probaron otras formas de mezclar los materiales en la superficie (media armónica,
geométrica, tensorial, y celdas partidas en ocho) y ninguna mejora a la vez la potencia y el campo.

De dónde sale ese exceso, medido aparte:

| Qué se cambia | Resultado |
|---|---|
| 10 celdas de radio, de 50 a 3.3 celdas por longitud de onda (100, 900 y 2450 MHz) | +11.5 %, +17.4 %, +52.8 % |
| 8.7 celdas por longitud de onda, de 10 a 30 celdas de radio | +17.4 %, +12.9 %, +11.2 % |

Es decir, hay dos errores que se suman y ninguno de los dos es el único culpable: con celdas grandes frente a la onda
pesa la malla, y con un cuerpo pequeño en celdas pesa la escalera; cada uno por separado deja un 11-12 %. No está
localizado en la superficie: con 10 celdas de radio, el interior profundo de la esfera absorbe un +14.6 % y la capa de
una celda pegada al borde, un +24 %, así que el campo entero sale alto, no sólo el del borde. Ajustar la permitividad
para que el número de onda del esquema sea el exacto a esa frecuencia (una corrección de dispersión numérica, probada
para esto) mejora el campo del 13.7 al 10.7 % pero deja la potencia igual (+17.8 %), así que no se ha incorporado. La
regla práctica sigue siendo la de la tabla: 20 celdas de radio para quedarse en el 7 %, y 40 para el 4.5 %.

## La bobina de varias vueltas

La espira admite varias vueltas en espiral (`turns`, y `vueltas` en el lenguaje), con el puente de vuelta por el plano
de al lado, como el de una bobina impresa. La inductancia que sale de la reactancia de la fuente, a 100 MHz (donde el
hilo mide 0.06 λ y la bobina es todavía cuasi-estática), con celdas de 6 mm, lado de fuera 48 mm y paso 6 mm:

| Vueltas | L medida | Fórmula | Diferencia |
|---|---|---|---|
| 1 | 115.1 nH | 111.9 nH (espira cuadrada, Grover) | +2.9 % |
| 2 | 309.0 nH | 362.2 nH (espiral plana, Mohan) | −14.7 % |
| 3 | 471.5 nH | 491.4 nH (espiral plana, Mohan) | −4.0 % |

La fórmula de la espira cuadrada es L = (2 μ₀ s/π)·[ln(s/r) − 0.774] con un radio de hilo de 0.2 celdas, que es lo que
viene a ser una arista de la malla; la de la espiral plana es la expresión de la lámina de corriente de
[Mohan et al.](https://ieeexplore.ieee.org/document/792620) (*IEEE J. Solid-State Circuits* 34:1419, 1999), pensada para
espirales con más vueltas y conductores anchos, así que el 15 % de la de dos vueltas entra en lo que esa fórmula falla
de suyo. La reactancia crece con las vueltas, pero menos que N², porque cada vuelta es más pequeña que la anterior.

Con el hilo cerca de una longitud de onda la bobina deja de ser una bobina: a 300 MHz la de dos vueltas sale con
reactancia de 25 kΩ (antiresonancia) y la de tres, capacitiva. Es el comportamiento que toca, no un error del cálculo,
pero conviene quedarse bastante por debajo de la autorresonancia si lo que se quiere es una bobina.

## El parche

El parche (`Patch`, y `tipo: parche` en el lenguaje) es una chapa sobre un plano de masa, con una sonda que las une;
entre las dos está lo que haya en la malla, que es aire, así que es un parche suspendido. Un parche de 50 × 40 mm a
6 mm de la masa, con celdas de 2 mm y la sonda a 15 mm del centro, barrido en frecuencia:

| Frecuencia | R | X |
|---|---|---|
| 2200 MHz | 14.5 Ω | +101 Ω |
| 2400 MHz | 81.1 Ω | +167 Ω |
| 2475 MHz | 196 Ω | +149 Ω |
| 2500 MHz | 232 Ω | +97 Ω |
| 2525 MHz | 234 Ω | +29 Ω |
| 2550 MHz | 202 Ω | −24 Ω |
| 2600 MHz | 120 Ω | −55 Ω |
| 2900 MHz | 16.7 Ω | +22 Ω |

La resistencia hace su pico entre 2500 y 2525 MHz. La fórmula del parche con la extensión de los bordes
([Balanis](https://www.wiley.com/en-us/Antenna+Theory%3A+Analysis+and+Design%2C+4th+Edition-p-9781118642061), *Antenna
Theory*, cap. 14), que con εᵣ = 1 queda *f* = c/(2(L + 2ΔL)) con ΔL = 4.02 mm, da 2583 MHz: un **2.8 %** por encima de
donde resuena aquí. La reactancia no pasa por cero justo en el pico porque la sonda añade su propia inductancia, como en
una antena de verdad.

Lo que hace la sonda, a 2500 MHz y con el mismo parche:

| Sonda, desde el centro | R medida | R por cos²(π y/L) |
|---|---|---|
| 4 mm | 19.8 Ω | 23.1 Ω |
| 10 mm | 104 Ω | 129 Ω |
| 16 mm | 232 Ω | 267 Ω |
| 22 mm | 362 Ω | 362 Ω (ajuste) |

Es decir, la resistencia que ve la sonda sigue la ley del coseno al cuadrado del modo del parche, dentro de un 20 %,
midiendo desde el borde que radia. Y el parche que no está en su frecuencia casi no acopla: a 2500 MHz, el de 50 mm
presenta 232 Ω, el de 44 mm (que resonaría a 2880) 38 Ω y el de 56 mm (que resonaría a 2341) 14 Ω.

Con `substrate` (`sustrato` en el lenguaje) entre las dos chapas hay un dieléctrico sin pérdidas, tan ancho como el
plano de masa (sus pérdidas, con `loss_tangent`, `perdidas` en el lenguaje, se cuentan más abajo; las medidas de esta
sección son sin ellas). Un parche de 25 × 20 mm con 4 mm de FR-4 (εᵣ = 4.4), cuya permitividad efectiva es 3.62:

| Celda | Celdas de sustrato | Pico de la resistencia | Fórmula | Diferencia |
|---|---|---|---|---|
| 2 mm | 2 | 2488 MHz (282 Ω) | 2765 MHz | −10.0 % |
| 1 mm | 4 | 2544 MHz (312 Ω) | 2765 MHz | −8.0 % |

Al afinar la malla sube hacia la fórmula, así que parte de la diferencia es la celda. El resto es de la fórmula misma:
está pensada para sustratos finos (hasta unas 0.02 λ) y aquí el sustrato mide 0.037 λ, grosor con el que el campo de los
bordes alarga el parche más de lo que ella cuenta, es decir, hacia donde está la medida. El parche en aire, con el
sustrato en 1, no acopla nada a esa frecuencia: 2.2 Ω frente a los 21 Ω del que lleva FR-4.

Con los lados automáticos, el lenguaje dimensiona el parche para la frecuencia que se le pida y el sustrato que lleve: a
2.4 GHz salen 56.9 mm de lado en aire, 40.0 mm con εᵣ = 2.2 y 28.7 mm con FR-4, que es lo que miden las antenas de WiFi
de placa.

## La chapa de detrás

`chasis` pone una chapa o una caja de metal detrás de la antena: la placa de masa de un móvil, un reflector o la
carcasa de un aparato. El metal se pone después de la antena, así que puede ir pegado a ella.

La prueba es la teoría de imágenes: un dipolo de media onda delante de un plano conductor se comporta como el dipolo
más su imagen en contrafase al doble de distancia, y su resistencia de entrada baja o sube en la resistencia mutua de
los dos, que tiene fórmula cerrada (Balanis, *Antenna Theory*, ec. 8-68). La tabla compara la resta de resistencias
que mide el programa, con chapa y sin ella, contra esa fórmula, con un dipolo de 150 mm a 1 GHz y una chapa de 1.5
longitudes de onda de lado:

| Chapa | Celda | d = λ/8 | d = λ/4 | d = λ/2 |
|---|---|---|---|---|
| 1.5 λ | 10 mm (λ/30) | 47.3 Ω | −42.1 Ω | 19.6 Ω |
| 1.5 λ | 5 mm (λ/60) | 40.7 Ω | −27.2 Ω | 11.1 Ω |
| 1.0 λ | 5 mm (λ/60) | 51.7 Ω | −24.5 Ω | |
| 1.0 λ | 2 mm (λ/150) | 50.8 Ω | −23.6 Ω | |
| Resistencia mutua | | 40.8 Ω | −12.5 Ω | 4.0 Ω |

Pegado al plano, con la chapa de 1.5 λ y celdas de λ/60, el acuerdo es del 0.4 %. El signo y el orden son los
correctos a cualquier distancia: a λ/8 la imagen resta más de la mitad de la resistencia y a λ/4 la suma. A esas
distancias mayores el modelo pasa de largo en unos 15 Ω, y afinar la malla de λ/60 a λ/150 no lo corrige, así que el
resto no es error de discretización y se queda sin explicar; como la resta vale ahí pocos ohmios, el valor es
orientativo. El dipolo de esta malla presenta 92.5 + 43.8j Ω él solo, frente a los 73 + 42j de un dipolo infinitamente
fino: la reactancia cuadra y la resistencia sale alta, que es lo que le pasa a un hilo de una celda de grueso.

La chapa tiene que ser bastante mayor que la antena. Con una de una longitud de onda de lado la resta a λ/8 se queda un
25 % alta, por los bordes, que están a un cuarto de onda de las puntas del dipolo; de 1.5 λ en adelante ya no cambia
(con 3 λ sale lo mismo).

## La carcasa

`pared` deja hueco el interior del chasis, y con `permitividad` o `conductividad` el chasis deja de ser metal y pasa a
ser una carcasa de ese material, como la de plástico de un aparato.

Dentro de un conductor perfecto no hay campo, así que una carcasa de metal hueca tiene que portarse por fuera igual
que la caja maciza. Sale igual a los cuatro dígitos, con cualquier grosor de pared, que es lo que se esperaba
(`benchmarks/chassis3d_validation.py --case carcasa`, dipolo de 150 mm a 1 GHz con una caja de 450 x 450 x 180 mm a un
octavo de onda, celdas de 10 mm):

| Pared | Resistencia | Reactancia | Potencia de entrada |
|---|---|---|---|
| maciza | 79.3 Ω | +154.2 Ω | 0.979 mW |
| 10 mm | 79.3 Ω | +154.2 Ω | 0.979 mW |
| 20 mm | 79.3 Ω | +154.2 Ω | 0.979 mW |
| 40 mm | 79.3 Ω | +154.2 Ω | 0.979 mW |

El material se comprueba contra la solución exacta de una capa entre aire y aire con incidencia normal: una onda plana
de 1 V/m contra una lámina de tres profundidades de piel de grueso, midiendo el campo por el eje
(`--case capas`). Con permitividad 4 y 0.5 S/m a 1 GHz la onda mide 114 mm dentro y la piel, 28 mm:

| Profundidad | Teoría | Medido, celdas de 6 mm | Medido, celdas de 4 mm |
|---|---|---|---|
| 0.2 pieles | 0.40 / 0.37 V/m | 0.359 V/m (−11 %) | 0.336 V/m (−10 %) |
| 0.6 pieles | 0.262 / 0.281 V/m | 0.242 V/m (−8 %) | 0.261 V/m (−7 %) |
| 0.9 pieles | 0.212 V/m | 0.200 V/m (−6 %) | 0.202 V/m (−5 %) |
| 1.1 pieles | 0.172 / 0.161 V/m | 0.163 V/m (−5 %) | 0.150 V/m (−7 %) |
| 1.4 pieles | 0.139 / 0.120 V/m | 0.128 V/m (−8 %) | 0.098 V/m (−19 %) |
| 2.6 pieles | 0.038 V/m | 0.090 V/m (+139 %) | 0.110 V/m (+190 %) |

(cada malla cae en profundidades algo distintas, de ahí los dos valores de teoría). Hasta una piel y pico el campo va
por debajo de la teoría entre un 3 y un 11 %, y afinar la malla de λ/19 a λ/28 dentro del material no lo corrige: el
sesgo es de la cara, que en una malla de Yee es una capa de transición de una celda, y el mismo material puesto como
tejido del cuerpo lo tiene igual (−8 % en la primera celda), así que no es cosa del chasis. La atenuación ajustada en
la primera mitad sale un 10 % corta, 32.4 frente a 35.8 Np/m. Con permitividad 10 y 1 S/m sale lo mismo, de −3 a −9 %
hasta una piel. Más adentro la comparación con la capa infinita deja de valer: lo que rodea la lámina de 1.5 λ de ancho
por los bordes llega al centro a −18 dB, y lo que la atraviesa, a −28 dB, así que de dos pieles en adelante lo que se
mide es el rodeo. Por eso las últimas filas se van: no es la lámina, es que por ahí ya no pasa nada.

Con la antena metida dentro de la carcasa, que es lo que pasa en un aparato de verdad (`--case envuelta`, el mismo
dipolo dentro de una caja de 186 x 60 x 60 mm con pared de 5 mm):

| Caso | Resistencia | Reactancia | Potencia de entrada |
|---|---|---|---|
| al aire | 92.5 Ω | +43.9 Ω | 2.080 mW |
| carcasa de plástico (permitividad 3) | 100.6 Ω | +40.8 Ω | 2.066 mW |
| la misma con 0.2 S/m | 88.0 Ω | +41.0 Ω | 2.123 mW |
| sólo una tapa delante | 95.3 Ω | +41.6 Ω | 2.086 mW |

Una pared de 5 mm es λ/60: desplaza la impedancia menos del 10 %, que es lo que se espera de tan poco dieléctrico, y
las pérdidas se la bajan. Esta parte no está contrastada con medidas ni con otro programa.

## La forma

`forma` saca al chasis de la caja recta: `redondeada` le redondea los cantos de la cara mayor con el radio que diga
`cantos`, como los de un móvil, y `cilindro` le da sección de elipse en el plano de los dos lados menores, como un
tubo o una lata. La caja que dan sus lados sigue siendo la que envuelve la pieza, y la malla escalona lo que se
curva.

Lo primero es que la forma sea la pedida. La tabla compara lo que ocupan las celdas con la cuenta exacta de un
rectángulo redondeado (`L·W − (4 − π)·r²` por el grosor) y de un cilindro elíptico (`π/4·a·b·L`), en una caja de
100 x 50 x 30 mm con cantos de 12 mm (`benchmarks/chassis3d_validation.py --case forma`):

| Celda | Redondeado medido | Redondeado exacto | Cilindro medido | Cilindro exacto |
|---|---|---|---|---|
| 8 mm | 147.46 cm³ (+2.8 %) | 143.50 cm³ | 122.88 cm³ (+6.1 %) | 115.81 cm³ |
| 4 mm | 151.55 cm³ (+1.3 %) | 149.64 cm³ | 128.00 cm³ (+6.1 %) | 120.64 cm³ |
| 2 mm | 146.16 cm³ (−0.1 %) | 146.29 cm³ | 119.60 cm³ (+1.5 %) | 117.81 cm³ |
| 1 mm | 146.16 cm³ (−0.1 %) | 146.29 cm³ | 118.40 cm³ (+0.5 %) | 117.81 cm³ |

La forma converge a la exacta, y el cilindro necesita más celdas porque toda su superficie es curva. Con celdas de la
mitad del radio de los cantos, el escalonado ya deja la pieza dentro del 3 %; con celdas mayores que el radio, el
canto redondeado no se distingue del recto y el programa avisa.

La pared hueca es la misma forma encogida, no la erosión de la de fuera, así que mantiene su grosor también donde la
pieza se curva. Eso se comprueba por donde importa: dentro de un conductor perfecto no hay campo, así que una
carcasa redondeada hueca tiene que portarse por fuera exactamente igual que la maciza, y así sale, hasta el último
dígito de la impedancia y del campo en cada celda.

Lo que la forma le cambia a la antena se mide con un dipolo de 150 mm a 1 GHz pegado al borde del chasis, como la
antena de un móvil, con un chasis de 150 x 75 x 24 mm a un décimo de onda y celdas de 5 mm. La sombra es el campo
medio en el plano que queda un cuarto de onda por detrás:

| Chasis | Resistencia | Reactancia | Potencia de entrada | Sombra |
|---|---|---|---|---|
| caja | 28.8 Ω | +75.0 Ω | 1.217 mW | 307.6 mV/m |
| cantos de 10 mm | 28.3 Ω | +74.6 Ω | 1.209 mW | 315.1 mV/m |
| cantos de 20 mm | 27.5 Ω | +74.0 Ω | 1.197 mW | 329.4 mV/m |
| cantos de 36 mm | 25.2 Ω | +71.3 Ω | 1.173 mW | 391.0 mV/m |
| cilindro | 30.8 Ω | +76.4 Ω | 1.246 mW | 309.2 mV/m |
| cantos de 20 mm, hueco | 27.5 Ω | +74.0 Ω | 1.197 mW | 329.4 mV/m |

El canto redondo deja pasar más: la sombra sube un 2 % con cantos de 10 mm, un 7 % con 20 y un 27 % con 36, que es
el máximo que cabe en esa cara. La resistencia de entrada acompaña, un 12 % abajo en el caso extremo, porque el metal
de detrás no es sólo una pantalla: también carga la antena. En el móvil del ejemplo 23 pasa lo mismo, algo menos:
con el chasis de 100 x 10 x 50 mm a 5 mm de la antena, la SAR en 10 g sube de 0.716 a 0.726 W/kg con cantos de
10 mm (+1 %) y a 0.750 con 20 (+5 %). El cilindro cambia poco (0.639 a 0.660 W/kg en un chasis de 20 mm de
grueso): su cara de delante sigue siendo igual de ancha, y lo que pierde lo pierde por los lados. No conviene leerlo
como una regla general, porque con la potencia de la antena fija la forma mueve a la vez lo que radia y lo que
aparta.

Esta parte no está contrastada con medidas ni con otro programa: lo que se comprueba aquí es la geometría, que es lo
único que añade la forma, sobre una física que ya se contrasta en las secciones anteriores.

## El giro

`giro` (`turn` en la biblioteca) gira el chasis alrededor de su centro y de un eje de la malla, escalonado como las
formas curvas. La antena no gira con él. Girado 90 grados sale celda a celda el chasis con esos dos lados cambiados, y
la pieza ocupa su volumen a menos de un 1 %, salvo a 45 grados justos, donde los centros caen en planos de la malla y
puede perder una capa en diagonal (−5 % con 8 celdas de grueso).

La comprobación que no depende de la malla sale de la teoría de imágenes. Una chapa grande inclinada θ sobre el eje de
un dipolo es un espejo cuyo plano pasa a `d·cos θ` de él, así que tiene que dar lo mismo que una paralela puesta a esa
distancia (`benchmarks/chassis3d_validation.py --case giro`; dipolo de 150 mm a 1 GHz, celdas de 10 mm, chapas
cuadradas de 450 mm y 20 mm de grueso):

| Chapa | Inclinada | Paralela a d·cos θ | Paralela a d |
|---|---|---|---|
| 30° a 70 mm | 107 +158j Ω | 117 +157j Ω (a 60 mm) | 148 +145j Ω |
| 45° a 85 mm | 115 +158j Ω | 117 +157j Ω (a 60 mm) | 177 +99j Ω |

A 45 grados coinciden a un 1-2 %; a 30, donde `d·cos θ` son 60.6 mm y la malla pone 60, a un 9 % en la resistencia.
Una chapa sin grosor a 70 mm, girada 15, 30 o 45 grados en su plano, da 169 +123j Ω como sin girar, a menos de un 1 %.

Una chapa de menos de dos celdas de grueso sólo puede girar en su plano: inclinada, la malla no la representa.

## Las ranuras

`ranura` (`Slot`) corta una caja del chasis, en sus propios ejes y desde su centro, así que gira con él; un lado de
cero lo atraviesa de lado a lado. Se ajusta a las celdas, con una como poco. Con ella, una antena metida en una caja de
metal ya no queda encerrada, y la fuente puede ir dentro de la ranura de una chapa, que es la antena de ranura.

Ésa tiene una comprobación exacta: una ranura en una chapa infinita es la complementaria de un dipolo, y el principio
de Babinet dice que `Z_ranura · Z_dipolo = η²/4`. En la malla un hilo resuena como si midiera cerca de una celda más
(13 aristas de 10 mm lo hacen a 0.997 GHz, 0.43 longitudes de onda), así que la ranura de 14 celdas y una de ancho se
compara con el hilo de 13 aristas (`--case ranura`):

| Antena | 0.90 GHz | 0.97 GHz | 1.04 GHz | 1.11 GHz | Resonancia |
|---|---|---|---|---|---|
| hilo de 13 aristas | 51 −50j | 66 −13j | 86 +22j | 112 +56j | 0.997 GHz |
| ranura en chapa de 45 cm | 201 +331j | 467 +231j | 425 −88j | 260 −146j | 1.021 GHz |
| ranura en chapa de 60 cm | 184 +311j | 431 +278j | 486 −86j | 260 −180j | 1.023 GHz |
| ranura en chapa de 75 cm | 202 +333j | 446 +221j | 443 −55j | 280 −165j | 1.026 GHz |

La ranura resuena a un 2-3 % del dipolo. El producto `Z_ranura · Z_dipolo / (η²/4)`, que sería 1, sale entre 0.9 y
1.2 en parte real y hasta 0.35 en la imaginaria de 0.97 a 1.11 GHz, y 0.7-0.75 a 0.90 GHz, con las chapas acabadas en
lugar de infinitas.

## Las piezas y lo que se queda en el aparato

Junto al chasis puede haber más cajas (`pieza` en el lenguaje, una lista de `Chassis` en la biblioteca): la placa, la
batería, la pantalla. Se ponen en orden, así que donde dos se pisan manda la última, y el metal que ya hubiera sigue
siendo metal. Se giran con el chasis, y con `giro: [x, y, z]` se gira alrededor de los tres ejes, en ese orden.

De cada caja de material con pérdidas, y del sustrato del parche, se da la potencia que se queda en ella (la tabla
`exposicion`, o `ExposureField.part_power` y `substrate_power`). La comprobación es un balance: dentro de una caja
gruesa con pérdidas no escapa casi nada, así que lo que se queda en ella y en el sustrato tiene que sumar lo que
entrega la antena, que se mide por otro lado, con la tensión y la corriente de la fuente
(`benchmarks/chassis3d_validation.py --case balance`; caja cúbica de 120 mm a 2450 MHz, sustrato FR-4 con
`tan δ` = 0.02):

| Celda | Caja | Antena | En la caja | En el sustrato | Suma |
|---|---|---|---|---|---|
| 4 mm | 1 S/m, pared de 24 mm | dipolo | 99.6 % | | 99.6 % |
| 4 mm | 1 S/m, pared de 24 mm | parche | 78.5 % | 21.3 % | 99.8 % |
| 6 mm | 1 S/m, pared de 24 mm | dipolo | 100.2 % | | 100.2 % |
| 6 mm | 1 S/m, pared de 24 mm | parche | 68.5 % | 31.7 % | 100.2 % |
| 4 mm | 0.5 S/m, pared de 20 mm | dipolo | 93.4 % | | 93.4 % |
| 4 mm | 0.5 S/m, pared de 20 mm | parche | 70.0 % | 25.4 % | 95.4 % |

Las dos últimas filas tienen menos de una profundidad y media de piel, y lo que falta es lo que la atraviesa. El
reparto del parche cambia con la celda porque sus medidas se ajustan a ella (con 6 mm, el sustrato de 8 mm queda en 6).
Esto comprueba la contabilidad, no que el reparto sea el de un aparato de verdad: no hay medidas con las que comparar.

## Frente a gprMax

Un dipolo de media onda delante de una cubeta plana con un líquido que imita a los tejidos de la cabeza, que es el montaje
con el que se comprueban los equipos de medir SAR. `benchmarks/cross_maxwell3d.py` resuelve la misma malla con gprMax
4.0.1, que emite un pulso en vez de una senoide.

| | 900 MHz, celdas de 5 mm | 2450 MHz, celdas de 2 mm |
|---|---|---|
| `\|E\|²` por vatio en el líquido, ocho profundidades | ≤ 0.02 % | ≤ 0.02 % |
| Impedancia de la antena, gprMax | 50.1 + 0.7j Ω | 35.2 − 41.9j Ω |
| Impedancia de la antena, wavesim | 50.1 + 0.7j Ω | 35.2 − 41.8j Ω |

Los dos usan el mismo método, así que esto comprueba el programa, no el error de la malla: para eso está la esfera.

## El cuerpo entero

Una onda de frente, con el campo eléctrico a lo largo del cuerpo (71 kg, 1.72 m, sin tocar el suelo). SAR media por cada
W/m²:

| Frecuencia | Celda | SAR media (W/kg) |
|---|---|---|
| 40 MHz | 8 mm | 0.0115 |
| **70 MHz** | 8 / 12 / 16 mm | **0.0313 / 0.0314 / 0.0317** |
| 100 MHz | 8 mm | 0.0166 |
| 200 MHz | 8 mm | 0.0091 |
| 450 MHz | 8 mm | 0.0072 |
| 900 MHz | 5 mm | 0.0076 |

El máximo sale a unos 70 MHz, donde el cuerpo mide casi media onda. Es donde lo dan los cálculos publicados con el
maniquí digital japonés TARO, también sin tocar el suelo (Chakarothai et al., Front. Public Health 9, 2021, 725310). Sus
valores sólo están en una figura, así que no se han comparado los números. Con el campo de través absorbe doce veces
menos.

## Límites

- **Un cuerpo pequeño en celdas absorbe de más.** Con un radio de 10 a 20 celdas, entre un 5 y un 17 %. La cabeza a
  900 MHz tiene unas 20; un dedo necesita `resolucion` más fina.
- La SAR en 10 g usa cubos de unos 21 mm. Con celdas de más de 10 mm sólo es orientativa.
- Las antenas son el dipolo recto, la espira cuadrada de una o varias vueltas y el parche sobre su plano de masa,
  todas alineadas con los ejes, y su metal es perfecto. El chasis es una caja recta, de cantos redondeados o de
  sección elíptica, maciza o con paredes de un grosor y con ranuras rectas; las piezas que van con él son cajas rectas
  macizas, de un solo material cada una. Girado, se escalona: un borde inclinado mide lo que la malla deja. Cada lado
  se ajusta a un número par de celdas, así que con celdas de 5 mm una pieza de 6 mm de grueso sale de 10.
- El metal de verdad no se modela con `conductividad`. En el acero la corriente entra una centésima de milímetro a
  1 GHz, mucho menos que una celda, así que para metal sale mejor el conductor perfecto, que es lo que hay sin tocar
  nada. `conductividad` es para carcasas que pierden poco: plásticos cargados, fibra de carbono, materiales que
  absorben.
- La SAR y la potencia absorbida son las del cuerpo. Lo que se queda en la carcasa, las piezas y el sustrato se da
  aparte, sumado por pieza, sin su reparto por dentro ni lo que se calientan.
- El sustrato del parche es uniforme y sin anisotropía, y su conductividad es la de la tangente de pérdidas en la
  frecuencia de la fuente. Con él la resonancia sale un 8-10 % por debajo de la fórmula (en aire, un 2.8 %).
- La bobina de varias vueltas se compara con fórmulas, no con medidas, y las vueltas van en espiral en un plano: no hay
  solenoides ni jaulas de pájaro.
- Una frecuencia en cada cálculo. En un corte, `microondas` sí tiene banda ancha.
- El cuerpo está en el aire, sin suelo. De pie sobre un suelo que conduce, la resonancia baja de frecuencia.
- Una parte del cuerpo se calcula como si estuviera cortada. Cambia poco cerca de la antena y mucho en la SAR media, que
  sólo se compara con su límite en `region: cuerpo`.
- Los límites son los que valen hasta 6 GHz. Por encima, la ICNIRP limita la potencia por superficie de piel.
- Sin comparar con medidas. Los valores de referencia de IEEE 1528 para el maniquí plano no se han podido consultar.
- Hace falta Numba. No usa la tarjeta gráfica.
