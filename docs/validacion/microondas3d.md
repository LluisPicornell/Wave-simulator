# Microondas y ondas de radio en tres dimensiones

`wavesim/em/maxwell3d.py` y `wavesim/em/sar.py`, y `microondas_3d` en el lenguaje. Calcula el campo dentro de un
`cuerpo_3d` o de un tramo de extremidad, y cuánta potencia absorbe cada tejido, con una onda que llega de lejos o con una
antena cerca de la piel. Son las ecuaciones de Maxwell completas, en una malla de Yee y a una frecuencia.

- **Tejidos.** La permitividad y la conductividad de Gabriel a la frecuencia de trabajo. Cada arista de la malla lleva la
  media de las cuatro celdas que la tocan.
- **Onda plana.** Entra por las caras de una caja que rodea al cuerpo. Se inyecta la que cumple las ecuaciones de la
  malla, no las del continuo, y por eso en el vacío no se escapa nada por las caras.
- **Antena.** Un hilo de metal perfecto con una fuente de 50 Ω en el centro. Los resultados se dan por la potencia que
  entrega, no por la que tendría disponible la fuente.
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
- La única antena es el dipolo, recto y a lo largo de un eje. No hay cajas de móvil, parches ni bobinas de resonancia.
- Una frecuencia en cada cálculo. En un corte, `microondas` sí tiene banda ancha.
- El cuerpo está en el aire, sin suelo. De pie sobre un suelo que conduce, la resonancia baja de frecuencia.
- Una parte del cuerpo se calcula como si estuviera cortada. Cambia poco cerca de la antena y mucho en la SAR media, que
  sólo se compara con su límite en `region: cuerpo`.
- Los límites son los que valen hasta 6 GHz. Por encima, la ICNIRP limita la potencia por superficie de piel.
- Sin comparar con medidas. Los valores de referencia de IEEE 1528 para el maniquí plano no se han podido consultar.
- Hace falta Numba. No usa la tarjeta gráfica.
