# Corrientes de baja frecuencia en tres dimensiones

`wavesim/em/quasistatic3d.py`, y `impedancia_3d` en el lenguaje. Calcula cómo se reparte la corriente entre electrodos
puestos sobre un `cuerpo_3d` o un tramo de extremidad: tomografía de impedancia, estimulación, electrocardiograma y
electroencefalograma. La ecuación es la del [caso 2D](eit.md), `div(σ* ∇φ) = 0`, con el modelo completo de electrodo.
Cambian cuatro cosas:

- **La malla es gruesa y la anatomía no.** Las celdas del cálculo son el doble de las del cuerpo, y la conductancia
  entre dos sale de las finas que hay entre sus centros. Con celdas gruesas de un solo tejido, la piel queda a trozos y
  deja de conducir.
- **La piel es la de debajo de la capa córnea.** La «piel seca» de las tablas reparte esa capa por todo el espesor. Bajo
  un electrodo con gel se usa 0.41 S/m, la media de McCann et al. (Brain Topogr. 32, 2019, 825). `piel: seca` vuelve a la
  tabla.
- **El músculo de brazos y piernas conduce mejor a lo largo**, 5.6 veces más que a través (Corović et al., Med. Biol.
  Eng. Comput. 48, 2010, 637).
- **En la cabeza, por debajo de 1 kHz, el cerebro, el cráneo y el líquido usan las medias de McCann et al.** Las tablas
  dan ahí un cerebro diez veces más resistente que lo medido.

Las pruebas están en `tests/test_quasistatic3d.py` y `tests/test_lang_impedancia3d.py`.

## Frente a soluciones exactas

| Prueba | Celda | Error |
|---|---|---|
| Bola aislada de 5 cm con electrodos puntuales: tensiones (función de Neumann) | 2 mm | 0.4-2.1 % |
| | 1 mm | ≤ 1.1 % |
| | 0.7 mm | ≤ 0.7 % |
| Cilindro con electrodos que cubren las tapas, con y sin contacto | 1-2 mm | ≤ 0.6 % |
| El mismo con un disco de medio radio (resistencia de estrechamiento de Yovanovich) | 1-2 mm | ≤ 1 % |
| con un disco de un cuarto del radio | 1-2 mm | 1.8-3.2 % |
| | 0.5 mm | 0.1 % |
| Dipolo de corriente en el centro de la bola: lo que capta cada electrodo | 2 mm / 1 mm | 1.8 % / 1.0 % |
| Dipolo a media distancia del borde | 2 mm / 1 mm | 2.6 % / 1.3 % |
| Dipolo paralelo a la superficie, a 15 mm de ella | 2 mm / 1 mm | 17.5 % / 5.8 % |
| Sensibilidad (jacobiano) frente a diferencias finitas, con fibras y celdas del doble | | 1e-7 |
| Potencia en los tejidos más la de los contactos, frente a la que ponen los electrodos | | ≤ 1e-5 |

Un electrodo que lleva corriente necesita unas cuatro celdas de diámetro para que su tensión salga a un 2-3 %. Los que
sólo miden no tienen ese problema. Un dipolo cerca de la superficie, como los de la corteza en el electroencefalograma,
pide celdas de 1 mm.

## Frente a medidas en personas

**Campo en el cerebro al estimular.** Huang et al. (eLife 6, 2017, e18834, con la corrección de 2018, e35178) midieron con
electrodos dentro del cráneo de diez pacientes y ajustaron con ello un modelo de cada cabeza. Con 1 mA de la frente a la
nuca y electrodos de 2 × 2 cm:

| Campo en el cerebro [V/m] | Huang et al. | wavesim, 3 mm | 2 mm | 1.5 mm |
|---|---|---|---|---|
| percentil 95 | 0.14 ± 0.02 | 0.19 | 0.16 | 0.18 |
| máximo | 0.28 ± 0.06 | | | |
| percentil 99.9 | | 0.52 | 0.34 | 0.46 |

El campo en la mayor parte del cerebro queda dentro de lo que varía de una persona a otra o un poco por encima. El máximo
de una sola celda no vale: en las esquinas de los escalones entre el líquido y la corteza llega a 1-1.5 V/m, y no baja al
afinar. Por eso `tejidos` da el 1 % más alto y no el máximo. El percentil 95 de Huang et al. es del conjunto de sus
montajes; el de aquí, del de la frente a la nuca.

**Resistencia de la mano al pie a 50 kHz**, dividida por la altura (1.76 m), con los cuatro electrodos de la
bioimpedancia:

| | R/H [Ω/m] | Xc/H [Ω/m] |
|---|---|---|
| hombres que hacen CrossFit (Heliyon 10, 2024, e29139) | 255 ± 33 | 34 ± 5 |
| hombres mayores sin sarcopenia (Sensors 23, 2023, 7090) | 267 ± 22 | 28 ± 3 |
| wavesim, celdas de 8, 6 y 4 mm | 436, 423, 388 | 27, 26, 23 |
| el mismo sin fibras en el músculo, 6 y 4 mm | 585, 543 | 35, 31 |
| con la piel seca, 6 mm | 468 | 31 |

Sale **un 45-50 % alta**. La muñeca, el tobillo y la rodilla, 30 cm entre los tres, ponen más de un tercio de la caída:
ahí este cuerpo tiene poco músculo y casi todo es hueso, grasa y tendón. Además las fibras se toman paralelas al eje del
cuerpo, y en el antebrazo se apartan 10-12°. No se ha ajustado nada para acercarla. Los resultados que son un cociente o
un cambio, como la tomografía, dependen mucho menos de esto.

**Corazón.** Un dipolo de 6.4 mA·mm hacia abajo y a la izquierda deja 1.0 mV en la derivación II, que es lo habitual en un
adulto. No es una comprobación, porque la fuerza del dipolo se ha elegido; dice qué orden de magnitud hay que poner.

## Tomografía

GREIT se entrena con cada cuerpo, como en 2D, con un objetivo en el centro de cada bloque. En un tanque de 5 cm de radio
con músculo, 16 electrodos por anillo y una bola de sangre:

| Anillos | Bola [mm] | Dónde sale [mm] |
|---|---|---|
| uno | (0, 25, 0), radio 8 | (2, 30, 0) |
| uno | (15, 25, 0), radio 8 | (2, 28, 0) |
| dos, a ±20 mm | (12, 0, −30), radio 8 | (14.5, 0, −32.6) |
| dos, a ±20 mm | (0, 0, 0), radio 10 | (0, 0, 0) |

Con un anillo no se sabe a qué altura está algo que no esté en su plano: la segunda fila sale en el plano de los
electrodos. En el tórax, con dos anillos separados 60 mm, una bola de sangre de 30 mm de radio en (1250, 80, 185) mm sale en
(1251, 82, 187) con celdas de 5 mm y en (1250, 81, 183) con celdas de 7. La comparación no lleva ruido, y las dos medidas
comparten malla y anatomía: con datos reales sale peor.

## Rendimiento

El sistema se resuelve con gradiente conjugado complejo y un multigrid 3D: 8-13 iteraciones en un tanque y 28-37 en el
cuerpo entero. Con cuatro núcleos, unos 0.9 s por electrodo y millón de celdas. Hace falta Numba. No usa la tarjeta
gráfica.

## Límites

- Las fibras del músculo van a lo largo del cuerpo en brazos y piernas. En el tronco y en el corazón, y en la sustancia
  blanca, la conductividad es la misma en todas direcciones.
- La piel es una sola capa. La impedancia de la capa córnea se pone como `contacto` del electrodo.
- Un cinturón alrededor del tronco aparta los brazos por debajo de la axila; no los levanta.
- Es una corriente alterna estacionaria. No hay excitación de nervios ni de músculo: el campo dice si puede haberla.
