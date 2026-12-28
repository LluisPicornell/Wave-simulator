# Cuerpo entero en 3D

![Cortes del atlas, radiografía y TAC de rodilla](../img/cuerpo_entero.png)

`wavesim.phantoms.body3d` trae un hombre adulto de 1.72 m en celdas de 2 mm (870 × 339 × 152), con 49 órganos y
tejidos (50 con la mama, que no está en el atlas y se añade aparte).
La anatomía es la de [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/): *BodyParts3D, © The Database
Center for Life Science licensed under CC Attribution 4.0 International*. El archivo del paquete
(`wavesim/phantoms/datos/cuerpo_2mm.npz`, 0.7 MB) es una obra derivada: las mallas se han voxelizado y completado como se
explica abajo.

```python
from wavesim.phantoms import BodyFracture, body_phantom

cuerpo = body_phantom()                                            # entero, a 2 mm
pierna = body_phantom("pierna", dx=1e-3, side="derecha",
                      fracture=BodyFracture("tibia", position=0.4, gap=3e-3, tilt_deg=30, side="derecha"))
corte = body_phantom("abdomen").slice_x(1.12)                      # corte transversal para los simuladores 2D
cuerpo.organ_masses()["liver"]                                     # 1.54 kg
```

Los nombres de las regiones están en `body3d.REGIONS` y los de los órganos, en `organs.ORGANS`.

## Cómo está hecho

`python -m wavesim.datasets.bodyparts3d carpeta` descarga las mallas (136 MB) y rehace el atlas en unos dos minutos. Con
`--dx 1` da uno de 1 mm, que se usa con `body_phantom(..., atlas="cuerpo.npz")`.

1. **Voxelizado** (`datasets/voxelize.py`). Una celda es de una pieza si su centro queda dentro, contando las vueltas de
   la superficie a lo largo de un rayo. El volumen de una esfera difiere un 0.4 % del de su malla.
2. **Huesos.** Las mallas sólo dan la superficie exterior. La cortical, el esponjoso y la cavidad medular se dibujan por
   profundidad, con el grosor de cada hueso.
3. **Piel.** La de BodyParts3D es una lámina de 2 mm con aberturas. Se separa el exterior del interior y se cubre lo que
   quedaba al aire (un 2 % de la superficie). Los ojos están abiertos.
4. **Lo que falta en las mallas.** Pulmones, médula espinal, líquido cefalorraquídeo, tiroides, faringe y parte de los
   músculos no vienen o vienen incompletos. Se **deducen**: el pulmón es el hueco de la caja torácica unido al árbol
   bronquial; la médula sigue el centro de los agujeros vertebrales; el músculo que falta en el tronco es lo que queda
   junto a músculos y huesos a más de 12 mm de la superficie, y el resto es grasa. En brazos y piernas los músculos de la
   base están todos, pero acaban a 10-12 mm de la superficie. Crecen hasta 8 mm, que son 2 de piel y 6 de grasa: la media
   de siete sitios de brazo, antebrazo, muslo y pierna medidos con ecógrafo en 59 hombres (Abe et al., J. Frailty Aging
   8, 2019, PMC12275733).

5. **Celdas de menos de 2 mm.** Repetir cada celda del atlas dejaría escalones, y en una ecografía cada escalón es un
   eco que no existe. Los contornos se suavizan antes de afinar (`body3d.resample_labels`): en una pendiente de 1 en 6,
   la superficie de la piel pasa de apartarse 0.53 mm del plano a 0.16 mm. A 1 mm los órganos grandes cambian de volumen
   un 1 % como mucho, la cortical entre un 0 y un 9 % según la región y los vasos pierden entre un 7 y un 20 %.

## Contraste con el hombre de referencia

Masas del atlas con las densidades de `materials.xray`, frente al hombre de referencia de la ICRP (1.76 m y 73 kg). La
publicación 89 no cuenta la sangre que hay dentro de cada órgano; la 133 sí. Las dos se han leído en artículos que las
reproducen: la 89 en la tabla 2 de PMC3859249 y la 133 en la tabla 6 de PMC9418401.

| Órgano | Atlas (g) | ICRP 89, sin sangre (g) | ICRP 133, con sangre (g) |
|---|---|---|---|
| Cuerpo entero | 70 550 | 73 000 | 73 000 |
| Músculo | 28 940 | 29 000 * | 29 800 |
| Grasa | 19 120 | 18 200 * | 17 500 |
| Piel | 3 750 | 3 300 | 3 470 |
| Hígado | 1 540 | 1 800 | 2 360 |
| Encéfalo | 1 490 | 1 450 | 1 520 |
| Pulmones | 1 660 | | 1 200 |
| Riñones | 204 | 310 | 422 |
| Bazo | 117 | 150 * | 228 |
| Corazón (pared) | 227 | 330 | 386 |
| Páncreas | 68 | 140 | 174 |
| Tiroides (deducido) | 18 | 20 * | 23 |
| Suprarrenales | 16 | 14 | 17 |

\* Escrito de memoria: esa tabla no los trae.

`tests/test_body3d.py` comprueba estas masas, que la piel envuelva todo el cuerpo, que cada órgano esté en su lado y a su
altura, que la médula vaya por dentro del canal y que las fracturas corten el hueso que toca.

## Complexiones

El atlas es un hombre de 1.72 m y 70.7 kg. Con `Build` (`estatura`, `anchura` y `grasa` en `cuerpo_3d`) se le cambia
la talla y el grosor de la grasa, sin otro atlas; las proporciones y las mamas van en el apartado siguiente:

- La talla estira el cuerpo entero, huesos y vísceras incluidos: son las mismas proporciones a otro tamaño. La masa
  va como `estatura · anchura²`.
- La grasa se añade o se quita debajo de la piel, y sólo donde el atlas ya tiene grasa subcutánea, así que no engorda
  la cara ni los dedos. El músculo, el hueso y las vísceras se quedan exactamente como estaban.

Medido en el cuerpo entero a 4 mm (kg):

| complexión | total | grasa | músculo | piel | cortical |
|---|---|---|---|---|---|
| atlas | 70.7 | 19.0 | 29.0 | 3.74 | 4.47 |
| estatura 1.60 m | 65.6 | 17.7 | 27.0 | 3.48 | 4.14 |
| estatura 1.85 m | 75.9 | 20.5 | 31.2 | 4.00 | 4.80 |
| anchura 108 % | 82.4 | 22.2 | 33.9 | 4.40 | 5.11 |
| grasa +10 mm | 87.4 | 35.2 | 29.0 | 4.42 | 4.40 |
| grasa −6 mm | 63.4 | 12.2 | 28.8 | 3.67 | 4.43 |

La piel sigue siendo una capa de una celda y su masa cambia sólo con la superficie. La grasa se calcula siempre en la
malla del atlas, antes de pasar a la celda que se pida, para que la capa que se mueve mida lo que mide de verdad; en
el cuerpo entero eso cuesta unos 8 segundos. Con la grasa la malla crece, así que la cortical, que es de una o dos
celdas, cae en otro sitio y su masa medida se mueve hasta un 3 % aunque el hueso sea el mismo. `tests/test_complexion.py`
comprueba las masas, que lo de dentro nunca quede al aire y que el músculo y el hueso no cambien con la grasa.

## Proporciones y mamas

Con la talla sola el cuerpo es siempre el mismo a otro tamaño. `piernas`, `cabeza` y `mamas` (en `Build`, `legs`,
`head` y `breasts`) cambian el reparto, que es lo que de verdad separa a un niño de un adulto:

- **Piernas**: se estira lo que queda por debajo de la entrepierna, que en el atlas está al 45 % de la estatura. Los
  pies se quedan en el suelo y el tronco sube o baja entero, sin cambiar.
- **Cabeza**: lo que queda por encima del cuello cambia de tamaño en los tres ejes. El cuello, donde el cuerpo se
  estrecha, hace de transición en un tercio del tramo, para que el contorno no dé un escalón. El factor es sobre el
  cuerpo, así que en un cuerpo encogido hay que pedir más para que la cabeza salga igual de grande.
- **Mamas**: el atlas es un hombre y no las tiene. Cada una es un medio elipsoide apoyado en la pared del pecho, de
  grasa con un núcleo de glándula que se lleva la mitad de la masa. Dónde van sale del pulmón: a un 42 % de su altura
  desde abajo y a un 70 % de su semiancho, así que acompañan a la talla y a la anchura. Lo que cae dentro del cuerpo
  no cambia nada, de modo que la mama se pega a la piel sin dejar hueco por los lados, y la piel que queda debajo
  pasa a ser grasa. El tamaño se ajusta en tres pasadas a los kilos que se piden, contando sólo lo que se añade.

Las tres cosas van antes que la talla, así que la estatura que se pida sale entera: lo que cambia es el reparto.

Medido en el cuerpo entero a 4 mm:

| complexión | estatura (m) | entrepierna | cabeza (ancho) | estaturas por cabeza | masa (kg) | grasa | músculo | glándula |
|---|---|---|---|---|---|---|---|---|
| atlas | 1.72 | 45 % | 156 mm | 7.5 | 70.7 | 19.0 | 29.0 | 0 |
| piernas 85 % | 1.60 | 41 % | 156 mm | 6.9 | 67.6 | 18.5 | 27.3 | 0 |
| piernas 115 % | 1.84 | 48 % | 156 mm | 7.9 | 73.5 | 19.6 | 30.7 | 0 |
| cabeza 120 % | 1.77 | 43 % | 192 mm | 6.4 | 73.9 | 19.4 | 29.3 | 0 |
| mamas 1 kg | 1.72 | 45 % | 156 mm | 7.5 | 71.5 | 19.4 | 28.9 | 518 g |
| mujer de 1.63 m, mamas 900 g | 1.63 | 45 % | 148 mm | 7.5 | 58.7 | 15.9 | 23.7 | 478 g |
| niño de 1.10 m | 1.10 | 34 % | 152 mm | 5.1 | 21.0 | 5.4 | 7.5 | 0 |

El niño es `estatura: 1100 mm, anchura: 65 %, piernas: 80 %, cabeza: 145 %`: un cuerpo pequeño con la cabeza casi del
tamaño de la de un adulto, que es lo que se ve en un niño de verdad. Sin tocar la cabeza, el mismo cuerpo se queda en
7.0 estaturas por cabeza y 100 mm de ancho de cráneo, que no es de nadie. La mujer es el atlas a 1.63 m y al 93 % de
ancho, con las mamas puestas.

Los kilos de mama salen con un 3 % de más (la piel que la cubre pesa algo más que la grasa que sustituye) y la mitad
es glándula: en el tórax, 1 kg pedido son 1.027 kg medidos con celdas de 2 mm y otros tantos con las de 6, y 1.096 con
las de 4, porque el bulto es pequeño y se redondea de otra manera en cada malla. En la tabla de arriba, la masa total
de cada fila lleva además el error que mete remuestrear el cuerpo entero a 4 mm, que es de unos cientos de gramos.
`tests/test_complexion.py` comprueba que cada factor cambia sólo lo suyo, que la estatura pedida sale entera, que las
mamas pesan lo que se pide y que nada de esto deja tejido al aire.

## Límites

- Es **una persona**: un hombre joven y delgado, al que se le pueden cambiar la talla, la grasa, el largo de las
  piernas y el tamaño de la cabeza, y al que se le pueden poner mamas (ver arriba). Lo de dentro sigue siendo suyo: no
  hay pelvis de mujer ni útero, los órganos de un niño no cambian de proporción entre ellos (el encéfalo de un niño
  pequeño pesa casi lo que el de un adulto, y aquí encoge con el resto) y el reparto de grasa es el mismo para todos.
  Los riñones, el páncreas y la pared del corazón son más pequeños que los de referencia.
- Las proporciones **las pone quien simula**: aquí no hay tablas de crecimiento que digan cuánto mide la pierna o la
  cabeza a cada edad. Lo que se da es la medida del atlas (entrepierna al 45 % de la estatura, 7.5 estaturas por
  cabeza) para poder partir de ella.
- La talla baja hasta la mitad de la del atlas, o sea 86 cm, que es un niño de año y medio. Más abajo no, y a esas
  tallas cada órgano es ya de pocas celdas.
- El pulmón pesa de más porque se le da la densidad media de IT'IS (0.39 g/cm³). La referencia, muy inspirado, es 0.26.
- El líquido cefalorraquídeo ocupa 0.8 l y un adulto tiene unos 0.15. El encéfalo de BodyParts3D es menor que su cráneo
  y el hueco se ha repartido entre la corteza y el líquido.
- A 2 mm una cortical fina (costillas, cráneo, muñeca) ocupa una sola celda, y la piel también. Con `dx` menor los
  contornos se suavizan, pero no hay más detalle que el del atlas.
- La mayoría de los músculos profundos del tronco y toda la grasa son deducidos. En la superficie de brazos y piernas el
  grosor de la grasa es el mismo en todas partes; en una persona cambia de un sitio a otro (0.5 cm en la pierna y 0.8 en
  el muslo).

## Propiedades de los órganos

Se han añadido 19 tejidos a todas las tablas de `wavesim.materials`. De dónde sale cada valor:

| Magnitud | Fuente | ¿Contrastado? |
|---|---|---|
| Dieléctrica | Gabriel 1996 (Cole-Cole) | 12 tejidos, a 64 y 128 MHz, con la tabla de PMC7806143: iguales con cuatro cifras. Vítreo, bilis y médula espinal, a 297 MHz, con la de PMC10624254 |
| Rayos X | ICRU-44, de la base de materiales de GATE | Leídos, salvo diente, cristalino, orina, bilis y tiroides |
| Térmica | IT'IS, de PMC8097345 y PMC4040531 | Leídos, salvo diente, orina, bilis y, en el tiroides, todo menos el riego |
| Resonancia | Stanisz 2005 y de Bazelaire 2004 | Leídos en artículos que los recogen |
| Acústica | Duck 1990 e IT'IS | La densidad, sí. Velocidad, atenuación y B/A, en seis órganos, con medidas de 2025 |
| Óptica | Jacques 2013 | El índice y la anisotropía, sí. La absorción y la dispersión son estimaciones por composición |

Los valores, uno a uno, en [propiedades](propiedades.md).
