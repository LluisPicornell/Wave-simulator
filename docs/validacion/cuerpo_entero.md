# Cuerpo entero en 3D

![Cortes del atlas, radiografía y TAC de rodilla](../img/cuerpo_entero.png)

`wavesim.phantoms.body3d` trae un hombre adulto de 1.72 m en celdas de 2 mm (870 × 339 × 152), con 49 órganos y tejidos.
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
   bronquial; la médula sigue el centro de los agujeros vertebrales; el músculo que falta es lo que queda entre
   músculos y huesos a más de 12 mm de la piel, y el resto es grasa.

5. **Celdas de menos de 2 mm.** Repetir cada celda del atlas dejaría escalones, y en una ecografía cada escalón es un
   eco que no existe. Los contornos se suavizan antes de afinar (`body3d.resample_labels`): en una pendiente de 1 en 6,
   la superficie de la piel pasa de apartarse 0.53 mm del plano a 0.16 mm. A 1 mm los órganos grandes cambian de volumen
   un 1 % como mucho, la cortical entre un 0 y un 9 % según la región y los vasos pierden entre un 7 y un 20 %.

## Contraste con el hombre de referencia

Masas del atlas con las densidades de `materials.xray`, frente al hombre de referencia de la ICRP (publicación 89: 1.76 m
y 73 kg). Los valores de la ICRP están escritos **de memoria**. La publicación no era accesible desde aquí.

| Órgano | Atlas (g) | ICRP 89 (g) |
|---|---|---|
| Cuerpo entero | 70 700 | 73 000 |
| Músculo | 30 530 | 29 000 |
| Grasa | 17 680 | 18 200 |
| Piel | 3 750 | 3 300 |
| Hígado | 1 540 | 1 800 |
| Encéfalo | 1 490 | 1 450 |
| Pulmones | 1 660 | 1 200 |
| Riñones | 204 | 310 |
| Bazo | 117 | 150 |
| Corazón (pared) | 227 | 330 |
| Páncreas | 68 | 140 |
| Tiroides (deducido) | 18 | 20 |
| Suprarrenales | 16 | 14 |

`tests/test_body3d.py` comprueba estas masas, que la piel envuelva todo el cuerpo, que cada órgano esté en su lado y a su
altura, que la médula vaya por dentro del canal y que las fracturas corten el hueso que toca.

## Límites

- Es **una persona**: un hombre joven y delgado. No hay mujer, niño ni otras complexiones, y los riñones, el páncreas y
  la pared del corazón son más pequeños que los de referencia.
- El pulmón pesa de más porque se le da la densidad media de IT'IS (0.39 g/cm³). La referencia, muy inspirado, es 0.26.
- El líquido cefalorraquídeo ocupa 0.8 l y un adulto tiene unos 0.15. El encéfalo de BodyParts3D es menor que su cráneo
  y el hueco se ha repartido entre la corteza y el líquido.
- A 2 mm una cortical fina (costillas, cráneo, muñeca) ocupa una sola celda, y la piel también. Con `dx` menor los
  contornos se suavizan, pero no hay más detalle que el del atlas.
- La mayoría de los músculos profundos y toda la grasa son deducidos.

## Propiedades de los órganos

Se han añadido 19 tejidos a todas las tablas de `wavesim.materials`. De dónde sale cada valor:

| Magnitud | Fuente | ¿Contrastado? |
|---|---|---|
| Dieléctrica | Gabriel 1996 (Cole-Cole) | 12 tejidos, a 64 y 128 MHz, con la tabla de PMC7806143: iguales con cuatro cifras. Cristalino, vítreo, bilis y médula espinal, de memoria |
| Rayos X | ICRU-44, de la base de materiales de GATE | Leídos, salvo diente, cristalino, orina, bilis y tiroides |
| Térmica | IT'IS, de PMC8097345 y PMC4040531 | Leídos, salvo diente, cristalino, orina, bilis y tiroides |
| Resonancia | Stanisz 2005 y de Bazelaire 2004 | No: de memoria |
| Acústica | Duck 1990 e IT'IS | La densidad, sí. Velocidad y atenuación, de memoria |
| Óptica | Jacques 2013 | No: de memoria o estimadas |
