# Atlas anatómico del cuerpo entero (BodyParts3D)

Código: `wavesim/body/` — `model.py` (interfaz común `BodyMesh`, `Bone`,
`BodyModel`), `download.py` (descarga), `bp3d.py` (lectura de los OBJ y caché),
`mapping.py` (FMA → tejidos), `voxelize.py` y `_numba_voxel.py` (voxelización,
distancia, decimado), `atlas.py` (`MeshAtlas`, `BodyParts3DAtlas`),
`fracture.py` (fracturas en coordenadas del hueso), `synthetic.py` (mallas de
prueba). Tests: `tests/test_body_atlas.py` (15 tests, ~10 s; los 5 que usan
BodyParts3D se saltan si no está descargado). Banco y figura:
`benchmarks/body_atlas.py --figure` → `docs/img/atlas.png`.

![Atlas](../img/atlas.png)

## Fuente, versión y licencia

- **BodyParts3D release 4.0** (16-5-2013), varón adulto japonés (1.73 m),
  árbol IS-A: 2234 mallas OBJ elementales (6.7 M triángulos; "polygon reduction
  rate 99 %", la única resolución publicada). Es la versión más reciente del
  directorio `LATEST` del LSDB Archive
  (<https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html>).
- `python -m wavesim.body.download` descarga a `$WAVESIM_CACHE/bodyparts3d/4.0`
  (por defecto `~/.cache/wavesim/...`, nunca al repositorio), reanudable con
  `Range` y verificado con tamaño y SHA-256 fijados en el código:

  | fichero | bytes | SHA-256 |
  |---|---|---|
  | `isa_BP3D_4.0_obj_99.zip` | 142 903 898 | `40665852c49f…7cd409e` |
  | `isa_parts_list_e.txt` | 128 086 | `ab7796deedd4…69780513` |
  | `isa_element_parts.txt` | 1 142 159 | `a3de74423f94…817cbeaf` |
  | `isa_inclusion_relation_list.txt` | 207 664 | `26e7d818e03a…3f5b07564`* |

  Total 144.4 MB (\*sumas completas en `download.FILES`).
- **Licencia** (página "License" de la base de datos, actualizada el
  27-2-2025): Creative Commons Attribution 4.0 International. Atribución
  exigida, literal: *"BodyParts3D, © The Database Center for Life Science
  licensed under CC Attribution 4.0 International"*
  (`download.ATTRIBUTION`; se escribe en `LICENSE_BodyParts3D.txt` junto a los
  datos y en el JSON de `write_display_json`). Las cabeceras de los OBJ de 2013
  aún citan la licencia anterior (CC BY-SA 2.1 Japón); vale la de la página
  actual. CC BY 4.0 permite redistribuir modelos derivados con atribución; aun
  así el repositorio sólo contiene código: las cachés derivadas (mallas en
  `.npz`, campos, mallas decimadas) se generan en la máquina del usuario.
- Referencia: Mitsuhashi N. et al., *BodyParts3D: 3D structure database for
  anatomical concepts*, Nucleic Acids Res. 37:D782-5, 2009 (PMID 18835852).
- Datos no fiables: el zip no se extrae (se leen sus `.obj` en memoria), de
  cada OBJ sólo se interpretan `v`, `f` y la cabecera; nada se ejecuta.

Coordenadas: BodyParts3D usa mm con +X a la izquierda, +Y posterior, +Z arriba
(comprobado: corazón en +X, esternón en −Y respecto a las vértebras). Se pasan
al marco común (m, +x izquierda, +y anterior, +z arriba, suelo en z = 0,
origen entre los pies). **Ese marco común es levógiro** (x × y = −z); las caras
se reordenan para que la normal por la regla de la mano derecha salga hacia
fuera. Un visor que trate las coordenadas como dextrógiras verá el cuerpo
reflejado izquierda-derecha.

## Mapeo FMA → tejidos

Primera regla que reconoce la parte (`mapping.RULES`), por concepto compuesto
FMA (`isa_element_parts.txt`) o por nombre; la prioridad decide los
solapamientos (gana la mayor).

| tejido (prioridad) | partes | n | volumen de mallas |
|---|---|---|---|
| hueso: cortical + médula/trabecular (80) | "bone organ" FMA5018 y nombres de huesos | 206 | 5.4 L |
| `tooth` (90), `disc` (72), `cartilage` (70) | dientes; discos intervertebrales; cartílagos costales, laríngeos, nasales, oreja | 28 / 23 / 30 | 23 / 126 / 132 cm³ |
| `tendon` (65) | ligamentos, tendón calcáneo, retináculos, membranas interóseas, cintilla iliotibial, línea alba, tienda del cerebelo; córnea y esclera | 54 | 0.3 L |
| `nerve` (52) | nervios y ganglios (casi sólo los orbitarios: BodyParts3D 4.0 no trae los nervios periféricos), retina | 42 | 8 cm³ |
| `blood` (50) | arterias y venas sistémicas, pulmonares y coronarias (FMA50722), cavidades cardiacas, coroides | 1041 | 1.7 L |
| `heart` (48) | paredes de aurículas y ventrículos, músculos papilares, válvulas | 19 | 256 cm³ |
| `csf` (55) | ventrículos cerebrales, acueducto, plexos coroideos | 11 | 34 cm³ |
| `brain_grey` (42) / `brain_white` (40) | 32 circunvoluciones, lóbulo occipital, cerebelo, núcleos / sustancia blanca, cuerpo calloso, tronco | 68 / 28 | 0.92 / 0.44 L |
| `vitreous`, `lens` (45-46) | vítreo, cámara anterior; cristalino | 6 | 10 cm³ |
| `liver`, `kidney`, `spleen`, `stomach`, `intestine` (30) | segmentos hepáticos; riñones y suprarrenales; bazo; estómago; duodeno, yeyuno, íleon, colon, recto, esófago (incluye el páncreas) | 86 | 5.0 L |
| `bladder` (31) | vejiga, vesícula, vías biliares | 20 | 95 cm³ |
| páncreas → `liver` (29) | sin clave propia: parénquima glandular blando | (3) | 129 cm³ |
| `fat_visceral` (20) | mesenterio, mesocolon, timo (graso en el adulto) | 3 | 58 cm³ |
| `cartilage` + aire (45) | tráquea y bronquios principales: cáscara de 2 mm de cartílago con aire dentro | 3 | 56 cm³ |
| `lung` (44) | árboles bronquiales segmentarios (dentro del pulmón) | 98 | 68 cm³ |
| `muscle` (10-15) | "muscle organ" FMA5022 y el resto (glándulas, lengua, genitales, faringe) | 464 | 19.4 L |
| excluidas | pelo, cejas, vello; la piel se usa como superficie | 4 | — |

**Tejidos nuevos.** El mapeo usa las claves `lung`, `brain_grey`,
`brain_white`, `csf`, `liver`, `kidney`, `spleen`, `heart`, `stomach`,
`intestine`, `bladder`, `cartilage`, `tendon`, `disc`, `vitreous`, `lens`,
`tooth`, `nerve`, `red_marrow`, `fat_visceral`, ya presentes en
`wavesim.materials` tras la fusión. Si alguna faltara (rama sin esos tejidos),
`mapping.resolve` la sustituye en tiempo de ejecución por el tejido existente
de la tabla única `TISSUE_FALLBACK` (pulmón → aire, LCR/vejiga/vítreo → agua,
cartílago/tendón/disco/nervio → fascia, diente → cortical, órganos → músculo…)
y `meta["tissue_substitutes"]` lo dice.

**Huesos.** BodyParts3D da la superficie exterior. La cortical son las celdas a
menos de `t` de esa superficie (transformada de distancia euclídea exacta dentro
de la máscara del hueso); dentro, médula amarilla en la diáfisis de los huesos
largos y trabecular en sus extremos y en el resto. `t` (`mapping.BONE_CORTEX`):
fémur 6 / 1.5 mm (diáfisis / epífisis), tibia 4 / 1.5, peroné 2 / 1, húmero
4 / 1.2, radio y cúbito 2.5 / 1, clavícula 2 / 1, metacarpianos, metatarsianos y
falanges 1.5 / 0.6, bóveda craneal 1.8, mandíbula 2.5, costillas 1, vértebras
0.8, coxal, escápula y esternón 1, resto 0.8 mm. Los de tibia, peroné, radio,
cúbito y fémur son los de `limb.CROSS_PRESETS` (coherentes con `limb_3d`); el
resto son estimaciones redondeadas de anatomía descriptiva (±50 %, no medidas
en este sujeto). La diáfisis es el tramo s ∈ [0.22, 0.78] del eje (transición
suave de 0.1). `BodyType.cortex` escala `t`.

**Piel y grasa.** La piel de BodyParts3D es una cáscara de dos superficies
cerradas (3.4 L entre ambas); la superficie del cuerpo es la exterior (su mayor
componente conexa, 69.7 L). Desde ella se generan piel (1.5 mm ×
`BodyType.skin`) y grasa subcutánea (grosor por región × `BodyType.fat`,
`mapping.FAT_BY_REGION`: muslo 12, pierna 5, antebrazo 4 mm como
`CROSS_PRESETS`; cabeza 4, cuello 5, tórax 10, abdomen 18, pelvis 15, brazo 6,
mano 2, pie 3 mm, estimaciones no verificadas). La grasa sustituye al músculo
y al relleno, no a huesos ni órganos. La región de cada punto es la del
segmento más cercano en unidades de su radio típico: un segmento por hueso de
cabeza, cuello y extremidades (eje PCA) y tres verticales en el tronco (pelvis,
abdomen y tórax entre la cadera, la apófisis xifoides y el manubrio). El
contorno del cuerpo es fijo: un tipo de cuerpo obeso engrosa la grasa hacia
dentro (sustituye músculo), no hincha el contorno.

**Relleno.** Lo que no ocupa ninguna malla dentro del cuerpo es pulmón en la
cavidad torácica, LCR en la craneal y músculo en el resto. Las cavidades se
calculan una vez a 2.5 mm y se guardan en la caché: celdas libres encerradas
en cada corte axial por huesos, cartílagos y músculos (tórax; con un cierre de
5 mm) o por la bóveda craneal (cráneo), por encima del diafragma (tórax) o a
menos de 10 mm del encéfalo (cráneo), y en `sample` se interpolan
trilinealmente (> 0.5).

## Voxelización en el marco de la sonda

`sample(center, axes, size, dx, fractures)` rasteriza directamente en el marco
orientado, con la convención de `wavesim.body.model`: `center` es el centro del
bloque y las coordenadas locales están centradas en 0 (`anchor="top"` la
cambia: `center` en la cara superior y z de 0 a Lz, como `limb_3d`). Fuera del
cuerpo, aire (o `background="gel"`, agua); máscaras "body" y "exterior".
`probe_pose(hueso, position, side, depth)` da `(center, axes)` sobre la piel
encima de un hueso. `wavesim.body.load_body("auto")` elige este atlas
(`atlas.load_atlas`) cuando está en la caché.

- **Paridad de rayos paralelos** a lo largo de x local: para cada columna se
  cuentan los cruces de la recta con los triángulos (rasterización 2D del
  triángulo proyectado, coordenada del cruce por baricéntricas) y una suma
  acumulada da los cruces antes de cada celda; impar = dentro. Sólo las
  mallas cuya caja corta el bloque; en las grandes (> 20 000 triángulos) una
  **rejilla de triángulos** (celdas de 2 cm, construida una vez por malla)
  descarta los que no proyectan sobre la sección del bloque.
- **Agujeros**: una columna con un total impar de cruces atraviesa un agujero;
  si hay alguna, se repite con rayos en y y en z y cada celda vota entre las
  direcciones válidas (empate → dentro). Los rayos que pasarían exactamente por
  una arista se evitan desplazando las columnas 1.6·10⁻³ de celda.
- Prioridad: las mallas se pintan de menor a mayor prioridad.
- Las cáscaras (cortical, tráquea, piel) necesitan la distancia a la superficie
  aunque esté fuera del bloque: se voxelizan en el bloque más un margen
  (cortical máxima + 1 celda) que luego se recorta. La grasa lejos de la
  superficie usa además la profundidad gruesa (3 mm) del cuerpo entero.
- Backends `numpy` / `numba` (`auto`): los cruces y la transformada de
  distancia tienen núcleo Numba; el resultado es idéntico.

## Fracturas

`fractures=[(nombre_de_hueso, Fracture3D)]` (`bones()` da los nombres: p. ej.
`tibia_derecha`, `radio_izquierdo`, `femur_derecho`, `fifth_metatarsal_bone`…).
Marco del hueso: x a lo largo del eje PCA desde `Bone.axis_start` (proximal:
el extremo alto; en el pie el del talón, en las costillas el vertebral, en la
clavícula el medial) hacia `axis_end`, **con x = 0 en `axis_start`**
(`Fracture3D.position` = distancia desde el extremo proximal, como fija
`wavesim.body.model`);
−z = cara anterior (dorso en el pie), que es el ángulo 0 de
`arc_center_deg`. Todos los parámetros de `Fracture3D` (planar, oblicua,
incompleta por `depth_fraction` o `span`, en arco, espiroidea, desplazada en z
e y, edema con bolsas, reacciones, microfracturas, hematoma) con las mismas
fórmulas y la misma superficie rugosa por semilla que `limb_3d`, sobre las
celdas reales del hueso; lo que necesita un radio usa el cilindro equivalente
de la sección en `position` (centro y radio mediano de la malla). El fragmento
distal desplazado se voxeliza trasladando la malla y su cortical se calcula
con su propia distancia. Máscaras "fracture", "hematoma", "edema" y "body".

## Validación medida

| comprobación | medido | referencia | tolerancia del test |
|---|---|---|---|
| esfera r = 10 mm a 0.25 mm (NumPy y Numba) | 4.1845 cm³ | analítico 4.1888, malla 4.1846 | 0.4 % / 0.2 % |
| esfera sin el casquete (agujero de 20 caras) | 0.0 % de celdas distintas | esfera cerrada | < 0.1 % |
| cilindro oblicuo en un marco girado al azar, 0.4 mm | +0.004 % | π r² L | 2 % |
| transformada de distancia NumPy y Numba | error < 1e-5 | fuerza bruta | 1e-5 |
| pierna sintética (cilindros de `CROSS_PRESETS`) frente a `limb_3d` sin rugosidad, 0.5 mm | 99.7 % de celdas iguales; fracciones ±0.001 (cortical 3.06 % frente a 3.00 %) | `limb_3d` | > 99 %, ±0.004 |
| fractura transversal en la tibia sintética frente a `limb_3d` | fractura 1826 / 1806 celdas, hematoma 8620 / 8598, edema 15028 / 15276 | `limb_3d` | ±10 % |
| fractura desplazada 2 mm | centro del fragmento distal desplazado 2.0 mm | 2 mm | ±0.4 mm |
| volumen del cuerpo (interior de la piel a 3 mm) | 69.71 L | malla exterior 69.72 L | — |

Volúmenes de órganos (suma de mallas) frente a las masas del varón de
referencia de ICRP 89 divididas por 1.05 g/cm³ (**cifras de ICRP citadas de
memoria, no verificadas**; sólo orden de magnitud): hígado 1951 / 1714 cm³
(1.14), riñones 211 / 295 (0.71), bazo 113 / 143 (0.79), corazón (paredes)
247 / 314 (0.79), encéfalo 1338 / 1381 (0.97), páncreas 129 / 133 (0.97),
estómago 566 / 143 (la malla incluye la luz; ICRP da la pared). Derivados:
pulmón 4.03 L (cavidad torácica libre, entre la FRC y la TLC de un adulto; la
malla incluye parte del mediastino libre), LCR 549 cm³ (todo el espacio libre
entre encéfalo y bóveda: el doble o el triple del LCR real, porque meninges y
senos venosos no tienen malla).

## Coste

`NUMBA_NUM_THREADS=2`, 4 núcleos compartidos. Bloque de 6×6×6 cm con una
fractura transversal (incluye el margen de las cáscaras):

| bloque | dx | celdas | tiempo | por celda | pico RSS del proceso |
|---|---|---|---|---|---|
| radio derecho | 0.5 mm | 1.7 M | 1.2 s | 0.71 µs | 0.52 GB |
| radio derecho | 0.25 mm | 13.8 M | 6.3 s | 0.46 µs | 1.27 GB |
| tibia derecha | 0.5 mm | 1.7 M | 1.0 s | 0.57 µs | 1.27 GB |
| tibia derecha | 0.25 mm | 13.8 M | 5.4 s | 0.39 µs | 1.34 GB |

Memoria: ~250 MB del atlas cargado más ~80 bytes por celda del bloque con
margen (etiquetas, malla de partes, distancia en float64 de la superficie,
grosor de grasa). Primera carga: parseo del zip 11 s y campos derivados ~40 s
(una vez; después 1.3 s desde la caché `.npz`, 130 MB). El cuerpo entero a
4 mm (7 M celdas) tarda 2 min (todas las mallas). Mallas de presentación
(decimado por agrupación de vértices: 4 mm en huesos, 8 mm en músculos, 6 mm
el resto, como mucho 1/4 del tamaño de cada malla): 2212 mallas, 262 k
vértices, 540 k triángulos, **12.1 MB en JSON** (9.6 MB en binario).

## Simplificaciones y lo que falta

- Un solo sujeto (varón, 1.73 m, BodyParts3D tiene errores declarados por sus
  autores); el contorno no cambia con el tipo de cuerpo (sólo la partición
  grasa/músculo y la cortical).
- Sin mallas de pulmón ni de meninges: pulmón y LCR son rellenos derivados
  (con un borde horizontal en la base del pulmón derecho donde la columna no
  corta el diafragma); el mediastino libre cuenta como pulmón. Fosas nasales,
  senos y faringe (aire) quedan como músculo; el abdomen libre, como músculo
  (no hay grasa visceral salvo el mesenterio).
- Faltan nervios periféricos (sólo los orbitarios), meniscos y cartílago
  articular (no hay mallas), fascia y periostio.
- Cortical por grosor fijo por hueso y zona, no medida; sin modo realista
  (porosidad, trabéculas explícitas).
- Fracturas: el radio equivalente es una aproximación en huesos no tubulares
  (vértebras, coxal); el plano de la grieta es infinito dentro del hueso.
- Mallas de 2013 con reducción de polígonos (la tibia tiene 1692 triángulos):
  la superficie ósea es facetada a escala de ~3-5 mm.

## Integración con la app

Con el atlas en la caché, `load_body("auto")` devuelve `BodyParts3DAtlas` sin
aviso (`tests/test_app.py`, `tests/test_body_atlas.py`). Las ocho modalidades
de `wavesim.app.simulate.run_study` con los parámetros mínimos de
`tests/test_app.py`, sonda sobre la tibia derecha y fractura transversal en su
punto medio, corren con el atlas: ecografía 1.8 s, transmisión 1.0 s,
radiografía 1.1 s, TAC 0.2 s, microondas 5.6 s, luz 1.0 s, RM 0.2 s, EIT 8.9 s.
