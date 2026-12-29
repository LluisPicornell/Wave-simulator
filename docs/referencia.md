# Referencia del lenguaje de escenas

<!-- Generado con «python -m wavesim.lang.reference». No lo edites a mano: cambia el registro. -->

Todas las instrucciones, con sus parámetros, unidades y valores por defecto. Para aprender el lenguaje empieza por la [guía](lenguaje.md). Desde la consola, `ayuda nombre` enseña lo mismo.

- [Sentencias](#sentencias)
- [Anatomía](#anatomía): [`material`](#material), [`fractura`](#fractura), [`cuerpo`](#cuerpo), [`segmento_3d`](#segmento_3d), [`fractura_3d`](#fractura_3d), [`cuerpo_3d`](#cuerpo_3d), [`seccion`](#seccion)
- [Formas](#formas): [`circulo`](#circulo), [`elipse`](#elipse), [`rectangulo`](#rectangulo), [`poligono`](#poligono), [`linea`](#linea), [`capa`](#capa), [`anillo`](#anillo), [`esfera`](#esfera), [`cilindro`](#cilindro)
- [Equipo](#equipo): [`sonda`](#sonda), [`emisor`](#emisor), [`receptor`](#receptor), [`tubo`](#tubo), [`electrodos`](#electrodos), [`lampara`](#lampara), [`fotodetector`](#fotodetector), [`sonda_matricial`](#sonda_matricial), [`electrodo`](#electrodo), [`cinturon`](#cinturon), [`dipolo`](#dipolo), [`ranura`](#ranura), [`pieza`](#pieza), [`antena`](#antena), [`haz`](#haz), [`objetivo`](#objetivo), [`fuente`](#fuente), [`transductor`](#transductor)
- [Simulaciones](#simulaciones): [`ecografia`](#ecografia), [`onda`](#onda), [`microondas`](#microondas), [`impedancia`](#impedancia), [`luz`](#luz), [`radiografia`](#radiografia), [`tac`](#tac), [`radiografia_3d`](#radiografia_3d), [`tac_3d`](#tac_3d), [`resonancia`](#resonancia), [`calentamiento`](#calentamiento), [`penetracion`](#penetracion), [`luz_3d`](#luz_3d), [`ecografia_3d`](#ecografia_3d), [`impedancia_3d`](#impedancia_3d), [`microondas_3d`](#microondas_3d), [`dosis`](#dosis), [`onda_3d`](#onda_3d), [`resonancia_3d`](#resonancia_3d)
- [Resultados](#resultados): [`grafica`](#grafica), [`tabla`](#tabla), [`comparacion`](#comparacion)
- [Funciones](#funciones)
- [Materiales](#materiales)

## Sentencias

| Forma | Qué hace | Ejemplo |
|---|---|---|
| `tipo nombre { … }` | Define un componente. | `cuerpo pierna { anatomia: tibia, ancho: 30 mm }` |
| `tipo nombre = otro con { … }` | Copia un componente cambiando algunos parámetros. | `cuerpo rota = pierna con { fractura { tipo: fisura } }` |
| `tipo nombre[clave] { … }` | Define uno de una familia; luego se usa como nombre[clave]. | `cuerpo caso[3 semanas] { fractura { semanas: 3 semanas } }` |
| `sea nombre = valor` | Guarda un valor con nombre. Para cambiarlo después: nombre = valor. | `sea f = 5 MHz` |
| `mostrar a, b como "título"` | Enseña componentes y resultados. Una expresión suelta también se enseña. | `mostrar pierna como "La pierna sana"` |
| `guardar valor en "archivo"` | Guarda en .png, .svg, .pdf, .gif (películas), .csv (gráficas y tablas) o .npz (datos). | `guardar pierna en "pierna.png"` |
| `escribir a, "texto {b}"` | Escribe textos y valores. Entre llaves va cualquier expresión. | `escribir "λ = {longitud_de_onda(musculo, f)}"` |
| `para x en lista { … }` | Repite para cada elemento de una lista o una familia. | `para f en [1, 2, 5] MHz { escribir f }` |
| `si condición { … } sino { … }` | Elige según una condición. Se combinan con y, o, no. | `si f > 3 MHz y f < 10 MHz { escribir "frecuencia alta" }` |
| `funcion f(a, b = 2) { devolver … }` | Define una función. | `funcion doble(x) { devolver 2 * x }` |
| `comprobar condición, "mensaje"` | Para la escena con un error si no se cumple. | `comprobar f < 10 MHz, "demasiada frecuencia"` |
| `usar "biblioteca"` | Carga una biblioteca incluida u otro archivo .onda de la carpeta de trabajo. | `usar "implantes"` |

## Anatomía

### `material`

Material propio: un implante, un gel, un maniquí o un tejido modificado.

```onda
material titanio {
  base: hueso_cortical
  densidad: 4430 kg/m3
  velocidad: 6100 m/s
  velocidad_cizalla: 3120 m/s
  atenuacion: 0.01 dB/cm/MHz
  composicion: "Ti 90, Al 6, V 4"
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `base` | material | agua | Tejido o material del que se copia todo lo que no se diga. |
| `color` | texto | el de la base | Color en las figuras, como «#a0a0a0». |
| `densidad` | kg/m3 | la de la base | Densidad de masa (mínimo 1, máximo 25000). |
| `velocidad` | m/s | la de la base | Velocidad de las ondas longitudinales (mínimo 100, máximo 15000). |
| `velocidad_cizalla` | m/s | la de la base | Velocidad de las ondas transversales; 0 en un fluido (mínimo 0, máximo 10000). |
| `atenuacion` | dB/cm/MHz | la de la base | Atenuación de las ondas longitudinales a 1 MHz (mínimo 0). |
| `atenuacion_cizalla` | dB/cm/MHz | la de la base | Atenuación de las ondas transversales a 1 MHz (mínimo 0). |
| `exponente_atenuacion` | número | el de la base | Exponente de la ley de potencia de la atenuación con la frecuencia (mínimo 0, máximo 2). |
| `no_linealidad` | número | la de la base | Parámetro B/A, para las simulaciones no lineales; sólo cuenta en los materiales sin ondas transversales (mínimo 0, máximo 20). |
| `conductividad_termica` | W/m/K | la de la base | Facilidad con la que conduce el calor (mínimo 0.001, máximo 500). |
| `calor_especifico` | J/kg/K | el de la base | Energía para calentar un kilo un grado (mínimo 50, máximo 10000). |
| `riego` | cm3/min/kg | el de la base | Sangre que pasa por minuto y kilo (mínimo 0, máximo 20000). |
| `ecogenicidad` | número | la de la base | Variación relativa de la impedancia dentro del material (0 = sin moteado) (mínimo 0, máximo 0.3). |
| `permitividad` | número | la de la base | Permitividad relativa, constante con la frecuencia (mínimo 1). |
| `conductividad` | S/m | la de la base | Conductividad eléctrica, constante con la frecuencia (mínimo 0). |
| `composicion` | texto | la de la base | Elementos y tanto por ciento de masa, para los rayos X (del H al U). |
| `absorcion_luz` | cm^-1 | el de la base | Coeficiente de absorción óptica (mínimo 0). |
| `dispersion_luz` | cm^-1 | el de la base | Coeficiente de dispersión óptica reducido (mínimo 0). |
| `indice_refraccion` | número | el de la base | Índice de refracción para la luz (mínimo 1, máximo 4). |
| `densidad_protones` | número | la de la base | Densidad de protones relativa al agua, para la resonancia (mínimo 0, máximo 2). |
| `t1` | ms | el de la base | Tiempo de relajación longitudinal (mínimo 0.001). |
| `t2` | ms | el de la base | Tiempo de relajación transversal (mínimo 0.0001). |
| `susceptibilidad` | ppm | la de la base | Susceptibilidad magnética en volumen. |

| Propiedad | Qué da |
|---|---|
| `.densidad` | Densidad de masa |
| `.velocidad` | Velocidad longitudinal del sonido |
| `.velocidad_cizalla` | Velocidad transversal del sonido |
| `.atenuacion` | Atenuación longitudinal a 1 MHz |
| `.impedancia` | Impedancia acústica (densidad por velocidad) |
| `.no_linealidad` | Parámetro de no linealidad B/A (0 si se trata como lineal) |
| `.conductividad_termica` | Conductividad térmica |
| `.calor_especifico` | Calor específico |
| `.riego` | Sangre que pasa por minuto y kilo |

Los tejidos de la tabla se escriben con su nombre: agua, aire, piel, grasa, musculo, sangre, hueso_cortical, hueso_trabecular, medula, hematoma, edema, fascia, periostio, callo_blando, pulmon, higado, rinon, bazo, pancreas, corazon, pared_digestiva, contenido_digestivo, sustancia_gris, sustancia_blanca, liquido_cefalorraquideo, cartilago, diente, humor_vitreo, cristalino, orina, bilis, glandula, nervio.

### `fractura`

Fractura del hueso: tipo, geometría, hematoma, edema y semanas de consolidación.

```onda
fractura { tipo: oblicua, angulo: 30 grados, hueco: 0.6 mm, semanas: 4 semanas }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `tipo` | transversal · oblicua · fisura · conminuta · incompleta · desplazada · intracortical · cortical_lejana · contusion_osea · estres | transversal | Clase de fractura; fija los valores que no se den. |
| `posicion` | mm | 0 mm | Coordenada x del centro de la grieta (corte longitudinal). |
| `angulo` | grados | según el tipo | Longitudinal: inclinación respecto a la perpendicular al hueso; transversal: dirección de la grieta (0 = hacia la sonda, 180 = cortical lejana). |
| `hueco` | mm | según el tipo | Anchura de la grieta, llena de hematoma; como poco se dibuja una celda (mínimo 0, máximo 20). |
| `escalon` | mm | según el tipo | Desplazamiento en profundidad del fragmento de la derecha (mínimo -20, máximo 20). |
| `profundidad` | % | según el tipo | Parte del grosor del hueso que atraviesa la grieta (mínimo 0, máximo 100). |
| `tramo` | lista de: número | según el tipo | Capas del hueso que cruza, [inicio, fin]: 0 periostio cercano, 1 endostio cercano, 2 endostio lejano, 3 periostio lejano. |
| `rugosidad` | mm | 0.08 mm | Irregularidad de la superficie de fractura (valor eficaz) (mínimo 0, máximo 2). |
| `hematoma` | mm | según el tipo | Grosor del hematoma sobre el periostio (mínimo 0, máximo 20). |
| `longitud_hematoma` | mm | según el tipo | Longitud del hematoma sobre el hueso (mínimo 0, máximo 100). |
| `edema` | mm | según el tipo | Longitud del edema de la médula (mínimo 0, máximo 100). |
| `profundidad_edema` | mm | según el tipo | Cuánto entra el edema en la médula desde el endostio (mínimo 0, máximo 50). |
| `fraccion_edema` | % | según el tipo | Parte de la médula de esa zona que tiene edema (mínimo 0, máximo 100). |
| `microfracturas` | entero | según el tipo | Número de microfracturas del hueso trabecular (mínimo 0, máximo 200). |
| `longitud_microfractura` | mm | 1.5 mm | Longitud de cada microfractura (mínimo 0, máximo 20). |
| `grietas_extra` | entero | según el tipo | Grietas adicionales alrededor de la principal (mínimo 0, máximo 8). |
| `reaccion_periostica` | mm | según el tipo | Grosor del hueso nuevo sobre el periostio (mínimo 0, máximo 10). |
| `reaccion_endostica` | mm | según el tipo | Engrosamiento del hueso hacia la médula (mínimo 0, máximo 10). |
| `longitud_reaccion` | mm | según el tipo | Longitud de la reacción ósea (mínimo 0, máximo 100). |
| `semanas` | semanas | fractura reciente | Tiempo desde la fractura: el hematoma da paso al callo, éste al hueso y, a partir de la semana 16, el callo se va reabsorbiendo (mínimo 0, máximo 520). |
| `callo_maximo` | mm | 4 mm | Grosor que alcanza el callo; dentro del canal crece otro de la mitad (mínimo 0, máximo 20). |
| `remodelacion` | semanas | 52 semanas | Lo que tarda el callo en reabsorberse una vez unida la fractura: en ese tiempo se queda en el 37 % y en el doble, en el 14 % (mínimo 1, máximo 520). |
| `hueso` | entero | el principal | En un corte transversal con varios huesos, cuál se rompe (1 = el principal) (mínimo 1, máximo 4). |

### `cuerpo`

Parte del cuerpo que se examina, con o sin fractura, o un medio vacío que dibujar.

```onda
cuerpo pierna_rota {
  anatomia: tibia
  complexion: sobrepeso
  fractura { tipo: desplazada, escalon: 1 mm }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `anatomia` | tibia · tibia_metafisis · antebrazo · muslo · pierna · vacio | tibia | Zona del cuerpo; «vacio» es un rectángulo de un solo material. |
| `corte` | longitudinal · transversal | longitudinal, salvo en «pierna» | Longitudinal (a lo largo del hueso, como en una ecografía) o transversal (de través, como en un TAC). |
| `complexion` | delgado · normal · sobrepeso · obeso · musculoso · anciano_osteoporotico | normal | Tipo de cuerpo: cambia piel, grasa, músculo y hueso. |
| `realismo` | basico · realista | basico | «realista» añade poros, trabéculas, fascias y periostio. |
| `fractura` | fractura | ninguna | La fractura; «ninguna» para quitarla. |
| `ancho` | mm | 40 mm; en un corte transversal, el de la anatomía | Longitud de hueso que se simula (corte longitudinal o vacío) (mínimo 2, máximo 500). |
| `profundidad` | mm | toda la extremidad; 40 mm si está vacío | Profundidad que se simula (mínimo 2, máximo 500). |
| `piel` | mm | el de la anatomía | Grosor de la piel (mínimo 0.1, máximo 10). |
| `grasa` | mm | el de la anatomía | Grosor de la grasa bajo la piel (mínimo 0, máximo 120). |
| `musculo` | mm | el de la anatomía | Grosor del músculo sobre el hueso (longitudinal) (mínimo 0, máximo 150). |
| `cortical` | mm | el de la anatomía | Grosor de la pared del hueso (mínimo 0.2, máximo 20). |
| `medula` | mm | el de la anatomía | Diámetro de la cavidad medular (longitudinal) (mínimo 0.5, máximo 80). |
| `gel` | mm | 3 mm | Gel entre la sonda y la piel (longitudinal) (mínimo 0.5, máximo 50). |
| `inclinacion` | grados | 0 grados | Inclinación del hueso respecto a la sonda (longitudinal) (mínimo -30, máximo 30). |
| `relleno` | material | agua | De qué está hecho un cuerpo «vacio». |
| `resolucion` | mm | la que necesite cada simulación | Tamaño de celda; mejor dejar que cada simulación elija el suyo (mínimo 0.005, máximo 5). |
| `semilla` | entero | 0 | Variante anatómica: la misma semilla da siempre el mismo cuerpo (mínimo 0, máximo 2.14748e+09). |

Dentro lleva: `circulo`, forma que se pinta encima, en el orden en que aparece (uno o varios); `elipse`, forma que se pinta encima, en el orden en que aparece (uno o varios); `rectangulo`, forma que se pinta encima, en el orden en que aparece (uno o varios); `poligono`, forma que se pinta encima, en el orden en que aparece (uno o varios); `linea`, forma que se pinta encima, en el orden en que aparece (uno o varios); `capa`, forma que se pinta encima, en el orden en que aparece (uno o varios); `anillo`, forma que se pinta encima, en el orden en que aparece (uno o varios).

| Propiedad | Qué da |
|---|---|
| `.hueso` | Profundidad de la superficie del hueso |
| `.endostio` | Profundidad a la que empieza la médula |
| `.hueso_lejano` | Profundidad a la que acaba el hueso |
| `.tamano` | [ancho, profundidad] |
| `.intacto` | El mismo cuerpo sin la fractura |

Las coordenadas son [x, z]: x = 0 es el centro y z es la profundidad desde la sonda. En un corte transversal el centro de la extremidad es [0, 0] y la sonda queda arriba, en z negativa.

### `segmento_3d`

Tramo de una extremidad en tres dimensiones, con un hueso tubular.

```onda
segmento_3d tramo { hueso: tibia, hueco: 1 mm, arco: 150 grados, giro: 90 grados }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `hueso` | tibia · perone · radio · cubito · femur | tibia | De dónde salen el radio, la cortical, la grasa y la piel. |
| `longitud` | mm | 30 mm | Longitud de hueso (mínimo 4, máximo 300). |
| `hueco` | mm | sin fractura | Anchura de una fractura transversal (mínimo 0, máximo 20). |
| `posicion` | mm | 0 mm | Coordenada x de la fractura. |
| `arco` | grados | 360 grados | Parte del contorno que rompe: 360 es completa y menos, incompleta (mínimo 5, máximo 360). |
| `giro` | grados | 0 grados | Hacia dónde mira una fractura incompleta (0 = arriba, 90 = hacia y positiva). |
| `musculo` | mm | 2 mm | Grosor del músculo alrededor del hueso (mínimo 0.5, máximo 80). |
| `grasa` | mm | el de la anatomía | Grosor de la grasa (mínimo 0.1, máximo 80). |
| `piel` | mm | el de la anatomía | Grosor de la piel (mínimo 0.1, máximo 10). |
| `cortical` | mm | el del hueso | Grosor de la pared del hueso (mínimo 0.2, máximo 15). |
| `resolucion` | mm | 0.3 mm | Lado de las celdas (mínimo 0.05, máximo 2). |

| Propiedad | Qué da |
|---|---|
| `.intacto` | El mismo segmento sin la fractura |

Es un tubo con capas concéntricas: sirve para ver una fractura que rompe sólo un lado del hueso, algo que un corte no puede representar. Más allá de los extremos se supone que la extremidad sigue igual.

### `fractura_3d`

Fractura completa de un hueso largo del «cuerpo_3d», llena de hematoma.

```onda
fractura_3d { hueso: tibia, hueco: 3 mm, inclinacion: 30 grados }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `hueso` | femur · tibia · perone · humero · radio · cubito · clavicula | tibia | El hueso. |
| `posicion` | % | 40 % | A qué altura: 0 % es el extremo de abajo (en la clavícula, el del esternón) (mínimo 5, máximo 95). |
| `hueco` | mm | 2 mm, o una celda si son más grandes | Separación entre los fragmentos (mínimo 0.1, máximo 50). |
| `inclinacion` | grados | 0 grados | Ángulo con la sección del hueso: 0 es transversal; 45, oblicua (mínimo 0, máximo 75). |

### `cuerpo_3d`

El cuerpo entero de un hombre adulto en tres dimensiones, o una parte; con «edad» y «sexo», el de la persona de referencia de la ICRP 89, y se le pueden cambiar la talla, la grasa y las proporciones.

```onda
cuerpo_3d vientre {
  region: abdomen
  esfera tumor { centro: [1080, -60, 120] mm, radio: 15 mm, material: glandula }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `region` | cuerpo · cabeza · cuello · tronco · torax · abdomen · pelvis · hombro · brazo · codo · antebrazo · mano · muslo · rodilla · pierna · tobillo · pie | cuerpo | Qué parte del cuerpo. |
| `lado` | izquierda · derecha | izquierda | El lado, en las regiones que están repetidas. |
| `edad` | número | adulto | Años de la persona de referencia de la ICRP 89: su talla, su masa, las proporciones de piernas y cabeza y la masa de sus órganos; entre 0, 1, 5, 10, 15 y adulto se interpola (mínimo 0, máximo 120). |
| `sexo` | hombre · mujer | hombre | Hombre o mujer de la persona de referencia; la mujer, con útero, ovarios y mamas en vez de próstata y genitales externos. |
| `resolucion` | mm | 2 mm, o la que deje unos 4 millones de celdas | Tamaño de celda; por debajo de 2 mm los contornos se suavizan, pero no hay más detalle (mínimo 0.2, máximo 10). |
| `estatura` | mm | 1720 mm, la del atlas, o la de la edad y el sexo | Lo que mide de pies a cabeza; estira el cuerpo entero, huesos incluidos, sin tocar el reparto que dejen «piernas» y «cabeza» (mínimo 430, máximo 3440). |
| `anchura` | % | 100 % | Ancho y espesor, en parte de los del atlas; la masa va con el cuadrado (mínimo 25, máximo 200). |
| `grasa` | mm | 0 mm | Grasa que se añade debajo de la piel, o se quita si es negativa; sólo donde el atlas ya tiene grasa, así que no engorda la cara ni los dedos (mínimo -100, máximo 100). |
| `piernas` | % | 100 % | Largo de las piernas, de la entrepierna al suelo, en parte del que tiene el atlas; un niño las tiene más cortas en proporción, y el tronco no cambia (mínimo 50, máximo 200). |
| `cabeza` | % | 100 % | Tamaño de la cabeza en parte del que tiene el atlas; un niño la tiene mayor en proporción, y el cuello hace de transición (mínimo 50, máximo 200). |
| `mamas` | g | 0 g | Lo que pesan las dos juntas; el atlas no las tiene, y se ponen delante del tórax como grasa con un núcleo de glándula (mínimo 0, máximo 5000). |

Dentro lleva: `fractura_3d`, fractura de un hueso largo; `esfera`, lesión o implante, en el orden en que se pintan (uno o varios); `cilindro`, lesión o implante, en el orden en que se pintan (uno o varios).

| Propiedad | Qué da |
|---|---|
| `.centro` | Centro de la región, o de la fractura |
| `.tamano` | [x, y, z] |
| `.organos` | Volumen y masa de cada órgano |
| `.intacto` | El mismo cuerpo sin la fractura |
| `.higado` | Un punto [x, y, z] de la parte más gruesa de un órgano, o el centro de una lesión, con su nombre: sirve para apuntarle, como en «haz { centro: vientre.higado }» |

Las coordenadas son [x, y, z]: x va de los pies (0) a la cabeza (1720 mm), y hacia la izquierda del paciente con el cero en el centro, y z de delante hacia atrás. Anatomía de BodyParts3D (© The Database Center for Life Science, CC BY 4.0). Para una simulación en dos dimensiones hace falta un corte: «seccion».

### `seccion`

Corte plano de un «cuerpo_3d», para usarlo en cualquier simulación 2D.

```onda
seccion corte_higado { cuerpo: vientre, en: 1100 mm, centro: -60 mm, ancho: 90 mm, profundidad: 90 mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d | obligatorio | De dónde se corta. |
| `plano` | transversal · sagital · coronal | transversal | Transversal (de través), sagital (visto de lado) o coronal (visto de frente). |
| `en` | mm | por el centro de la región o de la fractura | Por dónde se corta: x en un corte transversal, y en uno sagital, z en uno coronal. |
| `desde` | delante · detras · izquierda · derecha | delante; en el coronal, la derecha | Qué lado del cuerpo queda arriba, que es donde se apoya la sonda. |
| `centro` | mm | la mitad del corte | Coordenada del cuerpo que queda en el centro de la ventana. |
| `ancho` | mm | todo el corte | Anchura de la ventana (mínimo 5, máximo 2000). |
| `profundidad` | mm | todo el corte | Profundidad desde la piel (mínimo 3, máximo 1000). |
| `gel` | mm | 3 mm | Gel o aire que queda por encima de la piel (mínimo 0.5, máximo 50). |
| `resolucion` | mm | la que necesite cada simulación | Tamaño de celda; mejor dejar que cada simulación elija el suyo (mínimo 0.005, máximo 10). |
| `semilla` | entero | 0 | Otra semilla cambia el grano de la ecografía (mínimo 0, máximo 2.14748e+09). |

Dentro lleva: `circulo`, forma que se pinta encima, en el orden en que aparece (uno o varios); `elipse`, forma que se pinta encima, en el orden en que aparece (uno o varios); `rectangulo`, forma que se pinta encima, en el orden en que aparece (uno o varios); `poligono`, forma que se pinta encima, en el orden en que aparece (uno o varios); `linea`, forma que se pinta encima, en el orden en que aparece (uno o varios); `capa`, forma que se pinta encima, en el orden en que aparece (uno o varios); `anillo`, forma que se pinta encima, en el orden en que aparece (uno o varios).

| Propiedad | Qué da |
|---|---|
| `.tamano` | [ancho, profundidad] |
| `.intacto` | El mismo corte sin la fractura |

Las coordenadas del corte son [x, z]: x = 0 es el centro de la ventana y z la profundidad desde la piel más saliente. Sirve donde se pide un «cuerpo»: ecografía, onda, TAC, resonancia, microondas, impedancia, luz.


## Formas

### `circulo`

Círculo relleno.

```onda
circulo quiste { centro: [0, 12] mm, radio: 3 mm, material: agua }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `centro` | [x, z] en mm | obligatorio | Centro [x, z]: x es lateral y z la profundidad. |
| `radio` | mm | obligatorio | Radio (mínimo 0). |
| `material` | material | obligatorio | De qué está hecha. |
| `solo_en` | lista de: material | en todas partes | Pinta sólo donde haya estos materiales. |

### `elipse`

Elipse rellena.

```onda
elipse { centro: [2, 15] mm, semiejes: [6, 3] mm, giro: 20 grados, material: hematoma }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `centro` | [x, z] en mm | obligatorio | Centro [x, z]: x es lateral y z la profundidad. |
| `semiejes` | [x, z] en mm | obligatorio | Semiejes [horizontal, vertical] antes de girar. |
| `giro` | grados | 0 grados | Giro en el sentido de las agujas del reloj. |
| `material` | material | obligatorio | De qué está hecha. |
| `solo_en` | lista de: material | en todas partes | Pinta sólo donde haya estos materiales. |

### `rectangulo`

Rectángulo relleno, por ejemplo una placa o un clavo.

```onda
usar "implantes"
rectangulo placa { centro: [0, 6.7] mm, ancho: 25 mm, alto: 1.5 mm, material: titanio }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `centro` | [x, z] en mm | obligatorio | Centro [x, z]: x es lateral y z la profundidad. |
| `ancho` | mm | obligatorio | Lado horizontal antes de girar (mínimo 0). |
| `alto` | mm | obligatorio | Lado vertical antes de girar (mínimo 0). |
| `giro` | grados | 0 grados | Giro en el sentido de las agujas del reloj. |
| `material` | material | obligatorio | De qué está hecha. |
| `solo_en` | lista de: material | en todas partes | Pinta sólo donde haya estos materiales. |

### `poligono`

Polígono relleno definido por sus vértices.

```onda
poligono { puntos: [[-4, 6], [4, 6], [0, 12]] mm, material: grasa }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `puntos` | lista de: [x, z] en mm | obligatorio | Vértices [x, z], en orden. |
| `material` | material | obligatorio | De qué está hecha. |
| `solo_en` | lista de: material | en todas partes | Pinta sólo donde haya estos materiales. |

### `linea`

Segmento con grosor: una grieta, un hilo, un tornillo.

```onda
linea aguja { desde: [-15, 0] mm, hasta: [0, 14] mm, grosor: 0.8 mm, material: hueso_cortical }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `desde` | [x, z] en mm | obligatorio | Un extremo [x, z]. |
| `hasta` | [x, z] en mm | obligatorio | El otro extremo [x, z]. |
| `grosor` | mm | obligatorio | Grosor; como poco se dibuja una celda (mínimo 0). |
| `material` | material | obligatorio | De qué está hecha. |
| `solo_en` | lista de: material | en todas partes | Pinta sólo donde haya estos materiales. |

### `capa`

Capa horizontal que cruza todo el cuerpo.

```onda
capa { desde: 5 mm, grosor: 4 mm, material: hueso_cortical }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `desde` | mm | obligatorio | Profundidad a la que empieza. |
| `grosor` | mm | obligatorio | Grosor (mínimo 0). |
| `material` | material | obligatorio | De qué está hecha. |
| `solo_en` | lista de: material | en todas partes | Pinta sólo donde haya estos materiales. |

### `anillo`

Corona circular: un tubo, una férula o un hueso visto de frente.

```onda
anillo { centro: [0, 20] mm, radio: 11 mm, grosor: 4 mm, material: hueso_cortical }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `centro` | [x, z] en mm | obligatorio | Centro [x, z]: x es lateral y z la profundidad. |
| `radio` | mm | obligatorio | Radio exterior (mínimo 0). |
| `grosor` | mm | obligatorio | Grosor de la pared (mínimo 0). |
| `material` | material | obligatorio | De qué está hecha. |
| `solo_en` | lista de: material | en todas partes | Pinta sólo donde haya estos materiales. |

### `esfera`

Bola dentro de un «cuerpo_3d»: un tumor, un quiste, una prótesis de cabeza.

```onda
esfera tumor { centro: [1080, -60, 120] mm, radio: 15 mm, material: glandula }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `centro` | [x, y, z] en mm | obligatorio | Centro [x, y, z]. |
| `radio` | lista de: mm | obligatorio | Radio, o los tres semiejes [x, y, z] (mínimo 0.1, máximo 500). |
| `material` | material | obligatorio | De qué está hecha. |
| `solo_dentro` | verdadero o falso | verdadero | Pinta sólo dentro de la piel. |

### `cilindro`

Cilindro dentro de un «cuerpo_3d»: un clavo, un tornillo, una aguja, un catéter.

```onda
cilindro clavo { desde: [560, 85, 160] mm, hasta: [800, 100, 158] mm, radio: 6 mm, material: hueso_cortical }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `desde` | [x, y, z] en mm | obligatorio | Centro de una cara [x, y, z]. |
| `hasta` | [x, y, z] en mm | obligatorio | Centro de la otra. |
| `radio` | mm | obligatorio | Radio (mínimo 0.1, máximo 500). |
| `hueco` | mm | macizo | Radio del agujero, para un tubo o un blanco en anillo (mínimo 0.1, máximo 500). |
| `material` | material | obligatorio | De qué está hecha. |
| `solo_dentro` | verdadero o falso | verdadero | Pinta sólo dentro de la piel. |


## Equipo

### `sonda`

Sonda lineal de ecografía.

```onda
sonda lineal { frecuencia: 7.5 MHz, elementos: 128, paso: 0.2 mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `frecuencia` | MHz | 5 MHz | Frecuencia central (mínimo 0.05, máximo 30). |
| `elementos` | entero | los que quepan en el cuerpo | Número de elementos (mínimo 2, máximo 1024). |
| `paso` | mm | media longitud de onda | Distancia entre elementos (mínimo 0.01, máximo 10). |
| `ancho_elemento` | mm | el 85 % del paso | Anchura de cada elemento (mínimo 0.005, máximo 10). |
| `ancho_banda` | % | 60 % | Ancho de banda a -6 dB respecto a la frecuencia central (mínimo 5, máximo 150). |
| `posicion` | mm | 0 mm | Coordenada x del centro de la sonda. |

### `emisor`

Fuente de ondas mecánicas para la simulación «onda».

```onda
emisor plano { posicion: [0, 2] mm, ancho: 20 mm, frecuencia: 2 MHz }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `posicion` | [x, z] en mm | obligatorio | Centro del emisor [x, z]. |
| `frecuencia` | MHz | 1 MHz | Frecuencia central (mínimo 0.01, máximo 30). |
| `ancho` | mm | 0 mm | Longitud del emisor; 0 es un punto (mínimo 0, máximo 500). |
| `orientacion` | horizontal · vertical | horizontal | Cómo está colocado. |
| `tipo` | presion · fuerza_x · fuerza_z | presion | Qué aplica sobre el medio: presión o una fuerza en x o en z. |
| `senal` | pulso · continua | pulso | Pulso corto o seno continuo. |
| `ancho_banda` | % | 60 % | Ancho de banda del pulso a -6 dB (mínimo 5, máximo 150). |
| `angulo` | grados | 0 grados | Inclina el haz respecto a la perpendicular al emisor (mínimo -80, máximo 80). |
| `foco` | [x, z] en mm | sin enfocar | Punto [x, z] en el que se concentra el haz. |
| `retardo` | us | 0 us | Cuánto tarda en empezar (mínimo 0). |
| `amplitud` | kPa | 1 kPa | Presión emitida; todo el campo escala con ella, salvo en una onda «no_lineal». |

### `receptor`

Punto o tramo que registra la señal en la simulación «onda».

```onda
receptor detras { posicion: [0, 35] mm, ancho: 5 mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `posicion` | [x, z] en mm | obligatorio | Centro del receptor [x, z]. |
| `ancho` | mm | 0 mm | Longitud sobre la que se promedia; 0 es un punto (mínimo 0, máximo 500). |
| `orientacion` | horizontal · vertical | horizontal | Cómo está colocado. |
| `mide` | presion · velocidad_x · velocidad_z | presion | Qué registra. |

### `tubo`

Tubo de rayos X con ánodo de wolframio.

```onda
tubo blando { tension: 45 kV, filtro_aluminio: 2 mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `tension` | kV | 60 kV en radiografía, 120 kV en TAC | Tensión de pico (mínimo 20, máximo 150). |
| `filtro_aluminio` | mm | 2.5 mm en radiografía, 6 mm en TAC | Filtración de aluminio (mínimo 0, máximo 50). |
| `filtro_cobre` | mm | 0 mm | Filtración adicional de cobre (mínimo 0, máximo 5). |
| `energia` | keV | el espectro del tubo | Haz de una sola energía, en lugar del espectro del tubo (mínimo 10, máximo 1000). |

### `electrodos`

Electrodos sobre la piel para medir impedancia.

```onda
electrodos corona { numero: 32, ancho: 5 mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `numero` | entero | 16 | Cuántos hay, repartidos por igual (mínimo 4, máximo 64). |
| `ancho` | mm | 8 mm | Anchura de cada uno (mínimo 0.5, máximo 100). |
| `corriente` | mA | 1 mA | Corriente inyectada por metro de extremidad (mínimo 0). |
| `contacto` | ohm·m2 | contacto ideal | Impedancia de contacto con la piel (mínimo 0, máximo 10). |

### `lampara`

Luz que entra en el cuerpo: un láser, un LED o la punta de una fibra.

```onda
lampara { punto: [1655, 30, 165] mm, angulo: 90 grados, diametro: 5 mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `punto` | [x, y, z] en mm | el centro del cuerpo, de la fractura o de la primera lesión | Punto al que apunta; con «forma: fibra», donde está la punta. |
| `angulo` | grados | 0 | Desde dónde: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás (mínimo -360, máximo 360). |
| `direccion` | lista de: número | la del ángulo | Hacia dónde va, como vector [x, y, z]; sustituye a «angulo». [-1, 0, 0] es desde lo alto de la cabeza. |
| `forma` | haz · fibra | haz | «haz», desde fuera, o «fibra»: un punto dentro del tejido que brilla hacia todas partes. |
| `diametro` | mm | 5 mm | El del haz (mínimo 0.01, máximo 500). |
| `apertura` | grados | 0 grados | Ángulo entero en el que se abre: 0 en un láser, unos 120 grados en un LED (mínimo 0, máximo 180). |
| `perfil` | uniforme · gaussiano | uniforme | Reparto de la luz en el haz; en el gaussiano, «diametro» es el ancho a 1/e². |
| `distancia` | mm | apoyada | Hueco entre la lámpara y la piel (mínimo 0, máximo 2000). |

Va dentro de «luz_3d».

### `fotodetector`

Detector sobre la piel que recoge la luz que sale por ella.

```onda
fotodetector { separacion: 30 mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `separacion` | mm | la que salga de «punto» y «angulo» | Distancia en línea recta a la lámpara, por la piel y a lo largo del cuerpo; positiva, hacia la cabeza (mínimo -500, máximo 500). |
| `punto` | [x, y, z] en mm | el de la lámpara | Punto al que mira. |
| `angulo` | grados | el mismo que la lámpara | Por qué lado se apoya, como en «lampara»; 180 más que ella es justo enfrente (mínimo -360, máximo 360). |
| `direccion` | lista de: número | la del ángulo | Hacia dónde mira, como vector; sustituye a «angulo». |
| `diametro` | mm | 4 mm | El de la superficie que recoge (mínimo 0.1, máximo 100). |

Va dentro de «luz_3d».

### `sonda_matricial`

Sonda de ecografía con los elementos en cuadrícula, para ver en volumen.

```onda
sonda_matricial { apunta: [1080, -60, 110] mm, frecuencia: 1.5 MHz, elementos: [32, 32] }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `apunta` | [x, y, z] en mm | el centro del cuerpo, de la fractura o de la primera lesión | Punto del cuerpo al que mira su centro. |
| `angulo` | grados | 0 | Por qué lado se apoya: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás (mínimo -360, máximo 360). |
| `direccion` | lista de: número | la del ángulo | Hacia dónde mira, como vector [x, y, z]; sustituye a «angulo». [-1, 0, 0] es desde lo alto de la cabeza. |
| `giro` | grados | 0 grados | La gira sobre sí misma; con 0, su primer lado va a lo largo del cuerpo (mínimo -360, máximo 360). |
| `frecuencia` | MHz | 1.5 MHz | Frecuencia central; el tiempo de cálculo crece con su cuarta potencia (mínimo 0.05, máximo 10). |
| `elementos` | lista de: entero | [32, 32] | Cuántos tiene en cada lado: uno o dos números (mínimo 2, máximo 256). |
| `paso` | mm | media longitud de onda | Distancia entre elementos (mínimo 0.01, máximo 10). |
| `ancho_banda` | % | 60 % | Ancho de banda a -6 dB respecto a la frecuencia central (mínimo 5, máximo 150). |

Va dentro de «ecografia_3d».

### `electrodo`

Un electrodo redondo sobre la piel.

```onda
electrodo { punto: [1700, 60, 160] mm, angulo: 90 grados, diametro: 35 mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `punto` | [x, y, z] en mm | el centro del cuerpo, de la fractura o de la primera lesión | Punto del cuerpo sobre el que se pone. |
| `angulo` | grados | 0 | Por qué lado se apoya: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás (mínimo -360, máximo 360). |
| `direccion` | lista de: número | la del ángulo | Hacia dónde aprieta, como vector [x, y, z]; sustituye a «angulo». [-1, 0, 0] es desde lo alto de la cabeza. |
| `diametro` | mm | 20 mm | El del metal (mínimo 1, máximo 200). |
| `corriente` | mA | entra por el primero y sale por el segundo; los demás sólo miden | La que entra por él; negativa, la que sale. Entre todos tienen que sumar cero (mínimo -100000, máximo 100000). |
| `contacto` | ohm·m2 | 0.01 ohm·m2 | Impedancia de contacto; 0 es un metal pegado a la piel (mínimo 0, máximo 10). |

Va dentro de «impedancia_3d».

### `cinturon`

Electrodos repartidos alrededor de una extremidad o del tronco.

```onda
cinturon { numero: 16, anillos: 2 }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `punto` | [x, y, z] en mm | el centro del cuerpo, de la fractura o de la primera lesión | Punto del cuerpo a cuya altura va. |
| `numero` | entero | 16 | Electrodos de cada anillo (mínimo 4, máximo 64). |
| `anillos` | entero | 1 | Cuántos anillos; con dos o más se sabe también a qué altura está cada cosa (mínimo 1, máximo 4). |
| `separacion` | mm | 40 mm | Distancia entre anillos (mínimo 2, máximo 300). |
| `diametro` | mm | 10 mm | El de cada electrodo (mínimo 1, máximo 100). |
| `contacto` | ohm·m2 | 0.01 ohm·m2 | Impedancia de contacto; 0 es un metal pegado a la piel (mínimo 0, máximo 10). |

Va dentro de «impedancia_3d».

### `dipolo`

Corriente que nace dentro del cuerpo: el corazón al latir o una zona de la corteza.

```onda
dipolo { punto: [1260, 30, 100] mm, momento: [-5, 4, 0] mA·mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `punto` | [x, y, z] en mm | obligatorio | Dónde está. |
| `momento` | lista de: mA·mm | obligatorio | Corriente por distancia, como vector [x, y, z]: hacia la cabeza, hacia la izquierda y hacia atrás. |

Va dentro de «impedancia_3d». En este cuerpo, una derivación II de 1 mV corresponde a unos 6 mA·mm en el corazón. En la corteza, 0.01 mA·mm (10 nA·m) dejan alrededor de 1 µV en la piel.

### `ranura`

Una ranura o ventana cortada en el chasis de la antena: una rejilla, el hueco de un botón o el corte que separa los tramos del marco de un móvil.

```onda
ranura { tamano: [60, 5, 0] mm, centro: [0, 20, 0] mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `tamano` | [x, y, z] en mm | obligatorio | Lo que se corta, en los mismos tres sentidos que «chasis»: a lo largo, a lo ancho y de fondo; un cero lo atraviesa de lado a lado. |
| `centro` | [x, y, z] en mm | [0, 0, 0] mm | Dónde, contado desde el centro del chasis y en sus mismos ejes: si el chasis gira, la ranura gira con él. |

Va dentro de «antena», junto a «chasis», y puede haber varias. Se ajusta a las celdas, con una como poco en cada sentido.

### `pieza`

Otra pieza del aparato, que va con el chasis: la placa de circuito, la batería, la pantalla o el marco.

```onda
pieza bateria { tamano: [60, 40, 5] mm, permitividad: 12, conductividad: 1.5 S/m }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `tamano` | [x, y, z] en mm | obligatorio | Sus lados, en los mismos tres sentidos que «chasis»; un cero deja una chapa plana, que sólo vale de metal. |
| `centro` | [x, y, z] en mm | [0, 0, 0] mm | Dónde, contado desde el centro del chasis y en sus mismos ejes: si el chasis gira, la pieza gira con él. |
| `permitividad` | número | 1 | La de su material: con ella, o con «conductividad», la pieza deja de ser metal (mínimo 1, máximo 100). |
| `conductividad` | S/m | 0 S/m | Lo que conduce su material; con pérdidas, la tabla «exposicion» dice cuánta potencia se queda en ella (mínimo 0, máximo 10000). |

Va dentro de «antena», junto a «chasis», y puede haber varias. Cada lado se ajusta a un número par de celdas. Donde dos se pisan, o pisan al chasis, manda la última, y el metal que ya hubiera se queda.

### `antena`

Antena cerca del cuerpo: un hilo de media onda con la fuente en el centro, una espira cuadrada de una o varias vueltas, que es como son las bobinas de resonancia y los lectores sin contacto, o un parche sobre un plano de masa, que es la antena del WiFi y la de dentro de los móviles.

```onda
antena { punto: [1600, 0, 165] mm, angulo: 90 grados, distancia: 20 mm, potencia: 0.25 W }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `punto` | [x, y, z] en mm | el centro del cuerpo, de la fractura o de la primera lesión | Punto del cuerpo frente al que se pone. |
| `angulo` | grados | 0 | Por qué lado: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás (mínimo -360, máximo 360). |
| `direccion` | lista de: número | la del ángulo | Hacia dónde mira, como vector [x, y, z]; sustituye a «angulo». |
| `distancia` | mm | 15 mm, o la menor con la que el hilo no toca el cuerpo | Del hilo a la piel, frente al punto (mínimo 1, máximo 1000). |
| `tipo` | dipolo · espira · parche | dipolo | Hilo recto partido por el medio, espira cuadrada o parche sobre un plano de masa. |
| `eje` | largo · ancho · fondo | largo | Hacia dónde va el hilo; en una espira, por dónde sale su campo magnético: a lo largo del cuerpo (x), a lo ancho (y) o de delante atrás (z). |
| `longitud` | mm | media longitud de onda en el dipolo, y una décima parte en la espira | La del hilo; en una espira, el lado del cuadrado (mínimo 2, máximo 5000). |
| `vueltas` | entero | 1 | En una espira, cuántas vueltas da el hilo hacia dentro, como en una bobina impresa (mínimo 1, máximo 20). |
| `paso` | mm | dos celdas | Separación entre vueltas (mínimo 0.5, máximo 200). |
| `ancho` | mm | igual que la longitud | En un parche, el lado que no resuena (mínimo 2, máximo 5000). |
| `altura` | mm | una cincuentava parte de la longitud de onda | En un parche, lo que lo separa del plano de masa (mínimo 0.5, máximo 500). |
| `sonda` | mm | tres décimas de la longitud | En un parche, a cuánto del centro se pincha: cuanto más al borde, más impedancia (mínimo 0, máximo 2500). |
| `masa` | mm | tres veces la altura | En un parche, cuánto sobresale el plano de masa por cada lado (mínimo 0, máximo 1000). |
| `sustrato` | número | 1 | En un parche, la permitividad de lo que hay entre la chapa y la masa: 1 es aire, 4.4 el FR-4 de las placas de circuito (mínimo 1, máximo 100). |
| `perdidas` | número | 0 | En un parche con sustrato, su tangente de pérdidas, lo que se come el dieléctrico: en el FR-4 ronda 0.02 (mínimo 0, máximo 1). |
| `chasis` | [x, y, z] en mm | sin chasis | Chapa o caja de metal detrás de la antena, como la placa de masa de un móvil: sus lados a lo largo, a lo ancho y de fondo, y un cero deja una chapa plana. |
| `detras` | mm | dos celdas | A cuánto de la antena queda la cara de delante del chasis (mínimo 0, máximo 1000). |
| `pared` | mm | macizo | En el chasis, el grosor de sus paredes: deja hueco lo de dentro, que es lo que importa si lleva material o si algo va metido ahí (mínimo 0.01, máximo 1000). |
| `forma` | caja · redondeada · cilindro | caja | Qué forma tiene el chasis dentro de la caja que dan sus lados: «caja» es la caja recta, «redondeada» le redondea los cantos de la cara mayor, como un móvil, y «cilindro» le da sección de elipse, como un tubo o una lata. |
| `cantos` | mm | la décima parte del lado menor de la cara | En un chasis redondeado, el radio con el que se redondean sus cantos (mínimo 0.01, máximo 500). |
| `giro` | lista de: grados | 0 grados | Lo que gira el chasis alrededor de su centro: la antena se queda como estaba. Con tres ángulos, [x, y, z], gira alrededor de x, luego de y y luego de z (mínimo -360, máximo 360). |
| `eje_giro` | largo · ancho · fondo | el de hacia donde radia la antena, que lo gira en su plano | Alrededor de qué eje gira el chasis: a lo largo del cuerpo (x), a lo ancho (y) o de delante atrás (z). |
| `permitividad` | número | 1 | En el chasis, la permitividad de su material: con ella, o con «conductividad», el chasis deja de ser metal y pasa a ser una carcasa de ese material (mínimo 1, máximo 100). |
| `conductividad` | S/m | 0 S/m | En el chasis, lo que conduce su material: un plástico cargado ronda 0.1 y el metal de verdad no se modela así, porque su piel es mucho más fina que una celda (mínimo 0, máximo 10000). |
| `potencia` | W | 1 W | La que entrega la antena: lo que radia y lo que absorbe el cuerpo (mínimo 0, máximo 100000). |

Dentro lleva: `ranura`, una ranura o ventana cortada en el chasis (uno o varios); `pieza`, otra pieza del aparato, como la batería o la placa (uno o varios).

Va dentro de «microondas_3d».

### `haz`

Haz de radioterapia: fotones, electrones o protones que entran en el cuerpo.

```onda
haz { energia: 6 MeV, angulo: 90 grados, campo: [60, 40] mm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `particula` | fotones · electrones · protones · positrones | fotones | De qué es el haz. |
| `energia` | MeV | 6 MeV | Energía de las partículas; en un acelerador de fotones o un tubo, la máxima (mínimo 0.01, máximo 250). |
| `espectro` | acelerador · tubo · unico | acelerador en fotones de 4, 6, 10, 15, 18 MeV; si no, único | «acelerador» y «tubo» dan fotones de todas las energías hasta la máxima; «unico», todos iguales, como los de una fuente de cobalto. |
| `angulo` | grados | 0 grados | Giro del brazo: 0 entra por delante, 90 por la izquierda del paciente, 180 por detrás (mínimo -360, máximo 360). |
| `direccion` | lista de: número | la del ángulo | Hacia dónde va, como vector [x, y, z]; sustituye a «angulo». |
| `centro` | [x, y, z] en mm | el centro del cuerpo, de la fractura o de la primera lesión | Punto del cuerpo por el que pasa el eje del haz (el isocentro). |
| `en_la_piel` | verdadero o falso | verdadero con electrones y falso con lo demás | Lleva el centro del campo a la piel por la que entra el haz, como se hace con electrones. |
| `campo` | lista de: mm | [100, 100] mm | Lados del campo en el centro, [a lo largo del cuerpo, de través]; con un solo número, diámetro (mínimo 0, máximo 2000). |
| `distancia` | mm | 1000 mm; 2300 mm con protones | De la fuente al centro; 0 es un haz paralelo (mínimo 0, máximo 10000). |
| `meseta` | mm | una sola energía | Sólo con protones: varias energías para que la dosis sea pareja en los últimos milímetros del alcance (mínimo 1, máximo 400). |
| `dispersion` | % | 0 % | Desviación típica de la energía (mínimo 0, máximo 20). |
| `mancha` | mm | 0 mm | Desviación típica del punto del que sale cada partícula (mínimo 0, máximo 50). |
| `cuna` | mm | 0 mm | Cuña del cabezal: el metal que pone en un borde del campo, que de ahí baja a nada en el de enfrente, así que la dosis queda inclinada; en negativo, engorda hacia el otro lado (mínimo -200, máximo 200). |
| `cuna_eje` | largo · traves | largo | Por qué eje del campo engorda la cuña. |
| `cuna_material` | cobre · wolframio · aluminio | cobre | De qué es la cuña. |
| `laminas` | mm | 0 mm | Ancho de las láminas del colimador, que recortan el campo a la forma que tiene el blanco visto desde la fuente; sin ellas, el campo es el rectángulo entero (mínimo 0, máximo 50). |
| `conformar` | órgano o lesión | la lesión, o la fractura si la hay | Órgano o lesión al que se ajustan las láminas. |
| `margen` | mm | 5 mm | Lo que las láminas abren de más alrededor del blanco (mínimo 0, máximo 100). |
| `transmision` | % | 2 % | Lo que pasa por las láminas cerradas, en parte de lo que pasa por la abertura; en un colimador real, del 1.5 al 2 % (mínimo 0, máximo 10). |
| `proteger` | órgano o lesión | ninguno: un solo segmento | Órgano o lesión al que se le quita haz: las láminas lo reparten en segmentos, uno con todo el campo y otros a cada lado de su sombra (planificación directa, paso a paso). |
| `deja_pasar` | % | 30 % | Parte de la fluencia que llega a la sombra de lo protegido; fuera de ella llega toda (mínimo 0, máximo 100). |
| `fuga` | % | 0 % | Radiación que se cuela por el colimador, en parte de la que hay dentro del campo; la norma deja hasta 0.2 % en un acelerador clínico (mínimo 0, máximo 10). |
| `campo_maximo` | mm | 400 mm | El campo mayor que abre el cabezal, por donde se reparte la fuga (mínimo 10, máximo 2000). |
| `peso` | número | 1 | Parte de las partículas que lleva, respecto a los otros haces (mínimo 0, máximo 1e+06). |

Va dentro de «dosis». Con protones: «haz { particula: protones, energia: 150 MeV, meseta: 40 mm }». Los fotones del acelerador salen del frenado en wolframio, filtrados como en uno real. Con «laminas» y «proteger», el haz da varios segmentos y la fluencia de cada punto es la suma de los que lo ven; los pesos de los segmentos salen de «deja_pasar». Para que los decida un optimizador, pon «objetivo» en la dosis.

### `objetivo`

Lo que se le pide al reparto de la intensidad: la dosis de un blanco o el tope de un órgano.

```onda
objetivo { organo: higado, dosis: 50 Gy }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `organo` | órgano o lesión | obligatorio | Órgano o lesión. |
| `dosis` | Gy | no es un blanco | Dosis que tiene que recibir, pareja: es un blanco (mínimo 0.001, máximo 1000). |
| `maxima` | Gy | sin tope | Tope que no debe pasar ninguna parte (mínimo 0, máximo 1000). |
| `media` | Gy | sin tope | Tope de su dosis media (mínimo 0, máximo 1000). |
| `importancia` | número | 1 | Cuánto pesa frente a los demás objetivos (mínimo 0, máximo 1000). |

Va dentro de «dosis». Con objetivos, un optimizador reparte la intensidad de cada haz con sus láminas (IMRT paso a paso). Hace falta al menos un blanco, con «dosis»; un órgano que proteger lleva «maxima» o «media», como «objetivo { organo: medula_espinal, maxima: 20 Gy }».

### `fuente`

Radionúclido dentro del cuerpo: un radiofármaco en un órgano, o semillas.

```onda
fuente { nucleido: I131, organos: tiroides, actividad: 400 MBq, captacion: 30 %, eliminacion: 1500 h }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `nucleido` | C11 · N13 · O15 · F18 · Cu64 · Ga68 · Rb82 · Zr89 · Tc99m · I123 · In111 · Tl201 · I131 · Lu177 · Y90 · P32 · Sr89 · Sm153 · Co60 · Cs137 · Ir192 · I125 | obligatorio | Cuál. |
| `organos` | lista de: órgano o lesión | el cuerpo entero | Órganos o lesiones que lo captan, por igual en todo su volumen. |
| `posiciones` | lista de: [x, y, z] en mm | ninguna semilla | Dónde está cada semilla, en lugar de los órganos. |
| `actividad` | MBq | dosis por cada MBq que se administra | Actividad al empezar (mínimo 0, máximo 1e+09). |
| `captacion` | % | 100 % | Parte de la actividad que va a esos órganos (mínimo 0, máximo 100). |
| `eliminacion` | h | sólo desaparece por desintegración | Tiempo en el que el cuerpo expulsa la mitad (mínimo 0.001). |
| `tiempo` | h | hasta que se desintegra toda | Cuánto está puesta (mínimo 1e-06). |

Va dentro de «dosis». Los nombres van sin guion: F18, Tc99m, Lu177. Las fuentes encapsuladas (Co60, Cs137, Ir192, I125) sólo dan sus fotones: las paredes paran los electrones.

### `transductor`

Transductor de ultrasonido focalizado: un cuenco, o un disco plano.

```onda
transductor { foco: [1655, 30, 165] mm, angulo: 90 grados, frecuencia: 250 kHz }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `foco` | [x, y, z] en mm | el centro del cuerpo, de la fractura o de la primera lesión | Dónde se concentra el haz; con un disco, el punto al que apunta. |
| `angulo` | grados | 0 grados | Desde dónde: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás (mínimo -360, máximo 360). |
| `direccion` | lista de: número | la del ángulo | Hacia dónde emite, como vector [x, y, z]; sustituye a «angulo». [-1, 0, 0] es desde lo alto de la cabeza. |
| `forma` | cuenco · disco | cuenco | Cuenco, que se enfoca solo, o disco plano. |
| `diametro` | mm | 64 mm | De borde a borde (mínimo 1, máximo 400). |
| `distancia` | mm | 64 mm (o el diámetro, si es mayor), y más si hace falta para que quede fuera del cuerpo | Del centro del transductor al foco; en un cuenco es también su radio de curvatura (mínimo 1, máximo 500). |
| `frecuencia` | kHz | 250 kHz | Frecuencia; el tiempo de cálculo crece con su cuarta potencia (mínimo 20, máximo 5000). |
| `presion` | kPa | 100 kPa | La que emite, en su superficie (mínimo 0, máximo 10000). |
| `elementos` | entero | 1 | Piezas en las que se divide, cada una con su fase (mínimo 1, máximo 2048). |
| `corregir` | verdadero o falso | falso | Adelanta o retrasa cada elemento para que todas las ondas lleguen al foco a la vez, compensando el hueso que atraviesan. |

Va dentro de «onda_3d». Con «corregir» se simula antes la onda al revés, desde el foco: tarda el doble.


## Simulaciones

### `ecografia`

Ecografía en modo B con propagación elástica completa.

```onda
ecografia eco { cuerpo: pierna, frecuencia: 5 MHz, angulos: [-8, 0, 8] grados }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo o seccion | obligatorio | Lo que se examina. |
| `sonda` | sonda | lineal, tan ancha como quepa | La sonda. |
| `frecuencia` | MHz | la de la sonda o 5 MHz | Frecuencia central; manda sobre la de la sonda (mínimo 0.05, máximo 30). |
| `emision` | plana · focalizada · sintetica | plana | Ondas planas (rápida), haz focalizado línea a línea (como un ecógrafo clásico) o apertura sintética (la más nítida y la más lenta). |
| `angulos` | lista de: grados | [0] grados | Inclinaciones de las ondas planas que se suman (mínimo -45, máximo 45). |
| `foco` | mm | el centro de la imagen | Profundidad del foco de emisión (mínimo 0.5). |
| `salto` | entero | 2 | Emite uno de cada tantos elementos (focalizada y sintética) (mínimo 1, máximo 64). |
| `profundidad` | mm | 8 mm bajo la pared del hueso | Hasta dónde se ve (mínimo 3, máximo 300). |
| `formador` | das · cf · dmas · slsc | das | Cómo se combinan los canales: das (retardar y sumar), cf (coherencia), dmas (retardar, multiplicar y sumar) o slsc (coherencia espacial). |
| `rango` | dB | 60 dB | Rango dinámico de la imagen (mínimo 10, máximo 120). |
| `ganancia` | dB/cm | 0.5 dB/cm por MHz | Compensación de la atenuación con la profundidad (mínimo 0, máximo 20). |
| `ruido` | dB | sin ruido | Ruido electrónico respecto al pulso emitido (mínimo -200, máximo 0). |
| `armonico` | verdadero o falso | falso | Imagen armónica: se emite a la frecuencia dada y se escucha al doble, donde sólo está lo que genera el propio tejido (cuesta unas 30 veces más). |
| `presion` | kPa | 1000 kPa | Presión que emite cada elemento, para la imagen armónica (mínimo 1, máximo 5000). |
| `hueso_anisotropo` | verdadero o falso | falso | El sonido va más deprisa a lo largo del hueso. |
| `flujo` | m/s | la sangre quieta, sólo modo B | Velocidad de la sangre en el eje del vaso, que saca además el Doppler; con el perfil parabólico es la del centro (mínimo 0.001, máximo 10). |
| `angulo_flujo` | grados | 60 grados | Ángulo entre el haz y la sangre: 0 es de frente a la sonda y 180 de espaldas (mínimo 0, máximo 180). |
| `perfil_flujo` | parabolico · tapon | parabolico | Parabólico, el de un tubo largo, o tapón, toda la sección a la misma velocidad. |
| `prf` | kHz | 4 kHz | Emisiones por segundo de la tanda Doppler, que marca la velocidad máxima que se distingue (mínimo 0.1, máximo 50). |
| `emisiones` | entero | 12 | Cuántas emisiones tiene la tanda Doppler: cada una es una simulación (mínimo 4, máximo 64). |
| `filtro_pared` | entero | 1 | Grado del polinomio que se le quita a la tanda para borrar lo que no se mueve (mínimo 0, máximo 3). |
| `pulso` | Hz | la sangre corre siempre a «flujo» | Frecuencia del latido: la sangre corre a «flujo» sólo en el pico del latido y más despacio el resto del ciclo (forma típica, no medida) (mínimo 0.2, máximo 5). |
| `fase_latido` | % | 0 % | Punto del latido en que empieza la tanda: 0 es el arranque de la subida y 12 el pico (mínimo 0, máximo 100). |
| `indice_resistencia` | número | 0.7 | (pico − fin de diástole) / pico del latido; la carótida común sana da de 0.56 a 0.75 según el estudio (mínimo 0, máximo 0.95). |
| `vectorial` | verdadero o falso | falso | Doppler vectorial: una onda plana por ángulo en cada emisión de la tanda, y las dos componentes de la velocidad en vez de sólo la axial (cuesta tantas veces más como ángulos haya). |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |
| `calculo` | procesador · grafica | procesador | En el procesador o en la tarjeta gráfica, que pide «pip install wavesim[gpu]». |

| Propiedad | Qué da |
|---|---|
| `.imagen` | Imagen en modo B (dB) |
| `.amplitud` | Amplitud del eco sin comprimir |
| `.velocidad` | Doppler color: velocidad hacia la sonda (necesita «flujo») |
| `.potencia_flujo` | Doppler potencia: cuánto eco se mueve (necesita «flujo») |
| `.espectro` | Doppler espectral de lo que lleva color (necesita «flujo») |
| `.velocidad_lateral` | Doppler vectorial: velocidad a lo ancho de la imagen (necesita «vectorial») |
| `.velocidad_total` | Doppler vectorial: módulo de la velocidad (necesita «vectorial») |
| `.direccion_flujo` | Doppler vectorial: ángulo del flujo con el haz (necesita «vectorial») |
| `.latido` | Forma del latido: velocidad del eje del vaso en el ciclo (necesita «pulso») |
| `.pelicula` | El pulso propagándose (primera emisión) |
| `.presion_maxima` | Presión máxima en cada punto |
| `.senales` | Señal que recibe cada elemento en la primera emisión |

Resuelve las ondas longitudinales y transversales, con atenuación, dentro de un corte: el haz no se abre ni se enfoca fuera del plano. Con «armonico» la propagación es no lineal: cada emisión se repite con el pulso invertido y al sumar los ecos se anula la frecuencia emitida. Con «flujo» el moteado de la sangre corre entre las emisiones de la tanda y la fase de los ecos da la velocidad, como en un ecógrafo: por encima de «prf» / 4 por la longitud de onda el color da la vuelta. Con «pulso» la sangre sigue la forma de un latido y la tanda, que dura milisegundos, se toma en la «fase_latido» que se pida: para ver todo el ciclo hay que repetir la escena en varias fases. Con «vectorial» cada emisión se hace con dos o más ondas planas inclinadas y sus velocidades axiales dan las dos componentes por mínimos cuadrados; el modo B es el de la primera onda, sin componer.

### `onda`

Propagación de ondas mecánicas con los emisores y receptores que se quieran.

```onda
onda transmision {
  cuerpo: pierna
  emisor { posicion: [0, 2] mm, ancho: 15 mm, frecuencia: 1 MHz }
  receptor detras { posicion: [0, 40] mm }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo o seccion | obligatorio | Lo que se examina. |
| `duracion` | us | lo que tarda en cruzar el cuerpo | Tiempo que se simula (mínimo 0.01). |
| `campo` | presion · velocidad_x · velocidad_z · velocidad | presion | Qué magnitud sale en la película. |
| `moteado` | verdadero o falso | verdadero | Microestructura de los tejidos, que dispersa el sonido. |
| `no_lineal` | verdadero o falso | falso | La onda se deforma al avanzar y genera armónicos, como a las presiones de un ecógrafo; importa la «amplitud» de los emisores. |
| `hueso_anisotropo` | verdadero o falso | falso | El sonido va más deprisa a lo largo del hueso. |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |
| `calculo` | procesador · grafica | procesador | En el procesador o en la tarjeta gráfica, que pide «pip install wavesim[gpu]». |

Dentro lleva: `emisor`, fuente de la onda (uno o varios); `receptor`, punto de medida (uno o varios).

| Propiedad | Qué da |
|---|---|
| `.pelicula` | La onda propagándose |
| `.senales` | Lo que mide cada receptor: senales[1] o senales["nombre"] |
| `.presion_maxima` | Presión máxima en cada punto |
| `.indice_mecanico` | Presión máxima en MPa entre la raíz de la frecuencia (la más baja de los emisores) en MHz; pasa de 1.9, el límite de la FDA, donde la presión negativa podría cavitar un tejido con burbujas |
| `.absorcion` | Energía que cada pulso deja en los tejidos (J/m³) o, en onda continua, potencia (W/m³) |

Los bordes absorben la onda. El modelo es bidimensional. Con «no_lineal» la malla resuelve hasta el segundo armónico; el hueso sigue siendo lineal.

### `microondas`

Onda electromagnética plana que incide desde arriba (Maxwell completo).

```onda
microondas horno { cuerpo: pierna, frecuencia: 2.45 GHz }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo o seccion | obligatorio | Lo que se examina. |
| `frecuencia` | GHz | 2.45 GHz | Frecuencia; con «banda», la de las imágenes (mínimo 0.05, máximo 100). |
| `banda` | lista de: GHz | una sola frecuencia, la de «frecuencia» | [mínima, máxima]: un solo pulso que recorre toda la banda, con los tejidos que cambian con la frecuencia, y saca el «espectro» de absorción. |
| `puntos_espectro` | entero | 16 | Frecuencias en las que se guarda el campo para el «espectro»; más puntos, más memoria (mínimo 3, máximo 200). |
| `exterior` | aire · agua | aire | Lo que rodea al cuerpo: aire, o agua para acoplar mejor la onda. |
| `polarizacion` | perpendicular · plano | perpendicular | Hacia dónde apunta el campo eléctrico: perpendicular al corte, como el de una onda que llega de lado a un cuerpo largo, o dentro de él. |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |

| Propiedad | Qué da |
|---|---|
| `.campo` | Amplitud del campo eléctrico (dB respecto a la onda incidente) |
| `.onda` | El campo en un instante, con su signo |
| `.sar` | Potencia absorbida por kilo para 1 V/m incidente |
| `.espectro` | Con «banda»: potencia absorbida por metro de profundidad (W/m) para 1 V/m incidente, a cada frecuencia |

Por debajo de unos 50 MHz la onda es mucho mayor que el cuerpo: usa «impedancia». Con «banda» los tejidos se ajustan a su respuesta de Debye en esa banda (sólo dos dimensiones; las tres dimensiones se barren frecuencia a frecuencia). Con «polarizacion: plano» el campo cruza las superficies curvas, donde la malla las dibuja en escalera: el error es mayor que con la perpendicular, y hace falta «resolucion» más fina.

### `impedancia`

Corrientes de baja frecuencia entre electrodos y su tomografía.

```onda
impedancia z { cuerpo: rota, referencia: rota.intacto, frecuencia: 50 kHz }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo o seccion | obligatorio | Lo que se examina. |
| `electrodos` | electrodos | 16 de 8 mm | Los electrodos. |
| `frecuencia` | kHz | 50 kHz | Frecuencia de la corriente (mínimo 0.01, máximo 10000). |
| `referencia` | cuerpo o seccion | sin comparar | Cuerpo sano con el que comparar: se reconstruye dónde cambia la impedancia. |
| `inyeccion` | entero | 1 | Electrodo desde el que se enseña la corriente (mínimo 1, máximo 64). |
| `calculo` | diferencias · elementos | diferencias | Cómo se calcula el potencial: «diferencias» finitas sobre los píxeles del corte, o «elementos» finitos, con triángulos que siguen el contorno y electrodos de la anchura exacta. Sobre estos cuerpos, dibujados en píxeles, ninguno es más exacto: sirven para comprobar uno con otro. |
| `metodo` | greit · noser | greit | Cómo se reconstruye la tomografía: «greit» se entrena con el cuerpo de referencia y da una imagen limpia y pareja; «noser» afina más, con ondas y puntos sueltos alrededor. |
| `suavizado` | número | 0.01 | Regularización de «noser»: más alto, más borroso y más estable (mínimo 1e-08, máximo 100). |
| `cifra_ruido` | número | 1, o el doble del mínimo que admita el cuerpo | Cuánto ruido deja pasar «greit»: más alta, más nitidez y más ruido (mínimo 0.001, máximo 100). |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |

| Propiedad | Qué da |
|---|---|
| `.corriente` | Densidad de corriente de una inyección |
| `.potencial` | Potencial de una inyección |
| `.tensiones` | Tensión medida entre cada par de electrodos |
| `.cambio` | Cambio de las tensiones respecto a la referencia |
| `.reconstruccion` | Imagen del cambio de admitancia (necesita «referencia») |

La corriente se inyecta entre electrodos vecinos y se mide entre los demás pares de vecinos.

### `luz`

Luz visible o infrarroja dentro del tejido.

```onda
luz infrarrojo { cuerpo: pierna, longitud_onda: 800 nm }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo o seccion | obligatorio | Lo que se examina. |
| `longitud_onda` | nm | 800 nm | Longitud de onda (mínimo 450, máximo 1100). |
| `metodo` | difusion · montecarlo | difusion | «difusion» es rápido y vale lejos de la superficie; «montecarlo» sigue fotones uno a uno y vale en todas partes. |
| `fotones` | entero | 200000 | Fotones del método de Monte Carlo (mínimo 100, máximo 1e+09). |
| `fuente` | [x, z] en mm | haz ancho desde arriba | Fibra óptica dentro del tejido [x, z]. |
| `importancia` | ninguna · abajo · arriba | ninguna | Sólo con «montecarlo»: divide los fotones al acercarse al lado «abajo» o «arriba» y deja morir los que se alejan, para medir lo que sale por ese lado cuando es muy poco (10⁻⁸ de la luz que entra) con menos fotones; la media no cambia, lo de lejos sale más ruidoso y cada fotón cuesta más. Necesita Numba. |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |

| Propiedad | Qué da |
|---|---|
| `.fluencia` | Luz que llega a cada punto (dB respecto a la incidente) |
| `.transmision` | Fracción de la luz que sale por el lado opuesto |

### `radiografia`

Radiografía del corte: un perfil de la radiación que lo atraviesa.

```onda
radiografia placa { cuerpo: pierna, tubo: tubo { tension: 55 kV } }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo o seccion | obligatorio | Lo que se examina. |
| `tubo` | tubo | el habitual en clínica | El tubo de rayos X. |
| `angulo` | grados | 0 grados | Dirección del haz (0 = desde arriba). |
| `fotones` | número | 100000 | Fotones por elemento de detector; menos es menos dosis y más ruido (mínimo 1, máximo 1e+12). |
| `dispersa` | verdadero o falso | falso | Añade la radiación dispersa, calculada por Monte Carlo. |
| `largo` | mm | muy largo | Lo que mide el cuerpo a lo largo del eje del aparato, de pies a cabeza; sin él se toma muy largo y la radiación dispersa sale alta (mínimo 10, máximo 3000). |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |

| Propiedad | Qué da |
|---|---|
| `.perfil` | Radiación que llega a cada punto del detector |
| `.atenuacion` | Lo mismo en escala logarítmica |

El cuerpo es un corte de dos dimensiones, así que la placa es una línea y no una imagen.

### `tac`

Tomografía de rayos X con reconstrucción de la imagen en unidades Hounsfield.

```onda
tac corte { cuerpo: pierna_transversal, proyecciones: 720, ventana: [400, 2000] }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo o seccion | obligatorio | Lo que se examina. |
| `tubo` | tubo | el habitual en clínica | El tubo de rayos X. |
| `proyecciones` | entero | 360 | Número de ángulos (mínimo 8, máximo 5000). |
| `fotones` | número | 100000 | Fotones por elemento de detector; menos es menos dosis y más ruido (mínimo 1, máximo 1e+12). |
| `haz` | paralelo · abanico | paralelo | Paralelo o en abanico desde un foco, como en un escáner. |
| `reconstruccion` | filtrada · iterativa | filtrada | Retroproyección filtrada (rápida) o iterativa (aguanta pocos ángulos). |
| `iteraciones` | entero | 10 | Pasadas de la reconstrucción iterativa (mínimo 1, máximo 500). |
| `ventana` | lista de: número | [400, 2000] | [centro, ancho] de la escala de grises, en HU. |
| `dispersa` | verdadero o falso | falso | Añade la radiación dispersa, calculada por Monte Carlo. |
| `largo` | mm | muy largo | Lo que mide el cuerpo a lo largo del eje del aparato, de pies a cabeza; sin él se toma muy largo y la radiación dispersa sale alta (mínimo 10, máximo 3000). |
| `corregir_dispersa` | verdadero o falso | falso | Estima la radiación dispersa y la resta. |
| `estimador_dispersa` | montecarlo · primer_orden | montecarlo | Cómo se calcula la dispersa que se resta: «montecarlo» es el mismo cálculo que la añade a la medida (lo más favorable); «primer_orden» suma de forma determinista una sola dispersión, que es otro modelo y deja sin quitar la múltiple (entre un tercio y la mitad). |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |

| Propiedad | Qué da |
|---|---|
| `.imagen` | La imagen en unidades Hounsfield |

### `radiografia_3d`

Radiografía del cuerpo o de un segmento, como la de un equipo real.

```onda
radiografia_3d de_lado { cuerpo: tramo, angulo: 90 grados }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d o segmento_3d | obligatorio | Lo que se examina. |
| `tubo` | tubo | el habitual en clínica | El tubo de rayos X. |
| `angulo` | grados | 0 grados | Dirección del haz: 0 entra por delante; 90, de lado. |
| `fotones` | número | 100000 | Fotones por elemento de detector; menos es menos dosis y más ruido (mínimo 1, máximo 1e+12). |
| `dispersa` | verdadero o falso | falso | Añade la radiación dispersa, calculada por Monte Carlo. |
| `rejilla` | número | sin rejilla | Rejilla antidifusora ideal delante del detector: altura de sus láminas entre su separación, de 8 a 12 en un equipo real (mínimo 1, máximo 30). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |
| `calculo` | procesador · grafica | procesador | En el procesador o en la tarjeta gráfica, que pide «pip install wavesim[gpu]». |

| Propiedad | Qué da |
|---|---|
| `.imagen` | Atenuación en el detector, con el hueso en claro; las medidas son las del plano del centro del cuerpo |

Sin «dispersa», la placa es la de un detector que sólo viera los rayos directos. En el tronco y la cabeza el tubo es de 90 kV si no se dice otra cosa. Para la radiografía de un «cuerpo», que es un corte, está «radiografia».

### `tac_3d`

TAC de haz cónico del cuerpo o de un segmento: un volumen en Hounsfield.

```onda
tac_3d volumen { cuerpo: tramo, proyecciones: 200 }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d o segmento_3d | obligatorio | Lo que se examina. |
| `tubo` | tubo | el habitual en clínica | El tubo de rayos X. |
| `proyecciones` | entero | 360 | Radiografías de la vuelta (mínimo 30, máximo 2000). |
| `media_vuelta` | verdadero o falso | falso | Gira sólo media vuelta más la abertura del haz. |
| `fotones` | número | 10000 | Fotones por píxel y radiografía; menos es menos dosis y más ruido (mínimo 1, máximo 1e+12). |
| `corte` | mm | el centro, o la fractura | Coordenada x del corte transversal. |
| `ventana` | lista de: número | [800, 3000] | [centro, ancho] de la escala de grises, en HU. |
| `dispersa` | verdadero o falso | falso | Añade la radiación dispersa, calculada por Monte Carlo. |
| `rejilla` | número | sin rejilla | Rejilla antidifusora ideal delante del detector: altura de sus láminas entre su separación, de 8 a 12 en un equipo real (mínimo 1, máximo 30). |
| `corregir_dispersa` | verdadero o falso | falso | Estima la radiación dispersa y la resta. |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |
| `calculo` | procesador · grafica | procesador | En el procesador o en la tarjeta gráfica, que pide «pip install wavesim[gpu]». |

| Propiedad | Qué da |
|---|---|
| `.volumen` | El volumen entero, para recorrerlo |
| `.transversal` | Corte de través, en «corte» |
| `.longitudinal` | Corte a lo largo, visto de lado |
| `.frontal` | Corte a lo largo, visto de frente |

Una fractura transversal pierde contraste al alejarse del centro: es un límite de girar en círculo.

### `resonancia`

Imagen de resonancia magnética.

```onda
resonancia edema { cuerpo: pierna, secuencia: STIR, campo: 3 T }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo o seccion | obligatorio | Lo que se examina. |
| `secuencia` | T1 · T2 · PD · PD_FS · T2_FS · STIR · GRE · UTE · DWI | T1 | Contraste: T1 y PD para la anatomía, T2, STIR y las de grasa suprimida (FS) para el edema, GRE y UTE para el hueso, DWI para el agua que se mueve. |
| `campo` | T | 1.5 T | Campo magnético (mínimo 0.05, máximo 10). |
| `voxel` | mm | 0.4 mm | Tamaño de píxel (mínimo 0.05, máximo 10). |
| `senal_ruido` | número | 40 | Relación señal a ruido en el músculo; 0 = sin ruido (mínimo 0, máximo 1e+06). |
| `difusion` | s/mm2 | 1000 en la secuencia DWI, y nada en las demás | El valor b: cuánto pesan los gradientes de difusión, que apagan al tejido por el que el agua se mueve (la señal cae con exp(-b·ADC)); con él sale también «adc» (mínimo 0, máximo 10000). |
| `modelo_difusion` | simple · completo | simple | «simple» da un ADC a cada tejido; «completo» añade la sangre de los capilares (IVIM), que con b pequeños apaga de más a los órganos irrigados, y la curtosis del encéfalo. |
| `direccion_difusion` | media · fibras · transversal | media | Hacia dónde va el gradiente: «media» de tres direcciones, como la imagen de un equipo; «fibras», a lo largo del miembro, o «transversal». Sólo cambia en el músculo. |
| `motor` | ecuacion · bloch | ecuacion | «ecuacion» usa la señal de cada tejido; «bloch» simula los espines, con los artefactos de susceptibilidad y desplazamiento químico. |
| `trayectoria` | cartesiana · radial · espiral · epi | cartesiana, y radial en UTE | Cómo se recorre la lectura con «bloch»: la cartesiana desplaza la grasa; la radial y la espiral la emborronan, y con pocos disparos dejan rayas; «epi», la de la difusión, lo lee todo de un disparo y desplaza la imagen donde el campo se desvía. |
| `disparos` | entero | los que llenan la imagen, o 16 espirales | Radios o espirales de «radial» y «espiral» (mínimo 1, máximo 5000). |
| `corregir_campo` | verdadero o falso | falso | Deshace en «radial» y «espiral» lo que emborrona el desvío del campo, con su mapa. |
| `ancho_banda` | Hz | 130 Hz; en UTE el máximo del equipo y en EPI hasta 2000 Hz | Velocidad de lectura por píxel: más alta, menos desplazamiento de la grasa (mínimo 1, máximo 100000). |
| `flujo` | m/s | quieta | Velocidad de la sangre a través del corte, en el eje del vaso: brilla en GRE y se apaga en un espín-eco (mínimo 0, máximo 10). |
| `perfil_flujo` | parabolico · tapon | parabolico | Parabólico, con la del centro el doble de la media, o tapón, toda la sección a la misma velocidad. |
| `velocidad_maxima` | m/s | no se mide | Mide la velocidad de la sangre por contraste de fase, hasta este valor; por encima da la vuelta (mínimo 0.001, máximo 100). |
| `movimiento` | respiracion · vaiven · salto | quieto | Del cuerpo durante la toma: «respiracion» mueve lo de arriba y deja quieto lo apoyado; «vaiven» y «salto» lo mueven todo. |
| `amplitud_movimiento` | mm | 5 mm | Cuánto se mueve (mínimo 0, máximo 200). |
| `periodo_movimiento` | s | 4 s | Lo que tarda en repetirse, o cuándo ocurre el salto (mínimo 0.001, máximo 100000). |
| `grosor` | mm | 5 mm | Grosor del corte que cruza la sangre (mínimo 0.1, máximo 100). |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |

| Propiedad | Qué da |
|---|---|
| `.imagen` | La imagen de resonancia |
| `.velocidad` | La de la sangre, con «velocidad_maxima» |
| `.adc` | El mapa de difusión, con «difusion» o la secuencia DWI |

### `calentamiento`

Cuánto calienta los tejidos una onda mecánica, de microondas o de luz, o una corriente.

```onda
calentamiento fisioterapia {
  origen: ultrasonidos
  duracion: 5 min
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `origen` | onda, onda_3d, microondas, luz_3d, impedancia_3d o microondas_3d | obligatorio | La simulación que pone el calor. |
| `duracion` | s | 60 s | Tiempo de exposición (mínimo 0.001, máximo 86400). |
| `enfriamiento` | s | 0 s | Tiempo que se sigue mirando después (mínimo 0, máximo 86400). |
| `repeticion` | kHz | 1 kHz | Pulsos por segundo, si la onda es de pulsos (mínimo 1e-06). |
| `ciclo` | % | 100 % | Parte del tiempo que está encendido lo que emite sin parar (mínimo 0, máximo 100). |
| `densidad` | W/m2 | 10 W/m2 | Densidad de potencia de las microondas (mínimo 0). |
| `conveccion` | W/m2/K | 10 W/m2/K | Calor que se lleva el aire de la piel (mínimo 0.1). |
| `riego` | variable · fijo | variable | «variable»: la sangre que llega sube con la temperatura y se para donde el tejido se coagula, y el agua hierve a 100 °C; «fijo»: el riego de reposo y nada cambia. |
| `coagulacion` | tejido · higado | tejido | Parámetros de Arrhenius de la coagulación: «tejido»: los propios de la piel, el músculo y la grasa y los del hígado en los demás; «higado»: los del hígado en todos (lo que hacía la versión anterior). |
| `resolucion` | mm | 0.25 mm; con «onda_3d», un sexto de la longitud de onda y como mucho 1 mm | Tamaño de celda, que nunca es menor que el de la onda (mínimo 0.02, máximo 5). |

| Propiedad | Qué da |
|---|---|
| `.temperatura` | La temperatura más alta de cada punto, en °C (se parte de 37 °C) |
| `.aumento` | Lo mismo, como aumento |
| `.dosis` | Minutos equivalentes a 43 °C; se suele tomar como indicio de daño irreversible 240 en el músculo y 16 en el hueso |
| `.curva` | Temperatura del punto más caliente en el tiempo |
| `.necrosis` | Parte del tejido que queda coagulada, de 0 a 1 (Arrhenius); sirve para la ablación, por encima de 45 °C |
| `.carbonizado` | 1 donde el tejido pasa de 200 °C, y se seca y se quema; 0 en los demás |

Ecuación de Pennes: conducción más el calor que se lleva la sangre. Con «riego: variable» la sangre responde al calor, el tejido coagulado deja de recibirla y el agua hierve a 100 °C. Con un origen en 3D el resultado es un volumen. En dos dimensiones el calor no escapa hacia los lados del plano, así que en exposiciones largas sale algo más de lo real.

### `penetracion`

Cuánta señal se pierde al atravesar el cuerpo según la frecuencia.

```onda
penetracion p { cuerpo: pierna, onda: electromagnetica, desde: 100 MHz, hasta: 10 GHz }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo o seccion | obligatorio | Lo que se examina. |
| `onda` | ultrasonido · electromagnetica | ultrasonido | Tipo de onda. |
| `desde` | Hz | 0.1 MHz en ultrasonido, 1 MHz en las demás | Frecuencia menor (mínimo 1). |
| `hasta` | Hz | 20 MHz en ultrasonido, 100 GHz en las demás | Frecuencia mayor (mínimo 1). |
| `puntos` | entero | 60 | Cuántas frecuencias se calculan (mínimo 2, máximo 5000). |
| `posicion` | mm | 0 mm | Coordenada x de la línea que se atraviesa. |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |

| Propiedad | Qué da |
|---|---|
| `.perdida` | Pérdida en dB para cada frecuencia |

### `luz_3d`

Luz visible o infrarroja en el cuerpo, fotón a fotón: láser, LED o fibra, con detectores en la piel.

```onda
luz_3d frente {
  cuerpo: cabeza
  longitud_onda: 800 nm
  lampara { punto: [1650, 30, 165] mm, diametro: 3 mm }
  fotodetector { separacion: 20 mm }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d o segmento_3d | obligatorio | Lo que se examina. |
| `longitud_onda` | nm | 800 nm | Longitud de onda (mínimo 450, máximo 1100). |
| `potencia` | W | 1 W | La que da la lámpara (mínimo 0, máximo 10000). |
| `fotones` | entero | 1e6 | Cuántos se siguen; con el cuádruple, la mitad de ruido (mínimo 100, máximo 1e+10). |
| `margen` | mm | 40 mm | Lo que se simula alrededor de la lámpara y de los detectores (mínimo 2, máximo 500). |
| `resolucion` | mm | 1 mm; en un «segmento_3d», la suya | Tamaño de celda del cálculo (mínimo 0.002, máximo 20). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |

Dentro lleva: `lampara`, de dónde sale la luz; `fotodetector`, dónde se mide (uno o varios).

| Propiedad | Qué da |
|---|---|
| `.fluencia` | La luz que hay en cada punto, en dB sobre 1 mW/cm² |
| `.reparto` | Cuánta se absorbe y dónde, cuánta vuelve a salir y cuánta rebota |
| `.detectores` | Lo que recoge cada uno, con el camino que ha hecho esa luz |
| `.profundidad` | Fluencia en el eje de la lámpara, desde la piel |
| `.absorcion` | Potencia que se queda en los tejidos (W/m³); es lo que usa «calentamiento» |

El aire y el agua se atraviesan sin perder luz, y la que llega al borde de lo simulado se da por salida. El índice de refracción es el mismo, 1.4, en todos los tejidos.

### `ecografia_3d`

Ecografía en volumen con una sonda matricial.

```onda
ecografia_3d eco {
  cuerpo: tramo
  sonda_matricial { frecuencia: 1 MHz, elementos: [24, 24] }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d o segmento_3d | obligatorio | Lo que se examina. |
| `emision` | plana · divergente · focalizada · sintetica | plana | «plana» ilumina lo que queda justo debajo de la sonda; «divergente», una pirámide que se abre con la profundidad; «focalizada» concentra la onda en un punto, y sólo se ve el doble cono que ilumina; «sintetica» emite desde varios puntos de la sonda, uno tras otro, y al sumarlos queda enfocado todo el volumen. |
| `angulos` | lista de: grados | [0] grados | Inclinaciones de las ondas planas que se suman; cada una se emite dos veces, inclinada hacia cada lado de la sonda (mínimo -45, máximo 45). |
| `campo` | grados | 40 grados | Ángulo entero de la pirámide, con «emision: divergente» (mínimo 5, máximo 100). |
| `foco` | mm | la del punto al que apunta la sonda | Profundidad del foco, con «emision: focalizada» (mínimo 1, máximo 300). |
| `disparos` | lista de: entero | uno con «focalizada» y cuatro por lado, 16 en total, con «sintetica» | Cuántos haces, o puntos desde los que se emite, se reparten a lo largo de cada lado de la sonda: uno o dos números. Cada uno es una simulación (mínimo 1, máximo 64). |
| `profundidad` | mm | 10 mm más allá del punto al que apunta, sin pasar de 40 | Hasta dónde se ve, desde la sonda (mínimo 3, máximo 300). |
| `formador` | das · cf · dmas | das | Cómo se combinan los canales: das (retardar y sumar), cf (coherencia) o dmas (retardar, multiplicar y sumar). |
| `rango` | dB | 60 dB | Rango dinámico de la imagen (mínimo 10, máximo 120). |
| `ganancia` | dB/cm | 0.5 dB/cm por MHz | Compensación de la atenuación con la profundidad (mínimo 0, máximo 20). |
| `ruido` | dB | sin ruido | Ruido electrónico de cada canal respecto a la presión emitida (mínimo -200, máximo 0). |
| `armonico` | verdadero o falso | falso | Imagen armónica: se emite a la frecuencia de la sonda y se escucha al doble, donde sólo está lo que genera el propio tejido (cuesta unas 30 veces más). |
| `presion` | kPa | 1000 kPa | Presión que emite cada elemento, para la imagen armónica (mínimo 1, máximo 5000). |
| `semilla` | entero | 0 | Otra semilla cambia el grano de la imagen (mínimo 0, máximo 2.14748e+09). |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 5). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |
| `calculo` | procesador · grafica | procesador | En el procesador o en la tarjeta gráfica, que pide «pip install wavesim[gpu]». |

Dentro lleva: `sonda_matricial`, la sonda.

| Propiedad | Qué da |
|---|---|
| `.volumen` | La imagen entera (dB), para recorrerla |
| `.imagen` | Corte por el centro, a lo largo del primer lado |
| `.transversal` | Corte por el centro, a lo largo del segundo lado |
| `.amplitud` | Amplitud del eco sin comprimir |
| `.tejidos` | Qué hay de verdad bajo la sonda, en los mismos ejes que la imagen |
| `.pelicula` | El pulso propagándose (primera emisión) |
| `.senales` | Lo que oye la fila central de elementos |

Los ejes de la imagen son los de la sonda: x e y a lo largo de sus lados y z en profundidad, con el cero en el centro de su cara. Cada emisión ilumina todo el volumen, y entre emisión y emisión el tiempo se suma: tres ángulos son cinco simulaciones, y una apertura sintética de 4 x 4, dieciséis. Con «armonico» la propagación es no lineal: cada emisión se repite con el pulso invertido y al sumar los ecos se anula la frecuencia emitida.

### `impedancia_3d`

Corrientes de baja frecuencia entre electrodos: tomografía de impedancia, estimulación eléctrica, ECG y EEG.

```onda
impedancia_3d corriente_continua {
  cuerpo: cabeza
  frecuencia: 0.01 kHz
  corriente: 2 mA
  electrodo { punto: [1700, 45, 165] mm, angulo: 90 grados, diametro: 35 mm }
  electrodo { punto: [1680, -30, 165] mm, angulo: 0 grados, diametro: 35 mm }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d o segmento_3d | obligatorio | Lo que se examina. |
| `frecuencia` | kHz | 50 kHz | Frecuencia de la corriente (mínimo 0.01, máximo 1000). |
| `corriente` | mA | 1 mA | La que entra por un electrodo y sale por otro (amplitud) (mínimo 0, máximo 100000). |
| `referencia` | cuerpo_3d o segmento_3d | sin comparar | Cuerpo sano con el que comparar: se reconstruye dónde cambia la impedancia. |
| `piel` | hidratada · seca | hidratada | «hidratada», con gel bajo los electrodos, o «seca», que deja pasar mucha menos corriente. |
| `fibras` | verdadero o falso | verdadero | El músculo de brazos y piernas conduce mejor a lo largo. |
| `margen` | mm | lo que se separan entre ellos, y 50 mm como poco | Lo que se simula a lo largo del cuerpo más allá de los electrodos (mínimo 0, máximo 2000). |
| `inyeccion` | entero | 1 | En un cinturón, electrodo desde el que se enseña la corriente (mínimo 1, máximo 256). |
| `metodo` | greit · noser | greit | Cómo se reconstruye la tomografía, como en «impedancia». |
| `suavizado` | número | 0.01 | Regularización de «noser»: más alto, más borroso y más estable (mínimo 1e-08, máximo 100). |
| `cifra_ruido` | número | 1, o el doble del mínimo que admita el cuerpo | Cuánto ruido deja pasar «greit»: más alta, más nitidez y más ruido (mínimo 0.001, máximo 100). |
| `resolucion` | mm | entre 2 y 10 mm, según el tamaño y el número de electrodos; en un «segmento_3d», la suya | Tamaño de celda del cálculo (mínimo 0.002, máximo 20). |

Dentro lleva: `electrodo`, electrodos sueltos (uno o varios); `cinturon`, electrodos alrededor del cuerpo, para la tomografía; `dipolo`, corriente que nace dentro: ECG y EEG (uno o varios).

| Propiedad | Qué da |
|---|---|
| `.corriente` | Densidad de corriente (amplitud) |
| `.campo` | Campo eléctrico (amplitud) |
| `.cerebro` | El campo sólo en el cerebro, que es lo que cuenta para la estimulación |
| `.potencial` | Potencial eléctrico |
| `.calor` | Potencia media que se queda en los tejidos (W/m³); es lo que usa «calentamiento» |
| `.tejidos` | Campo y corriente en cada tejido |
| `.tensiones` | La de cada electrodo, respecto a la media de todos; en un cinturón, la de cada par de vecinos |
| `.impedancia` | La que hay entre los electrodos de la corriente, y entre cada dos de los que sólo miden |
| `.cambio` | Cambio de las tensiones respecto a la referencia |
| `.reconstruccion` | Imagen del cambio de admitancia (necesita «referencia» y un «cinturon») |

En un cinturón la corriente entra y sale por electrodos vecinos y se mide entre los demás pares de vecinos. Con un cinturón alrededor del tronco los brazos se apartan. En la cabeza y por debajo de 1 kHz se usan las conductividades de McCann et al. (2019). Necesita Numba.

### `microondas_3d`

Microondas y ondas de radio en el cuerpo (Maxwell completo): una onda que llega de lejos o una antena cercana, y cuánta potencia absorbe cada tejido.

```onda
microondas_3d movil {
  cuerpo: cabeza
  frecuencia: 900 MHz
  antena { punto: [1600, 0, 165] mm, angulo: 90 grados, distancia: 20 mm, potencia: 0.25 W }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d o segmento_3d | obligatorio | Lo que se examina. |
| `frecuencia` | GHz | 0.9 GHz | Frecuencia (mínimo 0.03, máximo 10). |
| `intensidad` | W/m2 | 10 W/m2 | Densidad de potencia de la onda que llega de lejos (mínimo 0, máximo 1e+07). |
| `angulo` | grados | 0 | Desde dónde llega: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás (mínimo -360, máximo 360). |
| `direccion` | lista de: número | la del ángulo | Hacia dónde va, como vector [x, y, z]; sustituye a «angulo». |
| `polarizacion` | largo · ancho · fondo | largo | Hacia dónde apunta el campo eléctrico: a lo largo del cuerpo (x), a lo ancho (y) o de delante atrás (z). |
| `resolucion` | mm | un octavo de la onda más corta dentro del cuerpo, entre 0.5 y 8 mm; en un «segmento_3d», la suya | Tamaño de celda del cálculo (mínimo 0.002, máximo 20). |

Dentro lleva: `antena`, de dónde sale la onda; sin ella llega de lejos.

| Propiedad | Qué da |
|---|---|
| `.sar` | Potencia absorbida por kilo en cada punto |
| `.sar_10g` | La misma, media en cubos de 10 gramos: la que limitan las normas |
| `.exposicion` | Potencia absorbida, SAR media y máxima, y qué parte del límite de la ICNIRP es |
| `.tejidos` | Qué absorbe cada tejido |
| `.campo` | Valor eficaz del campo eléctrico, en dB sobre 1 V/m |
| `.onda` | El campo en un instante, con su signo |
| `.absorcion` | Potencia que se queda en los tejidos (W/m³); es lo que usa «calentamiento» |

Los límites son los de la ICNIRP (2020) para el público, hasta 6 GHz. Una parte del cuerpo se calcula sola en el aire, como si estuviera cortada: para la SAR media usa «region: cuerpo». Un cubo de 10 g mide 21 mm: con celdas de más de 10 mm su SAR sólo es orientativa. Necesita Numba.

### `dosis`

Dosis de radiación en el cuerpo, siguiendo una a una las partículas.

```onda
dosis tratamiento {
  cuerpo: vientre
  prescrita: 2 Gy
  haz { energia: 6 MeV, angulo: 0 grados, campo: 50 mm }
  haz { energia: 6 MeV, angulo: 120 grados, campo: 50 mm }
  haz { energia: 6 MeV, angulo: 240 grados, campo: 50 mm }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d o segmento_3d | obligatorio | Lo que se examina. |
| `particulas` | número | 1e6 | Cuántas se siguen; con cuatro veces más, la mitad de ruido (mínimo 100, máximo 1e+11). |
| `prescrita` | Gy | dosis en % de la máxima; con una fuente, la de su actividad | Dosis que tiene que recibir el punto elegido; las demás van en proporción (mínimo 0). |
| `punto` | [x, y, z] en mm | el centro del primer haz | Dónde se da la dosis prescrita. |
| `particulas_reales` | número | se usa la dosis prescrita | Partículas que salen de los haces, en lugar de la dosis prescrita (mínimo 1). |
| `mostrar_organos` | lista de: órgano o lesión | las lesiones y los que más dosis reciben | Órganos y lesiones del histograma y de la tabla. |
| `mesa` | verdadero o falso | falso | Pone debajo del paciente la mesa del aparato, dos láminas de fibra de carbono con espuma en medio, que quitan parte de lo que entra por detrás. |
| `sesiones` | número | no se calcula | En cuántas sesiones iguales se da la dosis, para saber la biológica («eqd2») (mínimo 1, máximo 100). |
| `alfa_beta` | Gy | 10 Gy | Α/β del tumor, para la dosis biológica: 10 en la mayoría; 1.5 en la próstata (mínimo 0.5, máximo 30). |
| `niveles` | número | 8 | Con «objetivo», escalones de intensidad de cada haz: con más, más segmentos (mínimo 1, máximo 30). |
| `pincel` | mm | el ancho de las láminas | Con «objetivo», largo de cada trozo de lámina cuya intensidad se decide (mínimo 1, máximo 50). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |
| `calculo` | procesador · grafica | procesador | En el procesador o en la tarjeta gráfica, que pide «pip install wavesim[gpu]». |

Dentro lleva: `haz`, un haz; con varios, se suman (uno o varios); `fuente`, un radiofármaco o unas semillas; `objetivo`, lo que se pide: la dosis de un blanco o el tope de un órgano; con ellos, un optimizador reparte la intensidad de cada haz (uno o varios).

| Propiedad | Qué da |
|---|---|
| `.volumen` | La dosis sobre la anatomía |
| `.histograma` | Qué parte de cada órgano recibe al menos cada dosis |
| `.organos` | Tabla con la dosis de cada órgano |
| `.profundidad` | Dosis en el eje del primer haz, desde la piel |
| `.transversal` | Corte por el centro |
| `.sagital` | Corte por el centro |
| `.coronal` | Corte por el centro |
| `.media` | Dosis media del cuerpo |
| `.maxima` | La más alta |
| `.error` | Error estadístico de cada celda |
| `.eqd2` | Con «sesiones», la dosis biológica: la que haría lo mismo en sesiones de 2 Gy |
| `.objetivos` | Con «objetivo», tabla de lo que se pedía y lo que sale |
| `.segmentos` | Con «objetivo», segmentos y unidades de monitor de cada haz |
| `.higado` | Dosis media de un órgano o de una lesión, con su nombre |

Monte Carlo de fotones, electrones, positrones y protones, contrastado con Geant4. Con protones no se siguen los neutrones. «volumen» es la dosis física; «eqd2» cuenta cuántas sesiones son y, en los protones, su eficacia de 1.1. Es una herramienta para aprender e investigar, no para planificar un tratamiento.

### `onda_3d`

Ultrasonido focalizado en el cuerpo en tres dimensiones, con su paso por el hueso.

```onda
onda_3d foco {
  cuerpo: cabeza
  transductor { foco: [1655, 30, 165] mm, angulo: 90 grados, frecuencia: 250 kHz }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d | obligatorio | Lo que se examina. |
| `margen` | mm | 20 mm | Lo que se simula alrededor del foco y más allá de él (mínimo 5, máximo 200). |
| `duracion` | us | el doble de lo que tarda en cruzarlo todo | Lo que se deja propagar la onda antes de medir (mínimo 1). |
| `porosidad_cortical` | % | la de la tabla en todas las celdas | Cuánto varía la porosidad de la cortical de una celda a otra (desviación típica, en puntos de porcentaje) en torno al 5 % de la tabla (mínimo 0, máximo 30). |
| `porosidad_trabecular` | % | la de la tabla en todas las celdas | Lo mismo para el hueso esponjoso, en torno al 80 % de poros de la tabla (mínimo 0, máximo 30). |
| `rugosidad_hueso` | mm | superficie lisa | Desviación típica de la rugosidad de la superficie del hueso; no puede pasar de media celda (mínimo 0, máximo 5). |
| `correlacion_hueso` | mm | 5 mm | Tamaño de las manchas de la porosidad y la rugosidad del hueso (mínimo 0.5, máximo 50). |
| `semilla_hueso` | entero | 0 | Otra semilla da otro hueso con la misma estadística (mínimo 0). |
| `resolucion` | mm | la que necesita la frecuencia | Tamaño de celda del cálculo (mínimo 0.002, máximo 20). |
| `calculo` | procesador · grafica | procesador | En el procesador o en la tarjeta gráfica, que pide «pip install wavesim[gpu]». |

Dentro lleva: `transductor`, la fuente.

| Propiedad | Qué da |
|---|---|
| `.presion` | Amplitud de la presión sobre la anatomía |
| `.eje` | Presión en el eje del haz, y la que habría en agua |
| `.resumen` | Tabla con la presión, el tamaño y el desplazamiento del foco |
| `.intensidad` | En W/cm² |
| `.indice_mecanico` | Presión máxima en MPa entre la raíz de la frecuencia en MHz; pasa de 1.9, el límite de la FDA, donde la presión negativa podría cavitar un tejido con burbujas |
| `.absorcion` | Potencia que se queda en los tejidos (W/m³); es lo que usa «calentamiento» |
| `.corte` | La presión en el corte por el foco |
| `.pelicula` | La onda propagándose en ese corte |
| `.foco` | Punto [x, y, z] del tejido blando con más presión |

Onda continua, con el cuerpo rodeado de agua como en una bolsa de acoplamiento. El hueso lleva sus ondas transversales. La porosidad y la rugosidad del hueso son estadísticas, no las de un hueso medido: varían de una celda a otra, no se dibujan poros. El modelo es lineal: por encima de unos megapascales en el foco la onda real tiene armónicos que aquí no salen. Es una herramienta para aprender e investigar, no para tratar a nadie.

### `resonancia_3d`

Resonancia magnética del cuerpo: cortes en cualquier orientación o un volumen.

```onda
resonancia_3d craneo { cuerpo: cabeza, secuencia: T2, orientacion: sagital }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `cuerpo` | cuerpo_3d o segmento_3d | obligatorio | Lo que se examina. |
| `secuencia` | T1 · T2 · PD · PD_FS · T2_FS · STIR · GRE · UTE · DWI | T1 | Contraste, como en «resonancia». |
| `campo` | T | 1.5 T | Campo magnético, de los pies a la cabeza (mínimo 0.05, máximo 10). |
| `orientacion` | transversal · coronal · sagital | transversal | La de los cortes. |
| `modo` | cortes · volumen | cortes | «cortes», uno a uno, o «volumen», todo a la vez y con vóxeles más finos. |
| `voxel` | mm | 1 mm, o la celda del cuerpo | Lado del píxel (mínimo 0.05, máximo 20). |
| `grosor` | mm | 5 mm, y en un volumen, el píxel | Grosor del corte (mínimo 0.1, máximo 100). |
| `separacion` | mm | 0 mm | Hueco entre un corte y el siguiente (mínimo 0, máximo 100). |
| `corte` | mm | el centro, o la fractura | Coordenada del corte que enseña «imagen»: x en los transversales, y en los sagitales, z en los coronales. |
| `senal_ruido` | número | 40 | Relación señal a ruido en el músculo; 0 = sin ruido (mínimo 0, máximo 1e+06). |
| `difusion` | s/mm2 | 1000 en la secuencia DWI, y nada en las demás | El valor b: cuánto pesan los gradientes de difusión, que apagan al tejido por el que el agua se mueve (la señal cae con exp(-b·ADC)); con él sale también «adc» (mínimo 0, máximo 10000). |
| `modelo_difusion` | simple · completo | simple | «simple» da un ADC a cada tejido; «completo» añade la sangre de los capilares (IVIM), que con b pequeños apaga de más a los órganos irrigados, y la curtosis del encéfalo. |
| `direccion_difusion` | media · fibras · transversal | media | Hacia dónde va el gradiente: «media» de tres direcciones, como la imagen de un equipo; «fibras», a lo largo del miembro, o «transversal». Sólo cambia en el músculo. |
| `motor` | ecuacion · bloch | ecuacion | «ecuacion» usa la señal de cada tejido; «bloch» simula los espines, con el perfil del corte, la grasa desplazada y el campo que deforman los tejidos y el aire. |
| `ancho_banda` | Hz | 130 Hz o lo que quepa en el eco; en EPI hasta 2000 Hz | Velocidad de lectura por píxel: más alta, menos desplazamiento de la grasa (mínimo 1, máximo 100000). |
| `susceptibilidad` | verdadero o falso | sí, con «bloch» | Si los tejidos y el aire deforman el campo. |
| `interferencia` | verdadero o falso | falso | Si los pulsos de cada corte alcanzan a sus vecinos: sin hueco entre ellos, se pierde señal. |
| `trayectoria` | cartesiana · radial · espiral · epi | cartesiana, y radial en UTE | Cómo se recorre la lectura con «bloch»: la cartesiana desplaza la grasa; la radial y la espiral la emborronan, y con pocos disparos dejan rayas; «epi», la de la difusión, lo lee todo de un disparo y desplaza la imagen donde el campo se desvía. |
| `disparos` | entero | los que llenan la imagen, o 16 espirales | Radios o espirales de «radial» y «espiral» (mínimo 1, máximo 5000). |
| `corregir_campo` | verdadero o falso | falso | Deshace en «radial» y «espiral» lo que emborrona el desvío del campo, con su mapa. |
| `flujo` | m/s | quieta | Velocidad de la sangre a través del corte, en el eje del vaso: brilla en GRE y se apaga en un espín-eco (mínimo 0, máximo 10). |
| `perfil_flujo` | parabolico · tapon | parabolico | Parabólico, con la del centro el doble de la media, o tapón, toda la sección a la misma velocidad. |
| `velocidad_maxima` | m/s | no se mide | Mide la velocidad de la sangre por contraste de fase, hasta este valor; por encima da la vuelta (mínimo 0.001, máximo 100). |
| `movimiento` | respiracion · vaiven · salto | quieto | Del cuerpo durante la toma: «respiracion» mueve lo de arriba y deja quieto lo apoyado; «vaiven» y «salto» lo mueven todo. |
| `amplitud_movimiento` | mm | 5 mm | Cuánto se mueve (mínimo 0, máximo 200). |
| `periodo_movimiento` | s | 4 s | Lo que tarda en repetirse, o cuándo ocurre el salto (mínimo 0.001, máximo 100000). |
| `semilla_ruido` | entero | 0 | Otra semilla da otra realización del ruido (mínimo 0). |

| Propiedad | Qué da |
|---|---|
| `.volumen` | El volumen entero, para recorrerlo |
| `.imagen` | El corte más cercano a «corte» |
| `.campo` | Cuánto se desvía el campo en cada punto (con «bloch») |
| `.velocidad` | La de la sangre en ese corte, con «velocidad_maxima» |
| `.adc` | El mapa de difusión del corte, con «difusion» o la secuencia DWI |

Cada corte se calcula como si se adquiriera solo, salvo con «interferencia». El eco ultracorto (UTE) no deja tiempo para elegir un corte: con «bloch» necesita «modo: volumen».


## Resultados

### `grafica`

Varias curvas en los mismos ejes.

```onda
grafica {
  curva: curva([1, 2, 3] MHz, [2, 3.9, 6.1] dB, "medido")
  titulo: "Pérdida en la pierna"
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `curva` | lista de: valor | obligatorio | Curva, o lista de curvas; se puede repetir. Se puede repetir. |
| `nombres` | lista de: texto | los de las curvas | Nombre de cada curva en la leyenda. |
| `titulo` | texto | el de la magnitud | Título. |
| `eje_x` | texto | la magnitud | Rótulo del eje horizontal. |
| `eje_y` | texto | la magnitud | Rótulo del eje vertical. |
| `escala_x` | lineal · logaritmica | lineal | Escala horizontal. |
| `escala_y` | lineal · logaritmica | lineal | Escala vertical. |
| `puntos` | verdadero o falso | falso | Dibuja puntos en lugar de líneas. |
| `marca` | valor | ninguno | Línea vertical con rótulo: [posición, "texto"]; se puede repetir. Se puede repetir. |

### `tabla`

Tabla que se rellena fila a fila, normalmente dentro de un «para».

```onda
tabla velocidades {
  columnas: ["tejido", "velocidad"]
  para m en [grasa, musculo, hueso_cortical] { fila: ["{m}", m.velocidad] }
}
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `columnas` | lista de: texto | obligatorio | Cabecera de cada columna. |
| `fila` | lista de: valor | obligatorio | Valores de una fila; se repite una vez por fila. Se puede repetir. |
| `titulo` | texto | el nombre de la tabla | Título. |

### `comparacion`

Dos simulaciones iguales, sin y con lesión, y lo que cambia entre ellas.

```onda
comparacion c { sana: eco_sana, rota: eco_rota }
```

| Parámetro | Qué se escribe | Por defecto | Qué es |
|---|---|---|---|
| `sana` | ecografia, microondas, impedancia, luz, tac o resonancia | obligatorio | Simulación del cuerpo sano. |
| `rota` | ecografia, microondas, impedancia, luz, tac o resonancia | obligatorio | La misma simulación con la lesión. |
| `margen` | mm | 1 mm | Cuánto se amplía la zona de la lesión (mínimo 0). |

| Propiedad | Qué da |
|---|---|
| `.visibilidad` | Energía de lo que cambia respecto a la de la imagen sana, en la zona de la lesión (dB) |
| `.diferencia` | Imagen de la diferencia |

Es la comparación ideal con la misma persona sana, que en la clínica no se tiene: mide cuánta señal deja la lesión, no si un médico la vería. Una visibilidad de 0 dB significa que cambia tanto como lo que ya había.

## Funciones

### Análisis

| Función | Qué da | Ejemplo |
|---|---|---|
| `maximo(lista, curva, imagen o volumen)` | Valor más alto de lo que se le dé. | `maximo([3, 1, 2] mm)` |
| `minimo(lista, curva, imagen o volumen)` | Valor más bajo de lo que se le dé. | `minimo([3, 1, 2] mm)` |
| `media(lista, curva, imagen o volumen)` | Valor medio de lo que se le dé. | `media([3, 1, 2] mm)` |
| `suma(lista, curva, imagen o volumen)` | Suma de lo que se le dé. | `suma([3, 1, 2] mm)` |
| `desviacion(lista, curva, imagen o volumen)` | Desviación típica de lo que se le dé. | `desviacion([3, 1, 2] mm)` |
| `posicion_maximo(curva, imagen o volumen)` | Dónde está el máximo: x en una curva, [x, z] en una imagen, [x, y, z] en un volumen. | `posicion_maximo(curva([1, 2, 3] mm, [0, 5, 1]))` |
| `valor(imagen, [x, z]), valor(volumen, [x, y, z]) o valor(curva, x)` | Valor en un punto. | `valor(curva([1, 2, 3] mm, [0, 5, 1]), 1.5 mm)` |
| `media_en(imagen o volumen, centro, radio)` | Media dentro de un círculo, o de una esfera si es un volumen. | `media_en(corte.imagen, [0, -28] mm, 2 mm)` |
| `desviacion_en(imagen o volumen, centro, radio)` | Desviación típica dentro de un círculo o una esfera: el ruido, si la zona es uniforme. | `desviacion_en(corte.imagen, [0, 20] mm, 5 mm)` |
| `perfil(imagen, desde, hasta, puntos = 300)` | Curva con los valores de una imagen a lo largo de un segmento. | `perfil(corte.imagen, [-20, -28] mm, [20, -28] mm)` |
| `recortar(curva, desde, hasta)` | Parte de una curva entre dos posiciones. | `recortar(curva([1, 2, 3] mm, [0, 5, 1]), 1.5 mm, 3 mm)` |
| `anchura(curva, nivel = 0.5)` | Anchura del pico más alto a una fracción de su altura (0.5 = a media altura). | `anchura(curva([0, 1, 2, 3, 4] mm, [0, 1, 4, 1, 0]))` |
| `envolvente(curva)` | Amplitud instantánea de una señal que oscila. | `envolvente(eco.senales[1])` |
| `espectro(curva)` | Amplitud de cada frecuencia de una señal en el tiempo. | `espectro(eco.senales[1])` |
| `retardo(referencia, otra)` | Cuánto llega más tarde la segunda señal que la primera (correlación cruzada). | `retardo(onda_sana.senales[1], onda_rota.senales[1])` |
| `cambio(referencia, otra)` | Energía de la diferencia entre dos curvas respecto a la de la primera, en dB. | `cambio(onda_sana.senales[1], onda_rota.senales[1])` |
| `visibilidad(sana, rota, margen = 1 mm)` | Cuánto cambia la imagen en la zona de la lesión, en dB (ver el componente «comparacion»). | `visibilidad(eco_sana, eco_rota)` |
| `curva(x, y, nombre = "")` | Curva a partir de dos listas de números. | `curva([1, 2, 3] MHz, [0.5, 1.1, 1.6] dB, "grasa")` |

### Física

| Función | Qué da | Ejemplo |
|---|---|---|
| `longitud_de_onda(material, frecuencia, onda = "ultrasonido")` | Longitud de onda en un material. | `longitud_de_onda(musculo, 5 MHz)` |
| `profundidad_de_penetracion(material, frecuencia, onda = "ultrasonido")` | Profundidad a la que la intensidad cae al 37 %. | `profundidad_de_penetracion(musculo, 2.45 GHz, "electromagnetica")` |
| `reflexion(material_1, material_2, onda = "ultrasonido", frecuencia = 1 GHz)` | Fracción de la energía que se refleja al pasar de un material a otro, de frente. | `reflexion(musculo, hueso_cortical)` |
| `atenuacion(material, frecuencia, onda = "ultrasonido")` | Pérdida por centímetro recorrido. | `atenuacion(hueso_cortical, 3 MHz)` |

### Listas

| Función | Qué da | Ejemplo |
|---|---|---|
| `longitud(lista)` | Número de elementos de una lista. | `longitud([4, 5, 6])` |
| `repartir(desde, hasta, cuantos)` | Números igual de separados, extremos incluidos. | `repartir(1 MHz, 5 MHz, 9)` |
| `repartir_log(desde, hasta, cuantos)` | Números cuya proporción entre vecinos es constante. | `repartir_log(1 kHz, 1 GHz, 7)` |
| `ordenar(lista)` | Los números de menor a mayor. | `ordenar([3, 1, 2])` |
| `invertir(lista)` | La lista del revés. | `invertir([1, 2, 3])` |
| `aleatorios(desde, hasta, cuantos, semilla = 0)` | Números al azar entre dos límites; la misma semilla da los mismos números. | `aleatorios(-5 mm, 5 mm, 10)` |

### Matemáticas

| Función | Qué da | Ejemplo |
|---|---|---|
| `abs(x)` | Valor absoluto. | `abs(-3 mm)` |
| `raiz(x)` | Raíz cuadrada. | `raiz(9 mm2)` |
| `exp(x)` | Exponencial. | `exp(1)` |
| `ln(x)` | Logaritmo natural. | `ln(2.718)` |
| `log10(x)` | Logaritmo en base 10. | `log10(1000)` |
| `sen(angulo)` | Seno. | `sen(30 grados)` |
| `cos(angulo)` | Coseno. | `cos(30 grados)` |
| `tan(angulo)` | Tangente. | `tan(30 grados)` |
| `atan2(y, x)` | Ángulo del vector [x, y]. | `atan2(3 mm, 4 mm)` |
| `db(cociente)` | Cociente de amplitudes en decibelios: 20·log10. También de una curva o una imagen, punto a punto. | `db(0.5)` |
| `redondear(x, unidad = 1)` | Redondea al múltiplo más cercano de la unidad. | `redondear(12.37 mm, 0.5 mm)` |

## Materiales

Siempre disponibles: `agua`, `aire`, `piel`, `grasa`, `musculo`, `sangre`, `hueso_cortical`, `hueso_trabecular`, `medula`, `hematoma`, `edema`, `fascia`, `periostio`, `callo_blando`, `pulmon`, `higado`, `rinon`, `bazo`, `pancreas`, `corazon`, `pared_digestiva`, `contenido_digestivo`, `sustancia_gris`, `sustancia_blanca`, `liquido_cefalorraquideo`, `cartilago`, `diente`, `humor_vitreo`, `cristalino`, `orina`, `bilis`, `glandula`, `nervio`.

Con `usar "implantes"`: `titanio`, `acero`, `cemento_oseo`, `peek`, `polietileno`, `silicona`, `yeso`.

Con `usar "maniquies"`: `agar`, `hueso_sintetico`, `aluminio`, `nailon`.
