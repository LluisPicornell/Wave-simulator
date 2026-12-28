# El lenguaje de escenas

Una escena es un archivo de texto `.onda` que describe **qué se examina** (un cuerpo con sus tejidos, fracturas e
implantes), **con qué** (sondas, emisores, electrodos, tubos de rayos X) y **qué se quiere saber** (simulaciones,
gráficas, medidas). No hay que programar: se escribe lo que hay y el simulador elige la malla, el paso de tiempo y el
resto de detalles numéricos.

La lista completa de instrucciones, con todos sus parámetros, está en la [referencia](referencia.md). Para escribir y
ejecutar escenas: la [aplicación, la consola y la línea de órdenes](aplicacion.md).

- [Primeros pasos](#primeros-pasos)
- [Componentes](#componentes)
- [Números con unidades](#números-con-unidades)
- [Cuerpos](#cuerpos)
- [Dibujar sobre el cuerpo](#dibujar-sobre-el-cuerpo)
- [Materiales propios](#materiales-propios)
- [Simulaciones](#simulaciones)
- [Ver, guardar y medir](#ver-guardar-y-medir)
- [Repetir, elegir y reutilizar](#repetir-elegir-y-reutilizar)
- [Comprobar antes de calcular](#comprobar-antes-de-calcular)
- [Desde Python](#desde-python)
- [Límites](#límites)
- [Gramática](#gramática)

## Primeros pasos

```onda
# Una tibia con una fisura, vista por ecografía
cuerpo pierna {
  anatomia: tibia
  ancho: 30 mm
  fractura { tipo: fisura, hueco: 0.4 mm }
}

ecografia eco {
  cuerpo: pierna
  frecuencia: 3 MHz
}

mostrar pierna, eco
guardar eco en "eco.png"
```

Hay tres ideas: un **componente** se define con su tipo, un nombre y sus **parámetros** entre llaves; casi todos los
parámetros tienen un valor razonable si no se dan, y lo que se define se usa después por su nombre.

Lo que va detrás de `#` es un comentario. Los parámetros se separan con saltos de línea o comas. Las tildes y las
mayúsculas de los nombres del lenguaje dan igual: `anatomía` y `anatomia` son lo mismo.

## Componentes

```onda
sonda lineal { frecuencia: 5 MHz, elementos: 96 }          # con nombre, para usarla varias veces
cuerpo sana { anatomia: antebrazo, ancho: 34 mm }
ecografia a { cuerpo: sana, sonda: lineal }
ecografia b { cuerpo: sana, sonda { elementos: 64 } }      # o escrita en su sitio
```

Para probar una variante no hace falta repetirlo todo. `con` copia un componente y cambia sólo lo que se diga, también
dentro de lo que lleva dentro:

```onda
cuerpo rota { anatomia: antebrazo, fractura { tipo: oblicua, hueco: 0.8 mm } }
cuerpo curandose = rota con { fractura { semanas: 6 semanas } }   # la misma fractura, seis semanas después
cuerpo sana = rota con { fractura: ninguna }
ecografia eco { cuerpo: rota }
ecografia despues = eco con { cuerpo: curandose }
```

`auto` devuelve un parámetro a su valor automático: `con { frecuencia: auto }`.

Con corchetes se define una **familia**: varios componentes con el mismo nombre y una clave distinta.

```onda
cuerpo pierna { ancho: 24 mm }
para f en [2, 3] MHz {
  ecografia eco[f] { cuerpo: pierna, frecuencia: f }
}
mostrar eco[3 MHz], eco                                # una, o todas
```

## Números con unidades

Las magnitudes llevan su unidad, y el lenguaje no deja mezclarlas mal: sumar milímetros con segundos es un error, y
`ancho: 30` también, porque falta decir de qué.

```onda
sea lambda = 1540 m/s / (5 MHz)
escribir "La longitud de onda es {lambda}"
escribir [1, 2.5, 4] mm                 # la unidad vale para toda la lista
escribir 0..20 paso 5 grados            # 0, 5, 10, 15 y 20 grados
escribir 1..4                           # 1, 2, 3 y 4
```

- Longitud `nm µm mm cm m`, tiempo `ns µs ms s min h dias semanas`, frecuencia `Hz kHz MHz GHz THz`.
- Ángulos `grados rad`; decibelios `dB`; porcentajes `%`.
- Electricidad `V mV A mA µA ohm S`, energía `keV`, campo magnético `T`, presión `Pa kPa MPa`.
- Compuestas sin espacios: `kg/m3`, `m/s`, `dB/cm/MHz`, `S/m`, `ohm·m2`, `cm^-1`.

`u` vale por `µ` (`us`, `um`). Los decimales van con punto. Las operaciones son `+ - * / ^`, y las comparaciones
`== != < <= > >=`.

## Cuerpos

El eje **x** es lateral, con el cero en el centro, y **z** es la profundidad, que crece hacia abajo. Hay dos cortes:

- **Longitudinal**, a lo largo del hueso, como en una ecografía. `z = 0` es la superficie donde se apoya la sonda.
- **Transversal**, de través, como en un TAC. El origen es el centro de la extremidad, así que el lado de la sonda
  tiene `z` negativa.

```onda
cuerpo delgada { anatomia: tibia, complexion: delgado, ancho: 40 mm }
cuerpo a_medida { anatomia: muslo, piel: 1.8 mm, grasa: 12 mm, musculo: 35 mm, cortical: 5 mm }
cuerpo detallada { anatomia: antebrazo, realismo: realista, semilla: 3 }
cuerpo corte { anatomia: pierna }

escribir "El hueso empieza a {a_medida.hueso} de la superficie"
```

`semilla` cambia el azar (rugosidad, moteado, vasos): dos semillas son dos personas con la misma anatomía.

La fractura lleva su `tipo` y, si se quiere, los detalles: anchura del hueco, escalón, hematoma, edema, semanas de
consolidación. Hay fracturas que no llegan a la superficie (`intracortical`, `cortical_lejana`), lesiones por
sobrecarga (`estres`) y contusiones que sólo se ven en resonancia (`contusion_osea`).

`cuerpo.intacto` es el mismo cuerpo sin la fractura, para comparar.

### El cuerpo entero

`cuerpo_3d` es el cuerpo de un hombre adulto con sus órganos, huesos y vasos, o una `region`: `abdomen`, `pelvis`,
`cabeza`, `pierna`... Los puntos llevan tres coordenadas, `[x, y, z]`: **x** va de los pies (0) a la cabeza (1720 mm),
**y** hacia la izquierda del paciente, con el cero en el centro, y **z** de delante hacia atrás. Dentro se pueden poner
lesiones e implantes (`esfera`, `cilindro`) y una `fractura_3d`.

La complexión se cambia con `estatura` (la talla final, con el cuerpo estirado entero), `anchura` (ancho y espesor,
en tanto por ciento) y `grasa` (milímetros que se añaden o se quitan debajo de la piel, sin tocar el músculo ni el
hueso):

```
cuerpo_3d paciente { region: abdomen, estatura: 1600 mm, anchura: 106 %, grasa: 12 mm }
```

Para un niño o una mujer basta con `edad` (años) y `sexo` (`hombre` o `mujer`): la talla, el peso, las proporciones,
el músculo y la masa de cada órgano son los de la persona de referencia de la ICRP 89, y una mujer lleva útero, ovarios
y mamas. Valen con cualquier `region`, y lo que además se diga (`estatura`, `anchura`...) manda sobre la referencia:

```
cuerpo_3d nina { edad: 5, sexo: mujer }
cuerpo_3d cabeza_de_nino { region: cabeza, edad: 10 }
cuerpo_3d alta { sexo: mujer, estatura: 1750 mm }
```

Con qué se ha hecho cada cosa y qué no cambia, en [cuerpo entero](validacion/cuerpo_entero.md).

Las proporciones también se pueden poner a mano, en el cuerpo entero, con `piernas` (largo de la entrepierna al suelo,
que en el atlas está al 45 % de la estatura), `cabeza` (tamaño de la cabeza, con el cuello de transición) y `mamas` (lo
que pesan las dos juntas: el atlas es un hombre y no las tiene). Estos números dan un cuerpo de 1.10 m y 21 kg, con la
cabeza casi del tamaño de la de un adulto, y una mujer de 1.63 m y 58.7 kg:

```
cuerpo_3d nino { estatura: 1100 mm, anchura: 65 %, piernas: 80 %, cabeza: 145 % }
cuerpo_3d mujer { estatura: 1630 mm, anchura: 93 %, mamas: 900 g }
```

```onda
cuerpo_3d vientre {
  region: abdomen
  esfera tumor { centro: [1080, -60, 120] mm, radio: 15 mm, material: glandula }
}
radiografia_3d placa { cuerpo: vientre }
tac_3d escaner { cuerpo: vientre, proyecciones: 180, ventana: [40, 400] }
mostrar vientre, vientre.organos, placa, escaner
```

El cuerpo dispersa buena parte de los rayos X que no absorbe, y eso vela la placa. `dispersa: verdadero` lo añade, y
entonces se puede poner una `rejilla` delante del detector o, en el TAC, pedir `corregir_dispersa: verdadero`.
Esa corrección estima la dispersa con el mismo Monte Carlo que la añadió, que es lo más favorable; con
`estimador_dispersa: primer_orden` la estima con una suma determinista de una sola dispersión (otro cálculo, sin la
múltiple, que necesita Numba) y quita sobre la mitad o las dos terceras partes del error, según el grosor del cuerpo.

`seccion` saca un corte plano para las simulaciones en dos dimensiones: ecografía, onda, resonancia, microondas,
impedancia, luz y TAC lo aceptan como si fuera un `cuerpo`. En el corte, `x = 0` es el centro de la ventana y `z` la
profundidad desde la piel. `desde` dice qué lado queda arriba, que es donde se apoya la sonda.

```onda
cuerpo_3d vientre { region: abdomen }
seccion higado { cuerpo: vientre, en: 1150 mm, centro: -80 mm, ancho: 80 mm, profundidad: 90 mm }
seccion de_perfil { cuerpo: vientre, plano: sagital, en: 0 mm }
ecografia eco { cuerpo: higado, frecuencia: 2 MHz }
resonancia rm { cuerpo: de_perfil, secuencia: T2 }
```

La anatomía es de [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/) (© The Database Center for
Life Science, CC BY 4.0), con celdas de 2 mm. Con una resolución más fina los contornos salen lisos, pero no aparece
más detalle: las capas finas de la piel o un nervio pequeño no están.

### Un tramo de hueso con detalle

Para una fractura que rompe sólo un lado del hueso está `segmento_3d`, un tramo de extremidad con un hueso tubular y
celdas de décimas de milímetro. `arco` dice cuánto contorno rompe y `giro`, hacia dónde mira. Vale para las
radiografías, el TAC de haz cónico y la dosis.

```onda
segmento_3d tramo { hueso: tibia, longitud: 24 mm, hueco: 1 mm, arco: 140 grados, giro: 90 grados }
radiografia_3d de_lado { cuerpo: tramo, angulo: 90 grados }
tac_3d volumen { cuerpo: tramo, proyecciones: 180 }
mostrar tramo, de_lado, volumen.transversal, volumen.frontal
```

## Dibujar sobre el cuerpo

Dentro de un cuerpo se pueden pintar formas de cualquier material. Se pintan en orden, y las que tienen nombre salen
marcadas en las imágenes. `anatomia: vacio` da un rectángulo de un solo material para dibujar desde cero.

```onda
usar "implantes"

cuerpo operada {
  anatomia: antebrazo
  ancho: 30 mm
  rectangulo placa { centro: [0, 7.2] mm, ancho: 20 mm, alto: 1.5 mm, material: titanio }
  para x en [-6, 0, 6] mm {
    linea { desde: [x, 7 mm], hasta: [x, 12 mm], grosor: 1.5 mm, material: titanio }
  }
}

cuerpo bloque {
  anatomia: vacio
  relleno: musculo
  ancho: 30 mm
  profundidad: 30 mm
  circulo quiste { centro: [0, 12] mm, radio: 3 mm, material: agua }
}
```

`solo_en` limita una forma a algunos tejidos: `solo_en: [grasa, musculo]`.

## Materiales propios

Los tejidos se nombran directamente: `piel`, `grasa`, `musculo`, `hueso_cortical`, `medula`, `sangre`, `agua`,
`aire`... Un material nuevo parte de otro y cambia lo que haga falta. Vale en todas las simulaciones.

```onda
material gel_denso {
  base: agua
  densidad: 1.05 g/cm3
  velocidad: 1620 m/s
  atenuacion: 0.3 dB/cm/MHz
}
gel_denso                                # enseña la tabla con sus propiedades
```

Hay dos bibliotecas: `usar "implantes"` (titanio, acero, cemento óseo, PEEK, polietileno, silicona, yeso) y
`usar "maniquies"` (agar, hueso sintético, aluminio, nailon). Sus valores son orientativos.

## Simulaciones

| Componente | Qué calcula |
|---|---|
| `ecografia` | Imagen en modo B, con la propagación elástica completa (ondas longitudinales y transversales) |
| `ecografia_3d` | Ecografía en volumen con una sonda matricial apoyada en el cuerpo |
| `onda` | Propagación con los emisores y receptores que se quieran |
| `microondas` | Onda electromagnética (Maxwell) y potencia absorbida, con el campo perpendicular al corte o dentro de él |
| `microondas_3d` | Lo mismo en el cuerpo en tres dimensiones, con una onda que llega de lejos o una antena cercana |
| `calentamiento` | Temperatura y dosis térmica que produce una `onda`, unas `microondas`, una `onda_3d`, una `luz_3d`, una `impedancia_3d` o unas `microondas_3d` |
| `impedancia` | Corrientes de baja frecuencia entre electrodos y tomografía de impedancia |
| `impedancia_3d` | Lo mismo sobre el cuerpo en tres dimensiones, estimulación eléctrica, ECG y EEG |
| `luz` | Luz visible o infrarroja, por difusión o siguiendo fotones |
| `luz_3d` | Láser, LED o fibra sobre el cuerpo en tres dimensiones, con detectores en la piel |
| `onda_3d` | Ultrasonido focalizado en el cuerpo en tres dimensiones, con hueso y corrección de fases |
| `radiografia`, `tac` | Rayos X con el espectro del tubo, ruido y radiación dispersa |
| `radiografia_3d`, `tac_3d` | Placa y TAC de haz cónico del cuerpo o de un tramo de extremidad |
| `dosis` | Dosis de un tratamiento de radioterapia, un radiofármaco o unas semillas, órgano por órgano |
| `resonancia` | Imagen de resonancia magnética, por ecuaciones de señal o simulando los espines |
| `resonancia_3d` | Cortes en cualquier orientación, o un volumen, del cuerpo |
| `penetracion` | Pérdida al atravesar el cuerpo según la frecuencia |

```onda
cuerpo pierna { anatomia: tibia, ancho: 40 mm }

onda viaje {
  cuerpo: pierna
  emisor { posicion: [0, 1] mm, ancho: 12 mm, frecuencia: 1 MHz, foco: [0, 25] mm }
  receptor detras { posicion: [0, 45] mm }
}
mostrar viaje
escribir maximo(viaje.senales["detras"])
```

Cada simulación tiene sus **resultados**, que se piden con un punto: `eco.imagen`, `eco.pelicula`, `viaje.senales`,
`corte.imagen`. `mostrar eco` enseña el principal. La lista está en la referencia y en `ayuda ecografia`.

Una simulación puede partir de otra. `calentamiento` toma el calor que deja una onda y sigue la temperatura de los
tejidos durante la exposición ([validación](validacion/termico.md)):

```onda
cuerpo pierna { anatomia: tibia, ancho: 40 mm }

onda ultrasonidos {
  cuerpo: pierna
  emisor { posicion: [0, 1] mm, ancho: 25 mm, frecuencia: 1 MHz, senal: continua, amplitud: 100 kPa }
}
calentamiento sesion { origen: ultrasonidos, duracion: 5 min, enfriamiento: 2 min }

mostrar sesion
escribir "Punto más caliente: {maximo(sesion.temperatura)} °C"
```

`dosis` sigue una a una las partículas que entran en un `cuerpo_3d`. Dentro lleva uno o varios `haz` (fotones,
electrones o protones) o una `fuente` (un radionúclido en un órgano, o en semillas). Da un volumen que se recorre por
cortes, el histograma de cada órgano y una tabla; `plan.rinon` es la dosis media del riñón. Con `mesa: verdadero` el
paciente se tumba en la mesa del aparato, que le quita al haz que entra por detrás un 2.8 % a 6 MV
([validación](validacion/particulas.md)).

```onda
cuerpo_3d vientre {
  region: abdomen
  esfera tumor { centro: [1080, -60, 120] mm, radio: 15 mm, material: glandula }
}
dosis plan {
  cuerpo: vientre
  prescrita: 2 Gy                              # en el centro del haz; todo lo demás va en proporción
  para giro en [0, 120, 240] grados { haz { energia: 6 MeV, angulo: giro, campo: 50 mm } }
}
dosis protones {
  cuerpo: vientre
  haz { particula: protones, energia: 130 MeV, meseta: 40 mm, angulo: 270 grados, campo: 40 mm }
}
mostrar plan
escribir "El riñón recibe {plan.rinon}, y el tumor, {plan.tumor}"

cuerpo_3d cuello { region: cuello }
dosis yodo {
  cuerpo: cuello
  fuente { nucleido: I131, organos: tiroides, actividad: 400 MBq, captacion: 30 % }
}
mostrar yodo.volumen, yodo.organos
```

El cabezal lleva lo que lleva uno de verdad. Con `laminas` las del colimador recortan el campo a la forma que tiene
el blanco visto desde la fuente, con el `margen` que se pida: a igual dosis en el blanco, el resto del cuerpo se lleva
bastante menos. Con `cuna` se pone metal delante, nada en un borde del campo y lo que se diga en el de enfrente, y la
dosis queda inclinada; 10 mm de cobre la inclinan unos 30°. Con `proteger`, además, el haz se reparte en varios
segmentos para que detrás de un órgano llegue sólo `deja_pasar`: lo que ese órgano gana lo paga en parte la cobertura
del blanco, así que conviene mirar el histograma ([validación](validacion/particulas.md#varios-segmentos-por-haz)).

Con `objetivo` es al revés: se dice qué dosis se quiere y un optimizador reparte la intensidad de cada haz (IMRT paso a
paso). Cada `objetivo` es un blanco (`dosis`) o un órgano que proteger (`maxima`, `media`), y `importancia` dice cuánto
pesa. La dosis del primer blanco queda escalada para que de media reciba la suya; `.objetivos` enseña lo que se pedía y
lo que sale, y `.segmentos`, las unidades de monitor de cada haz. Con `sesiones`, `.eqd2` es la dosis biológica y las
tablas de órganos llevan su media ([validación](validacion/particulas.md#intensidad-modulada-con-objetivos)). El
`cilindro` con `hueco` sirve para dibujar un blanco en anillo.

```onda
cuerpo_3d tripa {
  region: abdomen
  resolucion: 5 mm
  cilindro diana { desde: [1105, 0, 182] mm, hasta: [1135, 0, 182] mm, radio: 24 mm, hueco: 11 mm, material: glandula }
}
dosis plan {
  cuerpo: tripa
  sesiones: 30
  para giro en [0, 72, 144, 216, 288] grados { haz { energia: 10 MeV, angulo: giro, campo: [80, 80] mm } }
  objetivo { organo: diana, dosis: 60 Gy }
  objetivo { organo: medula_espinal, maxima: 45 Gy, importancia: 2 }
}
mostrar plan.objetivos, plan.segmentos, plan.eqd2
```

```onda
cuerpo_3d tripa {
  region: abdomen
  esfera tumor { centro: [1080, -60, 120] mm, radio: 15 mm, material: glandula }
}
dosis conformado {
  cuerpo: tripa
  prescrita: 2 Gy
  haz { energia: 6 MeV, campo: [80, 80] mm, laminas: 10 mm, margen: 5 mm }   # se ajustan al tumor
  haz { energia: 6 MeV, angulo: 90 grados, campo: [80, 80] mm, cuna: 10 mm, conformar: tumor, laminas: 5 mm }
}
dosis sin_rinones {
  cuerpo: tripa
  prescrita: 2 Gy
  haz { energia: 6 MeV, campo: [80, 80] mm, laminas: 5 mm, proteger: rinon, deja_pasar: 30 % }
  haz { energia: 6 MeV, angulo: 90 grados, campo: [80, 80] mm, laminas: 5 mm, proteger: rinon }
}
```

El transporte está [contrastado con Geant4](validacion/particulas.md). Sirve para aprender e investigar, no para
planificar el tratamiento de una persona.

`onda_3d` enfoca un `transductor` en un punto del cuerpo. Da la presión en cada celda, y `calentamiento` puede partir de
ella. `cabeza.sustancia_gris` es un punto de la parte más gruesa de ese órgano: vale para apuntar a cualquiera sin
buscar sus coordenadas, también con un `haz`.

```onda
cuerpo_3d cabeza { region: cabeza }

onda_3d foco {
  cuerpo: cabeza
  transductor { foco: [1655, 30, 165] mm, angulo: 90 grados, frecuencia: 250 kHz, elementos: 128, corregir: verdadero }
}
mostrar foco
escribir "Al foco llegan {maximo(foco.presion)}"
```

Con `corregir: verdadero` cada elemento adelanta o retrasa su fase para compensar el hueso
([validación](validacion/ultrasonido_focalizado.md)).

`resonancia_3d` da cortes transversales, coronales o sagitales, o un volumen entero. Con `motor: bloch` simula los
espines: la grasa sale desplazada, el corte tiene su perfil y el aire deforma el campo a su alrededor
([validación](validacion/rm.md)).

```onda
cuerpo_3d cabeza { region: cabeza }

resonancia_3d cerebro { cuerpo: cabeza, secuencia: T2, orientacion: sagital }
resonancia_3d eco { cuerpo: cabeza, secuencia: GRE, campo: 3 T, voxel: 2 mm, motor: bloch }
mostrar cerebro.imagen, eco.campo
```

En `resonancia` y en `resonancia_3d`, con `motor: bloch`, el cuerpo puede respirar o moverse (`movimiento`) y la sangre
correr (`flujo`), más deprisa en el centro del vaso que junto a la pared (`perfil_flujo: tapon` la mueve toda igual).
Con `velocidad_maxima` se mide su velocidad. `interferencia` añade en los cortes 3D los pulsos de sus vecinos.

```onda
cuerpo_3d vientre { region: abdomen }
seccion corte { cuerpo: vientre }
resonancia respirando { cuerpo: corte, secuencia: GRE, motor: bloch, voxel: 2 mm, movimiento: respiracion }
resonancia sangre { cuerpo: corte, secuencia: GRE, motor: bloch, voxel: 2 mm, flujo: 40 cm/s, velocidad_maxima: 1 m/s }
mostrar respirando, sangre.velocidad
```

La secuencia `DWI` pesa la señal con la difusión del agua: los líquidos se apagan y el tejido denso se queda. Con
`difusion` se le pone otro valor b a cualquier secuencia, y entonces la simulación hace también la lectura sin peso y
`adc` da el mapa de difusión, en 1e-3 mm²/s, igual que en el equipo
([validación](validacion/rm.md#h-difusión)). `modelo_difusion: completo` añade la perfusión de los órganos y la
curtosis del encéfalo, y `direccion_difusion` mide a lo largo de las fibras del músculo o a través de ellas.

```onda
cuerpo_3d cabeza { region: cabeza }

resonancia_3d ictus { cuerpo: cabeza, secuencia: DWI, voxel: 2 mm, grosor: 5 mm }
resonancia_3d fuerte = ictus con { difusion: 2000 s/mm2, modelo_difusion: completo }
mostrar ictus.imagen, ictus.adc, fuerte.imagen
```

Con `motor: bloch`, `trayectoria: epi` lee la imagen de un solo disparo, como se hace la difusión en un equipo: sale
deprisa, pero la grasa se corre varios píxeles y el campo desviado deforma la imagen. Pide vóxeles de 1.5 a 3 mm.

```onda
cuerpo pierna { anatomia: pierna }

resonancia normal { cuerpo: pierna, secuencia: DWI, motor: bloch, voxel: 2 mm }
resonancia plana = normal con { trayectoria: epi }
mostrar normal.imagen, plana.imagen
```

`luz_3d` sigue fotones por el cuerpo desde una `lampara`: un láser, un LED o la punta de una fibra. Cada `fotodetector`
dice cuánta luz recoge, por qué tejidos ha pasado y cuánto ha tardado, y `calentamiento` puede partir de ella
([validación](validacion/optica3d.md)).

```onda
cuerpo_3d cabeza { region: cabeza }

luz_3d frente {
  cuerpo: cabeza, longitud_onda: 800 nm, potencia: 50 mW
  lampara { punto: [1650, 30, 165] mm, diametro: 3 mm }
  fotodetector { separacion: 20 mm }
}
mostrar frente.fluencia, frente.detectores
```

Con `flujo` la sangre de los vasos corre mientras se toma la imagen y la `ecografia` saca además el **Doppler**:
`angulo_flujo` es el ángulo entre el haz y la sangre (0 es de frente a la sonda), `perfil_flujo` dice si la sección va
entera a la misma velocidad o en parábola, y la tanda son `emisiones` ondas planas separadas por `prf`. `eco.velocidad`
pinta en rojo lo que se acerca y en azul lo que se aleja, `eco.potencia_flujo` dónde hay sangre y `eco.espectro` a qué
velocidades va. Por encima de la velocidad de Nyquist (`prf` por la longitud de onda, dividido entre cuatro) el color da
la vuelta, como en un ecógrafo ([validación](validacion/doppler.md)).

```onda
cuerpo brazo { anatomia: antebrazo }
ecografia eco {
  cuerpo: brazo, frecuencia: 4 MHz, profundidad: 20 mm
  flujo: 0.3 m/s, angulo_flujo: 60 grados, emisiones: 8
}
mostrar eco.velocidad, eco.espectro
```

Con `pulso` la sangre sigue la forma de un latido (`eco.latido` la dibuja) y `flujo` pasa a ser la velocidad del eje en
el pico; la tanda dura milisegundos, así que se toma en el punto del ciclo que diga `fase_latido` y para ver todo el
latido hay que repetir la escena con varias fases. Con `vectorial: verdadero` cada emisión de la tanda se hace con
dos ondas planas inclinadas (`angulos`, por defecto −15° y 15°) y, además de la velocidad axial, salen la lateral
(`eco.velocidad_lateral`), el módulo (`eco.velocidad_total`) y el ángulo del flujo (`eco.direccion_flujo`); cuesta tantas
veces más como ángulos haya ([validación](validacion/doppler.md)).

```onda
cuerpo brazo { anatomia: antebrazo }
ecografia eco {
  cuerpo: brazo, frecuencia: 4 MHz, profundidad: 20 mm
  flujo: 0.3 m/s, angulo_flujo: 60 grados, emisiones: 8
  pulso: 1.2 Hz, fase_latido: 12 %, vectorial: verdadero
}
mostrar eco.velocidad_lateral, eco.direccion_flujo, eco.latido
```

`ecografia_3d` apoya una `sonda_matricial` en la piel que hay encima del punto al que `apunta` y da la imagen entera. Los
ejes son los de la sonda: x e y a lo largo de sus lados y z en profundidad. El plano A y el B son los de una ecografía
normal, y el C es paralelo a la sonda. `eco.tejidos` enseña qué hay de verdad en esos mismos ejes. El tiempo crece con la
cuarta potencia de la frecuencia ([validación](validacion/ecografia3d.md)). Una onda plana lo ilumina todo de una vez,
pero no enfoca: `emision: sintetica` emite desde varios puntos de la sonda y afina la imagen en todo el volumen, a una
simulación por disparo, y `emision: focalizada` concentra la onda en un punto y sólo enseña lo que ilumina el haz.

Con `armonico: verdadero` se escucha al doble de la frecuencia emitida, y tarda unas 30 veces más: conviene emitir a menos
de 1 MHz.

```onda
segmento_3d tramo { hueso: tibia, hueco: 3 mm, arco: 200 grados }
ecografia_3d eco {
  cuerpo: tramo, profundidad: 15 mm, rango: 40 dB
  sonda_matricial { apunta: [0, 0, -11] mm, frecuencia: 1.2 MHz, elementos: [28, 24] }
}
mostrar eco.volumen, eco.tejidos
```

`microondas` calcula lo mismo en un corte, con una onda plana que llega desde arriba. A una sola `frecuencia` es una onda continua; con
`banda: [mínima, máxima]` un solo pulso recorre toda la banda, con los tejidos cambiando con la frecuencia (ajuste de
Debye), y la propiedad `espectro` da la potencia que se absorbe en cada frecuencia, mientras `campo`, `onda` y `sar` salen a la
`frecuencia` (que ha de estar dentro de la banda). Vale con las dos polarizaciones
([validación](validacion/maxwell.md)); en 3D se recorre una banda repitiendo el cálculo con `para`.

```onda
cuerpo pierna { anatomia: tibia, ancho: 60 mm }
microondas barrido { cuerpo: pierna, frecuencia: 2.45 GHz, banda: [1, 6] GHz }
mostrar barrido.espectro
```

`microondas_3d` calcula cuánta potencia absorbe el cuerpo de una onda de radio o de microondas. Sin más, la onda llega de
lejos: `angulo` dice por dónde, `polarizacion` hacia dónde apunta el campo eléctrico e `intensidad` cuánta potencia trae.
Con una `antena` dentro, sale de un dipolo, de una espira o de un parche cercanos a la piel (`tipo`); la espira puede dar varias `vueltas`, como una bobina impresa, el parche lleva su plano de masa y su sonda, y cualquiera de ellas puede llevar detrás un `chasis`, que es de metal macizo salvo que se le ponga `pared`, y entonces es una carcasa hueca, o `permitividad` y `conductividad`, y entonces es una carcasa de ese material en vez de metal; con `forma` deja de ser una caja recta y pasa a tener los cantos redondeados, como un móvil, o sección de tubo. Con `giro` se inclina alrededor del eje que diga `eje_giro` (sin él, en su plano) o, con tres ángulos, alrededor de x, de y y de z,
y con bloques `ranura` se le cortan ranuras y ventanas. Con bloques `pieza` van a su lado la placa, la batería o la pantalla,
y `exposicion` dice cuánto de lo que entrega la antena se queda en cada cosa del aparato. `sar_10g` y `exposicion` dan lo que limitan las normas
([validación](validacion/microondas3d.md)).

```onda
cuerpo_3d cabeza { region: cabeza }
microondas_3d movil {
  cuerpo: cabeza, frecuencia: 900 MHz
  antena { punto: [1600, 0, 165] mm, angulo: 90 grados, distancia: 20 mm, potencia: 0.25 W }
}
mostrar movil.sar_10g, movil.exposicion
microondas_3d inclinado = movil con {
  antena {
    chasis: [100, 6, 50] mm, detras: 8 mm, giro: 30 grados, eje_giro: largo
    ranura { tamano: [60, 0, 8] mm, centro: [0, 0, 15] mm }
  }
}
mostrar inclinado.sar_10g
microondas_3d por_dentro = movil con {
  antena {
    chasis: [120, 20, 64] mm, detras: 5 mm, pared: 5 mm, permitividad: 3, conductividad: 0.02 S/m
    pieza placa { tamano: [56, 0, 56] mm, centro: [28, 0, 0] mm }
    pieza bateria { tamano: [48, 10, 56] mm, centro: [-28, 0, 0] mm, permitividad: 12, conductividad: 1.5 S/m }
  }
}
mostrar por_dentro.exposicion
```

`impedancia` rodea un corte con electrodos y, con un cuerpo sano como `referencia`, reconstruye dónde ha cambiado la
impedancia. Con `calculo: elementos` el potencial se calcula con elementos finitos, sobre triángulos que siguen el
contorno y con electrodos de la anchura exacta, en vez de con diferencias finitas sobre los píxeles. Sobre estos cuerpos
los dos métodos se parecen, así que sirve para comprobar que un resultado no depende de cuál se use
([validación](validacion/eit.md)).

```onda
cuerpo pierna { anatomia: pierna, fractura { hueco: 1.5 mm, hematoma: 2 mm } }
impedancia tomografia { cuerpo: pierna, referencia: pierna.intacto }
impedancia comprobacion = tomografia con { calculo: elementos }
mostrar tomografia.reconstruccion, comprobacion.reconstruccion
```

`impedancia_3d` reparte corriente entre electrodos puestos en la piel. Con un `cinturon` alrededor del tronco o de una
extremidad, y un cuerpo sano como `referencia`, reconstruye dónde cambia la impedancia. Con `electrodo` sueltos da el campo
que llega a cada tejido. Con un `dipolo` dentro, lo que captan los electrodos: un electrocardiograma o un
electroencefalograma ([validación](validacion/impedancia3d.md)).

```onda
cuerpo_3d sano { region: torax }
cuerpo_3d herido = sano con {
  esfera { centro: [1250, 80, 185] mm, radio: 30 mm, material: sangre }
}
impedancia_3d tomografia {
  cuerpo: herido, referencia: sano
  cinturon { punto: [1250, 0, 130] mm, anillos: 2, separacion: 60 mm, diametro: 20 mm }
}
mostrar tomografia.reconstruccion
```

`onda`, `ecografia`, `onda_3d`, `radiografia_3d`, `tac_3d` y `dosis` aceptan `calculo: grafica` para usar la tarjeta
gráfica, si se ha instalado con `pip install "wavesim[gpu]"` ([qué hace falta](validacion/gpu.md)). En 2D la tarjeta
lleva el solver elástico completo (atenuación, hueso anisótropo, no linealidad); no se ha medido en una de verdad.

La resolución se elige sola a partir de la frecuencia. Se puede fijar con `resolucion`, y si es demasiado gruesa
aparece un aviso.

## Ver, guardar y medir

```onda
cuerpo t { anatomia: pierna, fractura { angulo: 0 grados, hueco: 1.5 mm } }
tac corte { cuerpo: t }

mostrar corte como "TAC de la pierna"
guardar corte en "corte.png"
guardar corte.imagen en "corte.npz"            # los números, para NumPy

sea linea_ct = perfil(corte.imagen, [-15, -28] mm, [15, -28] mm)
escribir "Densidad del músculo: {media_en(corte.imagen, [0, 10] mm, 5 mm)} HU"
grafica { curva: linea_ct, titulo: "Perfil a través de la tibia" }
```

Una expresión suelta en una línea se enseña, igual que con `mostrar`.

Se guarda en `.png`, `.svg` o `.pdf` (figuras), `.gif` (películas), `.csv` (gráficas y tablas) y `.npz` (datos). Los
archivos van siempre a la carpeta de trabajo: una escena no puede escribir fuera de ella.

`comparacion` enfrenta dos simulaciones iguales, sin y con lesión, y mide cuánto cambia la imagen en esa zona:

```onda
cuerpo t { anatomia: pierna, fractura { angulo: 0 grados } }
resonancia sana { cuerpo: t.intacto, secuencia: STIR }
resonancia rota = sana con { cuerpo: t }
comparacion c { sana: sana, rota: rota }
c
```

## Repetir, elegir y reutilizar

```onda
cuerpo rota { anatomia: antebrazo, ancho: 24 mm, fractura { tipo: fisura } }

sea frecuencias = [1.5, 2, 3] MHz
para f en frecuencias {
  ecografia sana[f] { cuerpo: rota.intacto, frecuencia: f }
  ecografia eco[f] = sana[f] con { cuerpo: rota }
}

funcion cambio_en_db(f) {
  devolver visibilidad(sana[f], eco[f])
}

grafica { curva: curva(frecuencias, [cambio_en_db(f) para f en frecuencias], "fisura") }

tabla {
  columnas: ["frecuencia", "visibilidad", "¿se nota?"]
  para f en frecuencias {
    sea v = cambio_en_db(f)
    si v > -6 dB { fila: [f, v, "sí"] } sino { fila: [f, v, "no"] }
  }
}
```

- `sea x = …` crea un valor; `x = …` lo cambia. Lo que se crea dentro de un componente o de una función no sale de él.
- `[expresión para x en lista si condición]` construye una lista. El primer elemento es `lista[1]`.
- No hay bucles sin fin: sólo se recorren listas.
- `usar "mis_cosas"` carga `mis_cosas.onda` de la carpeta de trabajo, para reutilizar materiales y cuerpos.
- `comprobar condición, "mensaje"` para la escena si algo no se cumple.

## Comprobar antes de calcular

Antes de ejecutar, la escena se revisa entera sin simular nada: salen todos los errores, con su línea y una pista, y
una estimación del tiempo y la memoria de cada simulación. Es lo que hace la aplicación mientras se escribe.

La estimación es aproximada. Mejora después de la primera simulación de cada tipo, porque se mide lo que tarda en tu
ordenador. Repetir una escena sin cambiar una simulación no la vuelve a calcular: el resultado se guarda en memoria.

## Desde Python

```python
from wavesim.lang import Session

s = Session("resultados")                     # la carpeta de trabajo
revision = s.check(texto)                     # errores, avisos y tiempo previsto
s.run(texto)
eco = s.names["eco"]                          # lo que ha definido la escena
eco.data["envelope"], eco.data["x"]           # los datos, en unidades del SI
s.run_line("maximo(eco.amplitud)")            # sigue donde se quedó
```

`Session(carpeta, emit)` llama a `emit(clase, datos)` con cada texto, vista, aviso y progreso.

Las instrucciones se registran en `wavesim/lang` con los decoradores `component` y `function`. Con eso aparecen solas en
la ayuda, el autocompletado, los formularios, la referencia y el asistente.

## Límites

- Lo que no lleva `_3d` en el nombre es un corte de **dos dimensiones**. El haz no se abre fuera del plano, y una
  radiografía es una línea.
- La propagación mecánica es lineal salvo que se pida lo contrario con `no_lineal` en una `onda` o `armonico` en una
  `ecografia` o una `ecografia_3d`. Entonces los tejidos blandos generan armónicos
  ([validación](validacion/no_lineal.md)); el hueso no.
- En el calentamiento, el riego sube con la temperatura y se para donde el tejido se coagula, y el agua hierve a
  100 °C, pero cuánto sube el riego es aproximado y por encima de la meseta de ebullición el modelo se queda corto.
  En dos dimensiones el calor no escapa del plano: el aumento tiende a salir mayor que el real.
- La comparación con el mismo cuerpo sano es ideal: en la práctica no se tiene. `visibilidad` mide cuánta señal deja la
  lesión, no si un médico la vería.
- Es una herramienta para aprender e investigar, no un producto sanitario.

## Gramática

```
escena      = { sentencia fin }                        fin = salto de línea | ";"
sentencia   = definicion | "sea" NOMBRE "=" expr | NOMBRE "=" expr | expr
            | "mostrar" expr {"," expr} ["como" expr] | "guardar" expr "en" expr | "escribir" expr {"," expr}
            | "para" NOMBRE "en" expr bloque | "si" expr bloque {"sino" "si" expr bloque} ["sino" bloque]
            | "funcion" NOMBRE "(" [NOMBRE ["=" expr] {"," …}] ")" bloque | "devolver" [expr]
            | "comprobar" expr ["," expr] | "usar" TEXTO
definicion  = TIPO NOMBRE ["[" expr "]"] (cuerpo | "=" expr)
cuerpo      = "{" { NOMBRE ":" expr | sentencia } "}"  separados por salto de línea, "," o ";"
bloque      = "{" { sentencia } "}"
expr        = logica [".." logica ["paso" logica]]
logica      = comparaciones unidas con "y", "o", "no"
comparacion = suma [("==" | "!=" | "<" | "<=" | ">" | ">=") suma]
suma        = términos con + - * / ^ y signo
término     = NUMERO [UNIDAD] | TEXTO | "verdadero" | "falso" | NOMBRE | TIPO cuerpo | término "con" cuerpo
            | "(" expr ")" [UNIDAD] | "[" … "]" [UNIDAD] | "[" expr "para" NOMBRE "en" expr ["si" expr] "]"
            | NOMBRE "(" argumentos ")" | término "." NOMBRE | término "[" expr "]"
```
