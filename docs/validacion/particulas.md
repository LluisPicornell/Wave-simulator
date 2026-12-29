# Transporte de partículas en 3D (`wavesim.particles`)

Fotones, electrones, positrones y protones de 1 keV a 250 MeV en cualquier `Phantom3D`, y la dosis que dejan. Sirve para
radioterapia externa, protones, medicina nuclear y la dosis de una radiografía o un TAC.

![Tres tratamientos y el pico de Bragg frente a Geant4](../img/dosis.png)

*Fotones de 10 MV en la próstata, protones en el hígado, I-131 en la tiroides y el pico de Bragg en agua. Se regenera con
`benchmarks/particles_figures.py`.*

## Qué hace

| partícula | interacciones |
|---|---|
| fotones | fotoeléctrico con fluorescencia K, Compton con electrones ligados, Rayleigh y pares; se sigue todo lo que sale |
| electrones y positrones | dispersión múltiple exacta (Goudsmit-Saunderson), colisiones duras de Møller y Bhabha, radiación de frenado, fluctuación de las pérdidas blandas, aniquilación en vuelo y en reposo |
| protones | Bethe con efecto densidad, electrones arrancados, fluctuación de pérdidas, dispersión múltiple y reacciones nucleares |

Cada historia tiene su propia semilla: el resultado no depende del número de hilos. El error estadístico se estima
repartiendo las historias en 16 tandas.

`Precision` fija hasta qué energía se sigue cada partícula y la longitud del paso. Sin decirlo, el corte de los electrones
se elige para que su alcance sea menor que un tercio de la celda.

## Comparación con Geant4

Referencias calculadas con Geant4 11 (`G4EmStandardPhysics_option4` y `QGSP_BIC_EMZ`), con la misma composición, densidad y
energía de excitación. Son haces de lápiz sobre láminas; los casos con tres o cuatro capas atraviesan agua, hueso y pulmón.
Los datos están en `benchmarks/data/cross_particulas/` y no hace falta Geant4 para repetir la comparación:

    python benchmarks/cross_particulas.py

| caso | energía total | mayor diferencia en una lámina (% del máximo) | anchura al 80 %: Geant4 / wavesim (cm) |
|---|---|---|---|
| electrones 1 MeV, agua | +0,06 % | 1,1 | 0,1406 / 0,1399 |
| electrones 10 MeV, agua | −0,03 % | 0,8 | 1,170 / 1,167 |
| electrones 15 MeV, agua, hueso y pulmón | −0,05 % | 1,0 | 2,602 / 2,614 |
| positrones 5 MeV, agua | −0,13 % | 0,8 | 0,718 / 0,713 |
| fotones 60 keV, agua y hueso | +0,39 % | 1,0 | 3,208 / 3,230 |
| fotones 100 keV, agua | +0,39 % | 1,0 | 7,858 / 7,866 |
| fotones 1,25 MeV, agua y pulmón | −0,15 % | 1,2 | 3,590 / 3,580 |
| fotones 6 MeV, agua | −0,47 % | 1,4 | 0,797 / 0,808 |

La anchura es la distancia al eje que encierra el 80 % de la energía a media profundidad.

| protones | energía total | R80: Geant4 / wavesim (cm) | anchura cerca del pico (cm) |
|---|---|---|---|
| 70 MeV, agua | −0,10 % | 4,102 / 4,100 | 0,127 / 0,130 |
| 150 MeV, agua | −0,51 % | 15,863 / 15,837 | 0,506 / 0,524 |
| 150 MeV, agua, hueso y pulmón | −0,57 % | 20,554 / 20,556 | 0,720 / 0,740 |
| 200 MeV, agua | −0,97 % | 26,061 / 26,057 | 0,843 / 0,848 |

R80 es la profundidad a la que la dosis cae al 80 % pasado el pico. A 70 y 150 MeV la lámina del pico difiere un 6 %: mide
0,5 y 1 mm y la curva es allí casi vertical. Lo que falta de energía son los neutrones y los fotones nucleares, que no se
siguen.

**Un desempate.** En el eje del haz de 6 MeV la primera comparación daba un 5 % menos que Geant4. Geant4 depende ahí de la
longitud de su paso (1007, 974 y 971 con pasos de 2,5, 0,6 y 0,25 mm), así que las referencias usan pasos de 0,25 mm como
mucho. Queda una diferencia del 1,1 %. Seguir una a una las colisiones con los núcleos, sin aproximar trayectorias, da
0,953 en esa columna: wavesim está un 0,4 % por encima y el modelo normal de Geant4 un 1,6 %. El ruido de ese cálculo es
del 0,5 %.

## Haces de acelerador

`linac_spectrum(mv)` calcula el espectro con la fórmula de Schiff filtrada por wolframio. El espesor del filtro está
ajustado para acercar la dosis en profundidad a la publicada, de modo que esta tabla es un ajuste y no una validación.
Campo de 10×10 cm² a 100 cm de la fuente, en agua:

| haz | profundidad del máximo (cm) | dosis a 10 cm (% del máximo) | valores publicados habituales |
|---|---|---|---|
| 4 MV | 1,5 | 60,3 | |
| 6 MV | 1,9 | 66,0 | 1,5; 66,5 a 67,5 |
| 10 MV | 2,6 | 72,9 | 2,3 a 2,5; 73 a 74 |
| 15 MV | 3,3 | 78,0 | 2,9; 76,6 a 77 |
| 18 MV | 3,7 | 80,4 | 3,2 a 3,3; 78 a 79 |

El máximo sale algo profundo, sobre todo a 15 y 18 MV: no se simulan los electrones que salen del cabezal. Para dosis en
la piel o en los primeros centímetros de un haz real esto importa. Los valores publicados de la última columna son de
memoria: contrástalos con los de tu máquina.

## La mesa del aparato

El paciente está tumbado en una mesa, y todo haz que entra por detrás la atraviesa antes que a él. La de
radioterapia es un emparedado: dos láminas de fibra de carbono de 2 mm con 40 mm de espuma en medio, 0,77 g/cm² en
total. `phantoms/couch.py` la pone debajo del cuerpo (`mesa: verdadero` en `dosis`) con esa composición y, cuando
las celdas son más gruesas que las láminas, les baja la densidad para que la masa por unidad de superficie siga
siendo la de verdad: a 2, 4 u 8 mm de celda sale la misma atenuación.

Bloque de agua de 18 cm, campo de 8 cm, 1,2·10⁷ partículas (`benchmarks/couch_validation.py`):

| haz | lo que quita en profundidad | dosis en la cara de entrada |
|---|---|---|
| 6 MV | 2,78 ± 0,67 % | 116 % de la que había |
| 15 MV | 1,60 ± 0,54 % | 132 % de la que había |
| cobalto, 1,25 MeV | 2,91 ± 0,67 % | 105 % de la que había |

Lo medido en la clínica a 6 MV está entre el 2 y el 4 % según el ángulo y el tamaño del campo (Munjal 2006,
*J Med Phys* 31:67; Sheykhoo 2017, *Rep Pract Oncol Radiother* 22:19; revisión del grupo TG-176 de la AAPM,
Olch 2014, *Med Phys* 41:061501), y todos esos trabajos ven también que la mesa hace de bolus y sube la dosis de
la piel por la que entra el haz, como aquí.

La mesa es un tablero plano y uniforme: no tiene raíles, ni la zona más gruesa del centro, ni el soporte de la
columna, que en una mesa real llegan a quitar bastante más en los ángulos que los cruzan.

## La fuga del colimador

El colimador no cierra del todo: por el cabezal se escapa algo de radiación a todo el campo que abre, y la norma
IEC 60601-2-1 la limita al 0,2 % de la que hay en el campo. Con `fuga` en el `haz`, esa parte de las partículas
sale repartida por `campo_maximo` (40 cm en el isocentro por defecto) en vez de por el campo. Todas pesan lo
mismo, así que no añade ruido: la fracción que se desvía es la que hace que la fluencia de fuera del campo sea
justo la pedida. Medido en el plano del isocentro: 0,00201 pidiendo 0,002 con campo de 10 cm y 0,00496 pidiendo
0,005 con campo de 6 cm.

No se endurece el espectro al atravesar el blindaje, y la fuga sale del mismo foco que el haz, no de todo el
cabezal.

## Cuña y colimador multiláminas

`cuna` pone metal delante del haz: nada en un borde del campo y lo que se pida en el de enfrente, con lo que la dosis
queda inclinada. Cada fotón se queda con el peso `exp(-mu·espesor)` del espesor que tiene la cuña por donde sale, y
como `mu` es el de su energía, el haz sale endurecido solo (40 mm de cobre suben la energía media del haz de 6 MV de
1,85 a 2,07 MeV). Medido en un cubo de agua de 30 cm con celdas de 5 mm, campo de 10 × 10 cm y el isocentro a 10 cm de hondo
(`python benchmarks/cuna_laminas.py 5`), con el **ángulo de cuña**, que es lo que se inclinan las isodosis ahí, y el
**factor de cuña**, lo que baja la dosis en el eje:

| cuña | ángulo | factor |
|---|---|---|
| sin ella | 0,7° | 1,000 |
| 5 mm de cobre | 17° | 0,908 |
| 10 mm de cobre | 32° | 0,825 |
| 20 mm de cobre | 51° | 0,684 |
| 40 mm de cobre | 68° | 0,476 |
| 5 mm de wolframio | 37° | 0,789 |
| 10 mm de wolframio | 56° | 0,630 |
| 20 mm de wolframio | 72° | 0,410 |
| 40 mm de wolframio | 80° | 0,185 |

Las cuñas de un acelerador van de 15 a 60 grados, así que de 5 a 30 mm de cobre cubren lo que se usa. El ángulo sale de
dos rectas ajustadas a la dosis, una a lo ancho del campo y otra a lo hondo, y con ocho millones de fotones el campo
sin cuña, que no está inclinado, sale en 0,7°: esa es la precisión de la medida. Los factores son más altos que los de
una cuña física del mismo ángulo (0,75 a 0,35), porque aquí el borde fino no tiene metal; se parecen más a los de una
cuña dinámica, que inclina la dosis moviendo la mordaza y apenas baja la del eje.

`laminas` recorta el campo a la forma del blanco visto desde la fuente: cada lámina se abre de lado a lado de su
sombra, con el `margen` que se pida, y por donde están cerradas pasa la `transmision` (2 % por defecto, como en un
colimador real). En el mismo cubo, con un blanco de 30 × 80 × 30 mm girado 35° dentro del campo y láminas de 10 mm:

| | penumbra del borde | la celda más fría del blanco | lo que se lleva el resto del cubo |
|---|---|---|---|
| láminas con 5 mm de margen | 9,2 mm | 89 % de la dosis media del blanco | 3,5 % de ella |
| rectángulo de 75 × 75 mm | | 88 % | 6,0 % |

Es para lo que sirven las láminas: la misma dosis en el blanco con casi la mitad fuera. La penumbra de un acelerador
real a esa profundidad va de 6 a 9 mm. Con el borde recto del rectángulo salen 7,3 mm, y los 9,2 de las láminas son
los de un perfil que cruza su escalera en diagonal. Con 2 mm de `mancha` focal sube a 9,5: poco, porque el blanco está
en el isocentro, que es donde menos borra la mancha.

### Varios segmentos por haz

`proteger` (y `shield` en la biblioteca) hace la planificación directa «campo dentro de campo»: un segmento abre todo lo
conformado con las unidades de monitor de `deja_pasar` y los demás abren lo que queda a los lados de la sombra del
órgano con el resto. La fluencia es la suma de los segmentos, así que vale 1 fuera de la sombra y `deja_pasar` dentro;
la fuga crece con las unidades de monitor, que suman más que las de un haz sin segmentar. Una lámina sólo abre un
hueco, por lo que hacen falta tantos segmentos como huecos tenga la que más: dos con un órgano en medio, tres con dos.
Las partículas se reparten entre haces según lo que emite cada uno, para que uno segmentado no salga más intenso por
donde está abierto.

Contado partícula a partícula, la fluencia en la sombra es la que se pide (0,50, 0,20 y 0,00 frente a 1,00 fuera,
`tests/test_particles_dose.py`). La dosis no baja tanto, porque el agua dispersa hacia la sombra
(`python benchmarks/cuna_laminas.py 5`, un haz de frente sobre una médula de 20 mm, a 10 cm de hondo):

| se deja pasar | llega a la sombra | a los lados | segmentos |
|---|---|---|---|
| 50 % | 55 % | 100 % | 3 |
| 20 % | 30 % | 98 % | 3 |
| 0 % | 13 % | 98 % | 2 |

El caso para el que se modula la intensidad es un blanco que abraza la médula: una herradura de 15 a 35 mm de radio,
con la médula de 10 mm de radio en el hueco y cinco haces de 6 MV. Dosis en parte de la media del blanco:

| plan | médula, media | médula, D2 | blanco, D95 | blanco, D2 |
|---|---|---|---|---|
| sin proteger | 0,71 | 1,08 | 0,93 | 1,09 |
| se deja pasar el 50 % | 0,49 | 0,72 | 0,90 | 1,12 |
| se deja pasar el 20 % | 0,31 | 0,49 | 0,85 | 1,19 |
| se deja pasar el 0 % | 0,17 | 0,27 | 0,81 | 1,23 |
| optimizado, tope del 50 % | 0,35 | 0,56 | 0,91 | 1,12 |
| optimizado, tope del 30 % | 0,23 | 0,39 | 0,90 | 1,12 |
| optimizado, tope del 15 % | 0,18 | 0,28 | 0,87 | 1,18 |

Con `proteger`, la médula se lleva hasta cuatro veces menos y lo paga el blanco, que queda menos parejo: parte de él
está en la sombra de la médula desde algún ángulo. El optimizador (siguiente apartado) lo compensa con los otros haces:
a igual dosis en la médula, el blanco queda mejor cubierto. El tope no es una garantía: con 30 % el 2 % más irradiado de
la médula recibe el 39 %.

### Intensidad modulada con objetivos

`optimize_beams` (y `objetivo` en el lenguaje) parte cada haz conformado en pinceles, calcula la dosis de cada uno por
Monte Carlo, busca las intensidades no negativas que menos incumplen los objetivos (mínimos cuadrados con penalizaciones
de un solo lado, un problema convexo que se resuelve con gradiente proyectado acelerado) y las convierte en segmentos de
láminas. La dosis que se enseña no es la que predice el optimizador: se vuelve a calcular entera, partícula a partícula,
con los segmentos, su transmisión y su fuga.

- En los tests, el solver llega a la solución de un caso que se resuelve a mano y los segmentos suman exactamente la
  intensidad pedida en escalones (`tests/test_particles_planning.py`).
- La escena de ejemplo `27_planificacion`, un anillo de 24 mm de radio con la médula en el hueco y siete haces de 10 MV:
  lo que más dosis recibe de la médula (su 2 %) baja de 62 a 44 Gy con un tope de 45, y el 95 % del tumor recibe 58 Gy
  de 60, lo mismo que conformando.
- Los objetivos se miran celda a celda. Promediando en bloques de 1 cm, que quita ruido, la médula de ese caso se iba a
  52 Gy sin que el optimizador lo viera.
- El ruido del Monte Carlo ensancha los histogramas: en un caso con celdas de 4 mm, con cuatro veces más partículas el
  95 % del blanco pasó de 52 a 56 Gy de 60. El aviso lo dice cuando el ruido pasa del 5 %.

No optimiza los ángulos ni las energías, no entrega con las láminas en movimiento y no tiene en cuenta que el paciente
respire o se coloque distinto cada día.

### Dosis biológica

`eqd2` es el modelo lineal cuadrático: `D (D/n + α/β) / (2 + α/β)` con `n` sesiones. α/β es 10 Gy en el tumor y las
lesiones (se cambia con `alfa_beta`), 2 Gy en el sistema nervioso central y el riñón y 3 Gy en lo demás, los valores de
la clínica para los efectos tardíos ([Fowler, Br J Radiol 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3473681/)). Los
protones se multiplican por 1,1. No cuenta la duración del tratamiento ni la reparación incompleta entre sesiones.

## Medicina nuclear

Los espectros beta se calculan con la función de Fermi. Su energía media coincide con la tabulada (ENSDF) al 0,8 % en las
transiciones permitidas, el I-131, el Lu-177 y el Sm-153; en Y-90 y Sr-89 sale un 2,2 % alta. El I-131 deja en la tiroides
1,75·10⁻¹² Gy por desintegración, cerca de lo tabulado para una glándula de 20 g.

Las intensidades de emisión están redondeadas y sólo incluyen las que cuentan para la dosis.

## Límites

- Los neutrones y los fotones de las reacciones nucleares no se siguen, y los fragmentos pesados dejan su energía donde
  nacen. No hay iones de carbono ni neutrones de aceleradores de más de 10 MV.
- El colimador define el campo y, si se le pide, deja pasar una fuga pareja por todo el campo del cabezal (ver
  arriba). La mesa es plana y uniforme (ver arriba).
- La cuña y las láminas atenúan el haz, y nada más: lo que la cuña dispersa hacia el campo y lo que se desvía en las
  láminas no se cuenta, el borde de cada lámina es recto y vertical (sin la punta redondeada ni el machihembrado de
  uno real, que ensanchan su penumbra y dejan pasar más entre dos), y la cuña no tiene espesor en su borde fino.
- Las láminas se abren a lo que ven del blanco de un lado al otro, así que un blanco con forma de C visto de canto
  sale cubierto entero. La modulación es de dos niveles (`deja_pasar` en la sombra y todo fuera), con los segmentos de
  la propia sombra: no hay optimización inversa de pesos, ni láminas en movimiento (VMAT, IMRT dinámica), ni giro del
  colimador, ni las restricciones de un equipo sobre el segmento más pequeño o el solapamiento entre láminas.
- La dispersión de electrones está comprobada en tejidos. En metales de número atómico alto la sección difiere de la exacta
  entre un −4 % y un +8 %, y bastante más en plomo por debajo de 0,3 MeV.
- Un haz de electrones de grosor nulo sale demasiado concentrado en sus primeras décimas de milímetro (1 MeV) o sus
  primeros milímetros (10 MeV), porque el paso mide más que eso. Con `Precision(max_deflection=0.02, max_loss=0.02)`
  coincide con Geant4 al 1 % y tarda entre dos y tres veces más.
- En la cola de los electrones, donde la dosis es menor del 0,4 % del máximo, falta un 16 %.
- El tejido es el del maniquí, no el de un paciente. No es un planificador: no sirve para decidir un tratamiento.

## De dónde salen los datos

- `atomos.npz` (secciones de fotones y factores de forma): xraylib (licencia BSD), OpenMC (MIT) y fórmulas publicadas. Se
  regenera con `python -m wavesim.datasets.atomic_data`, que pide `xraylib` y `h5py`; para simular no hacen falta.
- `protones.npz` (reacciones nucleares): resumen de simulaciones propias con Geant4 (`benchmarks/geant4/nuclear.cc`).
- No se copia ningún archivo de datos de Geant4: su licencia sólo permite usarlos dentro de Geant4.

Tests: `tests/test_particles_physics.py`, `tests/test_particles_dose.py` y `tests/test_cross_particulas.py`.
