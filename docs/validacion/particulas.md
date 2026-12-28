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

## Medicina nuclear

Los espectros beta se calculan con la función de Fermi. Su energía media coincide con la tabulada (ENSDF) al 0,8 % en las
transiciones permitidas, el I-131, el Lu-177 y el Sm-153; en Y-90 y Sr-89 sale un 2,2 % alta. El I-131 deja en la tiroides
1,75·10⁻¹² Gy por desintegración, cerca de lo tabulado para una glándula de 20 g.

Las intensidades de emisión están redondeadas y sólo incluyen las que cuentan para la dosis.

## Límites

- Los neutrones y los fotones de las reacciones nucleares no se siguen, y los fragmentos pesados dejan su energía donde
  nacen. No hay iones de carbono ni neutrones de aceleradores de más de 10 MV.
- El colimador define el campo y, si se le pide, deja pasar una fuga pareja por todo el campo del cabezal (ver
  arriba); no hay penumbra de las láminas mismas (la de la fuente sí, con «mancha»), ni cuñas, ni campos de forma
  libre. La mesa es plana y uniforme (ver arriba).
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
