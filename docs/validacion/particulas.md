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

## Medicina nuclear

Los espectros beta se calculan con la función de Fermi. Su energía media coincide con la tabulada (ENSDF) al 0,8 % en las
transiciones permitidas, el I-131, el Lu-177 y el Sm-153; en Y-90 y Sr-89 sale un 2,2 % alta. El I-131 deja en la tiroides
1,75·10⁻¹² Gy por desintegración, cerca de lo tabulado para una glándula de 20 g.

Las intensidades de emisión están redondeadas y sólo incluyen las que cuentan para la dosis.

## Límites

- Los neutrones y los fotones de las reacciones nucleares no se siguen, y los fragmentos pesados dejan su energía donde
  nacen. No hay iones de carbono ni neutrones de aceleradores de más de 10 MV.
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
