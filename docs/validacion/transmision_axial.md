# Dataset de transmisión axial: referencia, visibilidad, imitadores y coste

Medidas de `benchmarks/transmision_axial.py` (4 núcleos, ~50 min en total) sobre el generador
`wavesim.datasets.axial` (formato y opciones en [../dataset.md](../dataset.md#transmisión-axial-aparato-de-cribado-sin-imagen)).
Simulación elástica 2D del corte longitudinal (malla de 0.1 mm, modo realista), aparato sorteado por muestra:
0.5-1 MHz, 1-2 emisores, 1-8 receptores, separación emisor-primer receptor 35-55 mm, SNR 20-40 dB por canal,
ganancia de acoplamiento N(0, 2 dB) por elemento. Tres conjuntos: 120 fracturas con su gemela sana (semilla 11), 40
piernas sin fractura con un imitador y su gemela sin él (semilla 13) y 40 piernas sanas (semilla 12); 25 % niños,
el resto de todos los tipos de cuerpo.

## Referencia del ruido

La SNR por canal se refiere al FAS a 50 mm del emisor en una tibia sana de referencia (cuerpo normal sin variación
individual, hueso sin inclinar). Medido con `reference_fas_amplitude` (fuente de 10⁵ Pa):

| f0 (MHz) | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 |
|---|---|---|---|---|---|
| FAS a 50 mm (Pa) | 14.0 | 6.97 | 3.03 | 1.28 | 0.963 |

La caída con la frecuencia es la atenuación del hueso y del tejido blando. Las trazas del dataset se dividen por
este valor (interpolado en log-log): el FAS de la pierna de referencia vale 1 y σ del ruido = 10^(−SNR/20).

## Visibilidad: criterio frente a la medida con la gemela sana

**Medida** (`measure_against_twin`). La gemela es la misma pierna (anatomía, microestructura, imitador) sin la
fractura, medida con el mismo aparato. En la ventana del FAS de cada par emisor-receptor (hasta el límite de la onda
directa por la piel, que es lo que usa la técnica) se calcula la diferencia Δ entre las dos trazas sin ruido:

- d' = detectabilidad de Δ con un filtro adaptado frente al ruido de canal: d'² = 2·B·ΣΔ²/(fs·σ²), B ≈ 0.75·f0;
- ρ = ‖Δ‖/‖gemela‖ (cambio relativo de la ventana).

Visible medida si algún emisor tiene d' ≥ 5 y ρ ≥ 0.2. Un primer intento con el tiempo del primer arribo apilado
y varias realizaciones de ruido se descartó: a 20-40 dB el detector de umbral salta de periodo y su dispersión
(hasta microsegundos) medía la inestabilidad del detector, no la información de la señal.

**Criterio** (`axial_visible`, sin simular): fractura dentro del tramo de algún par emisor-receptor con 3 mm de
holgura y tipo que cambia el FAS (todos menos contusión ósea, intracortical cerrada, rodete < 1 mm y hematoma
subperióstico < 3 mm).

| Grupo | n | Visible (criterio) | Visible (medida) | Acuerdo | Criterio sí, medida no | Criterio no, medida sí |
|---|---|---|---|---|---|---|
| **Todas** | 120 | 67 % | 67 % | **90 %** | 6 | 6 |
| Colocación: entre | 70 | 87 % | 86 % | 96 % | 2 | 1 |
| Colocación: bajo | 23 | 83 % | 65 % | 83 % | 4 | 0 |
| Colocación: fuera | 27 | 0 % | 19 % | 81 % | 0 | 5 |
| Tipo: conminuta | 14 | 71 % | 79 % | 93 % | 0 | 1 |
| Tipo: contusión ósea | 5 | 0 % | 0 % | 100 % | 0 | 0 |
| Tipo: deformación plástica | 3 | 67 % | 100 % | 67 % | 0 | 1 |
| Tipo: desplazada | 9 | 44 % | 67 % | 78 % | 0 | 2 |
| Tipo: estrés | 10 | 90 % | 90 % | 100 % | 0 | 0 |
| Tipo: fisura | 8 | 88 % | 88 % | 100 % | 0 | 0 |
| Tipo: hematoma subperióstico | 3 | 33 % | 33 % | 100 % | 0 | 0 |
| Tipo: incompleta | 14 | 71 % | 64 % | 79 % | 2 | 1 |
| Tipo: intracortical | 13 | 38 % | 46 % | 92 % | 0 | 1 |
| Tipo: niño que empieza a andar | 2 | 50 % | 50 % | 100 % | 0 | 0 |
| Tipo: oblicua | 13 | 77 % | 69 % | 92 % | 1 | 0 |
| Tipo: rodete | 3 | 33 % | 33 % | 100 % | 0 | 0 |
| Tipo: Salter-Harris I / II / IV / V | 4 / 1 / 2 / 3 | 100 % | 75 / 0 / 100 / 67 % | 80 % (8/10) | 2 | 0 |
| Tipo: tallo verde | 2 | 100 % | 100 % | 100 % | 0 | 0 |
| Tipo: transversal | 11 | 73 % | 73 % | 100 % | 0 | 0 |
| Cuerpo: anciano osteoporótico | 16 | 69 % | 69 % | 100 % | 0 | 0 |
| Cuerpo: delgado | 14 | 71 % | 71 % | 86 % | 1 | 1 |
| Cuerpo: musculoso | 12 | 42 % | 50 % | 92 % | 0 | 1 |
| Cuerpo: niño | 32 | 75 % | 66 % | 84 % | 4 | 1 |
| Cuerpo: normal | 18 | 78 % | 83 % | 94 % | 0 | 1 |
| Cuerpo: obeso | 14 | 71 % | 64 % | 93 % | 1 | 0 |
| Cuerpo: sobrepeso | 14 | 43 % | 57 % | 86 % | 0 | 2 |
| SNR 20-27 / 27-34 / 34-41 dB | 47 / 41 / 32 | 68 / 68 / 62 % | 66 / 71 / 62 % | 89 / 88 / 94 % | 3 / 2 / 1 | 2 / 3 / 1 |
| f0 0.5-0.75 / 0.75-1 MHz | 60 / 60 | 65 / 68 % | 67 / 67 % | 92 / 88 % | 2 / 4 | 3 / 3 |

![Cambio frente a la gemela](../img/axial_cambio.png)

Resumen:

- **La posición manda.** Dentro del tramo emisor-receptor el cambio es grande: ρ mediana 0.72 (p10-p90 0.17-1.36),
  d' mediana 60 (5.4-265), retraso del FAS apilado mediana 276 ns (10-2281 ns; 80 de 91 con FAS medible). Fuera
  de la sonda, casi nada salvo a 3-5 mm del emisor (la fractura dispersa el campo cercano del elemento) y en las
  fracturas desplazadas o la deformación plástica, que cambian la profundidad del hueso bajo toda la sonda.
- **Se esperaba que contase sólo el tramo óseo de la onda de cabeza** (sin los `soft·tan θc` de bajada y subida por
  el tejido blando) **y no es así**: una fractura bajo un receptor (margen 0.6-2 mm) o a 3-5 mm por fuera también
  cambia la ventana. La holgura de 0 a 6 mm da el mismo acuerdo (90-91 %); con 3 mm se igualan los dos errores.
- **Tampoco hace falta que el FAS se separe de la onda directa**: tres fracturas en piernas con la separación por
  debajo de `min_separable_offset` se midieron visibles (el principio de la ventana cambia igual).
- **Tipos.** A diferencia de la ecografía de reflexión, la AT ve la fractura por estrés (perióstica o endóstica:
  9/10), la deformación plástica (3/3, una de ellas fuera de la sonda) y los Salter-Harris (7/10). La intracortical depende de si se abre a la médula (abierta
  5/5, cerrada 1/5). La contusión ósea, nunca (0/5). Rodete (1.2 mm sí; 0.6-0.7 mm no) y hematoma subperióstico
  (4.0 mm sí; 2.5-2.7 mm no): n = 3 cada uno en esta primera tanda; con n = 14 cada uno ver «Riesgos y su medida».
- **Desacuerdos «criterio sí, medida no»** (6): 5 con d' ≤ 1, en los que la ventana del FAS apenas tiene señal
  frente al ruido (FAS débil o tardío: niño con la fisis en el camino, obeso): la información no está en la señal
  registrada aunque la fractura esté en el camino. El otro tiene ρ = 0.17, justo bajo el umbral. «Criterio no,
  medida sí» (6): fracturas fuera de la sonda (5) y una intracortical cerrada.

**Qué no dice esta medida.** Compara con la misma pierna sana: dice que la información está en la señal, no que un
detector sin gemela la encuentre. El estudio de emisores y receptores midió con la estadística de tiempo, entre
personas, AUC 0.84-0.94 (1 emisor + 1 receptor, 40 dB) en fracturas que abren la cortical, 0.56 en el estrés
endóstico y casi nada en el cuerpo obeso: la variación entre personas tapa buena parte de lo que aquí es visible.

## Imitadores de fractura

La misma medida con la pierna sin imitador (`mimic_measured`; el imitador se coloca siempre en la zona de la sonda):

| Imitador | n | Dentro del tramo (±3 mm) | Cambio medible (todos) | Cambio medible (dentro) |
|---|---|---|---|---|
| callo en consolidación | 15 | 13 | 73 % | 85 % |
| callo remodelado | 10 | 10 | 100 % | 100 % |
| canal nutricio | 4 | 4 | 100 % | 100 % |
| inserción tendinosa | 11 | 11 | 91 % | 91 % |

**Para la AT los imitadores son negativos tan difíciles como las fracturas son positivos**: 85-100 % cambian el FAS
por encima del umbral, la misma proporción que las fracturas dentro del tramo (81 %). Es lógico: la técnica integra
todo lo que cambia la cortical cercana entre emisor y receptor, sin resolución espacial para distinguir una
grieta de un engrosamiento o un canal. Además, en los niños la fisis cae dentro del tramo en 43 de 55 muestras
(los presets pediátricos colocan la fractura cerca de ella), así que `physis_in_path` marca la mayoría de sus
negativos.

## Detección del FAS con ruido

Proporción de muestras (los tres conjuntos, n = 200) en las que el detector de umbral encuentra el FAS apilado en
algún emisor (`stack_tof_us` finito):

| Grupo | n | FAS detectado |
|---|---|---|
| Delgado / musculoso / normal / sobrepeso | 23 / 22 / 31 / 25 | 100 % |
| Niño | 55 | 80 % |
| Obeso | 20 | 65 % |
| Anciano osteoporótico | 24 | 62 % |
| 1 / 2 / 4 / 8 receptores | 48 / 48 / 57 / 47 | 79 / 81 / 89 / 96 % |
| SNR 20-27 / 27-34 / 34-41 dB | 75 / 72 / 53 | 81 / 93 / 85 % |
| Separación 35-42 / 42-49 / 49-56 mm | 64 / 68 / 68 | 86 / 88 / 85 % |
| Separable según `min_separable_offset` / no | 175 / 25 | 89 / 72 % |

Como en el estudio, el obeso pierde el FAS en un tercio de las piernas; el anciano osteoporótico también (cortical
fina y lenta). Más receptores apilados lo recuperan (79 → 96 %). La separación emisor-receptor apenas influye en
35-55 mm porque el apilado usa los receptores más lejanos.

![Trazas](../img/axial_trazas.png)

Arriba: una fractura incompleta a 11 mm del emisor (cuerpo normal, 0.78 MHz, 38 dB). Sin ruido, la fractura
atenúa y retrasa el FAS frente a la gemela; a la derecha, lo que registra el aparato (ruido y ganancia de
acoplamiento por receptor). En rojo, el límite de la onda directa.

## Coste

| Caso | s/muestra |
|---|---|
| 1 núcleo, sin gemela (n = 6, incluye la compilación JIT) | 29 (8-16 con 1 emisor, 40-52 con 2) |
| `workers=4`, 1 hilo cada uno, sin gemela (40 sanas) | 6.3 (9.5 muestras/min) |
| `workers=4`, con gemela (`twin_check`, 120 fracturas) | 14.9 |

Unos 18 s de núcleo por disparo (malla de ~250 × 1000 celdas). El coste crece con el ancho de la
sonda y con f0³; el ruido, el remuestreo a 20 MHz y los rasgos son despreciables. En 3D el ancho lateral de la malla
multiplicaría el coste por cientos: no se ofrece.

## Riesgos y su medida

Los riesgos de la versión anterior se midieron con `benchmarks/transmision_axial.py` (fases `sensibilidad`, `pediatricos`,
`lejana`, `clasificador`, `informe_riesgos`; 2 procesos). Las cifras de literatura (ganancia de acoplamiento, inclinación,
error de posición de aparatos reales) **no se han podido verificar**: no hubo acceso a PubMed ni a otros buscadores en
esta sesión, así que los valores del generador siguen siendo supuestos y lo que sigue acota cuánto importan.

### 1. Sensibilidad al aparato supuesto

24 fracturas con gemela (semilla 21; 1 emisor, 2-4 receptores, 0.5-0.8 MHz, sonda entre/bajo la fractura; 25 % niños),
repetidas con la misma anatomía, fractura y aparato salvo el parámetro que cambia (comparación pareada: los sorteos
normales se reescalan). La ganancia se aplica a las trazas limpias guardadas (sin simular de nuevo). «Δ» son
diferencias con la base (la ganancia, con su 0 dB) en la pierna **sana**: lo que el parámetro mueve los rasgos sin
fractura, frente a lo que mueve la fractura (|Δt apilado| mediana 323 ns, d' mediana 85, ρ mediana 0.91 dentro del tramo).

| Variante | Visible (medida) | Acuerdo con el criterio | d' mediana | ρ mediana | Δ amp. FAS (dB) | Δ velocidad (m/s) | Δ t apilado (ns) |
|---|---|---|---|---|---|---|---|
| Ganancia σ = 0 dB | 71 % | 79 % | 86 | 0.90 | 0 | 0 | 0 |
| Ganancia σ = 2 dB (base) | 71 % | 79 % | 85 | 0.91 | 1.4 | 0 | 10 |
| Ganancia σ = 4 dB | 71 % | 79 % | 79 | 0.91 | 2.8 | 0 | 22 |
| Ganancia σ = 6 dB | 71 % | 79 % | 70 | 0.91 | 4.2 | 0 | 61 |
| Inclinación σ = 0° | 71 % | 79 % | 81 | 0.92 | 0.07 | 56 | 8 |
| Inclinación σ = 0.3° (base) | 71 % | 79 % | 85 | 0.91 | - | - | - |
| Inclinación σ = 3° | 71 % | 79 % | 82 | 0.89 | 0.14 | 65 | 27 |
| Posición σ = 0 mm | 71 % | 79 % | 73 | 0.91 | 0.69 | 90 | 184 |
| Posición σ = 0.05 mm (base) | 71 % | 79 % | 85 | 0.91 | - | - | - |
| Posición σ = 1 mm | 67 % | 75 % | 105 | 1.01 | 2.8 | 842 | 504 |

(Las filas de inclinación y de posición con «-» son la propia base. El Δ de 56-184 ns en las filas de 0° y 0 mm es
la diferencia con la base, que sí tiene 0.3° y 0.05 mm.) La visibilidad medida cambia en 0 de 24 muestras con la
ganancia (0, 4 o 6 dB), la inclinación y la posición 0, y en 1 de 24 con la posición de 1 mm.

**Conclusión: robusta para la visibilidad, no para rasgos absolutos.** El acuerdo criterio-medida (79 % en este
subconjunto) y la visible medida no se mueven con ganancia 0-6 dB, inclinación 0-3° ni errores de posición hasta
0.05 mm, y sólo 1 de 24 cambia con 1 mm. Ese resultado es el esperado porque la visibilidad se mide contra la
gemela con el mismo aparato: los errores del aparato son comunes a las dos trazas. Lo que sí mueven es el valor
absoluto de los rasgos de una pierna sin fractura: el error de posición de 1 mm cambia la velocidad en 842 m/s y el
tiempo apilado en 504 ns (el aparato supone las posiciones nominales), el mismo orden que el retraso por la fractura
(323 ns); la ganancia de 6 dB mueve la amplitud 4 dB y no la velocidad ni, apenas, el tiempo (61 ns). Un detector sin
gemela tendría que conocer la posición de los elementos mejor que ~0.3 mm. n = 24 es poco para afirmar nada fino: el
resultado «0 de 24» tiene un intervalo de confianza al 95 % que llega al ~12 % (regla de tres).

El hueco de gel (altura del elemento sobre la piel) no se pudo barrer: la malla lo fija a mitad entre la PML y la
piel (el elemento más cerca de la piel que deja la PML); la inclinación de 3° (3-5 mm de desnivel en 60-100 mm) es la
variación de altura que se ha podido probar.

### 2. Umbrales pediátricos con n = 14 por tipo

Fracturas con gemela, sólo niños, la sonda entre o bajo la fractura (todas dentro del tramo). Medida visible = d' ≥ 5
y ρ ≥ 0.2.

| Tipo | n | Visible (medida) | Visible (criterio) | Acuerdo |
|---|---|---|---|---|
| Rodete (0.6-2.0 mm) | 14 | 79 % | 79 % | 71 % (10/14) |
| Hematoma subperióstico (1.2-3.9 mm) | 14 | 36 % | 43 % | 50 % (7/14) |
| Deformación plástica | 14 | 93 % | 100 % | 93 % (13/14) |
| Tallo verde | 14 | 100 % | 100 % | 100 % |

Rodete, por tamaño del abombamiento (mm → visible): 0.6 sí/no, 0.8 sí, 1.0 no, 1.1 sí, 1.2 no, 1.3-2.0 sí (las 8
muestras). El umbral de 1.0 mm del criterio **no se confirma**: dos rodetes de 0.6-0.8 mm sí cambian el FAS (ρ 0.45-0.60)
y dos de 1.0-1.2 mm no (ρ 0.17-0.23, d' 3-17); lo que decide es la anatomía (edad, espesor del hueso, f0 y SNR del
aparato), no el tamaño. El criterio acierta 10/14; sin umbral (todo rodete visible) acertaría 11/14, una diferencia de una muestra. Se deja el
criterio como está y se declara aproximado.

Hematoma subperióstico: visibles 2.2, 2.3, 2.6, 3.2 y 3.5 mm; no visibles 1.2-2.3 (5 muestras) y 3.1, 3.2, 3.3 y
3.9 mm. Casi todas las muestras tienen ρ 0.17-0.37, justo en el umbral de 0.2: el efecto de un hematoma delgado es
marginal y su visibilidad depende del ruido y de la anatomía más que de su grosor. El umbral de 3 mm no tiene
apoyo (acierta 7 de 14 = azar); ningún otro umbral por tamaño lo hace mejor (sin umbral, 5 de 14 visibles: 9
errores). No se cambia (sin una variable que lo explique, mover el umbral sería ajustar al ruido): queda como
**no fiable por debajo de 4 mm; la etiqueta «visible» del hematoma subperióstico es incierta**.

La deformación plástica (13/14) y el tallo verde (14/14) se confirman con n = 14: sólo falla una deformación de un
niño de 3.4 años (d' 0.9: sin señal).

### 3. Clasificador sin gemela: AUC real frente a «visible»

200 muestras (semilla 51; fracturas 50 %, imitadores 40 %, 25 % niños, aparato y colocación sorteados; 96 con
fractura, 63 visibles, 73 negativos difíciles). Regresión logística en numpy (L2, rasgos estandarizados, NaN
imputado con la mediana del entrenamiento) sobre rasgos derivados de las trazas que ve el aparato: velocidad,
atenuación, amplitud y tiempo del FAS (apilado, normalizado por el offset), residuos del ajuste tiempo-distancia y
amplitud-distancia, asimetría entre emisores, FAS hallado, fracción de FAS detectado, f0, offset, SNR, n_rx y n_tx.
Validación cruzada de 5 particiones por paciente (1 muestra por paciente), 20 repeticiones, media de la puntuación
fuera de muestra; IC por bootstrap.

| Objetivo | Conjunto | n (+/−) | AUC | IC 95 % |
|---|---|---|---|---|
| fractura presente | todos | 96/104 | 0.53 | 0.45-0.61 |
| visible | todos | 63/137 | 0.55 | 0.46-0.63 |
| visible | cuerpo normal | 9/11 | 0.74 | 0.48-0.93 |
| visible | niño | 18/36 | 0.63 | 0.47-0.81 |
| visible | sobrepeso | 5/12 | 0.65 | 0.32-0.93 |
| visible | musculoso | 7/21 | 0.51 | 0.22-0.80 |
| visible | delgado | 8/21 | 0.45 | 0.19-0.70 |
| visible | anciano osteoporótico | 9/18 | 0.38 | 0.17-0.62 |
| visible | obeso | 7/18 | 0.34 | 0.12-0.58 |
| visible | SNR ≥ 30 dB | 33/55 | 0.47 | 0.36-0.59 |
| visible | FAS separable | 57/112 | 0.57 | 0.48-0.66 |
| visible | positivos «entre» frente a todos los negativos | 47/137 | 0.55 | 0.45-0.65 |
| visible | SNR ≥ 30 dB, FAS separable, sin negativos difíciles | 29/24 | 0.48 | 0.33-0.65 |
| visible | sin negativos difíciles | 63/64 | 0.52 | 0.43-0.63 |
| visible | sólo negativos difíciles + positivos | 63/73 | 0.57 | 0.47-0.67 |

Por tipo (positivos frente a todos los negativos «visible»): AUC 0.34-0.68 en todos (oblicua 0.65, transversal 0.65,
conminuta 0.46, desplazada 0.34, fisura 0.37, intracortical 0.38; n = 5-15). El mejor rasgo suelto es la SNR del aparato
(0.60), es decir, el sesgo de cómo se sortean las muestras, no la fractura; los rasgos del FAS dan 0.51-0.57. Con el
espesor de tejido blando añadido como rasgo (un aparato real no lo conoce) tampoco mejora (0.54 en total).

**Conclusión: con estos rasgos y esta población, la AT sin gemela no detecta (AUC 0.5-0.55 global, IC que incluye
0.5; sólo el cuerpo normal sube a 0.74 con n = 9/11, IC 0.48-0.93).** Es mucho peor que el 0.84-0.94 del estudio
(1 emisor + 1 receptor, 40 dB, fracturas superficiales, cuerpo normal, una sola f0 y un solo offset, fractura siempre
entre emisor y receptor, AUC dentro de cada tipo de cuerpo, con las estadísticas de tiempo entre 6 y 6 piernas de
**una anatomía**) y concuerda con el resultado negativo en el cuerpo obeso. Lo que el estudio no tenía y aquí sí: la
variación entre personas de anatomía y calidad ósea, f0, offset, SNR y número de canales sorteados por muestra, la
colocación variable de la sonda y los negativos difíciles (imitadores, fisis). Un retraso de ~300 ns por la fractura
queda bajo la variación entre personas del tiempo del FAS. No se descarta que un modelo mejor (no lineal, con
normalizaciones por aparato, o entrenado con muchas más muestras que 200) obtenga más; esta cifra es un suelo con un
clasificador simple, no un techo. Así, la etiqueta `visible` (frente a la gemela) es una cota superior de información, y
para entrenar un detector hace falta bastante más que estos 200 ejemplos y un aparato o protocolo que controle el
tipo de cuerpo y el aparato. La sección 5 mide qué se recupera con una referencia del propio paciente.

### 4. Cortical lejana

`generate_axial_sample(..., far_cortex=True)` (`generate_axial_dataset(..., far_cortex=True)`) la admite y profundiza la
malla hasta el periostio lejano. 14 fracturas (semilla 41, cuerpos de adulto, con gemela, sonda entre/bajo): **0/14
visibles, ρ ≤ 0.001, d' ≤ 0.1** (en las 14, también con la fractura dentro del tramo): la onda de cabeza
viaja por la cortical cercana y la lejana queda fuera de la ventana del FAS. `cortical_lejana` está ahora en
`AXIAL_UNDETECTABLE_KINDS`, de modo que con la opción activada la fractura se etiqueta presente y no visible
(`visible = 0`). Cuesta más (malla ~2-3 veces más profunda). No se sortea por defecto: no cambia ningún dataset.
El 2D sigue siendo la limitación mayor: la lejana sólo se ha medido en 2D; en 3D, una fractura que no atraviesa la
cortical cercana podría perturbar el FAS por difracción lateral, lo que no se puede medir aquí.

### 5. Protocolos con referencia del propio paciente

`benchmarks/transmision_axial.py --fase diagnostico`, `--fase protocolos` y `--fase informe_protocolos` (2 procesos,
~2 h la de protocolos con la CPU compartida). Cifras de esta sección: medidas; las sigmas de asimetría y de variación a lo
largo del hueso son **supuestas** (sin literatura verificada; la de calidad ósea se contrastó después con el SOS
bilateral del radio, ver el final de esta sección).

**Diagnóstico: por qué el estudio daba 0.84-0.94 y aquí no.** Se repitió lo más parecido al estudio: aparato fijo
(1 MHz, 1 emisor + 1 receptor a 50 mm, 40 dB, sin errores de acoplamiento, inclinación ni posición), fracturas
desplazada o fisura siempre entre emisor y receptor, el tiempo apilado absoluto como estadística (sin clasificador),
40 piernas (semilla 61):

| Población | n (+/−) | AUC tiempo | IC 95 % | DT del tiempo en las sanas | retraso mediano | AUC con el tejido blando conocido (oráculo) | DT residual sanas |
|---|---|---|---|---|---|---|---|
| cuerpo normal | 21/19 | 0.66 | 0.48-0.83 | 2316 ns | 2179 ns | 0.69 | 725 ns |
| cuerpos sorteados | 21/19 | 0.68 | 0.50-0.84 | 3435 ns | 3911 ns | 0.78 | 1103 ns |

Incluso con el aparato del estudio y en el cuerpo normal, el AUC es 0.66, no 0.94: lo que falla no es el sorteo del
aparato sino la anatomía. El espesor del tejido blando (4.4-5.7 mm en el cuerpo normal) mueve el tiempo ~0.7 µs por mm;
restado (un oráculo que el aparato no tiene) queda una DT de 0.7 µs (inclinación del hueso ~N(0°, 2°),
microestructura, saltos del detector de umbral), todavía por encima del retraso de las fracturas más finas, y 2 de 19
sanas saltan ~7 µs (el detector pierde el FAS). Las 6 piernas por grupo del estudio (IC 0.71-0.96 a 0.5 MHz) no
bastaban para ver esta dispersión. En el dataset de protocolos (200 muestras, abajo), la DT robusta del tiempo apilado en
las sanas es:

| Fuente de variación (muestras sin fractura) | n | DT robusta (1.4826·MAD) |
|---|---|---|
| entre pacientes, tras quitar f0, separación, n_rx y SNR por regresión | 87 | 4236 ns |
| mismo paciente: principal − secciones del barrido (recta en 0) | 86 | 797 ns |
| mismo paciente: principal − contralateral | 84 | 716 ns |
| fractura visible: principal − barrido (mediana) | 49 | +452 ns |
| fractura visible: principal − contralateral (mediana) | 47 | +367 ns |

La referencia del propio paciente quita ~5/6 de la dispersión (4.2 → 0.7-0.8 µs), pero lo que queda (microestructura
de otra sección, asimetría supuesta del 3 %, recolocación y acoplamiento) sigue siendo del orden del retraso de la
fractura (0.4-0.45 µs de mediana). Por eso la mejora es real pero moderada.

**Protocolos medidos.** Las 200 muestras del clasificador sin gemela (misma población: semilla 51, fracturas 50 %,
imitadores 40 %, 25 % niños) con **1 emisor** (por coste: cada muestra son 4 disparos) y `reference=ReferenceProtocol()`
(2 secciones del mismo hueso + contralateral). Los rasgos sólo usan lo que mide el aparato:

- *único*: los 15 rasgos absolutos de la sección 3 (línea base);
- *gradiente*: + anomalía local a lo largo de los receptores del mismo disparo (máximo residuo de las rectas tiempo- y
  amplitud-distancia, salto entre receptores vecinos menos su mediana);
- *barrido* / *contralateral*: + la principal frente a la referencia (Δ tiempo apilado y por receptor, Δ amplitud,
  velocidad, atenuación y FAS hallado; en la ventana del FAS, retraso por correlación cruzada dentro de ±½ periodo,
  decorrelación y Δ energía). En el barrido, la recta de cada diferencia frente al desplazamiento evaluada en 0 (en el
  adulto, la media de los dos lados: quita la tendencia lineal del hueso; en el niño, extrapola desde un lado);
- *compacto*: sólo 8 rasgos relativos elegidos por la física (Δ tof por receptor, retraso, decorrelación y Δ energía,
  frente al barrido y al contralateral). Se añadió tras ver un avance con 44 muestras: no es una selección ciega.

Regresión logística como en la sección 3 (VC por paciente 5 × 20, IC por *bootstrap*). Objetivo `visible`:

![AUC por protocolo y tipo de cuerpo](../img/axial_protocolos.png)

| Protocolo | todos (63/137) | normal (9/11) | musculoso (7/21) | delgado (8/21) | sobrepeso (5/12) | osteoporótico (9/18) | obeso (7/18) | niño (18/36) |
|---|---|---|---|---|---|---|---|---|
| único (línea base) | 0.53 (0.45-0.62) | 0.68 | 0.52 | 0.45 | 0.50 | 0.54 | 0.36 | 0.52 |
| gradiente entre receptores | 0.52 (0.44-0.61) | 0.65 | 0.55 | 0.48 | 0.47 | 0.50 | 0.37 | 0.52 |
| barrido (2 secciones) | 0.53 (0.45-0.62) | 0.69 | 0.69 | 0.52 | 0.70 | 0.56 | 0.47 | 0.39 |
| contralateral | **0.63 (0.55-0.71)** | 0.70 | 0.82 (0.60-0.96) | 0.64 | 0.75 | 0.49 | 0.50 | 0.56 |
| barrido + contralateral | 0.62 (0.53-0.70) | 0.77 | 0.84 (0.66-0.97) | 0.67 | 0.78 | 0.58 | 0.48 | 0.47 |
| sólo relativos | 0.62 (0.53-0.70) | 0.77 | 0.76 | 0.69 | 0.78 | 0.67 | 0.65 | 0.44 |
| compacto (8 relativos) | 0.62 (0.53-0.71) | **0.82 (0.58-1.00)** | **0.92 (0.77-1.00)** | 0.72 (0.49-0.93) | 0.80 (0.53-1.00) | 0.59 (0.29-0.87) | 0.63 (0.30-0.94) | 0.41 (0.25-0.57) |

Con «fractura presente» como objetivo: 0.46 (único) → 0.57 (contralateral, IC 0.49-0.65). Por subconjuntos (objetivo
`visible`): sin negativos difíciles 0.55 → 0.63; sólo negativos difíciles + positivos 0.51 → 0.62; positivos «entre»
0.51 → 0.64; positivos «bajo» 0.58 → 0.61 (el gradiente entre receptores, pensado para ellos, no ayuda: 0.57). Por tipo
(único → barrido + contralateral, n = 5-15): conminuta 0.41 → 0.61, desplazada 0.49 → 0.67, estrés 0.65 → 0.79,
oblicua 0.49 → 0.58, transversal 0.62 → 0.68; fisura 0.51 → 0.47 e incompleta 0.63 → 0.57 no mejoran. Los rasgos
sueltos más útiles son relativos: Δ tof por receptor frente al contralateral (0.65), Δ tof por receptor y Δ energía
frente al barrido (0.61), decorrelación y Δ velocidad frente al contralateral (0.61); los absolutos y el gradiente,
0.54.

**Conclusión (honesta).** La referencia del propio paciente convierte un detector al azar (0.53) en uno débil
(0.62-0.63 global, IC por encima de 0.5) y en uno útil en los adultos de tejido blando fino o normal (0.77-0.92 en
normal y musculoso, 0.72-0.80 en delgado y sobrepeso, con IC anchos por n = 5-9 positivos). **Sigue sin funcionar en
el obeso (0.48-0.65, IC que incluye 0.5), en el anciano osteoporótico (0.49-0.67) y en el niño (0.41-0.56)**: en el
obeso el FAS es débil y a menudo no se detecta; en el osteoporótico la cortical porosa da más variación entre secciones
y lados; en el niño las dos secciones del barrido están del mismo lado (lejos de la fisis) y la extrapolación duplica el
ruido, y la fisis y los tipos pediátricos (rodete, hematoma) cambian poco el FAS. Lo que más pesa es el contralateral;
el barrido de 2 secciones solo apenas mejora el global (0.53) porque la microestructura de otra sección varía tanto
como el lado contrario y la tendencia del hueso se resta con ruido. Las cifras dependen de las sigmas supuestas (3 % de
asimetría de grosores, 5 %/100 mm de tendencia, 2 mm de recolocación, 2 dB de acoplamiento): con menos asimetría
mejorarían, con más empeorarían. **Medido después (dic. 2026)**: la asimetría bilateral publicada del SOS del radio es
~2.1 % propia del hueso (diferencia absoluta media 1.94 % en 260 mujeres; Vrahoriti et al., Eur Radiol 2004; resumen),
frente al ~1.5 % de la c_p que da `asym_quality_sigma` = 1 %. Subirla a 1.5 % (≈ 2.2 %) en 50 tibias de adulto con
sólo el contralateral (`benchmarks/asimetria_bilateral.py`) sube la DT de Δ tiempo entre lados sanos de 383 a 630 ns y
baja el AUC «visible» del contralateral de 0.64 a 0.52 (ΔAUC −0.12, IC −0.26 a 0.00). El valor por defecto no se cambió
(en la tibia no hay dato y las diferencias medias entre lados son menores); detalle en
[verificacion_valores.md](verificacion_valores.md).

**Recomendación para el aparato portátil.** (1) Medir siempre el punto doloroso **y el mismo punto del miembro
contralateral** con el mismo aparato y marcas anatómicas, y decidir con diferencias (tiempo por receptor, energía,
correlación de la forma de onda), nunca con valores absolutos. (2) Añadir 2 secciones del mismo hueso a los dos lados
del punto (en el niño no aportan). (3) Varios receptores (≥ 4) para promediar el tiempo por receptor; buena
electrónica. (4) No usarlo en obesos, osteoporóticos ni niños con este protocolo: ahí el resultado es al azar.
(5) Para entrenar con el dataset: `generate_axial_dataset(..., reference=ReferenceProtocol())`, rasgos relativos (no las
trazas absolutas), cuerpo y edad como estratos de evaluación; 200 muestras dan IC de ±0.2 por tipo de cuerpo, así que
cualquier cifra por subgrupo necesita bastantes más.

## Limitaciones

- 2D: el haz no se abre lateralmente y la onda de cabeza viaja por una cortical infinita en y; la amplitud absoluta
  y la caída con la distancia no son las de un aparato real (la referencia es relativa).
- Ganancia de acoplamiento (2 dB), inclinación (0.3°) y error de posición de los elementos (0.05 mm): valores
  supuestos, no verificados con literatura (sin acceso). La sensibilidad mide que la visibilidad frente a la gemela es
  robusta a ellos, no que sean realistas; el error de posición de 1 mm sí sacaría los rasgos absolutos de su rango.
  Los elementos quedan en el gel a ~0.4 mm de la piel (la PML no deja más sitio).
- Sin gemela, el detector simple da AUC ~0.5: la etiqueta `visible` es una cota de información, no una dificultad real.
  Con referencia del propio paciente (contralateral y barrido) sube a 0.62-0.63 global y 0.77-0.92 en adultos de
  tejido normal o fino, pero no en obesos, osteoporóticos ni niños (sección 5). La asimetría de calidad ósea (1 %) es
  menor que la publicada para el radio (~2.1 % de SOS); con la del radio la ventaja del contralateral cae a la mitad o
  desaparece (medido; las demás sigmas de asimetría y colocación siguen supuestas).
- Umbrales del criterio pediátrico: rodete < 1 mm no se confirma (n = 14: lo decide la anatomía), hematoma
  subperióstico < 3 mm es un azar (7/14); deformación plástica y tallo verde sí (13/14 y 14/14).
- Cortical lejana: opcional (`far_cortex`), medida 0/14 visibles, sólo en 2D.
