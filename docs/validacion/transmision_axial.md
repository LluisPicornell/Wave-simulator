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
  (4.0 mm sí; 2.5-2.7 mm no): n = 3 cada uno, umbrales aproximados.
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

## Limitaciones

- 2D: el haz no se abre lateralmente y la onda de cabeza viaja por una cortical infinita en y; la amplitud absoluta
  y la caída con la distancia no son las de un aparato real (la referencia es relativa).
- Ganancia de acoplamiento (2 dB), inclinación (0.3°) y error de posición de los elementos (0.05 mm): valores
  supuestos, no medidos. Los elementos quedan en el gel a ~0.4 mm de la piel (la PML no deja más sitio).
- Sin fracturas de la cortical lejana (la malla de la AT no llega).
- Umbrales del criterio con n pequeño en los tipos pediátricos (2-4 por tipo).
