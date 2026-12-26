# ¿Cuántos emisores y receptores para detectar fracturas? Estudio con simulación

Pregunta: para un dispositivo portátil y barato de detección rápida de fracturas, ¿mejora la
detección tener uno o varios emisores y uno o varios receptores, cuántos y en qué disposición?

Código: `benchmarks/estudio_emisores_receptores.py` (simulación y análisis, con caché en
`outputs/estudio_er/`), `wavesim/ultrasound/fmc.py` (captura de matriz completa y reconstrucción
de subconjuntos; tests en `tests/test_fmc.py`).

Las cifras incluyen la corrección de la dispersión numérica que `acquire_fmc` aplica por defecto
([cruzada_ultrasonido](validacion/cruzada_ultrasonido.md) §4). La muestra es de 893 simulaciones: 18 piernas sanas
frente a 9 (cuerpo normal) u 8 (obeso) de cada lesión. Una primera versión usó 281, con 6 sanas frente a 3 o 2;
al triplicarla cambiaron varias conclusiones, que están en [Qué cambió al ampliar la muestra](#qué-cambió-al-ampliar-la-muestra).

## Respuesta corta

**Sí, pero depende de para qué.** Hay dos aparatos distintos detrás de la pregunta:

1. **Para ver una fractura en una imagen (3 MHz, reflexión), hacen falta varios canales.** Un solo
   transductor quieto (A-scan) no distingue una tibia rota de una sana (AUC 0.50). La detección de una
   fractura desplazada 1 mm sube con el producto emisores × receptores, a 20 dB de SNR por canal: con
   producto 8 o menos el AUC es 0.37-0.66; con 64 (8×8), 0.72-0.83 en el cuerpo normal y 0.94-0.98 en el
   obeso, y con 128 o más (8×16 en adelante), 0.88-0.95 y 0.96-1.00. Lo que da más rendimiento por canal
   no es añadir receptores sino **emitir con todos los elementos a la vez** (onda plana): con 1 disparo
   iguala la ganancia de ruido de 32 disparos de un elemento (+27.7 dB) y, junto con un transductor de 1 mm
   movido con SAFT, es lo único que aguanta electrónica mala (0 dB por canal) en los dos cuerpos.
2. **Para un cribado sin imagen (0.5-1 MHz, transmisión axial a lo largo del hueso), basta 1 receptor por
   emisor si la electrónica es buena:** AUC 0.79-0.87 con 1 emisor y 0.88-0.94 con 2, uno en cada extremo
   (fracturas que abren la cortical, cuerpo normal, 40 dB). Más receptores no detectan más: sirven para
   **aguantar el ruido** (a 20 dB un receptor cae a 0.50; a 1 MHz, 2 emisores + 8 receptores apilados
   recuperan 0.78, y con 34, 0.86). En el cuerpo obeso esta técnica no es fiable: 0.70 en el mejor caso.

Las lesiones sutiles no se arreglan con más canales. En imagen a 3 MHz ninguna configuración detecta la
fisura fina, la grieta intracortical, la fractura por estrés ni la contusión: los AUC rondan 0.5. La única que
tiene señal en los dos cuerpos es la **fractura por estrés con reacción endóstica, en transmisión a través** con
2 receptores (0.84 y 1.00 a 40 dB). La fisura sólo la ve la transmisión axial a 1 MHz y en el cuerpo normal
(0.79 con 1 emisor, 0.88 con 2). La grieta intracortical, la contusión y la grieta de la cortical lejana no las
ve ninguna técnica en los dos cuerpos.

**Aviso sobre la precisión.** Los intervalos son de ±0.1-0.25. Un «1.00» significa «separó las 9 fracturas de las
18 sanas», y detectar 9 de 9 es compatible con una sensibilidad real de sólo el 66 % (límite inferior del 95 %).
Valen las tendencias que se repiten en los dos cuerpos y que la física explica (resolución, lóbulos, ganancia de
ruido), no las diferencias entre dos casillas vecinas.

## Resultados

Tablas completas: [estudio_emisores_receptores_tablas.md](estudio_emisores_receptores_tablas.md).

### 1. Calidad de imagen: qué compra cada canal

Dispersor puntual en agua a 6 mm, 3 MHz (λ = 0.5 mm). Ganancia de SNR respecto a un elemento que
emite y recibe.

![Resolución, lóbulos y ganancia de SNR](img/estudio_resolucion.png)

| Configuración | Disparos | Canales rx | FWHM lateral (mm) | Lóbulo máx. (dB) | Ganancia SNR (dB) |
|---|---|---|---|---|---|
| 1 emisor-receptor quieto (1×1) | 1 | 1 | sin resolución | −1 | 0.0 |
| Monoestático λ/2 movido, líneas A apiladas | 32 | 1 | 2.65 | 0 | −0.5 |
| Monoestático λ/2 movido, SAFT | 32 | 1 | 0.25 | −25 | 12.9 |
| Ídem con error de posición σ = 0.1 mm | 32 | 1 | 0.32 | −19 | 10.3 |
| Monoestático de 1 mm movido, SAFT | 29 | 1 | 0.61 | −23 | 32.0 |
| 1 emisor + 8 receptores (dispersa) | 1 | 8 | 0.44 | −13 | 8.1 |
| 8 emisores + 1 receptor (dispersa) | 8 | 1 | 0.41 | −12 | 6.9 |
| 1 emisor + 32 receptores | 1 | 32 | 0.47 | −16 | 14.4 |
| Onda plana, 1 ángulo (32 emiten a la vez) | 1 | 32 | 0.48 | −17 | 27.7 |
| Onda plana, 7 ángulos | 7 | 32 | 0.45 | −22 | 36.6 |
| Dispersa 2×2 | 2 | 2 | 0.18 | −3 | 2.3 |
| Dispersa 4×4 | 4 | 4 | 0.27 | −11 | 9.1 |
| Dispersa 8×8 | 8 | 8 | 0.30 | −18 | 15.6 |
| Dispersa 16×16 | 16 | 16 | 0.32 | −26 | 21.5 |
| Compacta 4×4 movida | 4 por posición | 4 | 2.25 | −44 | 10.6 |
| Compacta 8×8 movida | 8 por posición | 8 | 1.16 | −36 | 16.3 |
| Compacta 16×16 movida | 16 por posición | 16 | 0.62 | −30 | 22.0 |
| STA completa 32×32 | 32 | 32 | 0.34 | −30 | 27.9 |

Lectura:

- **La resolución la da la apertura, no el número de elementos.** Dos elementos en los extremos de
  8.2 mm ya dan 0.18 mm, pero con lóbulos de −3 dB: la imagen es una rejilla de fantasmas. Los elementos
  intermedios no afinan el punto; bajan los lóbulos (−11 dB con 4×4, −18 con 8×8, −26 con 16×16).
- **La sonda compacta (pocos elementos juntos) hace lo contrario:** lóbulos limpios (−30 a −44 dB) y
  mala resolución (2.3 mm con 4, 1.2 mm con 8), porque su apertura es pequeña.
- **Emisores y receptores son intercambiables para la imagen** (1×8 y 8×1: 0.44 y 0.41 mm, 8.1 y
  6.9 dB), como exige la reciprocidad. La diferencia es de coste: un receptor más es un canal de
  electrónica; un emisor más disparado por separado es un disparo más (tiempo), no un canal.
- **La ganancia de ruido sigue al producto N_tx × N_rx** (8×8: 15.6 dB; 32×32: 27.9 dB) cuando los
  emisores disparan de uno en uno. Disparando los 32 a la vez, un solo disparo da 27.7 dB.
- **Un transductor grande gana ruido gratis:** el de 1 mm (cuatro elementos λ/2 soldados) da 32 dB con
  un solo canal, a costa de resolución (0.61 mm) y de tener que moverlo conociendo su posición.

### 2. Detección de la fractura desplazada frente a N_tx × N_rx

Estadística: escalón de la línea cortical. Disposición dispersa (misma apertura de 8.2 mm).

![AUC N_tx × N_rx](img/estudio_auc_mapa.png)

Cuerpo normal, SNR 20 dB por canal (9 fracturas frente a 18 sanas; filas N_tx, columnas N_rx):

| N_tx \ N_rx | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| 1 | 0.37 | 0.45 | 0.43 | 0.60 | 0.68 | 0.76 |
| 2 | 0.46 | 0.62 | 0.53 | 0.69 | 0.72 | 0.81 |
| 4 | 0.53 | 0.59 | 0.39 | 0.73 | 0.83 | 0.91 |
| 8 | 0.47 | 0.58 | 0.67 | 0.72 | 0.91 | 0.95 |
| 16 | 0.68 | 0.75 | 0.83 | 0.94 | 0.95 | 0.91 |
| 32 | 0.70 | 0.75 | 0.88 | 0.90 | 0.91 | 0.90 |

- El AUC crece hacia la esquina de muchos emisores y muchos receptores, de forma aproximadamente
  simétrica, y lo que manda es el producto N_tx·N_rx:

  | N_tx·N_rx | Normal | Obeso |
  |---|---|---|
  | 8 o menos | 0.37-0.62 | 0.48-0.66 |
  | 64 | 0.72-0.83 | 0.94-0.98 |
  | 128 o más | 0.88-0.95 | 0.96-1.00 |

  Entre medias (16-32) depende del reparto: 0.39-0.76 y 0.54-0.96. La casilla 4×4 sigue siendo mala con la
  muestra ampliada (0.39 y 0.54).
- **En el cuerpo normal no se escapan fracturas: sobran alarmas.** Con 16×16, 32×32 y onda plana, las 9
  fracturas dan un escalón mayor de 0.6 mm, pero también lo dan de 3 a 6 de las 18 piernas sanas, con ruido o sin
  él. En las que se han mirado una a una, la línea que sigue el algoritmo salta al eco de la fascia superficial,
  1.4-2 mm por encima del hueso, en las columnas donde el eco cortical se apaga. En el cuerpo obeso esa fascia queda
  a más de 4 mm, fuera de la ventana de ±2.5 mm en que se busca la línea, y no hay falsas alarmas (0 de 18, salvo 3
  con la onda plana de 3 ángulos). No es falta de canales, sino de cómo se sigue la línea: exigir continuidad
  quizá lo arregle. No se probó, porque ajustar la estadística después de ver qué piernas fallan inflaría el AUC.
- **A 0 dB por canal sólo sobrevive la esquina, y sólo en el cuerpo normal:** 32×32 da 0.91; 16×32,
  0.80, y 32×16, 0.76; todo lo demás queda entre 0.34 y 0.64 sin orden. En el obeso, 32×32 da 0.66 y no
  se distingue del resto.

### 3. Configuraciones de aparato

AUC de la fractura desplazada (escalón) a 40 / 20 / 0 dB de SNR por canal. Entre corchetes, el IC 95 %
a 20 dB.

| Configuración | Disparos | Canales rx | Normal 40 / 20 / 0 dB | Obeso 40 / 20 / 0 dB |
|---|---|---|---|---|
| A-scan fijo (λ/2 o 1 mm) | 1 | 1 | 0.50 / 0.50 / 0.50 (sin imagen no hay escalón) | 0.50 / 0.50 / 0.50 |
| Monoestático λ/2 movido, sin SAFT | 32 | 1 | 0.55 / 0.62 [0.44-0.79] / 0.52 | 0.55 / 0.54 [0.32-0.75] / 0.40 |
| Monoestático λ/2 movido, SAFT | 32 | 1 | 0.84 / 0.83 [0.68-0.96] / 0.48 | 0.91 / 0.89 [0.79-0.96] / 0.58 |
| Ídem, posición con error σ = 0.1 mm | 32 | 1 | 0.82 / 0.76 [0.62-0.88] / 0.54 | 0.92 / 0.87 [0.74-0.96] / 0.46 |
| Monoestático 1 mm movido, sin SAFT | 29 | 1 | 0.77 / 0.75 [0.56-0.92] / 0.69 | 0.41 / 0.41 [0.18-0.66] / 0.49 |
| Monoestático 1 mm movido, SAFT | 29 | 1 | 1.00 / 1.00 / 0.98 | 1.00 / 1.00 / 0.98 |
| 1 emisor + 32 receptores | 1 | 32 | 0.67 / 0.76 [0.59-0.90] / 0.41 | 0.66 / 0.73 [0.58-0.89] / 0.51 |
| 32 emisores (uno a uno) + 1 receptor | 32 | 1 | 0.69 / 0.70 [0.51-0.87] / 0.45 | 0.74 / 0.74 [0.57-0.89] / 0.65 |
| Onda plana, 1 ángulo | 1 | 32 | 0.86 / 0.85 [0.69-0.97] / 0.80 | 1.00 / 1.00 / 1.00 |
| Onda plana, 3 ángulos | 3 | 32 | 0.86 / 0.85 [0.69-0.97] / 0.79 | 0.84 / 0.86 [0.71-1.00] / 0.81 |
| Onda plana, 7 ángulos | 7 | 32 | 0.85 / 0.85 [0.69-0.97] / 0.83 | 1.00 / 1.00 / 1.00 |
| STA dispersa 4×4 | 4 | 4 | 0.44 / 0.39 [0.16-0.63] / 0.49 | 0.63 / 0.54 [0.33-0.74] / 0.44 |
| STA dispersa 8×8 | 8 | 8 | 0.70 / 0.72 [0.53-0.87] / 0.48 | 0.93 / 0.94 [0.87-0.99] / 0.53 |
| STA compacta 8×8 movida | 8 por pos. | 8 | 0.90 / 0.89 [0.74-0.99] / 0.67 | 0.39 / 0.40 [0.18-0.65] / 0.43 |
| STA compacta 16×16 movida | 16 por pos. | 16 | 0.92 / 0.92 [0.81-1.00] / 0.74 | 0.88 / 0.88 [0.71-1.00] / 0.57 |
| STA completa 32×32 | 32 | 32 | 0.85 / 0.90 [0.76-1.00] / 0.91 | 1.00 / 0.98 [0.94-1.00] / 0.66 |
| STA completa 32×32 + factor de coherencia | 32 | 32 | 0.78 / 0.80 [0.64-0.94] / 0.81 | 0.83 / 0.81 [0.62-0.98] / 0.60 |

![Imágenes de ejemplo](img/estudio_imagenes.png)

![AUC frente al ruido](img/estudio_ruido.png)

- **Sin imagen no se ve.** El A-scan fijo (0.50) y las líneas A apiladas sin procesar (0.41-0.77) no detectan de
  forma fiable.
- **Con electrónica buena (≥ 20 dB) sólo una configuración separa todas las piernas en los dos cuerpos: el
  transductor de 1 mm movido con SAFT.** En su imagen, más borrosa, la línea no salta a la fascia (0 falsas
  alarmas de 18). Detrás van la onda plana (0.84-1.00), la sonda completa 32×32 (0.85-1.00), la compacta de 16×16
  (0.88-0.92) y el transductor λ/2 con SAFT (0.83-0.91). La dispersa de 8×8 se queda en 0.70-0.72 en el normal.
- **Con electrónica mala (0 dB) sólo quedan los que suman mucha energía:** el transductor de 1 mm con SAFT (0.98),
  la onda plana (0.79-0.83 en el normal, 0.81-1.00 en el obeso) y, sólo en el cuerpo normal, 32×32 (0.91; en el
  obeso, 0.66). El transductor λ/2 con SAFT, 1×32, 8×8 y 4×4 caen al azar.
- **Más ángulos de onda plana no mejoran la detección** (0.85 con 1, 3 y 7 en el normal), aunque sí la ganancia de
  ruido y los lóbulos (sección 1).
- **El factor de coherencia no ayuda** (32×32: entre 0.06 y 0.17 peor en todos los casos): se deja fuera.
- **La sonda compacta de 8×8 falla en el cuerpo obeso (0.40, frente a 0.89 en el normal)**: el hueso está más hondo
  y su apertura de 2 mm no lo resuelve. Con 16×16 (4 mm) aguanta en los dos (0.92 y 0.88).
- **El resultado del transductor de 1 mm con SAFT supone conocer su posición en cada disparo.** El error
  de posición sólo se simuló para el de λ/2 (σ = 0.1 mm: 0.76-0.87 a 20 dB, frente a 0.83-0.89 sin error); con un
  error de milímetros, como el de una mano sin seguimiento, el SAFT no enfoca y este resultado no vale.

### 4. Por qué: cambio que produce la lesión frente al que produce el ruido

Lesión central del cuerpo normal frente a la misma pierna sin lesión. D = cambio de la imagen en la
zona de la lesión menos el que produce el ruido (dB); D > 0 significa que la lesión cambia la imagen
más que el ruido. Columnas: D a 20 dB / D a 0 dB.

| Configuración | Desplazada | Fisura superficial | Intracortical | Estrés endóstica | Contusión |
|---|---|---|---|---|---|
| Monoestático λ/2, sin SAFT | +3.4 / −17.9 | −1.9 / −23.6 | −11.8 / −34.1 | −26.7 / −47.6 | −21.8 / −43.3 |
| Monoestático λ/2, SAFT | +2.7 / −18.6 | −0.3 / −22.2 | −8.3 / −30.5 | −25.0 / −45.8 | −21.0 / −42.6 |
| 1 emisor + 32 receptores | +8.3 / −12.8 | +2.6 / −18.7 | −8.3 / −29.9 | −22.7 / −43.5 | −20.7 / −42.3 |
| STA dispersa 4×4 | +4.2 / −17.0 | +0.2 / −21.2 | −14.5 / −36.7 | −30.0 / −50.7 | −23.2 / −44.5 |
| STA compacta 8×8 movida | +18.3 / −2.9 | +8.1 / −12.5 | −1.5 / −23.5 | −14.0 / −34.8 | −10.1 / −32.0 |
| STA completa 32×32 | +20.7 / −0.3 | +13.8 / −6.8 | +1.2 / −20.9 | −15.0 / −35.9 | −10.6 / −32.4 |
| Onda plana, 1 ángulo | +27.0 / +5.8 | +18.2 / −1.7 | +9.8 / −10.8 | −0.6 / −21.9 | +2.3 / −19.1 |
| Onda plana, 7 ángulos | +35.2 / +14.2 | +26.3 / +6.3 | +16.2 / −4.1 | +3.2 / −18.3 | +5.5 / −15.7 |

- El cambio que produce la lesión es casi el mismo con cualquier configuración (desplazada ≈ 0 dB,
  fisura ≈ −15 dB, internas −10 a −20 dB respecto a la imagen). **Lo que cambia entre configuraciones es
  cuánto ruido hay debajo**, es decir, la energía emitida y el número de señales que se suman.
- La onda plana gana 19 dB a «1 emisor + 32 receptores» con el mismo disparo y los mismos canales: la
  única diferencia es que emiten los 32 elementos en vez de uno.
- Las lesiones internas y la contusión producen un cambio 10-20 dB menor que la imagen: aunque el ruido
  no las tape (onda plana de 7 ángulos a 20 dB), quedan por debajo de la variación entre personas. Por
  eso su AUC ronda 0.5 y no mejora con los canales.

### 5. Lesiones sutiles a 3 MHz

AUC a 20 dB por canal, cuerpo normal / obeso:

| Configuración | Fisura (escalón) | Internas (exceso local bajo la cortical) | Contusión (energía bajo la cortical) |
|---|---|---|---|
| Monoestático 1 mm, SAFT | 0.65 / 0.57 | 0.61 / 0.48 | 0.42 / 0.67 |
| Onda plana, 1 ángulo | 0.52 / 0.52 | 0.59 / 0.45 | 0.45 / 0.52 |
| Onda plana, 7 ángulos | 0.55 / 0.54 | 0.60 / 0.54 | 0.55 / 0.66 |
| STA dispersa 8×8 | 0.59 / 0.51 | 0.54 / 0.36 | 0.55 / 0.64 |
| STA completa 32×32 | 0.60 / 0.68 | 0.57 / 0.37 | 0.50 / 0.73 |

Todo ronda el azar: de las 30 casillas, sólo una (contusión con 32×32 en el obeso, 0.73 [0.52-0.91]) tiene el
intervalo entero por encima de 0.5, y no se repite en el cuerpo normal (0.50). Con 30 casillas, una así es lo que
se espera por casualidad. Es coherente con el ejemplo 11: a 3 MHz en reflexión estas lesiones no se ven.

### 6. Baja frecuencia sin imagen

![Baja frecuencia](img/estudio_baja_frecuencia.png)

**Transmisión axial (AT)**, estadística *tiempo* (retraso del primer arribo por el hueso). AUC de las
fracturas superficiales (desplazada + fisura; 18 frente a 18 en el cuerpo normal):

| Configuración | Emisores | Receptores | 0.5 MHz, 40 dB | 0.5 MHz, 20 dB | 1 MHz, 40 dB | 1 MHz, 20 dB |
|---|---|---|---|---|---|---|
| Unidireccional | 1 | 1 | 0.79 [0.65-0.90] | 0.49 [0.43-0.55] | 0.87 [0.79-0.94] | 0.53 [0.45-0.62] |
| Unidireccional | 1 | 2 | 0.69 [0.53-0.84] | 0.53 [0.42-0.64] | 0.54 [0.35-0.73] | 0.66 [0.50-0.80] |
| Unidireccional | 1 | 4 | 0.64 [0.47-0.80] | 0.52 [0.39-0.63] | 0.71 [0.53-0.86] | 0.66 [0.50-0.80] |
| Unidireccional | 1 | 8 | 0.73 [0.56-0.87] | 0.64 [0.50-0.78] | 0.75 [0.59-0.89] | 0.77 [0.62-0.88] |
| Unidireccional | 1 | 17 | 0.72 [0.55-0.87] | 0.68 [0.55-0.80] | 0.76 [0.59-0.90] | 0.73 [0.59-0.86] |
| Bidireccional | 2 | 2 | 0.88 [0.79-0.96] | 0.50 | 0.94 [0.88-0.98] | 0.49 [0.47-0.50] |
| Bidireccional | 2 | 4 | 0.83 [0.70-0.94] | 0.46 [0.35-0.57] | 0.81 [0.66-0.93] | 0.68 [0.55-0.81] |
| Bidireccional | 2 | 8 | 0.77 [0.61-0.91] | 0.35 [0.22-0.49] | 0.84 [0.71-0.95] | 0.78 [0.66-0.89] |
| Bidireccional | 2 | 16 | 0.84 [0.71-0.95] | 0.51 [0.37-0.66] | 0.85 [0.70-0.97] | 0.77 [0.64-0.89] |
| Bidireccional | 2 | 34 | 0.82 [0.66-0.94] | 0.68 [0.54-0.81] | 0.82 [0.67-0.94] | 0.86 [0.76-0.94] |

- **Con buena electrónica basta un receptor por emisor**, y añadir receptores no mejora: la mejor fila a 40 dB es
  la de 2 emisores + 2 receptores (0.88 y 0.94), por delante de las que apilan más.
- **Emitir desde los dos extremos ayuda** (0.79 → 0.88 a 0.5 MHz, 0.87 → 0.94 a 1 MHz): la media de los dos
  sentidos compensa la inclinación del hueso.
- **Con electrónica de 20 dB, un receptor por emisor no ve nada (0.49-0.53) y varios apilados sí:** a 1 MHz, 0.77
  con 1 emisor + 8 receptores, 0.78 con 2 + 8 y 0.86 con 2 + 34. A 0.5 MHz la recuperación es menor (0.68 con
  todos los receptores).
- **Lo que detecta es el retraso, no la velocidad.** La pendiente tiempo-distancia (la «velocidad del
  hueso» de los equipos de osteoporosis) da 0.55-0.69, y el salto entre receptores 0.39-0.64: una
  fractura situada entre el emisor y los receptores retrasa todas las llegadas por igual y no cambia la
  pendiente.
- Por lesión (1 emisor + 1 receptor, 40 dB, cuerpo normal): **desplazada 0.90 / 0.96** (0.5 / 1 MHz),
  fisura 0.68 / 0.79, grieta intracortical 0.64 / 0.66 (el intervalo incluye 0.5), contusión 0.54 / 0.41. La
  fractura por estrés queda por debajo de 0.5 en los dos cuerpos (0.27 / 0.34 y 0.36 / 0.22): la reacción endóstica
  engrosa la cortical y la señal llega antes, no después, así que buscar un retraso la confunde con una pierna sana.
- **En el cuerpo obeso no es fiable.** A 0.5 MHz el primer arribo no se mide en 2 de 18 piernas sanas y
  en 10 de 32 con lesión aun sin ruido, y al apilar 4 receptores o más no se mide casi nunca; casi todas las
  casillas son 0.50. A 1 MHz, 1 emisor + 1 receptor da 0.70 [0.54-0.85] a 40 dB (desplazada, 0.82 [0.68-0.94]), pero al
  apilar varios el AUC baja a 0.34-0.51: con 4, no se encuentra el primer arribo en 5 de 18 sanas y en 9 de 16
  fracturadas, y la convención «no medible = sano» lo cuenta al revés. La pérdida de señal podría ser en sí un
  indicio; no se ha usado como estadística porque se vio al mirar los resultados.

**Transmisión a través (TT, 0.5 MHz)**, AUC por lesión a 40 dB, cuerpo normal / obeso:

| Receptores | Desplazada | Fisura | Intracortical | Estrés endóstica | Contusión | Cortical lejana |
|---|---|---|---|---|---|---|
| 1 (10 mm) | 0.41 / 0.38 | 0.27 / 0.34 | 0.45 / 0.37 | 0.49 / 0.59 | 0.56 / 0.69 | 0.28 / 0.31 |
| 2 (diferencia entre los dos) | 0.74 / 0.94 | 0.49 / 0.49 | 0.48 / 0.54 | **0.84 / 1.00** | 0.65 / 0.68 | 0.54 / 0.61 |
| 4 | 0.62 / 0.64 | 0.54 / 0.55 | 0.48 / 0.36 | 0.72 / 0.74 | 0.53 / 0.43 | 0.48 / 0.46 |
| 8 | 0.67 / 0.63 | 0.49 / 0.57 | 0.51 / 0.35 | 0.76 / 0.79 | 0.50 / 0.55 | 0.48 / 0.42 |
| 25 | 0.80 / 0.74 | 0.41 / 0.56 | 0.74 / 0.55 | **0.83 / 0.90** | 0.48 / 0.49 | 0.59 / 0.70 |

- Un solo receptor no sirve (0.27-0.69): el tiempo de vuelo absoluto depende del grosor de la pierna.
- **Comparar un receptor con otro sí ve la fractura por estrés con reacción endóstica:** 0.84 [0.65-0.98] y 1.00 con
  2 receptores; 0.83 [0.71-0.94] y 0.90 [0.79-0.98] con 25. Es la misma señal que encontró el ejemplo 11 (el
  engrosamiento endóstico adelanta la onda) y la única lesión sutil que alguna técnica del estudio detecta en los
  dos cuerpos. También ve la desplazada (0.74 [0.53-0.91] y 0.94 [0.84-1.00] con 2).
- La fisura, la grieta intracortical, la contusión y la cortical lejana no se detectan en los dos cuerpos con
  ningún número de receptores.
- **Necesita electrónica buena:** a 20 dB todo cae al azar (2 receptores: 0.35-0.58).
- Necesita acceso a los dos lados del miembro.

### 7. Emisores frente a receptores

| Qué se añade | Qué mejora | Qué cuesta |
|---|---|---|
| Un receptor más | Ruido (√N), lóbulos si amplía o rellena la apertura | Un canal analógico y de conversión |
| Un emisor más disparado por separado | Lo mismo que un receptor (reciprocidad) | Un disparo más (tiempo); el pulsador se puede multiplexar |
| Los emisores disparando a la vez | Energía emitida: +27.7 dB con 32, en un disparo | Un pulsador por elemento (barato frente a un canal de recepción) |
| Un elemento más grande | Ruido (el de 1 mm: +19 a +23 dB frente al λ/2) | Resolución y directividad; hay que moverlo |
| Apertura más ancha | Resolución | Tamaño de la sonda y contacto con la piel |

## Arquitecturas recomendadas

Ordenadas por coste. Las tres se apoyan en tendencias del estudio, no en cifras de sensibilidad.

| | Mínima: cribado sin imagen | Intermedia: imagen con pocos canales | Completa |
|---|---|---|---|
| Qué es | Transmisión axial a 1 MHz: 2 emisores en los extremos y 2-8 receptores o más entre ellos, en una regleta de ~110 mm | Sonda de 3 MHz y 8 mm con todos los elementos emitiendo a la vez (onda plana, 1-3 ángulos) y 16 canales de recepción | Sonda de 32 elementos a 3 MHz con onda plana de 1-7 ángulos, más la regleta axial de 1 MHz |
| Canales de recepción | 2 si la electrónica da 40 dB; 8 o más si da 20 dB | 16 | 32 + 8 |
| Qué detecta en el estudio | Fracturas que abren la cortical cercana, cuerpo normal: 0.94 (2 receptores, 40 dB) y 0.78-0.86 (8-34, 20 dB) | Fractura desplazada a 20 dB o mejor: 0.95-0.98 con 16×16; onda plana 0.85-1.00 | Lo anterior, y aguanta electrónica de 0 dB (0.79-1.00) |
| Qué no | Cuerpo obeso; grieta intracortical; estrés endóstica; contusión; cortical lejana | Lesiones sutiles; con 8×8 o menos, poco fiable en el cuerpo normal | Lesiones sutiles |
| Resultado | Un número (retraso), sin imagen | Imagen con lóbulos moderados | Imagen limpia |

- **La intermedia no se simuló tal cual.** El estudio tiene la onda plana con 32 receptores y la STA
  de 16×16 con emisores uno a uno; «onda plana con 16 receptores» es la combinación que
  sugieren las secciones 1 y 4 (la energía viene de emitir todos a la vez; los lóbulos, de tener
  receptores repartidos), pero su AUC no está medido.
- **Alternativa de un solo canal:** un transductor de 1 mm con codificador de posición y SAFT dio 0.98-1.00
  en los dos cuerpos y con cualquier ruido, el mejor resultado del estudio, con una resolución de 0.61 mm. Depende
  por completo de conocer la posición con precisión mucho mejor que λ = 0.5 mm, y eso no se probó para este
  transductor.
- **Para la fractura por estrés**, la única señal del estudio es la transmisión a través a 0.5 MHz con
  2 receptores (0.84 y 1.00), que exige abrazar el miembro y electrónica de 40 dB.

## Qué cambió al ampliar la muestra

La primera versión del estudio tenía 6 piernas sanas y 3 (normal) o 2 (obeso) de cada lesión. Con 18 y 9 u 8,
lo que se sostenía sólo en unas pocas piernas se ha movido:

| Afirmación de la primera versión | Antes | Ahora |
|---|---|---|
| Una sonda dispersa de 8×8 ya detecta la desplazada (normal, 20 dB) | 0.96 | 0.72 [0.53-0.87]: hacen falta 8×16 o más |
| La transmisión axial ve la grieta intracortical (normal, 0.5 / 1 MHz) | 0.94 / 0.85 | 0.64 / 0.66, no se distingue del azar |
| La transmisión a través con 2 receptores da algún indicio en todas las lesiones | 0.67-0.81 por grupos | Sólo estrés (0.84 / 1.00) y desplazada (0.74 / 0.94) |
| Onda plana a 20 dB en el cuerpo normal | 0.94-1.00 | 0.85, por falsas alarmas en piernas sanas |
| La sonda compacta de 8×8 va peor en el obeso | 0.83 | 0.40 |

Se mantienen: el A-scan fijo no sirve, el AUC crece con N_tx × N_rx, la onda plana y el transductor de 1 mm con SAFT
son los que aguantan el ruido, más receptores en transmisión axial sólo dan robustez, la axial falla en el
cuerpo obeso y las lesiones sutiles no se ven a 3 MHz.

## Límites

- **Muestra modesta:** 18 sanas frente a 8-9 de cada lesión por cuerpo; 12 metáfisis sanas frente a 8-9
  contusiones. Intervalos de ±0.1-0.25. No hay corrección por comparaciones múltiples: entre cientos de
  casillas, algunas son altas por azar.
- **Estadísticas elegidas a mano** (escalón, caída, energía bajo la cortical, retraso). Un lector humano
  o un clasificador entrenado podría hacerlo mejor o peor. La *caída* del eco cortical, asignada de
  antemano a las fracturas superficiales, sirve de poco: su mediana es 0.62 (normal) y 0.53 (obeso), y su mejor
  valor (λ/2 con SAFT y 8×8 en el normal, 0.76-0.77) no se repite en el obeso (0.55-0.57). Los
  mapas muestran el *escalón*, también asignado de antemano. El *tiempo* apilado de la transmisión axial
  se añadió a posteriori (ver el método).
- **El AUC se calcula dentro de cada tipo de cuerpo.** Un aparato real no sabe si el paciente es obeso;
  mezclar cuerpos empeoraría las estadísticas que dependen del grosor del tejido.
- **2D:** sin elevación, sin la curvatura del hueso, sin la pérdida de energía fuera del plano. Las
  ganancias de ruido y los lóbulos de una sonda real 1D con lente serán distintos.
- **Sin movimiento de la mano, sin variación del acoplamiento, sin burbujas en el gel.** El único error
  de posición simulado es σ = 0.1 mm en el monoestático λ/2 con SAFT.
- **Una sola anatomía** (tibia, corte longitudinal) y fracturas idealizadas del ejemplo 11.
- **El ruido es sólo electrónico, gaussiano y blanco en la banda.** No hay interferencias, ni
  cuantización, ni diafonía entre canales. Los niveles (40, 20, 0 dB) se refieren al eco cortical de un
  elemento λ/2 en la pierna de referencia; no se han derivado de un transductor y un amplificador
  concretos.
- **Sin validación con pacientes ni con maniquíes físicos.** Sirve para orientar el diseño, no para
  declarar sensibilidad o especificidad.

## Método

### Fantomas y tarea de detección

Corte longitudinal 2D de la tibia (`longitudinal_limb(..., realism="realista")`: porosidad cortical,
rugosidad multiescala, fascias). Cada pierna es una anatomía distinta (`random_limb_spec`): grosores de
piel, grasa, cortical y médula ±10 %, inclinación del hueso ~N(0°, 2°), y semilla propia de rugosidad y
microestructura. Dos tipos de cuerpo (normal y obeso: grasa ×3).

- **Negativos**: 18 tibias diafisarias sanas y 12 metáfisis sanas por cuerpo.
- **Positivos**: las lesiones del ejemplo 11 (`CASES`), cada una en 9 anatomías distintas (8 en el obeso)
  repartidas entre las posiciones de abajo:
  fractura desplazada 1 mm (control), fisura superficial, grieta intracortical, fractura por estrés con
  reacción endóstica, grieta de la cortical lejana y contusión ósea (en la metáfisis). Posiciones a 3 MHz:
  x = −2, 0, +2 mm (obeso: −2, +2); a baja frecuencia: −6, 0, +6 mm (obeso: −6, +6).
- Grupos para el AUC: **superficial** = desplazada + fisura (abren la cortical que mira a la sonda),
  **interna** = intracortical + estrés endóstica, **contusión** (frente a las metáfisis sanas),
  **lejana** (sólo transmisión a través).

Tamaño de muestra por cuerpo y grupo: normal 18 positivos (grupos de dos lesiones) o 9 (una lesión)
frente a 18 negativos (12 en la contusión); obeso 16 u 8 frente a 18 (12). Con 18 frente a 18, sólo los AUC por
encima de ~0.67 tienen el IC entero por encima de 0.5; con 9 frente a 18, por encima de ~0.73. **Las diferencias
entre configuraciones menores de ~0.15-0.2 no son concluyentes con esta muestra.**

### 3 MHz: captura de matriz completa

Sonda de 32 elementos a λ/2 (0.257 mm, apertura 8.2 mm, anchura de elemento 0.85·paso) en el gel sobre
la cara anterior, malla de 60 µm (λ/8 en la grasa), dominio de 15 mm de ancho hasta 6 mm bajo el
endostio cercano (8 mm en la metáfisis). Una simulación FDTD por elemento emisor (32 por fantoma, ~2 min
de núcleo cada FMC en el cuerpo normal, ~4 en el obeso). De cada FMC se reconstruyen, sin volver a
simular:

| Familia | Qué es | Disparos | Canales rx |
|---|---|---|---|
| Dispersa N_tx × N_rx | elementos repartidos por toda la apertura (N ∈ 1, 2, 4, 8, 16, 32): misma apertura, menos elementos | N_tx | N_rx |
| Compacta N_tx × N_rx | bloque contiguo de max(N_tx, N_rx) elementos (sonda pequeña) desplazado medio bloque cada vez por la superficie; cada columna de la imagen sale de la posición más cercana | N_tx por posición | N_rx |
| Monoestático | un solo transductor emisor-receptor (λ/2, o 1 mm = 4 elementos sumados) movido a 32 (29) posiciones: líneas A apiladas, o SAFT (suma con retardos de todas las posiciones); SAFT con error de posición σ = 0.1 mm | 1 por posición | 1 |
| A-scan fijo | el transductor monoestático quieto en el centro (sin imagen) | 1 | 1 |
| Onda plana | los 32 elementos disparan a la vez con retardos (síntesis por linealidad: Σ S_i(t − τ_i)); 1, 3 (±12°) o 7 ángulos | 1-7 | 32 |
| STA completa | 32 × 32 | 32 | 32 |

Formación de haz: DAS a 1540 m/s con aceptación angular ±45° (F# = 0.5) y sin ventana, igual para todas
(F# = 1.5 para el elemento de 1 mm, por su directividad); factor de coherencia (CF) sobre los receptores.
La síntesis por linealidad está verificada: la onda plana sintetizada a partir de la FMC coincide con la
simulada directamente con un error relativo de 2·10⁻⁷ (0°) y 7·10⁻⁵ (12°), y la FMC es recíproca
(S_ij = S_ji) a 7·10⁻⁶ (`tests/test_fmc.py`).

### Ruido electrónico

Ruido gaussiano blanco filtrado a la banda (filtro gaussiano centrado en f0 con −6 dB en f0 ± f0/2),
de valor eficaz σ fijo por canal, añadido **a cada disparo físico**: a cada pareja emisor-receptor en
STA, a cada receptor y ángulo en onda plana (no a las 32 trazas que se suman para sintetizarla: eso
inflaría el ruido √32), a cada posición del monoestático. El nivel se define como SNR por canal =
amplitud de la envolvente del eco cortical en un disparo de un elemento λ/2 central, recibido por ese
mismo elemento, en la pierna sana de referencia del cuerpo normal, frente a σ: 40 dB (electrónica
buena), 20 dB y 0 dB (electrónica barata con un elemento pequeño). El mismo σ absoluto se aplica al
cuerpo obeso, donde el eco llega más débil. Tres realizaciones de ruido por fantoma (el *bootstrap*
remuestrea fantomas enteros, no realizaciones). A baja frecuencia la referencia es la amplitud del
primer arribo en el receptor central de la pierna sana de referencia (40 y 20 dB).

### Estadísticas de detección (sin verdad de terreno)

Ninguna usa la máscara de la lesión. Se calculan en |x| ≤ 3 mm y "mayor = más sospechoso":

- **caída**: se sigue la línea cortical (máximo de cada columna en ±2.5 mm de la profundidad mediana
  del eco más fuerte); caída = mediana de su amplitud menos su mínimo local (media de 3 columnas), dB.
- **escalón**: mayor salto de la profundidad de la línea entre las medianas de 1 mm a cada lado, tras
  quitar la recta de Theil-Sen (la inclinación del hueso).
- **sub. local**: exceso local de energía de 0.75 a 4 mm bajo la línea (relativa a la cortical) frente
  a su mediana.
- **sub. global**: mediana de esa energía relativa (sólo comparable entre personas).
- A-scan fijo: −amplitud del eco más fuerte (caída) y energía bajo él (sub. global).
- Transmisión axial (AT): tiempo del primer arribo (FAS) por umbral (25 % del máximo antes de la onda
  directa y ≥ 4σ; el pulso debe caber 1.5 periodos antes de la onda directa, como en el ejemplo 11).
  - **tiempo** (la estadística principal): con 1 receptor, su tiempo de vuelo; con varios, el primer
    arribo de sus señales **apiladas** (cada traza se retrasa para alinear una onda de velocidad
    aparente c y se promedian; c se elige entre 2400 y 4200 m/s por la mayor amplitud), referido al
    receptor más lejano. El ruido independiente de n canales baja √n: es lo que un equipo con varios
    receptores gana frente a uno solo.
  - **lentitud** (pendiente tiempo-distancia por regresión, inversa de la velocidad aparente),
    **salto** (mayor salto de los residuos, ≥ 4 receptores) y **atenuación** (pendiente de la amplitud).
  - Bidireccional = media de los dos emisores (compensa la inclinación del hueso).
  - La estadística *tiempo* apilada se añadió **después** de ver los primeros resultados (la pendiente
    no ve una fractura situada entre el emisor y los receptores, porque sólo retrasa todas las llegadas
    por igual). No se ajustó con las etiquetas, pero es una elección a posteriori y hay que leerla así.
- Transmisión a través (TT): con 1 receptor (10 mm), el adelanto del primer arribo y la pérdida de
  energía; con 2, su diferencia; con ≥ 4, la mayor desviación del tiempo de vuelo respecto a una recta a
  lo largo del hueso (anomalía local, independiente del grosor total; hacen falta al menos 3 llegadas medidas).

Las estadísticas de caída/escalón se asignan de antemano a las lesiones superficiales y las
subcorticales a las internas y la contusión; las tablas completas tienen las cuatro.

AUC de Mann-Whitney sobre todas las parejas (positivo, negativo) y realizaciones de ruido; IC 95 % por
*bootstrap* de fantomas (2000 remuestreos, percentiles). Con separación perfecta el *bootstrap* da
[1.00-1.00], que es optimista: separar 9 de 18 por azar es muy improbable (1 entre 4.7 millones), pero detectar 9 de
9 fracturas sólo garantiza una sensibilidad mayor del 66 % (límite inferior de Clopper-Pearson al 95 %; con 8 de 8,
del 63 %).

Métricas con verdad de terreno, para explicar el porqué: resolución lateral (FWHM a −6 dB), lóbulo
secundario máximo y ganancia de SNR de cada configuración sobre un dispersor puntual en agua a 6 mm;
y, para la lesión central de cada tipo en el cuerpo normal, el cambio de la imagen en la región de la
lesión respecto a la misma pierna sin lesión (gemela), y D_ruido = ese cambio − el que produce el ruido.

### Baja frecuencia

- **AT** a 0.5 y 1 MHz: emisor de λ/2 sobre la piel en x = −45 mm y otro en +45 mm (dos simulaciones),
  41 receptores cada 1 mm en ±20 mm (distancias 25-65 mm). A menos de ~49 mm del emisor el FAS no se
  separa de la onda directa por la piel (medido: detectable en el 0-70 % de las piernas a 25-41 mm y en
  el 100 % desde 49 mm a 0.5 MHz), así que cada emisor usa sus 17 receptores lejanos (49-65 mm): de
  ellos se toman 1 (el más lejano), 2, 4, 8 o 17 repartidos. Unidireccional = 1 emisor + n receptores;
  bidireccional = 2 emisores + 2n receptores (cada emisor con los n lejanos a él).
- **TT** a 0.5 MHz: línea emisora de ~25 mm (como el ejemplo 11) en la cara anterior y 25 receptores
  puntuales cada 1 mm en ±12 mm bajo la piel posterior; receptores de 10 mm (1), 12 (2), 6 (4), 3 (8)
  o 1 mm (25).
