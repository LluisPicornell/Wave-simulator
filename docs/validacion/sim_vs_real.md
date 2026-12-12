# Simulación frente a ecografía real de hueso

Cuánto se parecen las ecografías del dataset (`wavesim/datasets`) a ecografías reales de hueso largo, medido con
estadísticas de imagen objetivas e iguales para las dos fuentes (`wavesim/datasets/realism_metrics.py`,
`benchmarks/sim_vs_real.py`). No hay imágenes clínicas del usuario todavía: la referencia real son imágenes abiertas
de cadáver adulto, **sin fracturas y sin niños**. Mide la distancia de aspecto general (speckle, eco óseo, sombra,
brillo), no la de las fracturas.

## Datos reales

| | |
|---|---|
| Fuente | **UltraBones100k**: Wu L., Cavalcanti N. A., Seibold M., Loggia G., Reissner L., Hein J., Beeler S., Viehöfer A., Wirth S., Calvet L., Fürnstahl P. *UltraBones100k: A reliable automated labeling method and large-scale dataset for ultrasound-based bone surface extraction.* Computers in Biology and Medicine 194 (2025) 110435, doi:10.1016/j.compbiomed.2025.110435 (arXiv:2502.03783). Repositorio https://github.com/luohwu/UltraBones100k |
| Licencia | CC BY 4.0 (`license.txt` y README del repositorio, **verificado**). Permite redistribuir con atribución; aun así aquí **sólo se guardan estadísticas** y un descargador que baja las imágenes del repositorio original. |
| Imágenes usadas | los 135 fotogramas de ejemplo del repositorio (`AI_ultrasound_segmentation/example_ultrasound_images`, PNG en gris de 8 bits, 118 de 950×811 y 17 de 884×829), ~10 por pierna de 14 piernas de cadáver (tibia, peroné y pie). Sin etiquetas en los ejemplos. |
| Píxel | 0.05392 mm (`scale_X`/`scale_Y` de `3D reconstruction/3D_reconstruction_from_US.py`, **verificado** en el código) y comprobado con la marca vertical del borde derecho: 93 px = 5.0 mm en los dos tamaños. 51 mm de ancho y 44 mm de profundidad. |
| Equipo y sonda | Aixplorer Ultimate (SuperSonic Imagine) con sonda lineal SL18-5: 256 elementos, 50 mm, banda 5-18 MHz. **Verificado** en el texto del artículo (arXiv:2502.03783v4, sección 2.1, que es la versión publicada; la v1 decía «4.0-15.0 MHz»). Con un cojín de gel (aiSon) entre la sonda y la piel: es la banda oscura de 1-3 mm con una línea clara debajo que se ve arriba en las reales. |
| Ajustes del ecógrafo | **Verificados** (tabla 1 del artículo, v3 y v4): preset «Orthopedics» retocado por el clínico; ganancia 48 %, profundidad máxima 5 cm, rango dinámico **62 dB**, imagen armónica desactivada, **SuperCompound activado** (composición espacial), Needle PLUS desactivado, *tissue tuner* 1540 m/s, foco a 2.5 cm, *sector size* «Large» y modo **Res** (de Res/Gen/Pen: el de mayor resolución, la parte alta de la banda). Los mismos para todo el dataset. La ficha de Hugging Face (`luohwu/UltraBones100k`, CC BY 4.0, leída en diciembre de 2026) no añade ajustes: describe ficheros y etiquetas. |
| No verificado | La frecuencia central del modo Res, la curva de gris, qué hace exactamente SuperCompound (número de ángulos, si incluye filtrado de speckle) y la TGC. El rango dinámico de 62 dB es el del equipo; su curva de gris no se conoce, así que las métricas en dB de las reales siguen siendo aproximadas. |

El dataset completo (~100 000 fotogramas, 42 GB, con máscaras de hueso derivadas de TAC) está en Hugging Face: la
ficha y la API se leen, pero los ZIP se sirven desde `us.aws.cdn.hf.co` (almacenamiento Xet), que el proxy de este
entorno bloquea, así que no se ha podido usar (ni siquiera leyendo sólo parte de un ZIP). El repositorio anuncia también **UltraBonesHip** (cadera de cadáver, en Hugging
Face; licencia CC BY-NC 4.0 según el `NOTICE.md` de `wujia-xyz/PFAD`, que la cita: no es libre para uso comercial),
igualmente inaccesible desde aquí.

**Otras fuentes buscadas (sin resultado utilizable).** En diciembre de 2026, con la API de búsqueda de GitHub
(«bone ultrasound dataset», «fracture ultrasound», «ultrasound fracture detection», «pediatric fracture ultrasound»,
«children fracture ultrasound», «buckle fracture», «wrist ultrasound», «distal radius ultrasound», «radius ultrasound
images», «forearm ultrasound dataset», «scaphoid ultrasound», «rib fracture ultrasound», «femur ultrasound», «tibia
ultrasound», «knee ultrasound dataset», «MSK ultrasound», «musculoskeletal ultrasound dataset», «bone surface
ultrasound», «ultrasound bone segmentation», «ultrasound bone shadow», «bone ultrasound images», «spine ultrasound
dataset») y listando el árbol de los candidatos con `git clone --filter=blob:none --no-checkout`:

- con imágenes de hueso pero **sin licencia** (todos los derechos reservados; no se usan): `adamsonr/ultrasound-bone-segmentation`
  (~200 PNG), `ardywibowo/BoneReconstruction` (TIFF y vídeos).
- con licencia abierta pero **sin ecografías reales**: `wujia-xyz/PFAD` (MIT; nubes de puntos derivadas de
  UltraBones100k), `antony-carrard/ultrasound-bone-segmentation` (BSD-3; sólo iconos), `luohwu/ComReg`,
  `philipfei/tactile-aware-3d-ultrasound-reconstruction`, `javadianf/Segmentation_Ultrasound`.
- sin datos: `XwK-P/MFG-CNN`, `prash-p/shadow-peak-us-bone-seg`, `Liuruhan/NHBS-Net`, `suni88/HongKong-PolyU-Ultrasound-spine-dataset`,
  `Viknesh-23/MSK-US-Research-Studio`, `GuiBerm/msk-ultrasound-cv`; el resto de resultados eran fetales, de mama o
  no eran ecografía.
- Hugging Face, arXiv, Zenodo, figshare, Mendeley Data, OSF, Kaggle, Dryad y PhysioNet: no accesibles desde este
  entorno (bloqueados por el proxy o sin resolución DNS), así que no se pudo buscar en ellos.

No hay, pues, ecografías abiertas de fracturas ni de muñeca pediátrica con las que comparar: sigue habiendo **una sola
fuente real**.

Descarga (sólo la carpeta de ejemplos, ~100 MB con el historial de git, medido; a `outputs/real_us/ultrabones100k`,
ignorado por git):

    python benchmarks/sim_vs_real.py --descargar

## Método

Todas las métricas se calculan sobre el gris mostrado `g ∈ [0, 1]` (lo que recibe una red) con el tamaño del píxel
en mm. Simuladas: `g = (dB + DR)/DR` con el rango dinámico sorteado de cada muestra (el mapa lineal de un escáner).
Reales: el PNG tal cual, sin las 20 columnas de la derecha (marca de escala).

- **Superficie ósea**: detector sin etiquetas de «pico con sombra» (`detect_bone_surface`): en cada columna, la fila
  que maximiza `g(z) − media(g[z+1 mm, z+6 mm])`, aceptada si el contraste pasa de 0.15, el pico está en el 10 % más
  brillante de la imagen y lo de debajo es menos de la mitad del pico; después, limpieza por continuidad lateral
  (tramos ≥ 2 mm). En las simuladas acierta la profundidad del fantoma con 0.16-0.20 mm de error mediano (n = 40); en
  las reales se revisó a ojo en 6 fotogramas (sigue la cortical y descarta casi todas las fascias). En las simuladas
  se repite todo con la **superficie conocida** del fantoma (máximo a ±1 mm de su profundidad) para ver si el
  detector sesga.
- **Speckle** (tejido entre la piel y 1 mm sobre el hueso, parches de 2 mm sin recorte): desviación del gris (no
  depende del DR), desviación del log en dB (5.57 dB en speckle de Rayleigh), SNR de la envolvente `10^(dB/20)` (1.91),
  m de Nakagami de la intensidad (1) y **asimetría del gris** (`speckle_gray_skew`; −1.14 en speckle sin suavizar, el
  log de una intensidad exponencial). La asimetría no depende ni del rango dinámico ni de la ganancia: separa un
  speckle promediado de uno visto con más rango dinámico, que también baja la desviación.
- **Grano**: FWHM de la autocovarianza de la envolvente en el parche, axial y lateral.
- **Hueso**: gris del pico, contraste frente a la mediana del tejido 1-5 mm por encima, espesor a −6 dB.
- **Sombra**: mediana 2-6 mm bajo la superficie menos la del tejido de encima; fracción en el negro (`g ≤ 0.02`).
- **Imagen**: momentos del gris, fracción en el negro y saturada, gris mediano del 10 % más profundo.
- **Distancia de Fréchet** entre gaussianas ajustadas a 12 métricas (estandarizadas con las reales), con su
  referencia: la misma distancia entre un subconjunto de reales del tamaño de las simuladas y el resto (mediana de 50
  sorteos). Depende de n (la referencia baja de ~4 con 12 a ~2 con 40): sólo se comparan cifras con el mismo n. Se da
  también **sin el grano** (10 métricas): el grano en mm lo fija sobre todo la frecuencia, y las reales (un solo
  equipo) lo tienen tan constante (axial 0.27-0.31 mm entre p10 y p90) que, estandarizado, domina la distancia.

**Simulaciones** (semilla 0, 2 procesos). La FDTD se hace una vez por anatomía: con `--raw` se guarda la IQ y su parte
de ruido (`iq_noise`), y `--reprocesar` rehace las imágenes con otros rangos del ecógrafo sorteando cada muestra con su
semilla (`reprocess_bmode`): con la misma semilla, la imagen es la que daría `generate_dataset` con esos rangos
(comprobado en un test y, sobre las 40 muestras, con diferencias < 1e-8 en las métricas). Así todos los conjuntos de
antebrazo comparten anatomías, frecuencia, ángulos y apertura, y sólo cambia el posprocesado.

- **A** — dataset por defecto, `--preset tibia` (ecógrafo aleatorio, `randomize=True`, 2.5-5 MHz, cuerpos y
  fracturas sorteados). La tabla da todavía las 16 imágenes de la versión anterior: el conjunto de 40 se interrumpió
  (4 hechas; la máquina compartida no daba para más) y se completa con la orden de abajo, que reanuda lo ya hecho. La
  tibia anteromedial tiene sólo piel y grasa sobre el hueso (4-8 mm): hay poco tejido homogéneo donde medir speckle.
- **B** — igual con `--preset antebrazo` (6 mm de músculo; hueso a ~12 mm, como la mediana real), 40 imágenes.
- **D** — B con la primera versión de `REAL_LIKE_RANGES` (`real_like_v1`: ganancia −14..0 dB, DR 50-75 dB,
  `noise_margin_db` −6..+6 dB, realce de bordes 0.1-0.4).
- **E** — B con la versión actual de `REAL_LIKE_RANGES` (D más speckle siempre suavizado, σ 1.5-2.5 px; realce de
  bordes en el 20 % de las imágenes; ganancia −20..−6 dB; curva γ 1.0-1.6).

Reproducir (antebrazo, ~2 h con 2 procesos en una máquina compartida):

    python benchmarks/sim_vs_real.py --generar 40 --workers 2 --preset antebrazo --calibrado --raw \
        --sim-dir outputs/sim_vs_real/antebrazo_raw            # FDTD una vez (D)
    python benchmarks/sim_vs_real.py --sim-dir outputs/sim_vs_real/antebrazo_raw --reprocesar defecto   # B
    python benchmarks/sim_vs_real.py --sim-dir outputs/sim_vs_real/antebrazo_raw --reprocesar real_like # E (figura)

(`--calibrado` usa hoy los rangos actuales; el conjunto guardado aquí se generó con los de `real_like_v1`, que es lo
mismo para la FDTD.)

## Resultados

Mediana [p10, p90] por imagen (`metricas_<nombre>.json`), 40 imágenes por conjunto. En gris salvo unidad; dB y λ de
las reales con DR = 60 dB y 10 MHz supuestos. La última fila de la tabla cuenta sólo las imágenes en las que el
detector encuentra hueso.

| Métrica | Real (n = 135) | A: tibia (n = 16, versión anterior) | B: antebrazo | D: `real_like_v1` | E: `REAL_LIKE_RANGES` |
|---|---|---|---|---|---|
| Desv. del gris en tejido blando (parches de 2 mm) | 0.0527 [0.0406, 0.0675] | 0.124 [0.0605, 0.196] | 0.114 [0.064, 0.149] | 0.111 [0.0697, 0.169] | 0.0716 [0.0467, 0.11] |
| Asimetría del gris en tejido blando (−1.14 sin suavizar) | 0.33 [0.216, 0.549] | — | -0.143 [-0.647, 0.129] | 0.00244 [-0.365, 0.259] | 0.183 [-0.0664, 0.368] |
| Desv. del log en tejido blando (dB) | 3.16 [2.43, 4.05] | 6.64 [3.44, 9.57] | 5.76 [3.6, 7.73] | 6.72 [4.55, 9.66] | 4.44 [2.95, 6.23] |
| SNR de la envolvente | 2.54 [1.78, 3.37] | 1.54 [0.75, 2.49] | 1.64 [1.11, 2.5] | 1.29 [0.851, 2.01] | 1.96 [1.42, 2.71] |
| m de Nakagami | 1.26 [0.588, 2.49] | 0.813 [0.19, 1.57] | 0.693 [0.29, 1.64] | 0.398 [0.245, 0.917] | 0.981 [0.593, 1.66] |
| Grano axial (FWHM) (mm) | 0.293 [0.269, 0.314] | 0.367 [0.235, 0.429] | 0.319 [0.238, 0.459] | 0.361 [0.257, 0.474] | 0.504 [0.438, 0.645] |
| Grano lateral (FWHM) (mm) | 0.637 [0.563, 0.741] | 1.08 [0.775, 1.82] | 0.857 [0.645, 1.19] | 1.19 [0.831, 1.55] | 1.28 [0.903, 1.57] |
| Grano axial (λ) | 1.9 [1.74, 2.04] | 0.814 [0.693, 1.18] | 0.754 [0.575, 1.09] | 0.804 [0.71, 1.08] | 1.26 [1.01, 1.49] |
| Grano lateral (λ) | 4.14 [3.66, 4.81] | 2.77 [1.46, 4.81] | 1.97 [1.46, 2.94] | 2.93 [2.06, 3.71] | 2.89 [2.26, 4.39] |
| Columnas con hueso detectado | 0.386 [0.218, 0.64] | 0.947 [0, 1] | 0.658 [0, 0.923] | 0.817 [0.35, 0.978] | 0.781 [0.328, 0.95] |
| Profundidad de la superficie (mm) | 12.4 [6.54, 20.9] | 4.7 [4.14, 7.81] | 12.1 [8.9, 21.2] | 11.6 [9.1, 21.3] | 11 [8.56, 19.9] |
| Contraste hueso − tejido (gris) | 0.439 [0.29, 0.606] | 0.41 [0.271, 0.569] | 0.54 [0.44, 0.652] | 0.482 [0.403, 0.554] | 0.413 [0.323, 0.474] |
| Contraste hueso − tejido (dB) | 26.4 [17.4, 36.4] | 19.6 [14.9, 27.8] | 27.8 [19.7, 34.9] | 28.9 [22.9, 34.1] | 24.4 [19.7, 29.2] |
| Espesor del eco cortical (−6 dB) (mm) | 0.515 [0.389, 0.717] | 0.453 [0.29, 0.57] | 0.41 [0.291, 0.547] | 0.418 [0.313, 0.556] | 0.626 [0.491, 0.85] |
| Espesor del eco cortical (λ) | 3.35 [2.53, 4.66] | 0.916 [0.758, 1.45] | 0.871 [0.752, 1.27] | 0.928 [0.77, 1.32] | 1.5 [1.27, 1.78] |
| Sombra − tejido (gris) | -0.184 [-0.293, -0.0247] | -0.233 [-0.384, -0.127] | -0.118 [-0.195, -0.0438] | -0.133 [-0.193, -0.0731] | -0.0932 [-0.176, -0.0542] |
| Sombra − tejido (dB) | -11.1 [-17.6, -1.48] | -12.7 [-21.4, -6.04] | -5.83 [-11, -2.07] | -7.8 [-12.8, -4.11] | -5.85 [-10.9, -2.95] |
| Sombra en el negro | 0.00436 [0, 0.182] | 0.0462 [0, 0.108] | 0.0274 [0, 0.105] | 0.127 [0, 0.322] | 0 [0, 0.458] |
| Gris del eco óseo | 0.776 [0.584, 0.902] | 1 [0.88, 1] | 0.971 [0.82, 1] | 0.771 [0.665, 0.916] | 0.626 [0.509, 0.766] |
| Gris del tejido sobre el hueso | 0.318 [0.147, 0.473] | 0.538 [0.407, 0.728] | 0.39 [0.266, 0.543] | 0.269 [0.173, 0.47] | 0.211 [0.121, 0.336] |
| Gris medio | 0.148 [0.0856, 0.249] | 0.379 [0.224, 0.476] | 0.45 [0.308, 0.573] | 0.301 [0.192, 0.444] | 0.233 [0.159, 0.322] |
| Desv. del gris | 0.162 [0.125, 0.201] | 0.204 [0.161, 0.259] | 0.213 [0.179, 0.247] | 0.21 [0.177, 0.234] | 0.177 [0.143, 0.216] |
| Asimetría del gris | 1.16 [0.565, 1.9] | 0.952 [0.308, 1.45] | 0.659 [0.164, 1.07] | 0.668 [0.361, 1.16] | 0.892 [0.567, 1.2] |
| Fracción de la imagen en el negro | 0.303 [0.0939, 0.517] | 0.031 [0, 0.121] | 0.0152 [0, 0.063] | 0.101 [0.00146, 0.225] | 0.0203 [0.000114, 0.245] |
| Fracción saturada | 0 [0, 0] | 0.0107 [0, 0.0428] | 0.0243 [0, 0.0757] | 0 [0, 0.000593] | 0 [0, 0] |
| Gris del 10 % más profundo | 0 [0, 0.0416] | 0.212 [0.104, 0.372] | 0.255 [0.141, 0.385] | 0.0631 [0, 0.167] | 0.0558 [0.00739, 0.0956] |
| Imágenes con hueso detectado | 134/135 | 13/16 | 31/40 | 39/40 | 40/40 |
| Distancia de Fréchet, 12 métricas (referencia real-real) | — | 74 (6.3), n = 16 | 28.8 (2.1) | 28.9 (1.9) | **17.8** (1.9) |
| Distancia de Fréchet sin el grano, 10 métricas (referencia) | — | — | 21.8 (1.8) | 20.0 (1.6) | **7.7** (1.5) |
| Las mismas, sólo las 28 anatomías no usadas para elegir E | — | — | 32.7 / 24.4 | 33.4 / 22.3 | **22.0** / **9.2** |

Entre paréntesis, la referencia real-real con el mismo número de simuladas completas. Los rangos de E se eligieron
mirando las 12 primeras anatomías (con ellas, 12 imágenes: Fréchet 52 → 31 y sin grano 31.5 → 8.2, referencia ~4);
en las otras 28 la mejora se mantiene (fila de abajo). La versión anterior de este documento daba, con 12-16 imágenes,
distancias de 49-74 frente a ~4-6: no son comparables con éstas (la distancia crece con pocas muestras).

![Distribuciones de las métricas, real frente a E](sim_vs_real.png)

Figura: `python benchmarks/sim_vs_real.py --sim-dir outputs/sim_vs_real/antebrazo_raw --reprocesar real_like` (sólo
distribuciones).

**Se parece** (dataset por defecto, A y B):

- Contraste del eco óseo frente al tejido en gris y en dB, profundidad de la superficie (antebrazo) y, en la tibia, la
  sombra posterior (ver tabla).
- Espesor del eco cortical y grano axial en mm, cerca de las reales (en λ difieren 2-4 veces, pero la frecuencia real
  no se conoce: en mm, que es lo que ve una red con el mismo píxel, están cerca).
- El detector de hueso encuentra la superficie a 0.16-0.20 mm de la del fantoma: las cifras de hueso y sombra no
  dependen mucho del detector (columna «superficie conocida» de los JSON).

**Difiere en el dataset por defecto** (medido en la versión anterior y confirmado con n = 40):

1. **El eco óseo satura** (gris del pico 0.97 en B frente a 0.78; 2.4 % de la imagen saturada frente a 0).
2. **El ruido llena el fondo y las sombras**: el 10 % más profundo queda en gris ~0.26 frente a 0, la imagen es más
   clara (gris medio 0.45 en B frente a 0.15) y casi nada está en el negro (1.5 % frente a 30 %; parte de esa
   diferencia es el campo real más profundo, 44 mm frente a 20-30 mm). En 9 de 40 imágenes de B el detector no
   encuentra hueso (1 de 135 reales).
3. **Speckle más rugoso**: desviación del gris en el tejido 0.11 frente a 0.053, m de Nakagami 0.69 frente a 1.26,
   asimetría −0.14 frente a +0.33. Causa en la sección siguiente.
4. **Grano lateral más grueso** en mm (0.86 frente a 0.64 en B).

D (`real_like_v1`) corrige 1 y 2 (pico 0.77, fondo 0.06, sin saturación, hueso en 39 de 40) pero no 3 ni 4, y su
distancia de Fréchet es la de B. E corrige además el speckle (desviación 0.072, m 0.98, SNR 1.96, asimetría +0.18) y
baja la distancia de 28.9 a 17.8 (sin el grano, de 20.0 a 7.7). A cambio, con E:

- el grano axial pasa de 0.36 a 0.50 mm (real 0.29) y el espesor del eco cortical de 0.42 a 0.63 mm (real 0.52): el
  suavizado ensancha todo lo que en la simulación ya es del tamaño de la longitud de onda (ver abajo);
- el eco óseo queda algo oscuro (0.63 frente a 0.78) y la sombra, menos marcada (−5.9 dB frente a −11.1 dB; D,
  −7.8 dB): la ganancia baja que compensa el aclarado del suavizado también acerca el tejido al suelo;
- la imagen sigue más clara que las reales y con menos negro (gris medio 0.23 frente a 0.15; 2 % frente a 30 %).

## Speckle: por qué es más rugoso

Experimento controlado sobre las 40 anatomías de antebrazo (`reprocess_bmode`: misma IQ, sólo cambia el
posprocesado; ecógrafo D sin realce de bordes):

| Variante | Desv. del gris | Asimetría | m de Nakagami | SNR | Grano axial (mm / λ) | Grano lateral (mm / λ) |
|---|---|---|---|---|---|---|
| Real (UltraBones100k) | 0.053 | +0.33 | 1.26 | 2.54 | 0.29 / 1.9 | 0.64 / 4.1 |
| Sin suavizar | 0.133 | −0.24 | 0.37 | 1.19 | 0.31 / 0.74 | 1.17 / 2.7 |
| Sin suavizar, DR 100 dB | 0.066 | −0.53 | 0.55 | 1.44 | 0.29 / 0.70 | 1.01 / 2.4 |
| Suavizado σ = 1 px (λ/4) | 0.093 | +0.11 | 0.58 | 1.46 | 0.40 / 0.97 | 1.20 / 2.8 |
| Suavizado σ = 2 px (λ/2) | 0.067 | +0.09 | 1.09 | 2.01 | 0.52 / 1.27 | 1.34 / 3.0 |
| Suavizado σ = 3 px | 0.051 | +0.06 | 1.97 | 2.87 | 0.61 / 1.44 | 1.43 / 3.3 |

- **Las reales tienen el speckle promediado.** Su asimetría (+0.33) no se alcanza sin suavizar con ningún rango
  dinámico: un rango dinámico de 100 dB baja la desviación del gris a la de las reales, pero deja la asimetría en
  −0.53 y la m en 0.55. Con suavizado de σ ≈ 2 píxeles (λ/2) coinciden a la vez la desviación, la m, la SNR y la
  desviación del log. Qué hace el equipo (filtro de reducción de speckle, composición espacial o de frecuencias,
  persistencia) **no está verificado**: sólo se mide que el resultado es un speckle promediado.
- **No es la densidad de dispersores**: la heterogeneidad del fantoma es ruido blanco por celda (λ/8), muchos
  dispersores por celda de resolución; eso da speckle de Rayleigh (m ≤ 1) y sólo cambia la intensidad del eco con
  `SCATTER_STRENGTH`, no su estadística, así que no puede dar m > 1 ni asimetría positiva (razonamiento, no medido
  con otra densidad). No se ha cambiado.
- **No es el número de ondas planas**: sin suavizar, la desviación del gris es 0.12, 0.12, 0.12 y 0.15 con 1, 3, 5 y 7
  ondas (la composición es coherente: no promedia speckle); el grano lateral baja de 3.1 λ con una onda a 2.4-2.6 λ.
- **El grano en mm es la frecuencia, y el lateral también la textura.** Sin suavizar, el grano axial va como
  0.93 mm/f[MHz] + 0.06 mm (ajuste en 2.5-5 MHz): a 10 MHz serían 0.15 mm, y con el suavizado de σ = 2 px (que
  escala con λ) 0.36 mm, cerca de las reales (0.29 mm). El lateral va como 2.1 mm/f + 0.6 mm: tiene una parte de
  ~0.6 mm que no depende de la frecuencia (la textura del fantoma: perimisio y fascias orientados según el hueso, que
  en la vista longitudinal es el eje lateral) y a 10 MHz daría ~0.8 mm frente a 0.64. Bajar el F# de recepción de 1.5
  a 0.7 (formando de nuevo la imagen desde el RF guardado, 4 imágenes) sólo lo reduce un 3-15 %. En λ (con los 10 MHz
  supuestos para las reales), la simulación suavizada queda en 1.3 λ axial y 3.0 λ lateral frente a 1.9 y 4.1: un
  equipo real a ~6-7 MHz efectivos con el mismo suavizado lo explicaría igual de bien; la frecuencia real no se
  conoce. Simular directamente a 7 y a 10 MHz (2 anatomías) no se pudo completar: el contenedor se reinició dos
  veces durante la FDTD; queda pendiente comprobar la extrapolación.

Conclusión: con 2.5-5 MHz no se pueden igualar a la vez la suavidad del speckle y el tamaño del grano en mm. E iguala
la primera (es lo que más pesa en la distancia sin grano) y empeora el grano axial; igualar las dos pide simular a
frecuencias de imagen más altas (coste ∝ f³: 7 MHz cuesta ~13 veces 3 MHz, `docs/dataset.md`).

## Recomendaciones

1. **Para imágenes como éstas** (cadáver, un equipo de gama alta, sonda lineal de alta frecuencia), generar con
   `scanner_ranges=REAL_LIKE_RANGES`. No se cambia el valor por defecto: hay una sola fuente real (un equipo,
   cadáveres), cambiaría el hash y las cifras ya medidas de `docs/dataset.md`, y E empeora el grano axial, el espesor
   del eco cortical y la sombra. Si el equipo clínico es desconocido, mezclar conjuntos generados con los rangos por
   defecto y con `REAL_LIKE_RANGES` cubre los dos aspectos (**no medido**).
2. **Rangos ya disponibles** para ajustar a otro equipo sin tocar código: `speckle_prob`, `speckle_sigma_px`,
   `edge_prob`, `edge_gain`, `gain_db`, `dynamic_range_db`, `noise_margin_db`, `gamma` (`SCANNER_RANGES`). Con un
   conjunto generado con `--raw`, `--reprocesar` mide cualquier combinación en segundos por imagen sin repetir la FDTD
   (para rangos nuevos, añadirlos a `RANGE_PRESETS` del benchmark).
3. **Grano lateral y axial en mm**: sólo bajan con más frecuencia; alternativa barata: `f_range` con más peso cerca de
   5 MHz. La parte del grano lateral que no depende de la frecuencia (~0.6 mm) viene de la textura del fantoma: si
   las imágenes clínicas son transversales o de otro músculo, medirla antes de cambiarla.
4. **Anatomía**: mezclar presets con músculo sobre el hueso (`antebrazo`, `muslo`) si las imágenes clínicas son de
   peroné, radio o fémur; la tibia anteromedial sí es así de superficial.
5. **Con datos clínicos** (muñeca pediátrica, fracturas): repetir esta comparación con `--real-dir` antes de entrenar,
   con el rango dinámico y la frecuencia del preset del equipo; las cifras de este documento son de adultos de cadáver
   y de un solo equipo.

## Comparar con imágenes clínicas propias

    python benchmarks/sim_vs_real.py --real-dir carpeta_png --real-pixel-mm 0.08 --real-dr 60 --real-f0 7.5 \
        --real-crop-right 0 --sim-dir outputs/sim_vs_real/antebrazo

- Entrada: una carpeta de PNG (o JPG/TIFF/`.npy`) en gris, **un fotograma por fichero**, tal como se ven en
  pantalla, sin el marco del equipo (recortar texto, escalas y logotipos antes, o con `--real-crop-right`; el resto
  del recorte, a mano). Para DICOM, exportar a PNG con el visor del equipo o con cualquier herramienta, **sin
  anotaciones**.
- `--real-pixel-mm`: mm por píxel (en el DICOM, *Pixel Spacing* o las regiones de ultrasonido; o medir la escala de
  profundidad de la pantalla). Sin él se busca la marca de 5 mm de UltraBones100k.
- `--real-dr` y `--real-f0`: rango dinámico y frecuencia del preset del equipo (sólo para las métricas en dB y λ).
- Anonimización: antes de copiar nada, quitar nombre, fecha, número de historia, nombre del centro y cualquier texto
  quemado en la imagen; no subir las imágenes al repositorio (`outputs/` ya está ignorado). El script sólo lee píxeles
  y escribe estadísticas en `outputs/sim_vs_real/metricas_<nombre>.json`.
- Con fracturas reales conviene añadir pronto las métricas sobre la ROI de la fractura (escalón cortical, hematoma);
  ahora sólo se mide el aspecto general.


## Limitaciones

- Una sola fuente real: un equipo, cadáveres (tejido post mortem, conservación no verificada; sin flujo ni
  movimiento), adultos, sin fracturas, ~10 fotogramas por pierna muy correlacionados (sólo 14 piernas independientes).
  `REAL_LIKE_RANGES` está ajustado a esa fuente: con otro equipo puede alejar en vez de acercar.
- Frecuencia, rango dinámico, curva de gris y procesado del equipo real no verificados (ver *Datos reales*): las
  cifras en dB y en λ de las reales son aproximadas, y la reducción de speckle se deduce de la imagen.
- Simulación a 2.5-5 MHz frente a una sonda de 5-18 MHz: el grano y el espesor del eco se comparan en mm, que es lo que
  ve una red con el mismo tamaño de píxel; la extrapolación a 10 MHz es un ajuste lineal en 1/f, no una simulación.
- 40 imágenes por conjunto de antebrazo (16 en la tibia): los percentiles p10/p90 siguen siendo orientativos, y los tres conjuntos de antebrazo
  comparten las 40 anatomías (las diferencias entre ellos son sólo del ecógrafo).
