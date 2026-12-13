# Simulación frente a ecografía real de hueso

Cuánto se parecen las ecografías del dataset (`wavesim/datasets`) a ecografías reales de hueso largo, medido con
estadísticas de imagen objetivas e iguales para las dos fuentes (`wavesim/datasets/realism_metrics.py`,
`benchmarks/sim_vs_real.py`). No hay imágenes clínicas del usuario todavía: las referencias reales son imágenes
abiertas de cadáver adulto (UltraBones100k) y de hombro in vivo de voluntarios sanos, **sin fracturas y sin niños**.
Mide la distancia de aspecto general (speckle, eco óseo, sombra,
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
- Zenodo (API de búsqueda, diciembre de 2026: «bone ultrasound», «fracture ultrasound», «ultrasound bone
  segmentation», «musculoskeletal ultrasound», «wrist ultrasound», «radius ultrasound», «tibia ultrasound», «bone
  surface ultrasound», «spine ultrasound dataset», «rib fracture ultrasound»): el único con ecografías de hueso reales
  y licencia abierta es el de **hombro in vivo** (abajo). `4323048` es RF de materiales que imitan hueso (fantoma, no
  tejido); `23558392` (M2-US, CC BY 4.0) reúne 67 620 imágenes de 30 regiones sin hueso largo en su descripción (no
  se ha bajado); RibFrac y los demás son TAC o no son ecografía.
- PubMed Central: no se encontró ningún conjunto de imágenes de hueso descargable; tampoco la frecuencia central del
  modo Res de la SL18-5 (búsquedas «SL18-5 center frequency», «SuperCompound»).
- Hugging Face: sólo UltraBones100k y UltraBonesHip (CC BY-NC 4.0), los dos con los ZIP en el CDN bloqueado.

No hay ecografías abiertas de fracturas ni de muñeca pediátrica con las que comparar.

### Segunda referencia: hombro in vivo

| | |
|---|---|
| Fuente | Sewify A., Steffens M., Perrier N., Antico M., Lavaill M., Edwards C., Pivonka P., Fontanarosa D. *Shoulder 3D Ultrasound Mosaicking Dataset.* Zenodo, 2026, doi:10.5281/zenodo.20283247 |
| Licencia | CC BY 4.0 (ficha de Zenodo y README del ZIP, **verificado**) |
| Imágenes usadas | 14 volúmenes (2 por cada uno de los 7 ensayos de 5 voluntarios sanos, los que tienen el húmero segmentado), leídos del ZIP de 8.5 GB con peticiones HTTP Range (~53 MB por volumen). Cada volumen (512 × 403 × 256, `uint8`) es un barrido de una sonda lineal: el corte de índice fijo en el eje lento (paso 0.24 mm) es una imagen B, profundidad en filas (0.107 mm) y lateral en columnas (0.110 mm). Se toman 9 cortes de la mitad central de cada barrido, recortados al campo de la sonda: **126 imágenes**, 124 con hueso detectado (cabeza humeral, acromion). |
| Equipo y ajustes | **no documentados** en el conjunto (ni sonda, ni frecuencia, ni rango dinámico). La imagen se ha reconstruido en 3D (posible interpolación en el plano), así que el grano medido puede diferir algo del de la imagen original. |

Es una fuente independiente de la primera en todo: tejido vivo, otra región (hombro, con más tejido sobre el hueso,
6.9 mm de mediana), otro equipo, y **speckle sin promediar** (m de Nakagami 0.40, desviación del gris 0.104 frente a
1.16 y 0.053 en UltraBones100k). Entre las dos fuentes reales, la distancia de Fréchet es **13.2** con las 12 métricas
y 11.8 sin el grano (134 frente a 124 imágenes): la «distancia a lo real» depende mucho del equipo, y la referencia
real-real de cada fuente (~2) mide sólo la variabilidad dentro de ella.

Descarga (a `outputs/real_us/`, ignorado por git; nada se versiona salvo estadísticas):

    python benchmarks/sim_vs_real.py --descargar            # UltraBones100k (~100 MB)
    python benchmarks/sim_vs_real.py --descargar-hombro     # hombro (~750 MB) y extracción de los cortes

## Método

Todas las métricas se calculan sobre el gris mostrado `g ∈ [0, 1]` (lo que recibe una red) con el tamaño del píxel
en mm. Simuladas: `g = (dB + DR)/DR` con el rango dinámico sorteado de cada muestra (el mapa lineal de un escáner).
Reales: el PNG tal cual, sin las 20 columnas de la derecha (marca de escala) en UltraBones100k; las métricas en dB
usan su rango dinámico verificado, 62 dB (antes se suponían 60).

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

Las imágenes con composición incoherente (F) se rehacen formando de nuevo la imagen de cada onda plana desde el RF
guardado (la suma reproduce la IQ guardada con correlación 0.9996); como el ruido de cada ángulo no se guardó, se
sortea una plantilla con la misma estadística y sólo se añade ruido si el nivel pedido es mayor que el que ya lleva el
RF (`angle_raw` e `incoherent_from_coherent` del benchmark; los conjuntos generados con `incoherent_prob` guardan la
IQ de cada ángulo y se rehacen de forma exacta). Las muestras con una sola onda plana (10 de 40) quedan con una: en el
generador serían tres (otra FDTD). `reprocess_bmode` puede cambiar ahora también la TGC: el nivel del ruido se vuelve
a calibrar con ella (comprobado: con el mismo ecógrafo la imagen guardada sale con error < 1e-5 dB).

- **A** — dataset por defecto, `--preset tibia` (ecógrafo aleatorio, `randomize=True`, 2.5-5 MHz, cuerpos y
  fracturas sorteados), con `--raw`. En diciembre de 2026 van 20 de 40 (la máquina compartida da ~0.5 núcleos por
  proceso; la orden de abajo reanuda). La tibia anteromedial tiene sólo piel y grasa sobre el hueso (4-8 mm): en
  8-12 de 20 imágenes no hay tejido homogéneo suficiente para todas las métricas de speckle.
- **B** — igual con `--preset antebrazo` (6 mm de músculo; hueso a ~12 mm, como la mediana real), 40 imágenes.
- **D** — B con la primera versión de `REAL_LIKE_RANGES` (`real_like_v1`: ganancia −14..0 dB, DR 50-75 dB,
  `noise_margin_db` −6..+6 dB, realce de bordes 0.1-0.4).
- **E** — B con la versión anterior de `REAL_LIKE_RANGES` (`real_like_e`: D más speckle siempre suavizado,
  σ 1.5-2.5 px; realce de bordes en el 20 % de las imágenes; ganancia −20..−6 dB; curva γ 1.0-1.6).
- **F** — B con la versión actual de `REAL_LIKE_RANGES` (`real_like`): rango dinámico 60-64 dB (62 dB verificado),
  composición incoherente (SuperCompound verificado), σ 1-2 px, TGC 0-0.9 dB/cm, γ 1.2-1.9; el resto como E.
- **G** — B con `UNSMOOTHED_REAL_RANGES` (`sin_suavizar`): D con el rango dinámico, la TGC y una curva γ 1.0-1.6;
  composición coherente y sin suavizado forzado. No se ajustó con el hombro: se probó una sola vez. Es la primera
  versión (`sin_suavizar_v1` en el benchmark); la actual (ganancia −6..6 dB, γ 1.0-1.3) se ajustó con el mismo
  encuadre que las reales (ver «Brechas con el hombro: causas»). Las tablas de esta sección son de G v1.

Reproducir (antebrazo, ~2 h con 2 procesos en una máquina libre):

    python benchmarks/sim_vs_real.py --generar 40 --workers 2 --preset antebrazo --calibrado --raw \
        --sim-dir outputs/sim_vs_real/antebrazo_raw            # FDTD una vez
    python benchmarks/sim_vs_real.py --sim-dir outputs/sim_vs_real/antebrazo_raw --reprocesar defecto   # B
    python benchmarks/sim_vs_real.py --sim-dir outputs/sim_vs_real/antebrazo_raw --reprocesar real_like # F (figura)
    python benchmarks/sim_vs_real.py --referencia hombro --sim-dir outputs/sim_vs_real/antebrazo_raw \
        --reprocesar sin_suavizar --real-encuadre 0.53 --figura docs/validacion/sim_vs_real_hombro.png  # G, hombro
    python benchmarks/sim_vs_real.py --generar 40 --workers 3 --preset tibia --raw \
        --sim-dir outputs/sim_vs_real/tibia_raw                # A (reanuda)

(El conjunto guardado se generó con los rangos de `real_like_v1`, que para la FDTD da lo mismo que `--calibrado`
salvo en las muestras de una onda; con los rangos actuales `--calibrado` compone además de forma incoherente.)

## Resultados

Mediana [p10, p90] por imagen (`metricas_<nombre>.json`), 40 imágenes simuladas de antebrazo por conjunto (las
mismas anatomías; sólo cambia el ecógrafo). En gris salvo unidad. Detector de superficie en todas las columnas.

| Métrica | Real UltraBones (n = 135) | Real hombro (n = 126) | B: defecto | E: anterior | F: `REAL_LIKE_RANGES` | G: `UNSMOOTHED_REAL_RANGES` |
|---|---|---|---|---|---|---|
| Desv. del gris en tejido blando (parches de 2 mm) | 0.0527 [0.0406, 0.0675] | 0.104 [0.0505, 0.165] | 0.114 [0.064, 0.149] | 0.0716 [0.0467, 0.11] | 0.0696 [0.0419, 0.101] | 0.121 [0.0772, 0.17] |
| Asimetría del gris en tejido blando (−1.14 sin suavizar) | 0.33 [0.216, 0.549] | 0.168 [0.0379, 0.408] | -0.143 [-0.647, 0.129] | 0.183 [-0.0664, 0.368] | 0.338 [0.152, 0.575] | 0.173 [-0.0748, 0.419] |
| SNR de la envolvente | 2.45 [1.72, 3.26] | 1.23 [0.892, 2.62] | 1.64 [1.11, 2.5] | 1.96 [1.42, 2.71] | 1.96 [1.38, 2.9] | 1.14 [0.785, 1.77] |
| m de Nakagami | 1.16 [0.54, 2.3] | 0.404 [0.2, 1.36] | 0.693 [0.29, 1.64] | 0.981 [0.593, 1.66] | 0.904 [0.522, 1.51] | 0.358 [0.207, 0.728] |
| Grano axial (FWHM) (mm) | 0.291 [0.268, 0.314] | 0.292 [0.256, 0.322] | 0.319 [0.238, 0.459] | 0.504 [0.438, 0.645] | 0.435 [0.383, 0.58] | 0.356 [0.243, 0.454] |
| Grano lateral (FWHM) (mm) | 0.636 [0.56, 0.737] | 0.741 [0.494, 0.969] | 0.857 [0.645, 1.19] | 1.28 [0.903, 1.57] | 1.51 [1.17, 1.66] | 1.21 [0.913, 1.52] |
| Columnas con hueso detectado | 0.386 [0.218, 0.64] | 0.594 [0.31, 0.817] | 0.658 [0, 0.923] | 0.781 [0.328, 0.95] | 0.832 [0.512, 1] | 0.745 [0.415, 0.951] |
| Profundidad de la superficie (mm) | 12.4 [6.54, 20.9] | 6.9 [4.28, 11.4] | 12.1 [8.9, 21.2] | 11 [8.56, 19.9] | 9.47 [2.98, 13.9] | 10.9 [7.81, 15.7] |
| Contraste hueso − tejido (gris) | 0.439 [0.29, 0.606] | 0.411 [0.269, 0.701] | 0.54 [0.44, 0.652] | 0.413 [0.323, 0.474] | 0.405 [0.307, 0.501] | 0.498 [0.41, 0.596] |
| Espesor del eco cortical (−6 dB) (mm) | 0.504 [0.381, 0.7] | 0.489 [0.354, 0.632] | 0.41 [0.291, 0.547] | 0.626 [0.491, 0.85] | 0.527 [0.406, 0.718] | 0.396 [0.289, 0.491] |
| Sombra − tejido (gris) | -0.184 [-0.293, -0.0247] | -0.25 [-0.394, -0.0552] | -0.118 [-0.195, -0.0438] | -0.0932 [-0.176, -0.0542] | -0.0816 [-0.184, 0.0682] | -0.124 [-0.2, -0.0685] |
| Sombra en el negro | 0.00436 [0, 0.182] | 0.0161 [0, 0.168] | 0.0274 [0, 0.105] | 0 [0, 0.458] | 8.79e-05 [0, 0.21] | 0.0912 [0, 0.485] |
| Gris del eco óseo | 0.776 [0.584, 0.902] | 0.902 [0.827, 0.975] | 0.971 [0.82, 1] | 0.626 [0.509, 0.766] | 0.619 [0.499, 0.747] | 0.76 [0.589, 0.86] |
| Gris del tejido sobre el hueso | 0.318 [0.147, 0.473] | 0.472 [0.218, 0.66] | 0.39 [0.266, 0.543] | 0.211 [0.121, 0.336] | 0.203 [0.104, 0.378] | 0.219 [0.134, 0.405] |
| Gris medio | 0.148 [0.0856, 0.249] | 0.209 [0.133, 0.293] | 0.45 [0.308, 0.573] | 0.233 [0.159, 0.322] | 0.209 [0.123, 0.268] | 0.229 [0.146, 0.348] |
| Desv. del gris | 0.162 [0.125, 0.201] | 0.226 [0.188, 0.254] | 0.213 [0.179, 0.247] | 0.177 [0.143, 0.216] | 0.164 [0.133, 0.202] | 0.203 [0.161, 0.24] |
| Asimetría del gris | 1.16 [0.565, 1.9] | 1.46 [1, 1.88] | 0.659 [0.164, 1.07] | 0.892 [0.567, 1.2] | 1.07 [0.787, 1.32] | 1.02 [0.616, 1.43] |
| Fracción de la imagen en el negro | 0.303 [0.0939, 0.517] | 0.121 [0.00206, 0.444] | 0.0152 [0, 0.063] | 0.0203 [0.000114, 0.245] | 0.0542 [0, 0.307] | 0.127 [0.0102, 0.295] |
| Fracción saturada | 0 [0, 0] | 0.00192 [0.000486, 0.00532] | 0.0243 [0, 0.0757] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0.000203] |
| Gris del 10 % más profundo | 0 [0, 0.0416] | 0.0627 [0.00784, 0.188] | 0.255 [0.141, 0.385] | 0.0558 [0.00739, 0.0956] | 0.026 [0.00183, 0.0743] | 0.0172 [0, 0.0798] |

Distancia de Fréchet (12 métricas / sin el grano, 10), con la referencia real-real del mismo tamaño entre paréntesis:

| Conjunto simulado | frente a UltraBones100k | frente al hombro in vivo |
|---|---|---|
| B: defecto (antebrazo, 40) | 28.4 (2.0) / 21.2 (1.7) | 14.5 (1.5) / 10.1 (1.3) |
| E: `real_like_e` (antebrazo, 40) | 17.4 (1.9) / 7.3 (1.5) | 20.1 (1.2) / 12.1 (1.0) |
| F: `REAL_LIKE_RANGES` (antebrazo, 40) | **16.7** (2.0) / **5.8** (1.7) | 21.0 (1.3) / 11.8 (1.1) |
| G: `UNSMOOTHED_REAL_RANGES` (antebrazo, 40) | 26.3 (1.9) / 17.3 (1.6) | **12.2** (1.3) / **6.0** (1.1) |
| Antebrazo 0-19 (con las que se eligió F): E → F | 22.4 → 22.4 / 6.9 → 4.8 | |
| Antebrazo 20-39 (no usadas): E → F | 25.2 → 25.6 (2.6) / 9.3 → 8.7 (2.0) | |
| A, tibia (20 de 40; 8-12 completas, no usada): B / E / F / G | 66 / 40 / 44 / 48 (3.5-5.3); sin grano 41 / 16 / 18 / 30 | 32 / 33 / 35 / **19** (3.1-4.9); sin grano 19 / 15 / 18 / **7.2** |
| Las dos fuentes reales entre sí | 13.2 / 11.8 | |

(B, E, F y G «frente a UltraBones100k» usan ahora su rango dinámico verificado, 62 dB; con los 60 supuestos antes, E
daba 17.8 / 7.7.)

Lo que dicen las cifras:

- **Cada fuente real pide un posprocesado distinto.** UltraBones100k tiene el speckle promediado (Aixplorer con
  SuperCompound); el hombro, no (m 0.40, como el speckle de Rayleigh sin suavizar). El dataset por defecto (B), sin
  suavizado forzado, ya está cerca del hombro en speckle y grano (contribución casi nula a la distancia); lo aleja el
  brillo (gris medio 0.45 frente a 0.21). G (sólo más oscuro, con TGC baja) baja la distancia al hombro de 14.5 a
  12.2 (sin grano, de 10.1 a 6.0), **por debajo de la que hay entre las dos fuentes reales** (13.2), y en la tibia
  no usada de 32 a 19 (sin grano, de 19 a 7.2). F y E acercan a UltraBones100k y alejan del hombro.
- **F frente a E** (UltraBones100k): con las 40 imágenes, 17.4 → 16.7 y, sin el grano, 7.3 → 5.8; en las 20 no
  usadas para elegirlo, 25.2 → 25.6 y 9.3 → 8.7; en la tibia (pocas imágenes completas), algo peor que E (44 frente a
  40). Es decir: la distancia total no cambia de forma significativa. Lo que sí cambia, por mediana: asimetría del
  speckle 0.18 → 0.34 (real 0.33), espesor del eco cortical 0.63 → 0.53 mm (0.50), grano axial 0.50 → 0.44 mm
  (0.29), gris medio 0.23 → 0.21 (0.15), asimetría del gris 0.89 → 1.07 (1.16) y fracción en el negro 2 % → 5 %
  (30 %); empeora el grano lateral (1.28 → 1.51 mm, real 0.64) y la sombra queda igual de débil (−0.08 frente a
  −0.18). Se adopta F porque sus dos cambios principales están verificados en el equipo (62 dB y composición
  espacial) y sustituyen parte del suavizado que ensanchaba el grano axial y el eco cortical, no porque mejore la
  distancia.
- **Lo que queda es el grano.** En F, el grano axial y el lateral aportan ~10 de las 16.7 unidades de la distancia a
  UltraBones100k (sus medias quedan a 2-3 desviaciones de las reales y su dispersión es 3-4 veces la real, porque f0
  varía de 2.5 a 5 MHz y el equipo real es uno). Sin el grano, F queda a 5.8 (referencia 1.7).

Figuras (sólo distribuciones, ninguna imagen real): F frente a UltraBones100k y G (versión actual) frente al hombro
recortado al encuadre de las simuladas (`--real-encuadre 0.53`).

![Distribuciones de las métricas, real frente a F](sim_vs_real.png)

![Distribuciones de las métricas, hombro in vivo frente a G](sim_vs_real_hombro.png)

## Brechas con el hombro: causas

Con G v1 frente al hombro quedaban cuatro diferencias: eco óseo más oscuro (gris 0.76 frente a 0.90), tejido sobre
el hueso más oscuro (0.22 frente a 0.47), sombra débil (−0.12 frente a −0.25) y grano lateral mayor (1.21 frente a
0.74 mm). Lo medido sobre cada causa propuesta:

- **No es la física del eco.** En dB respecto al tejido 1-5 mm sobre el hueso (eco limpio sin TGC, perfil alineado al
  pico por columna, mediana de las 40 anatomías de antebrazo), el pico óseo queda a **+26 dB** y el eco 3.5-7 mm por
  debajo a **−13 dB**. En las reales, leyendo el gris como lineal en dB con 62 dB de rango: hueso − tejido +27 dB
  (UltraBones100k) y +25.5 dB (hombro), sombra −11 dB y −15.5 dB. El coeficiente de reflexión y la sombra ya son los
  de las reales a ±2-3 dB; lo que difiere es cómo se muestra.
- **Encuadre (la causa principal de 1 y 2).** En las reales el hueso está al 17 % (hombro) y 28 % (UltraBones100k)
  de la altura de la imagen; en el antebrazo simulado, al 53 % (`depth="auto"` corta a media médula). La sombra, que
  ocupa el 70-80 % de las reales, baja su gris medio; al ajustar la ganancia de G v1 para igualar ese gris medio, la
  simulación (con poca sombra) tenía que oscurecerse entera, hueso y tejido incluidos. Con `--real-encuadre 0.53`
  (cada real recortada para que el hueso quede al 53 %) el gris medio de las reales sube a 0.22 y 0.44, y lo que se
  compara es la física y el procesado. La distancia entre las dos fuentes sube a 20 (eran 13.2): con el mismo
  encuadre difieren más. Esa cifra compara dos equipos y dos anatomías; no es la cota para juzgar la simulación
  (ver «Qué referencia usar»).
- **Ganancia y curva.** Con el encuadre igualado, la ganancia −6..6 dB y γ 1.0-1.3 (sin suavizado) es lo mejor de lo
  probado para el hombro y pasa a ser `UNSMOOTHED_REAL_RANGES`. Una ganancia referida a la mediana del tejido (como un
  autoajuste de ganancia) se probó y se descartó: mismo efecto que subir la ganancia, sin mejora añadida.
- **Grano lateral.** No lo fija la PSF: con 1, 3 o 7 ondas planas da 1.20 / 1.32 / 1.25 mm y con F# de recepción
  1.5 / 1.0 / 0.75, 1.25 / 1.23 / 1.21 mm (8 anatomías, sin suavizado). Tampoco los septos del músculo: quitarlos
  (`SoftTissueStructure`, ablación FDTD con la misma anatomía, 3 MHz, una onda) da 1.10 frente a 0.98 mm. Lo que lo
  baja es la ganancia: con la curva oscura gran parte del speckle queda cerca del suelo y el grano lo forman manchas
  sueltas, más anchas; con la ganancia nueva, 1.21 → 0.98 mm (hombro con el mismo encuadre: 0.96). Y la frecuencia:
  a 7 MHz, 1.22 → 0.95 y 0.80 → 0.60 mm en las dos anatomías repetidas (axial 0.26 → 0.18 y 0.26 → 0.12 mm).
- **Sombra.** En el antebrazo sigue más débil en la imagen mostrada (−11.5 dB en las anatomías 0-19 y −8.9 dB en
  las 40, frente a −15.3 dB del hombro con el mismo encuadre y −11.4 dB de UltraBones100k), aunque el eco limpio
  3.5-7 mm bajo el pico esté a −13 dB. El ruido electrónico no influye (con el ruido 40 dB más bajo, −11.5 → −11.3
  dB). En la tibia simulada, con la cortical más gruesa, la sombra ya es más fuerte que en las dos reales (−0.34 en
  gris frente a −0.27 del hombro, encuadre 0.27). La diferencia depende de la anatomía. La causa no es la porosidad
  ni la atenuación de la cortical, que están dentro de lo publicado (ver «Cortical: porosidad y atenuación frente a
  la literatura»).

Antes → después (Fréchet total / sin grano; encuadre igualado al de cada conjunto; cota con pacientes disjuntos en
«Qué referencia usar»):

| Conjunto | frente al hombro | frente a UltraBones100k |
|---|---|---|
| Antebrazo 0-19 (con las que se eligió), G v1 → G | 18.8 / 14.3 → 10.7 / 7.3 | 27.9 / 17.6 → 30.5 / 21.4 |
| Antebrazo 20-39 (no usadas), G v1 → G | 17.6 / 11.0 → **12.5 / 7.7** | 31.7 / 18.3 → 30.1 / 18.8 |
| Tibia 0-39 (no usada; hueso al 27 %, encuadre 0.27), G v1 → G | 13.0 / 6.2 → **11.0 / 4.0** | 30.2 / 20.0 → 35.8 / 25.4 |
| Antebrazo 20-39, F (para UltraBones100k) | 38.4 / 27.7 | 23.2 / 7.4 |

Medianas en el hombro con el mismo encuadre (antebrazo, 40; G v1 → G, real): eco óseo 0.76 → 0.88 (0.93), tejido sobre
el hueso 0.22 → 0.35 (0.50), sombra −0.12 → −0.14 (−0.25), grano lateral 1.21 → 0.98 mm (0.96). En la tibia el grano
lateral no baja (1.66 → 1.64 mm). F sigue siendo lo mejor frente a UltraBones100k; G sólo vale para un equipo sin
reducción de speckle.

### Qué referencia usar

La referencia que da el benchmark desde el principio (n imágenes reales al azar frente al resto) sale optimista: los
cortes de un mismo volumen (hombro: 9 por volumen, 5 pacientes) o de un mismo espécimen (UltraBones100k: 14) caen en
las dos partes. La cota para juzgar una simulación es lo que se separa de su propia fuente un grupo de pacientes
nuevos: n imágenes de unos pacientes frente a las de los demás (`frechet_group_reference`, que el benchmark imprime
ahora). Mediana [percentil 90] de 100 sorteos, n = 20:

| Fuente (encuadre) | al azar, total / sin grano | pacientes disjuntos, total / sin grano |
|---|---|---|
| Hombro, sin recortar | 1.8 / 1.6 | 6.8 [16.0] / 6.8 [15.3] |
| Hombro, 0.53 | 3.1 / 2.2 | 6.4-6.9 [13.7] / 5.4-6.0 [12.4] |
| Hombro, 0.27 | 2.2 / 1.7 | 8.6 [16.2] / 7.2 [14.7] |
| UltraBones100k, 0.53 | 2.4 / 1.8 | 4.0 [6.0-7.1] / 3.0 [4.1-4.8] |
| UltraBones100k, sin recortar | 2.8 / 2.0 | 4.0 [6.2] / 3.2 [6.3] |

(Con n = 40, UltraBones100k 2.6-2.7 y el hombro 6.2-7.8.) Con esa cota:

- El antebrazo no usado frente al hombro (12.5 / 7.7, encuadre 0.53) queda por debajo del percentil 90 de un grupo de
  pacientes nuevos (13.7 / 12.4). Supera la mediana en el total (6.4-6.9), y sin el grano está casi en ella (5.4-6.0).
- La tibia frente al hombro (11.0 / 4.0, encuadre 0.27) queda dentro: total entre la mediana y el percentil 90, y sin
  el grano por debajo de la mediana.
- Frente a UltraBones100k, F en el antebrazo no usado (23.2 / 7.4) está lejos de la cota en el total (4.0 [6-7]),
  sobre todo por el grano, y cerca sin él (3.0 [4-5]).
- Las 20 de la distancia entre las dos fuentes reales son otra cosa: dos equipos y dos anatomías.

## Cortical: porosidad y atenuación frente a la literatura

| Magnitud | Modelo (`CorticalPorosity`, `ACOUSTIC`) | Publicado (adulto) | Fuente |
|---|---|---|---|
| Porosidad cortical | 5 % (gradiente ×2.5 hacia el endostio) | 2.1-9.2 % (mediana 3.9 %, tibia de cadáver, µCT); 4.5 ± 2.2 % y 5.4 ± 2.3 % (tibia in vivo, HR-pQCT, ROI propia; 2.0-2.5 % con el software del equipo) | resultados de búsqueda (µCT, no leído); Armbrecht et al., JBMR Plus 5:e10536 (2021), PMC8567489, texto completo |
| Diámetro de poro | mediana 60 µm, log-normal σ 0.4 (Q10-Q90 36-100 µm) | Q10-Q90 19-91 µm (tibia, µCT; los poros > 100 µm aportan ~50 % de la porosidad); pico 37 µm, Q10-Q90 29-45 µm (CortBS in vivo, 4-9 MHz, modelo de dispersión); 120 ± 15 µm de media en HR-pQCT (no resuelve < ~100 µm) | resultados de búsqueda (µCT, no leído); Armbrecht 2021 |
| Atenuación de la cortical | 5.0 dB/(cm·MHz), lineal: 15 dB/cm a 3 MHz, 20 a 4, 25 a 5 | 6.7 ± 2.2 dB/(cm·MHz) (radio in vivo, 3.5 MHz, eco de impulsos, 5 sujetos, «aparente»); α = 19.6 ± 4.8 dB/cm + 1.6 ± 0.6 dB/(cm·MHz)·f en la tibia in vivo (4-9 MHz; 26 dB/cm a 4 MHz y 28 a 5) | Minonzio et al., Phys Med Biol 66 (2021), resumen; Armbrecht 2021, texto completo |

Todo cae dentro de lo publicado: no se cambia el modelo. La atenuación queda en el lado bajo, un 20-25 % por
debajo de las medias in vivo a 3.5-5 MHz pero dentro de su dispersión. Fuera de la banda medida, la ley lineal no
coincide: la pendiente de la tibia (1.6) es mucho menor que la del radio (6.7) y la del modelo (5). Los poros del
modelo son algo mayores que el pico de CortBS (que sale de un modelo de dispersión) y coinciden con la µCT.

Ablación FDTD (antebrazo, semillas 5-7, 3 MHz, una onda plana, eco limpio en dB respecto al tejido sobre el hueso;
el parche de la atenuación sólo está en memoria):

- **Atenuación 5 → 8 dB/(cm·MHz)**, por encima de la media publicada: de 1 a 5 dB menos eco 2-4 mm bajo el pico
  (semilla 5: +3.1 → −0.7 a 2 mm y −6.4 → −11.7 a 3 mm). Más abajo, 0-3 dB. Con 6.7, la media in vivo, el efecto sería
  aún menor, así que no cierra la diferencia con el hombro.
- **Sin poros** (`cortical=None`): el eco 1 mm bajo el pico cambia de signo según la anatomía (semilla 5: −7 dB;
  semilla 6: +4 dB; semilla 7: +2 dB) y no cambia la sombra de forma consistente. En la ronda anterior se atribuyó a
  la porosidad, con una sola anatomía; con tres, no se sostiene.

Como no cambia ningún valor por defecto, los tests de imitadores (negativos) y pediátricos y la visibilidad de las
fracturas no cambian.

## Composición espacial (SuperCompound): experimento controlado

Las 30 anatomías de antebrazo con ≥ 3 ondas planas, la misma IQ por ángulo (formada de nuevo desde el RF), rango
dinámico 62 dB, ganancia −8 dB, sin curva ni realce; sólo cambia cómo se combinan los ángulos:

| Variante | Desv. del gris | Asimetría | m de Nakagami | SNR | Grano axial (mm) | Grano lateral (mm) | Eco cortical (mm) |
|---|---|---|---|---|---|---|---|
| Real (UltraBones100k) | 0.053 | +0.33 | 1.16 | 2.45 | 0.29 | 0.64 | 0.50 |
| Coherente (suma compleja), sin suavizar | 0.124 | −0.24 | 0.36 | 1.14 | 0.33 | 1.12 | 0.38 |
| Coherente, suavizado σ = 2 px (como E) | 0.071 | +0.10 | 1.02 | 1.93 | 0.53 | 1.34 | 0.69 |
| **Incoherente** (media de envolventes) | 0.079 | **+0.30** | 0.57 | 1.56 | **0.33** | 1.35 | **0.42** |
| Incoherente, σ = 1 px | 0.066 | +0.30 | 0.86 | 2.00 | 0.41 | 1.46 | 0.51 |
| Incoherente, recepción dirigida al mismo ángulo | 0.080 | +0.20 | 0.50 | 1.49 | 0.33 | 1.31 | 0.40 |
| Incoherente, F# de recepción 1.0 | 0.081 | +0.29 | 0.53 | 1.52 | 0.32 | 1.24 | — |
| Coherente por grupos de 3 ángulos, incoherente entre grupos | 0.113 | +0.03 | 0.40 | 1.22 | 0.33 | 1.17 | 0.39 |

- Promediar las envolventes de cada ángulo da la asimetría del speckle de las reales **sin ensanchar el grano axial
  ni el eco cortical**, que es lo que hacía el suavizado de E. Es la causa plausible del aspecto de las reales: el
  equipo compone ángulos (SuperCompound activado, verificado); cómo lo hace exactamente (número de ángulos, si filtra
  además) no se conoce.
- No basta para la m de Nakagami ni la desviación de las reales: con ondas planas de ±6-16° el speckle se
  decorrela poco entre ángulos (m 0.34, 0.47, 0.49 y 0.50 con 1, 3, 5 y 7 ondas, n = 10, 6, 10 y 14); dirigir
  también la recepción no ayuda. Por eso F mantiene un suavizado moderado (σ 1-2 px).
- El precio es el grano lateral: cada ángulo por separado no tiene enfoque sintético de emisión (1.12 → 1.35 mm).
  Bajar el F# de recepción lo recupera sólo en parte.
- En el generador, una muestra con una sola onda plana pasa a tres con composición incoherente (cuesta 3 veces su
  FDTD; de media, ~12 % más con el sorteo de 1/3/5/7 ondas).

## Sombra y eco óseo

- **Causa de la sombra débil** (40 anatomías de antebrazo, eco limpio `iq − iq_noise` con TGC, mediana): el eco
  2-6 mm bajo la superficie queda sólo **10.7 dB** por debajo del tejido 1-5 mm por encima; el ruido electrónico, a
  20.7 dB. Es eco, no ruido; en las imágenes de eco limpio a 70 dB se ve como speckle bajo el hueso que decae con
  la profundidad, probablemente de la médula (dispersión 0.015) a través de la cortical (atenuación 5 dB/(cm·MHz) en
  `materials`; no se ha separado de los lóbulos laterales). En las reales la sombra
  mostrada es −11 dB respecto al tejido con el suelo del rango dinámico muy cerca (gris medio 0.15): la diferencia
  está sobre todo en cómo se muestra (con el tejido en gris 0.2 y la sombra a −11 dB del tejido, ésta queda en el
  tercio inferior de la escala, no en el negro). Las propiedades de los tejidos las revisa otra tarea; aquí no se
  han cambiado.
- **TGC**: bajarla (0-0.9 dB/cm frente a 0.6-2.7) oscurece el fondo y la sombra (en E sobre las anatomías 0-19,
  sombra −0.099 → −0.149 en gris y gris del 10 % más profundo 0.040 → 0.029, medidos). Está justificado porque la
  sonda real trabaja a ≥ 5 MHz, donde la atenuación por centímetro es mayor que en la simulación; pero la TGC real no
  se conoce.
- **Eco óseo oscuro** (0.62 en F frente a 0.78): la imagen se normaliza al máximo de la envolvente, que en las
  simuladas suele ser la piel o una fascia (el hueso queda 5-10 dB por debajo en las 4 revisadas; en las reales el hueso es lo más
  brillante salvo el cojín de gel), y la ganancia baja que oscurece el tejido baja también el hueso. Subir la ganancia
  (−16..−4 dB) aclara el hueso (0.68) pero aclara aún más el tejido y empeora la distancia (sin grano 7.1 → 10.3).
  La curva más oscura (γ 1.2-1.9) es lo que mejor separa hueso y tejido de lo probado.

## Speckle: por qué es más rugoso

Experimento controlado sobre las 40 anatomías de antebrazo (`reprocess_bmode`: misma IQ, sólo cambia el
posprocesado; ecógrafo D sin realce de bordes; medido con la versión anterior, rango dinámico de las reales
supuesto en 60 dB):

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
  conoce.
- **Comprobación a 7 MHz** (una anatomía, la 0 de antebrazo, misma semilla, simulada a 7 MHz frente a sus 4.72 MHz;
  coherente, 62 dB, sin curva): grano axial sin suavizar 0.263 → **0.178 mm** (el ajuste en 1/f daba 0.19) y lateral
  1.22 → **0.95 mm** (el ajuste daba 0.90); con σ = 2 px, 0.47 → 0.36 mm y 1.62 → 1.20 mm; eco cortical 0.29 →
  0.27 mm. La extrapolación se confirma, también la parte del grano lateral que no baja con la frecuencia: a 7 MHz
  sigue en 0.95 mm frente a 0.64 en las reales. Una sola anatomía (la segunda sigue en curso: con la máquina
  compartida, ~1 h por imagen a 7 MHz): orientativo. `python benchmarks/sim_vs_real.py --generar 2 --workers 1
  --preset antebrazo --raw --f-range 7 7 --sim-dir outputs/sim_vs_real/antebrazo_7mhz`.

Conclusión: con 2.5-5 MHz no se pueden igualar a la vez la suavidad del speckle y el tamaño del grano en mm. E iguala
la primera (es lo que más pesa en la distancia sin grano) y empeora el grano axial; igualar las dos pide simular a
frecuencias de imagen más altas (coste ∝ f³: 7 MHz cuesta ~13 veces 3 MHz, `docs/dataset.md`).

## Recomendaciones

1. **El equipo manda.** Para imágenes de un ecógrafo con reducción de speckle (Aixplorer y similares, composición
   espacial), `scanner_ranges=REAL_LIKE_RANGES`; para uno sin ella (como el del hombro), `UNSMOOTHED_REAL_RANGES`.
   Si el equipo clínico es desconocido, mezclar conjuntos generados con los dos (y con los rangos por defecto): cada
   uno acerca a una de las dos fuentes reales y aleja de la otra (tabla de distancias). La mezcla no se ha medido.
   No se cambia el valor por defecto: cambiaría el hash y las cifras de `docs/dataset.md`, y ninguna opción es mejor
   para las dos fuentes.
2. **Rangos disponibles** para ajustar a otro equipo sin tocar código: `incoherent_prob`, `speckle_prob`,
   `speckle_sigma_px`, `edge_prob`, `edge_gain`, `gain_db`, `dynamic_range_db`, `noise_margin_db`, `gamma` y `tgc`
   (`SCANNER_RANGES`). Con un conjunto generado con `--raw`, `--reprocesar` mide cualquier combinación sin repetir la
   FDTD (añadirla a `RANGE_PRESETS` del benchmark), también la TGC y la composición incoherente.
3. **Grano en mm**: es lo que más separa de UltraBones100k y sólo baja con la frecuencia. La sonda real trabaja en
   5-18 MHz (modo Res: la parte alta) y el dataset simula 2.5-5 MHz, por debajo de toda su banda. Para imitar ese
   equipo, `f_range` cerca de 5 MHz (coste ~2 veces el del dataset por defecto) y, si el tiempo lo permite, ≥ 7 MHz
   (~13 veces 3 MHz). Frente al hombro, el grano de 2.5-5 MHz ya es parecido.
4. **Anatomía**: mezclar presets con músculo sobre el hueso (`antebrazo`, `muslo`) si las imágenes clínicas son de
   peroné, radio o fémur; la tibia anteromedial sí es así de superficial.
5. **Con datos clínicos** (muñeca pediátrica, fracturas): repetir esta comparación con `--real-dir` antes de entrenar,
   con el rango dinámico y la frecuencia del preset del equipo.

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

- Dos fuentes reales, ninguna con fracturas ni niños: UltraBones100k (un equipo, cadáveres, ~10 fotogramas por
  pierna muy correlacionados, 14 piernas) y el hombro (5 voluntarios sanos, equipo sin documentar, cortes de un
  volumen reconstruido, ~9 por volumen y 14 volúmenes). `REAL_LIKE_RANGES` está ajustado a la primera; con otro
  equipo puede alejar en vez de acercar (lo hace con el hombro).
- No verificados: frecuencia central del modo Res, curva de gris, qué hace SuperCompound y la TGC del equipo de
  UltraBones100k; nada del equipo del hombro. La composición incoherente es un modelo de la composición espacial, no
  su implementación.
- F se eligió mirando 20 anatomías de antebrazo tras probar ~10 variantes; en las otras 20 y en la tibia no mejora la
  distancia de forma significativa (sí varias medianas). G se probó una sola vez frente al hombro. Las imágenes de una
  sola onda plana de los conjuntos guardados no se componen (en el generador, sí).
- Simulación a 2.5-5 MHz frente a una sonda de 5-18 MHz: el grano y el espesor del eco se comparan en mm; la
  extrapolación en 1/f se ha comprobado a 7 MHz con una sola anatomía, no a 10 MHz.
- 40 imágenes por conjunto de antebrazo y 20 de 40 en la tibia (de ellas, 8-12 con todas las métricas): los
  percentiles y la distancia de la tibia son orientativos; los conjuntos de antebrazo comparten anatomías (las
  diferencias entre ellos son sólo del ecógrafo).
- El conjunto completo de UltraBones100k (con máscaras óseas de TAC y la tibia separada) no se ha podido usar: Hugging
  Face sirve los ZIP desde un CDN que el proxy de este entorno bloquea.
