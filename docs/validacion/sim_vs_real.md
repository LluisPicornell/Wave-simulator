# Simulación frente a ecografía real de hueso

Cuánto se parecen las ecografías del dataset (`wavesim/datasets`) a ecografías reales de hueso largo, medido con
estadísticas de imagen objetivas e iguales para las dos fuentes (`wavesim/datasets/realism_metrics.py`,
`benchmarks/sim_vs_real.py`). No hay imágenes clínicas del usuario todavía: la referencia real son imágenes abiertas
de cadáver adulto, **sin fracturas y sin niños**. Mide la distancia de aspecto general (speckle, eco óseo, sombra,
brillo), no la de las fracturas.

## Datos reales

| | |
|---|---|
| Fuente | **UltraBones100k**: Wu L., Cavalcanti N. A., Seibold M., Loggia G., Reissner L., Hein J., Beeler S., Viehöfer A., Wirth S., Calvet L., Fürnstahl P. *UltraBones100k: A reliable automated labeling method and large-scale dataset for ultrasound-based bone surface extraction.* Computers in Biology and Medicine (2025) 110435, doi:10.1016/j.compbiomed.2025.110435. Repositorio https://github.com/luohwu/UltraBones100k |
| Licencia | CC BY 4.0 (`license.txt` del repositorio). Permite redistribuir con atribución; aun así aquí **sólo se guardan estadísticas** y un descargador que baja las imágenes del repositorio original. |
| Imágenes usadas | los 135 fotogramas de ejemplo del repositorio (`AI_ultrasound_segmentation/example_ultrasound_images`, PNG en gris de 8 bits, 118 de 950×811 y 17 de 884×829), ~10 por pierna de 14 piernas de cadáver (tibia, peroné y pie). Sin etiquetas en los ejemplos. |
| Adquisición | Aixplorer Ultimate (SuperSonic Imagine), sonda lineal SL18-5 (5-18 MHz, 50 mm): **no verificado**, tomado del resumen del artículo por un buscador (arXiv bloqueado aquí). Píxel 0.05392 mm (script de reconstrucción 3D del repositorio), comprobado con la marca vertical del borde derecho: 93 px = 5.0 mm en los dos tamaños. 51 mm de ancho y 44 mm de profundidad. |
| Rango dinámico, frecuencia | desconocidos. Se suponen 60 dB y 10 MHz (**no verificados**); sólo afectan a las métricas en dB y en λ, no a las de gris ni a las de mm. |

El dataset completo (~100 000 fotogramas, 42 GB, con máscaras de hueso derivadas de TAC) está en Hugging Face, que
el proxy de este entorno bloquea; tampoco eran accesibles Zenodo, figshare, Mendeley Data, OSF, Kaggle, Dryad,
PhysioNet ni arXiv. En GitHub no se encontraron ecografías abiertas de fracturas ni de muñeca pediátrica (búsquedas
«ultrasound fracture», «wrist ultrasound», «distal radius ultrasound», «bone ultrasound dataset»): la comparación
con fracturas y con niños queda pendiente de datos.

Descarga (sólo la carpeta de ejemplos, ~100 MB con el historial de git, medido; a `outputs/real_us/ultrabones100k`, ignorado por git):

    python benchmarks/sim_vs_real.py --descargar

## Método

Todas las métricas se calculan sobre el gris mostrado `g ∈ [0, 1]` (lo que recibe una red) con el tamaño del píxel
en mm. Simuladas: `g = (dB + DR)/DR` con el rango dinámico sorteado de cada muestra (el mapa lineal de un escáner).
Reales: el PNG tal cual, sin las 20 columnas de la derecha (marca de escala).

- **Superficie ósea**: detector sin etiquetas de «pico con sombra» (`detect_bone_surface`): en cada columna, la fila
  que maximiza `g(z) − media(g[z+1 mm, z+6 mm])`, aceptada si el contraste pasa de 0.15, el pico está en el 10 % más
  brillante de la imagen y lo de debajo es menos de la mitad del pico; después, limpieza por continuidad lateral
  (tramos ≥ 2 mm). En las simuladas acierta la profundidad del fantoma con 0.15-0.30 mm de error mediano; en las reales
  se revisó a ojo en 6 fotogramas (sigue la cortical y descarta casi todas las fascias). En las simuladas se repite
  todo con la **superficie conocida** del fantoma (máximo a ±1 mm de su profundidad) para ver si el detector sesga.
- **Speckle** (tejido entre la piel y 1 mm sobre el hueso, parches de 2 mm sin recorte): desviación del gris (no
  depende del DR), desviación del log en dB (5.57 dB en speckle de Rayleigh), SNR de la envolvente `10^(dB/20)` (1.91)
  y m de Nakagami de la intensidad (1).
- **Grano**: FWHM de la autocovarianza de la envolvente en el parche, axial y lateral.
- **Hueso**: gris del pico, contraste frente a la mediana del tejido 1-5 mm por encima, espesor a −6 dB.
- **Sombra**: mediana 2-6 mm bajo la superficie menos la del tejido de encima; fracción en el negro (`g ≤ 0.02`).
- **Imagen**: momentos del gris, fracción en el negro y saturada, gris mediano del 10 % más profundo.
- **Distancia de Fréchet** entre gaussianas ajustadas a 12 métricas (estandarizadas), con su referencia: la misma
  distancia entre un subconjunto de reales del tamaño de las simuladas y el resto (mediana de 50 sorteos).

Simulaciones (`--generar`, 4 procesos; semilla 0):

- **A** — dataset por defecto: tibia, ecógrafo aleatorio (`randomize=True`, 2.5-5 MHz), cuerpos y fracturas sorteados,
  16 imágenes (18 min). La tibia anteromedial tiene sólo piel y grasa sobre el hueso (4-8 mm): hay poco tejido
  homogéneo donde medir speckle.
- **B** — igual con `--preset antebrazo` (6 mm de músculo; hueso a ~12 mm, como la mediana real), 12 imágenes.
- **C** — B con ganancia −20..−6 dB, DR 50-75 dB y `noise_margin_db` −6..+6 dB (primer intento), misma semilla:
  mismas anatomías y mismo resto del ecógrafo.
- **D** — B con `--calibrado` (`REAL_LIKE_RANGES`: C con ganancia −14..0 dB y realce de bordes 0.1-0.4), misma
  semilla. Cada conjunto de antebrazo, ~22 min.

## Resultados

Mediana [p10, p90] por imagen (`metricas_<nombre>.json`). En gris salvo unidad; dB y λ de las reales con DR = 60 dB
y 10 MHz supuestos. La distancia de Fréchet usa sólo las simuladas con todas las métricas (7-12) y su referencia
(entre paréntesis) es la de un grupo de reales del mismo tamaño frente al resto: ~4-6 sin diferencia de fondo.

| Métrica | Real (n = 135) | A: tibia | B: antebrazo | C: ganancia −20..−6 | D: `REAL_LIKE_RANGES` |
|---|---|---|---|---|---|
| Desv. del gris en tejido blando (parches de 2 mm) | 0.0527 [0.0406, 0.0675] | 0.124 [0.0605, 0.196] | 0.113 [0.0525, 0.156] | 0.155 [0.0601, 0.173] | 0.131 [0.0572, 0.159] |
| Desv. del log en tejido blando (dB) | 3.16 [2.43, 4.05] | 6.64 [3.44, 9.57] | 5.43 [3.41, 8.6] | 8.73 [4.26, 10.1] | 7.63 [4.05, 10.4] |
| SNR de la envolvente | 2.54 [1.78, 3.37] | 1.54 [0.75, 2.49] | 1.76 [0.986, 2.61] | 1.02 [0.766, 2.1] | 1.13 [0.745, 2.23] |
| m de Nakagami | 1.26 [0.588, 2.49] | 0.813 [0.19, 1.57] | 0.658 [0.234, 1.82] | 0.308 [0.187, 0.863] | 0.4 [0.232, 1.15] |
| Grano axial (FWHM) (mm) | 0.293 [0.269, 0.314] | 0.367 [0.235, 0.429] | 0.329 [0.22, 0.43] | 0.353 [0.234, 0.43] | 0.354 [0.253, 0.43] |
| Grano lateral (FWHM) (mm) | 0.637 [0.563, 0.741] | 1.08 [0.775, 1.82] | 0.886 [0.618, 1.04] | 1.35 [0.821, 1.7] | 1.15 [0.832, 1.5] |
| Grano axial (λ) | 1.9 [1.74, 2.04] | 0.814 [0.693, 1.18] | 0.777 [0.618, 1.09] | 0.85 [0.739, 1.11] | 0.839 [0.717, 1.12] |
| Grano lateral (λ) | 4.14 [3.66, 4.81] | 2.77 [1.46, 4.81] | 2.14 [1.49, 2.98] | 2.97 [2.09, 5.38] | 2.96 [1.97, 3.82] |
| Columnas con hueso detectado | 0.386 [0.218, 0.64] | 0.947 [0, 1] | 0.47 [0, 0.915] | 0.654 [0.275, 0.915] | 0.75 [0.217, 0.941] |
| Profundidad de la superficie (mm) | 12.4 [6.54, 20.9] | 4.7 [4.14, 7.81] | 12.7 [10.6, 15.1] | 12.5 [9.62, 17.6] | 12.7 [11, 18] |
| Contraste hueso − tejido (gris) | 0.439 [0.29, 0.606] | 0.41 [0.271, 0.569] | 0.489 [0.462, 0.726] | 0.487 [0.346, 0.591] | 0.459 [0.386, 0.617] |
| Contraste hueso − tejido (dB) | 26.4 [17.4, 36.4] | 19.6 [14.9, 27.8] | 29.9 [24.5, 37.7] | 30 [23.4, 38.6] | 30.3 [23.8, 35.2] |
| Espesor del eco cortical (−6 dB) (mm) | 0.515 [0.389, 0.717] | 0.453 [0.29, 0.57] | 0.379 [0.272, 0.505] | 0.367 [0.282, 0.481] | 0.394 [0.303, 0.489] |
| Espesor del eco cortical (λ) | 3.35 [2.53, 4.66] | 0.916 [0.758, 1.45] | 0.919 [0.714, 1.16] | 0.918 [0.664, 1.29] | 0.93 [0.754, 1.35] |
| Sombra − tejido (gris) | -0.184 [-0.293, -0.0247] | -0.233 [-0.384, -0.127] | -0.122 [-0.182, -0.0341] | -0.117 [-0.167, -0.0381] | -0.151 [-0.187, -0.0763] |
| Sombra − tejido (dB) | -11.1 [-17.6, -1.48] | -12.7 [-21.4, -6.04] | -5.83 [-11.1, -1.8] | -7.22 [-11.5, -2.18] | -9.52 [-12.5, -4.45] |
| Sombra en el negro | 0.00436 [0, 0.182] | 0.0462 [0, 0.108] | 0.0569 [0, 0.147] | 0.269 [0.000195, 0.576] | 0.198 [0, 0.466] |
| Gris del eco óseo | 0.776 [0.584, 0.902] | 1 [0.88, 1] | 1 [0.805, 1] | 0.691 [0.581, 0.814] | 0.734 [0.636, 0.844] |
| Gris del tejido sobre el hueso | 0.318 [0.147, 0.473] | 0.538 [0.407, 0.728] | 0.328 [0.267, 0.538] | 0.177 [0.0743, 0.329] | 0.248 [0.176, 0.414] |
| Gris medio | 0.148 [0.0856, 0.249] | 0.379 [0.224, 0.476] | 0.396 [0.295, 0.581] | 0.178 [0.139, 0.344] | 0.226 [0.195, 0.428] |
| Desv. del gris | 0.162 [0.125, 0.201] | 0.204 [0.161, 0.259] | 0.208 [0.148, 0.242] | 0.179 [0.154, 0.208] | 0.206 [0.175, 0.217] |
| Asimetría del gris | 1.16 [0.565, 1.9] | 0.952 [0.308, 1.45] | 0.842 [-0.0912, 1.07] | 0.928 [0.604, 1.57] | 0.715 [0.385, 1.14] |
| Fracción de la imagen en el negro | 0.303 [0.0939, 0.517] | 0.031 [0, 0.121] | 0.0225 [0, 0.0952] | 0.235 [0.00609, 0.343] | 0.163 [0.00163, 0.239] |
| Fracción saturada | 0 [0, 0] | 0.0107 [0, 0.0428] | 0.0189 [0, 0.0633] | 0 [0, 0] | 0 [0, 0.000557] |
| Gris del 10 % más profundo | 0 [0, 0.0416] | 0.212 [0.104, 0.372] | 0.27 [0.129, 0.38] | 0.0272 [0, 0.115] | 0.0546 [4.98e-10, 0.164] |
| Imágenes con hueso detectado | 134/135 | 13/16 | 9/12 | 12/12 | 11/12 |
| Distancia de Fréchet (referencia real-real) | — | 74 (6.3) | 52 (4.7) | 49 (3.9) | 50 (3.9) |

![Distribuciones de las métricas, real frente a D](sim_vs_real.png)

Figura: `python benchmarks/sim_vs_real.py --sim-dir outputs/sim_vs_real/antebrazo_calibrado2` (sólo distribuciones).

**Se parece** (dataset por defecto, A y B):

- Contraste del eco óseo frente al tejido en gris: 0.41-0.49 frente a 0.44; en dB 20-30 frente a 26 (con DR supuesto).
- Sombra posterior en la tibia: −12.7 dB frente a −11.1 dB.
- Espesor del eco cortical: 0.38-0.45 mm frente a 0.52 mm (−13 a −26 %); grano axial 0.33-0.37 mm frente a 0.29 mm
  (+13 a +25 %). En λ difieren 2-4 veces, pero la frecuencia real (5-18 MHz) no se conoce: en mm, que es lo que ve
  una red con el mismo píxel, están cerca.
- El detector de hueso encuentra la superficie a 0.15-0.30 mm de la del fantoma: las cifras de hueso y sombra no
  dependen mucho del detector (con la superficie conocida, contraste y sombra cambian ≤ 0.07 de gris).

**Difiere** (medido):

1. **El eco óseo satura**: gris del pico 1.0 frente a 0.78, y 1-2 % de la imagen saturada frente a 0. La ganancia
   (−6..+12 dB respecto al máximo de la imagen) deja sin margen al hueso; el equipo real lo deja ~13 dB por debajo
   del blanco (con el DR supuesto).
2. **El ruido llena el fondo y las sombras**: el 10 % más profundo queda en gris 0.21-0.27 frente a 0 (las reales
   llegan al negro), y en 3 de 16 (A) y 3 de 12 (B) imágenes el hueso **no se distingue** (sin sombra: el ruido a
   17-19 dB sobre el suelo iguala al tejido; casi siempre a 4.7-4.9 MHz), frente a 1 de 135 reales. La sombra de B
   es la mitad de profunda (−5.8 dB frente a −11.1 dB). La imagen entera es más clara (gris medio 0.38-0.40 frente a
   0.15) y casi nada está en el negro (2-3 % frente a 30 %; parte de esa diferencia es el campo real más profundo,
   44 mm frente a 20-30 mm). El ajuste de `noise_margin_db` (4-20 dB) evitaba un negro uniforme bajo el hueso como
   atajo para la red, pero las reales sí tienen ese negro.
3. **Speckle más rugoso**: desviación del gris en el tejido 0.11-0.12 frente a 0.053 (×2.1-2.4; no depende del DR
   supuesto); m de Nakagami 0.66-0.81 frente a 1.26. Por imagen, las simuladas con suavizado de speckle ≥ 1 px y sin
   realce de bordes dan 0.046-0.065, como las reales; con realce de bordes o sin suavizado, 0.12-0.19. Las reales
   parecen tener reducción de speckle o composición espacial del equipo (**no verificado**).
4. **Grano lateral más grueso**: 0.89-1.08 mm frente a 0.64 mm: es la frecuencia (2.5-5 MHz frente a 5-18 MHz) y la
   apertura, no el posprocesado.
5. **Tejido sobre la tibia más claro** (0.54 frente a 0.32): sobre la cara anteromedial de la tibia sólo hay piel y
   grasa, con interfaces brillantes, y no hay dónde medir speckle; con 6 mm de músculo (B) el gris del tejido coincide
   (0.33). Es anatomía distinta de la real (peroné y pie con músculo), no un defecto demostrado.

**Calibración (C, D; mismas anatomías y semilla que B).** C (ganancia −20..−6 dB, DR 50-75 dB, ruido −6..+6 dB)
oscurece demasiado el tejido (0.18) y lleva al negro el 27 % de las sombras. D (`REAL_LIKE_RANGES`: ganancia
−14..0 dB, DR 50-75 dB, `noise_margin_db` −6..+6 dB, realce de bordes 0.1-0.4) corrige 1 y 2: pico óseo 0.73
(real 0.78) sin saturación, fondo 0.05 (real 0), hueso visible en 11 de 12, sombra −9.5 dB (real −11.1), gris medio
0.23 (0.15) y 16 % en el negro (30 %); el tejido queda algo oscuro (0.25 frente a 0.32). No corrige 3 ni 4 (speckle
0.13, grano lateral 1.15 mm), que dominan la distancia de Fréchet: 52 → 50 frente a ~4 entre reales.

## Recomendaciones

1. **Ganancia, rango dinámico y ruido**: generar con `scanner_ranges=REAL_LIKE_RANGES` (`wavesim.datasets`) cuando el
   objetivo sean imágenes como éstas. No se cambia el valor por defecto: hay una sola fuente real (un equipo,
   cadáveres), cambiaría el hash y las cifras ya medidas de `docs/dataset.md`. Si el equipo clínico es desconocido,
   una opción intermedia es unir los dos rangos (ganancia −14..+12 dB, ruido −6..+20 dB) para cubrir ambos aspectos
   (**no medido**).
2. **Speckle**: subir la probabilidad del suavizado de speckle (hoy 0.5) a ~0.8-1 con σ ≥ 1 px y bajar la del realce
   de bordes (hoy 0.4); o simular composición espacial con más ángulos. Las probabilidades no están en
   `SCANNER_RANGES`: es un cambio de código que hay que medir con este benchmark (objetivo: desviación del gris
   ~0.05-0.07 en tejido, m de Nakagami ~1).
3. **Grano lateral**: sólo baja con más frecuencia o más apertura. 7 MHz cuesta ~6 veces lo de 3 MHz
   (`docs/dataset.md`); alternativa barata: `f_range` con más peso cerca de 5 MHz y `fill` alto.
4. **Anatomía**: mezclar presets con músculo sobre el hueso (`antebrazo`, `muslo`) si las imágenes clínicas son de
   peroné, radio o fémur; la tibia anteromedial sí es así de superficial.
5. **Con datos clínicos** (muñeca pediátrica, fracturas): repetir esta comparación con `--real-dir` antes de entrenar;
   las cifras de este documento son de adultos de cadáver.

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
- Frecuencia real mucho más alta que la simulada (5-18 MHz frente a 2.5-5 MHz): el grano y el espesor del eco se
  comparan en mm, que es lo que ve una red con el mismo tamaño de píxel, pero no separan física de procesado.
- Rango dinámico y curva de gris del equipo real desconocidos: las cifras en dB de las reales son aproximadas.
- Pocas simulaciones (12-16 por conjunto, ~1-2 min de núcleo por imagen): los percentiles son orientativos.
