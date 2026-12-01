# Aplicación de navegador: estudios sobre el cuerpo entero

```bash
python -m wavesim.app                 # abre el navegador en http://127.0.0.1:<puerto libre>/
python -m wavesim.app --no-browser --port 8000 --body parametric --workers 2
```

Un servidor local (sólo biblioteca estándar de Python, escucha **sólo en
127.0.0.1**) sirve una página con el cuerpo humano en 3D. Se elige la zona, se
coloca con el ratón una sonda o fuente a la distancia y con el ángulo que se
quiera, se elige el estudio (ecografía, transmisión de ultrasonido, radiografía,
TAC, microondas, luz, RM, EIT), se pueden poner fracturas en los huesos largos,
y el resultado se ve en un panel y **situado en su plano dentro de la escena
3D**. Funciona sin internet: three.js r160 (licencia MIT, `static/vendor/three/LICENSE`
y sumas SHA-256 en `README.txt`) va dentro del paquete.

![Cuerpo entero](img/app_cuerpo.png)

## Uso

1. **Cuerpo**: arrastrar gira la vista, la rueda acerca, el botón derecho
   desplaza. Las capas (piel, músculo, hueso, órganos) se encienden y apagan y
   tienen su opacidad. El selector **Región** («Pierna derecha», «Brazo
   izquierdo», «Cabeza»...) encuadra la cámara.
2. **Sonda**: en modo «Colocar sonda», un clic en la piel coloca la sonda
   apoyada en la normal de la superficie y con su eje largo a lo largo del
   hueso más cercano (ecografía longitudinal). Los deslizadores giran la sonda
   (ángulo de ataque, inclinación lateral, rotación alrededor del haz) y el
   modo «Girar sonda» muestra un manipulador de giro (los deslizadores lo
   siguen). La **distancia a la piel** depende del estudio: 0-30 mm de gel en
   ecografía (0 = contacto), 0.3-1.5 m de fuente a piel en radiografía, 0-200 mm
   de antena en microondas. Se dibuja el plano de imagen, el cono de rayos X
   o la caja de la simulación.
3. **Estudio**: el formulario se genera con los parámetros que declara cada
   modalidad en el backend (`/api/modalities`). Antes de lanzar se ve la
   **estimación** de tiempo, memoria, celdas y `dx`; si no cabe en memoria
   (límite 3 GB por trabajo) se avisa y se sugiere qué bajar (frecuencia,
   volumen, resolución, usar el corte 2D). «Simular» lanza el trabajo en un
   proceso aparte con barra de progreso y botón de cancelar; una petición
   idéntica a otra ya hecha sale de la caché.
4. **Fracturas**: en modo «Fractura», clic en un hueso, elegir el tipo
   (`FRACTURE_KINDS_3D`) y la posición a lo largo del hueso (mm desde el
   extremo proximal) y «Añadir». Los demás parámetros (grosor, desplazamiento,
   hematoma...) toman los rangos típicos de `random_fracture_3d` con semilla fija.
5. **Resultado**: imágenes con su escala y una tabla de metadatos; la imagen
   principal aparece texturizada en su plano en 3D («Encuadrar el resultado en
   3D»). Clic en una imagen la amplía.

![Sonda en la pierna y ecografía en su plano](img/app_ecografia.png)

| Ecografía 2 MHz de la espinilla (tibia a ~6 mm) | Radiografía AP con fractura desplazada de tibia |
|---|---|
| ![](img/app_ecografia_imagen.png) | ![](img/app_radiografia_imagen.png) |

![Radiografía: cono y detector en la escena](img/app_radiografia.png)

## Con el atlas real (`--body atlas`)

Probado en Chromium con `node benchmarks/app_e2e.js --body atlas --todas`: sonda sobre la espinilla derecha,
fractura desplazada de tibia puesta desde el panel y las ocho modalidades, todas terminan sin error.

| Estudio (tibia derecha, fractura a 210 mm) | Tiempo medido |
|---|---|
| Ecografía 2 MHz, 3 ángulos (307 × 345) | 97 s |
| Ecografía matricial 3D 1 MHz, 10 mm, 20 mm de profundidad (200 × 84 × 84) | 404 s (estimado 5.4 min) |
| Transmisión 0.5 MHz | 16 s |
| Radiografía 60 kVp, 4 mAs, vóxel 0.75 mm (155 × 267 × 267) | 32 s |
| TAC 90 proyecciones, vóxel 1.5 mm (80 × 80 × 27) | 26 s |
| Microondas 1 GHz, caja 60 mm | 30 s |
| Luz 800 nm, 10⁵ fotones | 24 s |
| RM T2, 160 mm | 8 s |
| EIT 16 electrodos, celda 2 mm | 36 s |

![Cuerpo del atlas](img/app_atlas_cuerpo.png)

| Ecografía 2D | Ecografía matricial 3D |
|---|---|
| ![](img/app_atlas_ecografia.png) | ![](img/app_atlas_matricial.png) |

| Radiografía con fractura de tibia | RM |
|---|---|
| ![](img/app_atlas_radiografia.png) | ![](img/app_atlas_rm.png) |

![EIT: cambio de admitividad por la fractura](img/app_atlas_eit.png)

**Lateralidad.** El marco del cuerpo (x = izquierda del sujeto, y = anterior, z = arriba) es levógiro: no hay
rotación propia que lo lleve al de three.js, así que el visor dibuja todo bajo un grupo con `x` invertida
(si no, el cuerpo saldría en espejo: visto de frente, la izquierda del sujeto a la izquierda de la pantalla). El
manipulador de giro de la sonda trabaja sobre un apoderado en coordenadas de pantalla. Comprobado con el atlas
(`tests/test_body_atlas.py`): corazón, estómago, bazo, colon descendente y riñón izquierdo en x > 0; hígado,
vesícula, apéndice y riñón derecho en x < 0; todos los huesos y regiones «derecho/izquierdo» en su lado; las
mallas tienen volumen firmado positivo. Una pega del propio BodyParts3D: los músculos «Left/Right flexor pollicis
brevis» llevan el lado cambiado (no afecta a ninguna modalidad). El cuerpo paramétrico sigue el mismo convenio.

## Qué simula cada modalidad

| Modalidad | Solver | Geometría | Aproximaciones |
|---|---|---|---|
| Ecografía (0.5-15 MHz; lineal, convexa, matricial; onda plana compuesta o focalizada) | `ultrasound.simulate_scan` (elastodinámica FDTD 4.º orden, GSLS, CPML) | Corte 2D en el plano de la sonda, `dx = 1450 m/s / (f · ppw)` (ppw = 7 por defecto) | Haz invariante en elevación; la convexa es una lineal con ondas planas a ±20°; el hueco sonda-piel es gel o agua (el aire exterior se sustituye); la matricial usa `scan3d.simulate_scan_3d` (FDTD 3D, plano central x-z; si el módulo faltara se avisa y se hace el corte 2D) |
| Transmisión de baja frecuencia (0.1-1.5 MHz) | `ultrasound.ElasticSolver` | Corte 2D que atraviesa el miembro: emisor en la sonda, fila de receptores al otro lado | Presión máxima en el plano, trazas y tiempo de vuelo en el receptor central |
| Radiografía (40-150 kVp, mAs, filtro Al) | `em.xray3d.acquire3d` (Siddon, policromático, panel plano, Poisson) | Fuente en la posición elegida, detector perpendicular al rayo central detrás del cuerpo; volumen del grosor del cuerpo a lo largo del rayo | Sólo radiación primaria (sin scatter ni rejilla); fotones por píxel = mAs × fluencia a 1 m (`simulate.fluence_per_mas_1m`: kerma de tubo 50 µGy/mAs a 80 kVp y 2.5 mm Al, ∝ kVp², dividido por el kerma por fotón del espectro de Kramers; ~8·10⁵ fotones/mm²/mAs a 80 kVp) — **los 50 µGy/mAs son de memoria (40-100 típico), no verificados** (sólo fijan el ruido) |
| TAC de haz cónico | `em.xray3d.ct_scan3d` (FDK) | Volumen alrededor del hueso más cercano, órbita de 360° alrededor de su eje | Sin scatter ni movimiento; se muestran el corte transversal y el longitudinal en UH |
| Microondas (0.1-10 GHz, polarización) | `em.fdtd3d.Maxwell3DSolver` (Yee 3D, CPML, TF/SF) | Caja 3D desde la antena hasta atravesar el cuerpo; `dx = λ_tejido / ppw` (10) | Onda plana de incidencia normal (la antena no se modela); el cuerpo se recorta en las caras z de la caja de campo total; SAR relativo y \|E\| en el plano de la sonda |
| Luz (400-1400 nm) | `em.montecarlo` (o `em.optics` difusión) | Corte 2D en el plano de la sonda, haz fino que entra por la piel | 2D (el haz fino es una línea en elevación); n = 1.4 en todo el tejido |
| RM (secuencias de `mri.SEQUENCES`, 1.5/3 T) | `mri.mri_scan` (analítico o Bloch) | Corte por el hueso más cercano: plano de la sonda, axial, coronal, sagital o transversal al hueso | Corte de una celda de grosor; sin bobinas ni movimiento (salvo Bloch) |
| EIT (1-1000 kHz, 8-32 electrodos) | `em.quasistatic` (COCG + multigrid) | Corte transversal al hueso más cercano, sólo el miembro que contiene ese punto, anillo de electrodos en su piel | 2D (corriente por metro), electrodos ideales; con fractura, reconstrucción de diferencias frente al mismo corte sano |

## Cuerpo

`wavesim/body/model.py` define la interfaz común (`BodyModel`: `meshes`,
`bones`, `regions`, `sample`). La app usa el atlas BodyParts3D
(`wavesim.body.atlas`) si está instalado y descargado; si no, el **cuerpo
paramétrico** (`wavesim/body/parametric.py`) y lo avisa en la cabecera:

- extremidades con `phantoms.limb_3d` (fémur; tibia y peroné; húmero con una
  sección propia; radio y cúbito), con su rugosidad, vasos, tipo de cuerpo y
  todas las fracturas;
- tronco, cuello, cabeza, articulaciones, manos y pies analíticos con columna,
  costillas, pulmones, corazón, hígado, riñones y encéfalo (con tejidos
  sustitutos mientras `materials` no tenga los de órganos: aire en el pulmón,
  músculo en hígado, riñón y encéfalo).

`sample(center, axes, size, dx)` devuelve el fantoma en el marco de la sonda.
Cada extremidad se rasteriza con `limb_3d` en una malla alineada con ella que
cubre sólo la parte de la caja que cae dentro; si esa malla pasara de 12 M
celdas (caja muy girada y celda fina) se rasteriza con celda mayor
(`meta["anatomy_dx"]`) y se lee por vecino más cercano. Las fracturas sólo se
pueden poner en los huesos largos de las extremidades.

## Límites de tamaño y tiempo

Medidos en este equipo (4 núcleos compartidos, Numba con 2 hilos):

| Estudio | Malla | Tiempo |
|---|---|---|
| Ecografía 2 MHz, 25 × 30 mm, 3 ángulos | 307 × 345 (dx 0.104 mm) | 27-60 s (≈ 1.2 min estimado) |
| Ecografía 1 MHz, 8 × 10 mm, 1 ángulo (prueba) | ~90 × 100 | ~4 s |
| Radiografía 200 × 200 mm, vóxel 0.75 mm | 141 × 267 × 267 | 12-17 s |
| Radiografía 200 × 200 mm, vóxel 1 mm | 106 × 200 × 200 | 3-5 s |
| Microondas 1 GHz, caja 20 mm (prueba) | ~40 × 15 × 15 | ~5 s |
| EIT 8 electrodos, celda 3 mm (prueba) | ~35 × 35 | ~4 s |

- La ecografía 2D crece con f³ (celdas ∝ f², pasos ∝ f): a 5 MHz y 40 mm
  de profundidad son varios minutos por ángulo; a 15 MHz conviene una ventana
  de pocos mm. La 3D cuesta del orden de 1000 veces más (n³ celdas).
- Microondas: celdas ∝ f³; por encima de ~5 GHz la caja debe ser de pocos
  cm (la penetración es de pocos mm). Memoria ≈ 150 B/celda.
- El límite de memoria por trabajo es 3 GB (`simulate.MEMORY_LIMIT`); por
  encima, la app no lanza el trabajo y propone alternativas.
- La estimación de tiempo usa costes por celda y paso medidos y se recalibra
  con cada trabajo terminado (media móvil del cociente real/estimado por
  modalidad). El primer trabajo de cada proceso compila los núcleos de Numba
  (unos segundos más).

## API

| Ruta | Qué devuelve |
|---|---|
| `GET /api/body` | Mallas (vértices `float32` y caras `uint32` little-endian en base64), límites y aviso |
| `GET /api/regions`, `/api/bones`, `/api/modalities` | Regiones (cajas), huesos (ejes), modalidades con parámetros y rangos |
| `POST /api/estimate` | Plan: caja, `dx`, celdas, memoria, tiempo, avisos, sugerencias y geometría de previsualización |
| `POST /api/simulate` | `job_id` (o el de una petición idéntica ya hecha); 413 si no cabe en memoria |
| `GET /api/job/<id>`, `POST /api/job/<id>/cancel` | Estado, etapa y progreso; cancelación |
| `GET /api/result/<id>`, `/api/result/<id>/<n>.png` | Metadatos, capas 3D (planos con imagen, líneas, cajas, puntos) e imágenes |

La petición es `{"modality", "params", "pose": {"skin_point", "beam", "x_axis",
"distance"}, "fractures": [{"bone", "kind", "position"}]}` en coordenadas del
cuerpo (metros; origen entre los pies, +z arriba, +y anterior, +x izquierda
del sujeto).

Seguridad: sólo 127.0.0.1, cabecera `Host` local obligatoria (contra *DNS
rebinding*), peticiones de como mucho 1 MB y ningún fichero fuera de
`wavesim/app/static/`. La cancelación es cooperativa: los solvers de onda la
comprueban cada 50 pasos; rayos X, Monte Carlo y EIT sólo entre etapas.

## Pruebas

- `tests/test_app.py` (~30 s): interfaz del cuerpo paramétrico, `sample` en
  marcos orientados (girar la sonda 90° gira el fantoma), fractura en
  coordenadas del hueso, cada modalidad con parámetros mínimos produce
  imagen, aviso de memoria, cancelación, API completa y seguridad básica.
- `node benchmarks/app_e2e.js [--body atlas --todas]` (~1-2 min; con atlas y todas las modalidades ~15 min): Playwright abre la app en Chromium,
  encuadra la pierna derecha, coloca la sonda con un clic, lanza una
  ecografía y, tras poner una fractura de tibia desde el panel, una
  radiografía, y guarda `docs/img/app_*.png`.

## Pendiente

- Ecografía 3D con la sonda matricial: funciona con el atlas (404 s para 10 mm × 20 mm a 1 MHz), pero la imagen
  del plano central es gruesa (dx 0.2 mm) y el coste crece con n³.
- Encuadre del resultado: para cortes pequeños dentro del miembro (EIT, TAC) la cámara queda dentro de la pierna
  y se ve a través de las capas.
- Fracturas en huesos del tronco y la cabeza (el paramétrico sólo las admite en las extremidades). Scatter en la
  radiografía y antena real en microondas no se modelan; la dosis sólo se usa para fijar la fluencia.
