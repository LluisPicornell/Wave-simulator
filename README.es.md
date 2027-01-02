# Wave-simulator

[English](README.md) | **Español**

Simulador de ondas a través de tejidos humanos. Sirve para estudiar si el
ultrasonido, las microondas, la luz, los rayos X o la resonancia magnética
permiten ver el interior de una extremidad (en concreto, **fracturas óseas**)
y con qué facilidad. También sirve para generar imágenes sintéticas
etiquetadas con las que entrenar una red neuronal detectora de fracturas.

Trabaja en cortes 2D de una extremidad y en un **cuerpo entero en 3D** con sus
órganos: ultrasonido focalizado, ondas de radio y microondas, radiografía y TAC,
resonancia magnética, luz, corrientes entre electrodos, dosis de radioterapia y de
medicina nuclear, y calentamiento. Está escrito en Python + NumPy, con Numba y
tarjeta gráfica (OpenCL) opcionales. Se puede usar con una aplicación gráfica,
un pequeño lenguaje de escenas, una consola o Python.

## Qué simula y con qué física

Cada tipo de onda necesita una física distinta. Usar la equivocada daría
resultados sin sentido (por ejemplo, resolver los rayos X como onda en una
malla exigiría unos 10¹⁰ puntos por milímetro).

| Modalidad | Física | Módulo |
|---|---|---|
| **Ultrasonido** (0.5-15 MHz) | Elastodinámica completa: ondas P y S, conversión de modo en el hueso, reflexión y refracción según la impedancia, speckle por microestructura, rugosidad de las superficies. FDTD de 4.º orden, con corrección de la dispersión numérica en `simulate_scan` y `acquire_fmc`. Atenuación viscoelástica GSLS con un peso por mecanismo (2 mecanismos por defecto: error < 3 % frente a la ley α₀·f^y en la banda del pulso). Corrección de la interfaz fluido-sólido a incidencia oblicua. Bordes CPML, con M-PML automática si una capa sólida (cortical) los cruza. Cortical transversalmente isótropa opcional (`anisotropic_bone=True`, desactivada por defecto). Propagación no lineal opcional en los tejidos blandos (Westervelt, B/A por tejido; `nonlinear=True`). | `wavesim.ultrasound` |
| **Imagen de ultrasonido** | Sonda con respuesta de elemento y apodización; onda plana, emisión focalizada y STA; imagen armónica por inversión de pulso (`harmonic=True`); formadores de haz DAS, factor de coherencia, DMAS y SLSC; corrección de velocidad por dos capas; ruido electrónico por canal opcional (`noise_db`); **Doppler** color, potencia y espectral, con la sangre corriendo entre las emisiones de la tanda (con forma de latido y modo vectorial a partir de varios ángulos de onda plana), filtro de pared y estimador de Kasai; métricas de PSF, speckle, CNR y gCNR; captura de matriz completa (FMC) y reconstrucción con cualquier subconjunto de emisores y receptores. | `wavesim.ultrasound` (`transducer`, `scan`, `beamforming`, `doppler`, `quality`, `fmc`) |
| **Ultrasonido 3D** | Mismo esquema (velocidad-tensión, 4.º orden, CPML con M-PML automática en el hueso, GSLS, cortical anisótropa opcional, corrección de interfaz) en malla 3D, con fantoma de tibia tubular y, opcional, porosidad y rugosidad estadísticas del hueso (`variability3d`). Para dominios de pocos cm a ≲ 1 MHz. Ultrasonido focalizado en onda continua con `simulate_focused`: transductor de cuenco o de disco, de uno o muchos elementos, y corrección de las fases a través del hueso. **Ecografía en volumen** con sonda matricial (`simulate_volume`): ondas planas o divergentes, haces con foco y apertura sintética, DAS, CF y DMAS, y moteado con el nivel de retrodispersión calibrado y la ley de frecuencia de cada tejido. | `wavesim.ultrasound.elastic3d`, `focused`, `matrix`, `wavesim.phantoms.limb3d` |
| **Radio y microondas** (10 MHz-300 GHz) | Maxwell FDTD con las dos polarizaciones del plano (TM y TE) y Cole-Cole de Gabriel 1996: banda estrecha (propiedades a f₀) o **banda ancha** con ajuste de Debye multipolo (ADE) en un solo pulso; promedio sub-celda opcional; kernels Numba. Da el campo, la penetración, el SAR y, con una banda, el espectro de absorción de un cuerpo. **En 3D** (`MaxwellSolver3D`), una onda plana, un dipolo, una bobina de una o varias vueltas o un parche cerca del cuerpo entero, con la SAR media en 10 g y los límites de la ICNIRP. | `wavesim.em.fdtd_tm`, `fdtd_te`, `fdtd_dispersive`, `fdtd_te_dispersive`, `maxwell3d` |
| **Baja frecuencia** (< 10 MHz) | Régimen cuasi-estático div(σ* ∇φ) = 0 con la admitividad compleja de Gabriel, electrodos ideales o **modelo completo de electrodo (CEM)**, reconstrucción de diferencias de un paso o **Gauss-Newton** (Tikhonov, Laplaciano, NOSER, TV), **GREIT** entrenado con cada cuerpo, precondicionador multigrid (EIT). En 2D, además, **elementos finitos** sobre triángulos que siguen el contorno, como segunda forma de calcularlo (`calculo: elementos`). **En 3D** (`QuasiStaticSolver3D`), sobre el cuerpo entero: tomografía con uno o varios anillos de electrodos, campo de la estimulación eléctrica en cada tejido, ECG y EEG de un dipolo, músculo con fibras. | `wavesim.em.quasistatic`, `quasistatic3d`, `fem`, `eit`, `multigrid` |
| **Terahercios, IR, visible, UV** | Transporte de luz: difusión, atenuación balística y **Monte Carlo de fotones** (estilo MCML/MCX, Fresnel, resolución temporal opcional, Numba). **En 3D** (`simulate_light`), sobre el cuerpo entero: láser, LED o fibra, y detectores en la piel con el camino y el tiempo de vuelo de la luz. | `wavesim.em.optics`, `montecarlo`, `montecarlo3d` |
| **Rayos X y gamma** (10 keV-10 MeV) | Beer-Lambert con NIST/ICRU-44, espectro de tubo con líneas K, efecto ánodo y filtros de Al/Cu; haz paralelo o en abanico (FBP con vuelta completa o *short scan*, OS-SART con TV) y haz cónico sobre segmentos 3D o el cuerpo entero (radiografía 2D y FDK); radiación dispersa por Monte Carlo (Compton con S(x,Z), Rayleigh) y su corrección en el TAC (`scatter_correction`), en el corte y en el haz cónico, con rejilla antidifusora, y en el corte también con un estimador determinista de primer orden que no es el Monte Carlo que la genera; detector con MTF y ruido; endurecimiento del haz, ruido de Poisson. | `wavesim.em.xray`, `fanbeam`, `conebeam`, `xray_scatter`, `xray_first_order`, `cone_scatter`, `xray_detector` |
| **Radioterapia y medicina nuclear** | Monte Carlo 3D de fotones, electrones, positrones y protones con el transporte acoplado, en el cuerpo entero: haces de acelerador con cuña y colimador de láminas que se ajusta al blanco, intensidad modulada con un optimizador que cumple objetivos por órgano, dosis biológica (EQD2), protones con meseta, 22 radionúclidos en un órgano o en semillas; dosis por órgano e histogramas. | `wavesim.particles` |
| **Resonancia magnética** | Dos motores: ecuaciones de señal analíticas (por defecto, instantáneo) o **Bloch espacial** (`engine="bloch"`) con isocromatos: desplazamiento químico de la grasa, campo B0 por susceptibilidad, T2*, bobina de superficie y ruido en k-space; lectura cartesiana, radial, espiral o eco-planar, con corrección del campo en radial y espiral; respiración y otros movimientos, sangre que corre con perfil parabólico y su velocidad por contraste de fase. Secuencias T1, T2, DP-FS, STIR, GRE, UTE y DWI, con mapa de ADC de dos pesos de difusión y, si se pide, perfusión (IVIM), curtosis y la dirección de las fibras del músculo. **En 3D** (`mri_volume`), sobre el cuerpo entero: varios cortes con pulso selectivo, con o sin interferencia entre vecinos, o un volumen con doble codificación de fase, en cualquier orientación, con el campo dipolar de la susceptibilidad en las tres dimensiones. | `wavesim.mri` |
| **Calentamiento** | Calor que dejan el ultrasonido (lo que disipa el propio modelo viscoelástico, con ondas P y S) y las microondas (SAR), ecuación de Pennes con riego por tejido, en 2D y en 3D, dosis térmica CEM43, riego que responde a la temperatura, coagulación de Arrhenius por tejido, ebullición y carbonización, e índice mecánico del ultrasonido. | `wavesim.thermal` |

### Tejidos

Piel, grasa, músculo, sangre, hueso cortical, hueso trabecular, médula
amarilla, hematoma, médula con edema, callo blando, agua/gel y aire. Cada uno tiene
propiedades acústicas, elásticas, dieléctricas, de rayos X, ópticas y de
RM (`wavesim/materials/`).

### Fantomas con fractura

`wavesim.phantoms` genera cortes longitudinales (tibia, antebrazo, muslo) y
transversales (pierna con tibia y peroné, antebrazo con radio y cúbito,
muslo). Incluyen:

- interfaces rugosas (piel, periostio, endostio) y heterogeneidad interna;
- fracturas transversales, oblicuas, fisuras, conminutas, incompletas y
  desplazadas (escalón cortical);
- fracturas **internas** que no abren la cortical que mira a la sonda:
  intracorticales, de la cortical lejana, contusión ósea trabecular
  (microfracturas y edema, preset `tibia_metafisis`) y fracturas por estrés
  con reacción perióstica o endóstica;
- grieta con superficie rugosa, hematoma perióstico y edema de médula;
- **consolidación** (`with_healing(fractura, semanas)`): el hematoma pasa a
  callo blando, que se osifica desde los extremos hacia la grieta, y dentro del
  canal crece otro callo de la mitad de grosor; pasada la semana 16 la
  remodelación reabsorbe los dos (al año queda el 37 % y a los dos, el 14 %) y
  el canal se recanaliza. El calendario y las propiedades del callo son
  estimaciones;
- **tipos de cuerpo** (`BODY_TYPES`: delgado, normal, sobrepeso, obeso,
  musculoso, anciano osteoporótico) que escalan piel, grasa, músculo y hueso
  según rangos publicados; los datasets los sortean;
- máscara de verdad de terreno de la fractura (para segmentación);
- un **modo realista** opcional (`realism="realista"`, ver más abajo): hueso
  poroso, red trabecular, rugosidad fractal, fascias y periostio.

La misma semilla produce la misma anatomía a cualquier resolución. Así se
puede comparar una modalidad con otra sobre el mismo "paciente".

## Instalación

```bash
pip install -e ".[dev]"         # numpy, matplotlib (+ pytest para los tests)
pip install -e ".[dev,fast]"    # además Numba: ultrasonido ~5x más rápido por hilo, TAC ~40x
pip install -e ".[dev,fast,gpu]"  # además pyopencl, para usar la tarjeta gráfica
pip install -e ".[dev,fast,ml]"   # además PyTorch, para entrenar la red neuronal
```

**Backend rápido opcional (Numba).** Los solvers elástico, de Maxwell, de Bloch,
los Monte Carlo y los proyectores de rayos X usan por defecto
`backend="auto"`: kernels Numba fusionados y paralelos si Numba está instalado,
y NumPy si no. Ambos dan el mismo resultado (los tests los comparan).
`backend="numpy"` fuerza la referencia; `backend="numba"` falla con un error
claro si falta Numba. En el elástico sólo admite float32. La primera ejecución
compila los kernels (unos segundos, luego quedan en caché) y el número de hilos
se controla con `NUMBA_NUM_THREADS`. En Linux, wavesim hace que los hilos en
espera se duerman enseguida (`GOMP_SPINCOUNT=1000`, si no lo has fijado tú): con
otros programas en marcha, la espera activa de OpenMP llega a frenar cada paso
hasta 100 veces.

**Tarjeta gráfica opcional (OpenCL).** El ultrasonido 2D y 3D (ondas, imágenes
de modo B y captura de matriz completa), el haz cónico y la dosis aceptan
`backend="gpu"` (`calculo: grafica` en el lenguaje). Los resultados coinciden con
los de la CPU (en 2D a 2·10⁻⁶ del máximo, en 3D a 2·10⁻⁶), pero sólo se ha
probado con un OpenCL que corre en el procesador, donde no es más rápido que
Numba (×0.5-1.2). No se sabe si lo es en una tarjeta de verdad:
`python benchmarks/gpu_timing.py` lo mide en la tuya
([detalle](docs/validacion/gpu.md)).

**Red neuronal opcional (PyTorch).** `wavesim.datasets.train` entrena un clasificador
(«¿hay fractura?») o una U-Net pequeña («¿dónde?») con los datasets que escribe
`generate_dataset`, y da la sensibilidad por tipo de fractura en muestras que no
ha visto. Todo salvo la red (leer, partir, medir) funciona sin PyTorch. Los
resultados son sólo con imágenes sintéticas
([qué mide y qué no](docs/validacion/red_neuronal.md)).

## Uso rápido

### La aplicación

```bash
wavesim app mis_escenas      # se abre en el navegador; nada sale de tu ordenador
```

![La aplicación](docs/img/app_principal.png)

Monta una simulación con formularios o escribiéndola, mira el montaje antes de
calcular nada y explora los resultados. Dentro de la ventana hay una consola que
admite órdenes de escenas o Python sobre las mismas variables, y un asistente
opcional que escribe y ejecuta escenas a partir de lo que le pidas (Anthropic,
cualquier servicio compatible con OpenAI o un modelo local). Guía:
[`docs/aplicacion.md`](docs/aplicacion.md).

### El lenguaje de escenas

Todo es un archivo de texto corto que define los componentes y las simulaciones:

```onda
cuerpo pierna {
  anatomia: tibia
  fractura { tipo: desplazada, escalon: 1.5 mm }
}
ecografia eco { cuerpo: pierna, frecuencia: 3 MHz }
resonancia rm { cuerpo: pierna, secuencia: STIR }
mostrar pierna, eco, rm
```

```bash
wavesim ejecutar escena.onda     # ejecutarla desde la terminal
wavesim ejemplos                 # veintiocho escenas ya hechas
wavesim ayuda ecografia          # todos los parámetros de una instrucción
```

Las unidades forman parte del lenguaje, las escenas se comprueban antes de
calcular nada y hay variables, funciones, bucles y barridos. Guía:
[`docs/lenguaje.md`](docs/lenguaje.md); todas las instrucciones:
[`docs/referencia.md`](docs/referencia.md).

### Desde Python

```python
from wavesim.phantoms import longitudinal_limb, Fracture
from wavesim.ultrasound import simulate_bmode
from wavesim.em import xray
from wavesim.mri import mri_scan

# Tibia con una fractura desplazada 1 mm
p = longitudinal_limb("tibia", Fracture(displacement=1e-3), width=24e-3, depth=22e-3, dx=0.06e-3)

eco = simulate_bmode(p, f0=3e6, angles=(-8, 0, 8))          # ecografía (1-2 min)
tac = xray.ct_scan(p.replace_tissue("water", "air"))          # TAC (segundos)
rm = mri_scan(p.replace_tissue("water", "air"), "STIR")       # RM (instantáneo)
```

## Ejemplos

Cada script guarda sus figuras en `outputs/`:

| Script | Qué muestra |
|---|---|
| `examples/01_fantomas.py` | Anatomías y todos los tipos de fractura |
| `examples/02_propagacion_ultrasonido.py` | Animación del pulso atravesando la tibia fracturada y mapa de presión máxima (penetración y sombra acústica) |
| `examples/03_ecografia_fractura.py` | Ecografía modo B: sana, fractura desplazada y fisura |
| `examples/04_espectro_penetracion.py` | Penetración en todo el espectro y tabla de pérdidas al cruzar el antebrazo |
| `examples/05_microondas.py` | Campo eléctrico y SAR de 128 MHz a 10 GHz, y cambio por la fractura |
| `examples/06_rayos_x_tac.py` | TAC transversal y longitudinal, y radiografía |
| `examples/07_resonancia.py` | La misma pierna con seis secuencias de RM |
| `examples/08_luz.py` | Luz de 450 a 1450 nm a través del antebrazo |
| `examples/09_generar_dataset.py` | Dataset etiquetado para entrenar una red neuronal |
| `examples/10_impedancia_eit.py` | EIT de una pierna a 50 kHz con 16 electrodos: potencial y densidad de corriente sana vs fracturada, cambio de tensiones de borde y reconstrucción de diferencias |
| `examples/12_realismo.py` | Fantoma básico frente a realista (hueso poroso, trabéculas, fascias) en ecografía, TAC y RM, en adulto sano y anciano osteoporótico |
| `examples/13_luz_montecarlo.py` | Luz en el antebrazo a 800 nm: Monte Carlo de fotones frente a difusión (la difusión falla cerca de la piel iluminada y en las fronteras) |
| `examples/14_rm_artefactos.py` | RM de la pierna con el simulador de Bloch espacial: desplazamiento químico de la grasa y campo B0 de la susceptibilidad, sin y con artefactos |
| `examples/15_consolidacion.py` | La misma fractura a las 1, 4, 8 y 16 semanas en ecografía (con ruido electrónico) y TAC: del hematoma al callo óseo |
| `examples/16_entrenar_red.py` | Entrena un clasificador o un segmentador (PyTorch) con un dataset generado y lo mide en muestras que no ha visto |
| `examples/11_fracturas_internas_baja_frecuencia.py` | ¿Ve el ultrasonido de baja frecuencia (0.25-1 MHz) las fracturas internas que la ecografía no ve? Transmisión a través de la pierna y axial por la cortical, en cuerpo normal y obeso (`--procesos N` para paralelizar; ~8 min con 4) |

### Resultado principal: ¿qué atraviesa un antebrazo de ~47 mm?

Salida de `04_espectro_penetracion.py`: pérdida de intensidad al cruzarlo
entero a incidencia normal, rodeado de agua. Para radio y microondas las
reflexiones se calculan de forma coherente (matriz de transferencia: las capas
más finas que λ interfieren); para el ultrasonido, sumadas por interfaz (el
pulso de banda ancha promedia la interferencia).

| Onda | Pérdida | Comentario |
|---|---|---|
| Ultrasonido 1 MHz / 5 MHz | 15 / 42 dB | Atraviesa, pero el hueso refleja y atenúa mucho; por eso la ecografía ve la superficie del hueso y deja sombra debajo |
| RF de RM 64 MHz | 3 dB | Penetra (por eso funciona la RM), pero λ en el tejido ≈ 50 cm: no da resolución por sí sola |
| Microondas 915 MHz / 2.45 GHz | 9 / 21 dB | Penetran unos cm; λ ≈ 1.8 cm en músculo a 2.45 GHz: resolución muy pobre |
| Ondas mm 60 GHz | 650 dB | Se absorben en la piel |
| Terahercios 1 THz | ~1900 dB | El agua los absorbe en ~50 µm |
| Infrarrojo cercano 800 nm | 79 dB (difusa) | Algo de luz atraviesa, pero totalmente difusa: ningún fotón llega sin desviarse |
| Luz verde 530 nm | 460 dB | La hemoglobina la absorbe |
| UV 300 nm | > 3000 dB | No pasa de la epidermis |
| Rayos X 60 keV | 5 dB | Atraviesa con contraste hueso/tejido blando: es la herramienta estándar para fracturas |
| Gamma 662 keV | 2 dB | Atraviesa casi sin contraste |

### Ecografía de la fractura

![Ecografía modo B](docs/img/03_ecografia.png)

Sonda lineal de 3 MHz (λ ≈ 0.5 mm) sobre la tibia. La fractura desplazada
(escalón de 1 mm) se ve con claridad: cambio medio de 10 dB en la zona (10.0 dB). La
fisura de 0.15 mm apenas se distingue (4.5 dB) porque es más fina que λ/3,
igual que en la clínica. El edema de la médula no se ve: queda en la sombra
acústica del hueso.

![Propagación del pulso](docs/img/02_propagacion.png)

Propagación del pulso (fotogramas de `02_propagacion.gif`): reflexión en la
superficie del hueso, división del frente en el escalón de la fractura,
transmisión más rápida por la cortical y dispersión por la microestructura.

### Rayos X, TAC y resonancia

![TAC y radiografía](docs/img/06_rayos_x.png)

![Resonancia](docs/img/07_resonancia.png)

La RM ve la fractura sobre todo por el edema y el hematoma (brillantes en
STIR y DP con saturación grasa). En microondas (`05_microondas.py`), la
fractura con su edema y hematoma cambia el campo una mediana de 1.5 dB a
2.45 GHz, pero con una resolución de centímetros.

![Penetración en todo el espectro](docs/img/04_penetracion.png)

### Fracturas internas: ¿las ven las frecuencias bajas?

![Detección de fracturas internas](docs/img/11_resumen.png)

`11_fracturas_internas_baja_frecuencia.py` compara la ecografía (3 MHz) con
dos técnicas de ultrasonido de baja frecuencia (0.25, 0.5 y 1 MHz): la
transmisión a través de la pierna (TT) y la transmisión axial a lo largo de la
cortical (AT, la de la ultrasonometría ósea). Para no confundir la fractura
con diferencias anatómicas, el índice D resta al cambio que produce la
fractura la diferencia entre dos piernas sanas (D ≥ 6 dB = detectable).

| Lesión | Ecografía 3 MHz | Baja frecuencia |
|---|---|---|
| Fractura desplazada 1 mm (control) | sí (D ≈ +12 dB) | sí en AT (+8 a +12 dB) |
| Grieta intracortical o de la cortical lejana | no | no (D entre −2 y −21 dB) |
| Fractura por estrés con reacción endóstica | no | **sí en TT** (+7 a +9 dB): la señal llega ~0.45 µs antes |
| Contusión ósea (edema trabecular) | no | dudoso en TT (+4 a +6 dB) |

Cifras del cuerpo normal. En el cuerpo obeso, la AT a 0.25 MHz da D ≈ +2 dB para la
fisura superficial y +3 dB para la grieta intracortical (dudoso), y sólo a esa
frecuencia (a 0.5 y 1 MHz, D < 0); con una sola pareja de piernas sanas de
referencia no basta para darlo por detección.

Conclusión: ninguna técnica distingue la **grieta** interna en sí, porque
mide 0.1-0.3 mm, mucho menos que la longitud de onda (6 mm a 0.25 MHz), y
dispersa casi nada. Lo que la baja frecuencia sí ve es la **reacción del
hueso**: el engrosamiento endóstico de una fractura por estrés cambia el
tiempo de vuelo a través de todo el hueso. En la práctica las diferencias de
grosor entre personas también cambian ese tiempo, así que haría falta
comparar con la pierna contralateral o barrer a lo largo del hueso. En un
cuerpo obeso la onda guiada por la cortical (AT) deja de separarse de la
onda directa a baja frecuencia. Límites: corte 2D (la tibia real es un tubo),
hueso isótropo y sin porosidad, simulación sin ruido.

### ¿Cuántos emisores y receptores necesita un aparato portátil?

[docs/estudio_emisores_receptores.md](docs/estudio_emisores_receptores.md)
(`benchmarks/estudio_emisores_receptores.py`, 893 simulaciones con ruido
electrónico y piernas sanas distintas como negativos) compara desde un solo
transductor hasta una sonda de 32 × 32. En imagen a 3 MHz la detección de una
fractura desplazada crece con emisores × receptores (en el cuerpo normal, AUC
0.37 con 1 × 1, 0.72 con 8 × 8 y 0.95 con 16 × 16), y emitir con todos los
elementos a la vez es lo que más rinde por canal. En transmisión axial a
0.5-1 MHz basta un receptor por emisor con buena electrónica (AUC 0.79-0.94);
más receptores sólo dan robustez al ruido, y en el cuerpo obeso la técnica no
es fiable. De las lesiones sutiles, la única con señal en los dos cuerpos es
la fractura por estrés, en transmisión a través. Con 18 sanas frente a 8-9 de cada lesión son tendencias,
no cifras de sensibilidad.

### Modo realista: hueso poroso, trabéculas y fascias

![Fantoma básico frente a realista](docs/img/12_realismo.png)

`longitudinal_limb(..., realism="realista")` y `cross_section_limb(..., realism="realista")`
añaden al fantoma de capas:

- **porosidad cortical**: canales de Havers del 5 % en el adulto sano y ~18 %,
  con cavidades y trabecularización endocortical, en `anciano_osteoporotico`;
- una **red trabecular** explícita (BV/TV, grosor, orientación y perforación);
- **rugosidad fina autoafín** (espectro en ley de potencia) en periostio,
  endostio y fracturas;
- **fascias, septos de la grasa, perimisio y periostio**.

Lo que la malla resuelve se dibuja explícito; lo demás queda como fracción de
poro por celda, con la misma densidad media. Cada física usa su regla de
mezcla: lineal (densidad, rayos X, óptica y RM), Maxwell Garnett (dieléctrica)
y Hashin-Shtrikman (elasticidad). Por defecto (`realism=None`) el fantoma es el
de siempre; los datasets usan el modo realista.

En `12_realismo.py`:
- **ecografía**: las fascias dan ecos en la grasa (+17.5 dB) y la cortical porosa
  cambia las reverberaciones limpias por un moteado difuso;
- **TAC**: en el anciano la cortical baja ~300 HU y su desviación pasa de 146 a
  657 HU;
- **RM**: la cortical porosa del anciano se aclara en T1 (de 0.18 a 0.63 respecto
  al músculo).

Las propiedades de fascia y periostio son estimaciones. Por defecto el hueso es
isótropo; la cortical transversalmente isótropa (tensor de Rho 1996, ver
`docs/validacion/anisotropia.md`) se activa con `anisotropic_bone=True`.

### Impedancia eléctrica (baja frecuencia)

A 50 kHz la corriente atraviesa la pierna sin problema, pero su resolución es
de ~1 cm. En `10_impedancia_eit.py` el hematoma de la fractura cambia hasta un
~40 % algunas tensiones de borde (~13 % de la tensión máxima), y la
reconstrucción de un paso lo localiza con un error de ~6 mm (7.2 mm en la
validación; Gauss-Newton con Laplaciano baja a 2-4 mm, con una sola realización
de ruido). Sirve para detectar y localizar de forma aproximada, no para ver la
grieta. El modelo completo de electrodo (`contact_impedance`) incluye la
impedancia de contacto, pero con la piel del fantoma el contacto apenas cambia
la imagen. Ver `docs/validacion/eit.md`.

En 3D, `impedancia_3d` pone los electrodos sobre el cuerpo entero. Con dos anillos en
el tórax, una bola de sangre de 3 cm de radio en el pulmón sale a unos 2 mm de su sitio
(sin ruido). Ver `docs/validacion/impedancia3d.md`.

`ecografia_3d` apoya una sonda matricial en la piel y da una imagen que se corta por donde se
quiera, también en paralelo a la piel. Una rotura de 3 mm en la tibia se ve como un hueco en
el eco del hueso. Ver `docs/validacion/ecografia3d.md`.

`microondas_3d` da la potencia que absorbe el cuerpo de una emisora lejana o de una antena
cerca de la piel: un dipolo, una espira de una o varias vueltas (la inductancia de la bobina queda a un 3-15 % de
las fórmulas de Grover y de Mohan) o un parche sobre su plano de masa, con sustrato o sin él (resuena un 2.8 % por
debajo de la fórmula de Balanis en aire y un 8-10 % con FR-4, y la sonda sigue la ley del coseno al cuadrado dentro de
un 20 %). Cualquiera de ellas puede llevar detrás un `chasis`, la placa de un móvil o la carcasa de un aparato:
delante de una chapa, la resistencia del dipolo cambia en lo que dice la teoría de imágenes, a un 0.4 % con celdas
finas; con `pared` la carcasa es hueca, y de metal da por fuera lo mismo que la maciza; y con `permitividad` y
`conductividad` es de un material con pérdidas, que atenúa dentro de un 3-11 % de lo que dicen las tres capas. Con
`giro` se inclina y con `ranura` se le abren huecos: una ranura en una chapa resuena a un 2-3 % de su dipolo
complementario, como pide Babinet. Con `pieza` van a su lado la placa, la batería o la pantalla, y la tabla de
exposición dice cuánto de lo que entrega la antena se queda en la carcasa, en cada pieza y en el sustrato del parche
(dentro de una caja con pérdidas las cuentas cuadran al 0.4 %).
Una antena como la de un móvil, de 0.25 W a
900 MHz y a 2 cm de la oreja,
deja 1.0 W/kg de media en 10 g, la mitad del límite para el público. Ver
`docs/validacion/microondas3d.md`.

## Estructura

```
wavesim/
  core/         mallas 2D/3D, bordes absorbentes CPML/M-PML, señales
  materials/    propiedades por tejido y por física (con sus fuentes)
  phantoms/     generadores de extremidades, rugosidad, fracturas, tibia 3D, cuerpo entero
  ultrasound/   solvers elásticos 2D/3D, atenuación GSLS, sonda, STA, FMC,
                formadores de haz, métricas de calidad de imagen, focalizado
  em/           Maxwell FDTD (banda estrecha y ancha), EIT (CEM, Gauss-Newton,
                multigrid, 3D), óptica (difusión y Monte Carlo), rayos X (espectro,
                abanico, SART, scatter, detector), mapa del espectro
  particles/    Monte Carlo de radiación en 3D: haces, radionúclidos y dosis
  mri/          secuencias analíticas, Bloch espacial, susceptibilidad
  thermal.py    calentamiento de los tejidos y dosis térmica
  viz/          figuras y animaciones
  datasets/     generación de datos etiquetados y entrenamiento de la red (PyTorch opcional)
  lang/         lenguaje de escenas: analizador, componentes, simulaciones, ejemplos
  app/          aplicación web local, consola y asistente
  cli.py        la orden `wavesim`
  analysis.py   métricas de visibilidad de la fractura
examples/       scripts de demostración
benchmarks/     validación cuantitativa y de rendimiento (generan docs/validacion/)
tests/          validación física (pytest)
docs/           guías, referencia del lenguaje, comparativa y resultados de validación
```

## Validación

`pytest` (1762 tests) compara cada solver con
soluciones analíticas y comprueba los fantomas y los datasets. Los benchmarks
de `benchmarks/` repiten las comparaciones con más resolución y escriben sus
tablas en [`docs/validacion/`](docs/validacion/) (un documento por tema, con
las cifras medidas, las referencias que no se pudieron verificar y los
riesgos). Resumen de lo medido:

- **Ultrasonido elástico** ([elastico](docs/validacion/elastico.md)): velocidad
  de fase igual a la del propio esquema (1e-6); convergencia de segundo orden
  en R y T; |R(θ)| agua-cortical ≤ 0.7 % hasta 22° y ángulo crítico a ±0.15°;
  ondas de Lamb S0/A0 a ≤ 2 % de Rayleigh-Lamb (placa libre y en agua). Fuera
  de tolerancia: |R| de 4-5 % en los bordes de 28-53° y 59-70° y de 9-17 % cerca
  de los críticos (limitación del montaje finito, no cambia con la malla).
- **Atenuación** ([atenuacion](docs/validacion/atenuacion.md)): error frente a
  la ley α₀·f^y < 3 % en [0.5, 1.8]·f₀ con 2 mecanismos (y de 1 a 2); con 1
  mecanismo, 14 % a 97 %. Coste de 2 mecanismos: ×1.5.
- **No linealidad** ([no_lineal](docs/validacion/no_lineal.md)): 2.º armónico a
  ≤ 0.9 % de Fubini hasta el 60 % de la distancia de choque y a ≤ 0.7 % de la
  solución con atenuación hasta 6 cm; haz enfocado de 1 MPa a través de capas a
  ≤ 5 % de k-Wave con 15 celdas por longitud de onda y ≤ 1.5 % con 30. En 3D con
  16 celdas, 2.º armónico a ≤ 1.5 % desde el foco y a ≤ 7 % cerca del emisor, donde
  aún es débil.
- **Calentamiento** ([termico](docs/validacion/termico.md)): calor del ultrasonido
  a ≤ 1 % del flujo neto de energía (también en hueso, con ondas S); ecuación de
  Pennes a ≤ 0.3 % de tres soluciones exactas, a ≤ 1 % en 3D y a 0.03 % de FiPy (con la coagulación del músculo);
  la de la piel y la grasa sólo se comprueba contra su fórmula, no contra medidas.
- **Anisotropía** ([anisotropia](docs/validacion/anisotropia.md)): velocidades
  qP y qSV frente a Christoffel a ≤ 0.1 %.
- **Estabilidad** ([estabilidad](docs/validacion/estabilidad.md)): la cortical
  que cruza la CPML ya no crece en 40 000 pasos (M-PML automática, sólo en el hueso);
  el precio es una reflexión dentro del hueso de −28 dB en amplitud, mayor en 3D. Junto a
  la piel, la capa cambia la señal menos de −50 dB.
- **3D** ([elastico3d](docs/validacion/elastico3d.md)): velocidades ≤ 0.4 %,
  equivalencia con el 2D extruido a ~1e-6 y reflexión oblicua a 0.8 %.
- **Doppler** ([doppler](docs/validacion/doppler.md)): la velocidad medida sigue el coseno del ángulo entre el haz
  y la sangre con un 4 % de defecto, cero a 90°, y se envuelve donde dice la velocidad de Nyquist en las cuatro prf
  probadas. A lo largo del latido la velocidad axial sigue la forma de onda a 0.003 m/s (una tanda en cuatro
  fases) y el modo vectorial recupera la componente axial a un 1-5 % y la lateral a 0.01-0.03 m/s, a 0.3 m/s y con
  dos ángulos de ±15°.
- **Ecografía en volumen** ([ecografia3d](docs/validacion/ecografia3d.md)): un punto sale a menos de
  0.05 mm de su sitio y hasta un 9 % más ancho que uno ideal (16 % con apertura sintética); el coeficiente de retrodispersión del
  moteado es 1.01 ± 0.04 veces el de Born.
- **Ultrasonido focalizado** ([ultrasonido_focalizado](docs/validacion/ultrasonido_focalizado.md)):
  foco en agua a ≤ 0.4 % de la integral de Rayleigh y, detrás de una placa de
  hueso, a ≤ 0.3 % de la solución exacta. El índice mecánico (`indice_mecanico`, aviso a 1.9) sólo se comprueba contra
  su fórmula.
- **Cuerpo entero** ([cuerpo_entero](docs/validacion/cuerpo_entero.md)): 1.72 m y 70.7 kg frente a los
  1.76 m y 73 kg del hombre de referencia de la ICRP; las masas de los órganos,
  en una tabla, con las que no cuadran. Con «edad» y «sexo», las doce personas de
  referencia salen con su talla y su músculo, la masa a un 1.1 % y las vísceras a un
  3 % (el encéfalo del recién nacido, a un 7 %).
- **Radiación** ([particulas](docs/validacion/particulas.md)): energía total a ≤ 0.5 % de Geant4 con
  fotones y electrones, y a ≤ 1 % con protones; alcance de los protones a ≤ 0.3 mm.
- **Imagen de ultrasonido** ([imagen_ultrasonido](docs/validacion/imagen_ultrasonido.md)):
  FWHM lateral dentro de 13 % de la teoría; FWHM axial de un dispersor puntual
  entre −2 y +5 % de la teoría si se cuenta con que en 2D es una línea (+6 a +13 %
  si no); SNR de speckle 1.85 frente a 1.91.
- **Maxwell** ([maxwell](docs/validacion/maxwell.md)): ajuste de Debye ≤ 0.7 %
  frente a Gabriel (0.1-10 GHz); β y α en músculo y grasa a ≤ 0.23 % y ≤ 1.6 %;
  losa multicapa a ≤ 0.11 dB (banda estrecha) y ≤ 0.31 dB (banda ancha,
  dx 0.125 mm); cilindro frente a Mie 2D a 1.7-3.3 % con 15-20 puntos por
  longitud de onda y promedio sub-celda. Con el campo en el plano (modo TE), la losa se
  queda en 0.09 dB y el cilindro en el 9.3 % dentro y el 5.3 % fuera con 20 puntos por
  longitud de onda; el dipolo tumbado da el coseno exacto y la espira radia igual en todo
  el plano, los dos conservando la potencia a un 0.5 %. El mismo modo en banda ancha (un
  pulso): losa a 0.03 dB y 0.6°, antebrazo a un 1 % del campo de banda estrecha y un 0.25 % de
  su potencia absorbida, y cilindro de músculo al 6-9 % dentro y 5-6 % fuera de 0.5 a 3 GHz. En 3D ([microondas3d](docs/validacion/microondas3d.md)),
  una esfera de músculo absorbe un 4-17 % más que en la serie de Mie (de 40 a 10 celdas de
  radio), y el cuerpo entero resuena a 70 MHz.
- **Óptica** ([optica](docs/validacion/optica.md)): Monte Carlo frente a van de
  Hulst (R y T a ≤ 1.6 σ), Fresnel exacto (1e-7) y atenuación balística (≤ 1.2 σ);
  frente a la difusión, ±1.5 % en μ_eff, 1-3 % en la fluencia desde el primer
  milímetro y 34 % más en la piel iluminada; un círculo (normal suavizada) a un 1 % de la
  solución exacta, y la división de fotones por importancia, a un 1 % de 10⁷ fotones normales
  en una losa de 70 mm.
  En 3D ([optica3d](docs/validacion/optica3d.md)), lo que absorbe cada tejido de un
  antebrazo coincide con MCX a ≤ 0.0005 de la luz.
- **Rayos X** ([rayos_x](docs/validacion/rayos_x.md)): abanico igual al haz
  paralelo en FBP, también con *short scan* (207°, un 42 % menos de vistas);
  OS-SART gana a FBP un 25-32 % con 30-60 vistas; HVL frente a SpekPy a un 0.2 %
  de media (máx. 0.7 %) en 14 espectros que no entraron
  en el ajuste.
- **RM** ([rm](docs/validacion/rm.md)): el Bloch espacial reproduce las
  ecuaciones de señal a 1e-11 o mejor; desplazamiento químico y campo de un
  cilindro (≤ 0.7 % con B0 alineado con la malla) frente a la solución exacta. El 3D
  da lo mismo que el 2D en un objeto extruido.
- **EIT** ([eit](docs/validacion/eit.md)): CEM frente a la serie de Fourier a
  ≤ 1.5 %; Gauss-Newton localiza una inclusión en un disco a 0.08-0.33 mm
  (Laplaciano, TV, Tikhonov; 0.15-0.6 mm con otros tamaños y ruidos); GREIT, entrenado con cada cuerpo, a 2.2 mm de la
  fractura de una pierna con 20 ruidos distintos; multigrid de 922 a 13-16 iteraciones
  ([rendimiento_em](docs/validacion/rendimiento_em.md)). En 3D ([impedancia3d](docs/validacion/impedancia3d.md)),
  electrodos y dipolos en una bola a ≤ 2.6 % de la solución exacta con celdas de 2 mm, y el campo de
  la estimulación en el cerebro, 0.16-0.19 V/m por mA (percentil 95), frente a 0.14 ± 0.02 medido en pacientes.
- **Materiales**: el modelo dieléctrico reproduce los valores de referencia
  de Gabriel/IT'IS a 1 GHz (< 1 %); la atenuación de rayos X, la
  de todos los elementos del NIST de 10 keV a 1 MeV (≤ 0.4 %).

Además de las soluciones analíticas, cada modalidad se ha comparado con al
menos un simulador de referencia (ver la sección siguiente).

## Comparación con otros simuladores

[docs/comparativa_simuladores.md](docs/comparativa_simuladores.md) compara
wavesim con los simuladores de referencia de cada modalidad: k-Wave, SimSonic,
Field II, openEMS, Meep, gprMax, MCX, GATE, ASTRA, KomaMRI, JEMRIS, EIDORS y
los fantomas XCAT/Virtual Population. Explica qué hace mejor cada uno, cuándo
usar otro en lugar de wavesim y cómo validarlo contra ellos, con una tabla de
brechas cerradas y abiertas.

**Comparación cruzada directa** (cada herramienta ejecutada aquí en CPU, en un
entorno aparte; no son dependencias del proyecto; detalle en
`docs/validacion/cruzada_*.md`):

| Modalidad | Referencia | Acuerdo medido |
|---|---|---|
| Ultrasonido | k-Wave, Devito | forma de onda 0.6-1.7 % (descontado el retardo); 2.º armónico ≤ 1.5 %; R y T ≤ 0.28 %; atenuación ±1.1 %; \|R\| agua-hueso a 45° a 0.1-0.7 % de la analítica |
| Ultrasonido elástico 3D | Devito (el mismo esquema, escrito de otra manera) | [fuerza puntual en un sólido e interfaz agua-sólido](docs/validacion/cruzada_elastico3d.md): sin la corrección de interfaz, ≤ 0.18 % del máximo; la corrección cambia las trazas un 0.3-2 %. Misma discretización: comprueba la implementación, no el esquema |
| Ultrasonido transcraneal 3D | k-Wave, OptimUS (y otros 9) | [banco internacional](docs/validacion/cruzada_transcraneal.md): 1-3 % con capas planas, 7 % con capas curvas, 17 % con un trozo de cráneo real, donde los demás difieren entre sí un 5-20 % |
| Ecografía en volumen | k-Wave | 144 canales: correlación 0.9956; la imagen, a un 2.9 % |
| Maxwell | gprMax | losa 0.013 dB; pierna: campo 0.04-0.6 %, SAR 0.13-1.2 %; dipolo y maniquí plano en 3D ≤ 0.02 % |
| Luz | MCML, MCX | totales ≤ 0.15 %; perfiles ≤ 2.5 %. En 3D, un antebrazo frente a MCX: ≤ 0.1 % |
| Rayos X | ASTRA, SpekPy, Geant4, XCIST | proyector ≤ 0.4 %; HVL 0.2 % de media; radiación dispersa a un 1.6-3.5 % de Geant4 (XCIST usa un núcleo genérico y no concuerda) |
| Resonancia | MRzeroCore, Sycomore | señal compleja de seis secuencias a una parte por millón; pulso con forma 0.3 % |
| EIT | pyEIT | cambio de tensiones 0.5 %; posición 0-0.9 mm |

Los tests `tests/test_cross_*.py` comparan wavesim con resultados guardados de
esas herramientas, sin necesidad de instalarlas.

## Precisión de los datos y limitaciones

- **Fuentes**: las tablas son de la literatura, y en
  [propiedades](docs/validacion/propiedades.md) se comparan una a una con medidas publicadas
  en abierto, con la versión 5.0 de la base de IT'IS (densidad, sonido, calor, agua, RM
  y composición para los rayos X) y con los espectros de OMLC. La **absorción de la luz**
  de la hemoglobina, el agua y el lípido es la de OMLC (a un 3 %; el lípido sólo hasta
  1100 nm, con puntos aproximados más allá), pero su **dispersión** y la composición de
  cada tejido son representativas y entre personas y estudios varían un factor de dos. Las
  de **RM** del edema, el hematoma y la piel son representativas, y IT'IS no tiene
  tiempos de relajación de la piel, la grasa, el hueso, el pulmón, el riñón, el tubo
  digestivo, el cristalino, el vítreo ni la bilis. Donde wavesim conserva un valor que se
  aparta de IT'IS (la atenuación del músculo, la grasa, el cartílago, la sustancia gris,
  el pulmón y el cristalino; T1 y T2 del músculo, el hígado, el cerebro y la médula
  amarilla) sigue las fuentes citadas en propiedades (en la atenuación, medidas
  ex vivo y Duck) y no el promedio de IT'IS. Entre personas varían
  un 5 % en velocidad del sonido y hasta un 50 % en atenuación.
- **Cuerpo entero**: la anatomía es la de [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/)
  (© The Database Center for Life Science, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), en celdas
  de 2 mm: un hombre adulto de 1.72 m y 70.7 kg. Con «edad» y «sexo» sale la persona de
  referencia de la ICRP 89, del recién nacido al adulto, con su talla, su peso, sus
  proporciones y la masa de su músculo y de cada víscera (útero, ovarios y mamas en una
  mujer), y a mano se le cambian la talla, la grasa y las proporciones («estatura»,
  «anchura», «grasa», «piernas», «cabeza», «mamas»). Las formas siguen siendo las de un
  solo hombre: la pelvis de la mujer es la suya, los huesos de un niño no tienen
  cartílagos de crecimiento y sus tejidos se toman con las propiedades de los del adulto.
  La piel, de una celda, pesa de más (214 g en el recién nacido, con 175 de referencia).
  Los músculos, el tiroides y el pulmón no venían completos y se dedujeron.
- **Atenuación**: con 2 mecanismos (por defecto) el error es < 3 % en la banda
  del pulso (±0.5-1.8 f₀); en pulsos de banda muy ancha usar `n_mechanisms=3`.
  Con 1 mecanismo, el valor anterior, llega a ~14 %. Con `y = 2` y pérdidas muy
  altas el error sube a 3.7 % (2 mecanismos).
- **2D**: la dispersión y la difracción de un objeto 3D no son idénticas a las de
  un corte (una fuente puntual es una línea infinita: la amplitud decae como
  d^-1.9 en lugar de d^-3 en la transmisión axial). El solver 3D lo resuelve,
  pero sólo para dominios pequeños (~40 Mceldas·paso/s por hilo, ~130 con 4), y el
  hueso sólo tiene porosidad y rugosidad estadísticas (celda a celda), no poros dibujados. La
  "radiografía" de un corte 2D es un perfil 1D; la imagen de rayos X útil en 2D
  es el TAC. Para una radiografía de verdad está el haz cónico (`radiografia_3d` en
  el lenguaje, `conebeam.radiograph` en Python).
- **Ultrasonido**: tejidos blandos como fluido; la no linealidad es opcional,
  sólo para pulsos y en los tejidos blandos, y no resuelve choques; sonda ideal salvo
  la respuesta de elemento. La ecografía en volumen va a 1-2 MHz porque el tiempo crece con la
  cuarta potencia de la frecuencia, y cada emisión es una simulación entera. La frecuencia con la que
  crece el moteado sólo está medida en personas para el hígado, el riñón y la grasa; en 2D su nivel no es el
  medido, que es de 3D. El Doppler mueve el moteado de la sangre, no resuelve el fluido: no hay remolinos,
  ni Doppler armónico o con microburbujas, y el latido es una forma típica (no medida, sin movimiento de la pared) que
  se ve tanda a tanda, no en un espectrograma continuo; la tanda es de ondas planas, una por ángulo
  ([doppler](docs/validacion/doppler.md)). Ninguna variante de
  formación de haz mejora de forma clara la visibilidad de la fisura de 0.15 mm
  (sin ruido electrónico ni observador). La capa absorbente refleja dentro del hueso
  −28 dB (amplitud) en 2D y entre −17 y −20 en 3D, y eso cuenta para las ondas guiadas a lo largo de
  él ([estabilidad](docs/validacion/estabilidad.md)). La anisotropía de la cortical sólo está alineada con la
  malla: ignorar una inclinación del eje de 5° cambia la velocidad a través del hueso un 0.2 %, la de 10° un 0.7 % y
  la de 20° un 2.5 % ([anisotropia](docs/validacion/anisotropia.md)).
- **Calentamiento**: con una onda 2D el calor no sale del plano y el aumento tiende a pecar
  por exceso; la absorción se toma igual a la atenuación. El riego sube con la temperatura y
  se para donde el tejido coagula, pero cuánto sube es aproximado; la coagulación usa los
  parámetros de Arrhenius de la piel, el músculo y la grasa (el de la grasa, de un solo artículo de modelado,
  es el menos firme) y los del hígado en los demás tejidos. Por encima de la meseta de ebullición el vapor
  no se mueve y el tejido carbonizado (más de 200 °C) sólo se marca, conduce igual. No se simula la
  cavitación: el índice mecánico sólo avisa si pasa de 1.9. Sin contrastar con medidas en
  personas (sí con FiPy).
- **Ultrasonido focalizado**: lineal y en onda continua; el transductor no refleja
  y cada hueso tiene una velocidad fija salvo que se pida variación (`porosidad_cortical`, `porosidad_trabecular`,
  `rugosidad_hueso`: estadística de una celda a otra, no la de un hueso concreto; con ±3 % de porosidad la presión
  máxima en el tejido blando cambia un 0.03 %, y con 0.4 mm de rugosidad un 0.2-2 %). Detrás de un hueso curvo, con 6 celdas por longitud de onda,
  la presión sale entre un 3 y un 9 % alta. No es para tratar a nadie.
- **Radiación**: con protones no se siguen los neutrones ni los gamma nucleares; no hay
  iones pesados. La mesa del aparato se puede poner («mesa: verdadero», quita un 2.8 % a
  6 MV), pero es plana y uniforme, sin raíles ni soporte de la columna; el colimador define
  el campo y deja pasar la fuga que se le pida («fuga: 0.2 %», pareja por todo el campo del
  cabezal). Las láminas recortan el campo a la forma del blanco («laminas: 10 mm») y la cuña
  inclina la dosis («cuna: 10 mm» de cobre, unos 30°), pero las dos sólo atenúan: no dispersan,
  y el borde de cada lámina es recto y vertical. El optimizador de «objetivo» reparte la
  intensidad entre ángulos y energías que se eligen a mano, entrega paso a paso, sin láminas en
  movimiento, y no tiene en cuenta que el paciente respire o se coloque distinto cada día: sus
  topes son lo que intenta, no una garantía. La dosis biológica («eqd2») es el modelo lineal
  cuadrático con un 1.1 para los protones, sin tiempo total ni reparación entre sesiones. No
  sirve para planificar el tratamiento de una persona.
- **Maxwell**: en 2D están las dos polarizaciones, en banda estrecha y ancha, pero en la del campo en
  el plano el error con superficies curvas es de dos a tres veces el de la otra (9 % frente a
  3 % con 20 celdas por longitud de onda). En 3D, una frecuencia en cada cálculo (una banda se recorre repitiendo el
  cálculo con `para`: un pulso en 3D con polos de Debye pediría unos 770 bytes por celda para guardar la DFT de tres
  componentes a 16 frecuencias, y no está hecho), dipolos y
  espiras (de una o varias vueltas) y parches alineados con los ejes como únicas antenas, el chasis es una caja recta,
  de cantos redondeados o de sección elíptica, maciza o de paredes, de metal perfecto o de un material con pocas
  pérdidas (en un metal de verdad la corriente entra mucho menos que una celda) y con ranuras rectas, las piezas de
  dentro son cajas macizas de un material cada una, todo se ajusta a un número par de celdas, de lo que se queda en el
  aparato se da el total de cada pieza pero no su calentamiento, y los cuerpos de 10-20 celdas de radio
  absorben un 5-17 % de más (la mitad es la escalera de la superficie y la otra mitad, la
  malla frente a la onda). En 2D, la fuente de onda plana de banda ancha debe estar en una
  zona homogénea, y el error de campo fuera del cilindro de hueso se queda en ~0.8 % sin
  origen identificado.
- **Óptica**: los espectros de absorción de la hemoglobina, el agua y el lípido son los de OMLC, pero cuánto hay de
  cada uno en un tejido y su dispersión son valores representativos, y entre estudios un factor de dos no es raro; la g de algunos es una suposición
  ([propiedades](docs/validacion/propiedades.md)); la normal de las superficies curvas sale
  del contorno suavizado, en 2D y en 3D, con una precisión de unos 1.5 grados en 3D (un círculo refleja como un círculo, a un 1 %
  de la solución exacta: antes, con la normal de la cara de la celda, un 11 % de más y no mejoraba con `dx`); la transmisión de la
  pierna a 800 nm es 10⁻⁸ en las columnas gruesas y 10⁻¹¹ en el centro: con 2·10⁶ fotones sólo
  se mide lo primero y con mucho error. Dividir los fotones por importancia (`importancia: abajo`,
  sólo Numba y en 2D) llega hasta unos 10⁻⁹, con un 19-31 % de error si se lanzan 10⁶ fotones por corrida
  (con 10⁵ puede salir hasta 6 veces bajo con un error estimado pequeño; el programa avisa cuando el resultado
  depende de muy pocos fotones), pero no
  llega al centro (pediría un salto de importancia mayor que su tope de copias), y si lo alcanza
  avisa, porque entonces el resultado sale por debajo de lo cierto con un error aparente pequeño.
- **Rayos X**: la radiación dispersa del corte extruye el objeto a lo largo del eje, y sin
  «largo» lo toma infinito, con lo que sale alta en un cuerpo corto (+9 % con 16 cm, +79 %
  con 8); da la fluorescencia por absorbida en el sitio, que con estos tejidos cuesta un 1 % de la
  energía en el peor caso, y no tiene ensanchamiento Doppler; la del haz cónico acaba en el borde de la malla; su
  corrección en el TAC usa por defecto el mismo Monte Carlo que la genera, así que es más
  favorable que con datos reales; la alternativa (`correction_estimator="first_order"`, en el lenguaje
  `estimador_dispersa: primer_orden`) es otro cálculo pero deja fuera la dispersión múltiple, así que quita sólo el
  53-66 % del error (existe sólo para el corte 2D y comparte los datos atómicos con el Monte Carlo); ninguna de las dos
  se ha comparado con un escáner real; el espectro está ajustado a SpekPy, no a medidas.
- **RM**: el movimiento durante un mismo TR no cuenta, ni el latido; el perfil del flujo supone vasos a lo largo del
  cuerpo. La difusión se aplica como atenuación, sin gradientes; la dirección sólo en el músculo y sin tensor (nada de
  DTI), y la perfusión y la curtosis son medias de adultos sanos. La distorsión de la EPI se ve pero no se corrige, y
  no hay supresión de grasa antes de ella. Spoiling ideal; χ de los órganos ≈ agua, salvo encéfalo, hígado, grasa y
  hueso, porque las medidas no permiten separarlos; error de 2.6-5.5 % en el campo B0 con B0 oblicuo a la malla.
  Comparada con MRzeroCore, no con KomaMRI ni JEMRIS.

- **EIT**: los elementos finitos son sólo en 2D y, con cuerpos dibujados en píxeles, no son más exactos que las
  diferencias finitas (difieren un 10 % en el cambio de las tensiones por una fractura). En 3D, la resistencia de la mano
  al pie sale un 20-25 % por encima de la medida en personas de su grosor (la mitad es el dibujo del cuerpo en vóxeles de
  1.5-3 mm), y hace falta Numba. En 2D, la imagen de GREIT es borrosa (una fractura de 4 mm ocupa unos 17).
- **Rendimiento**: una ecografía de 3 MHz y 24×22 mm con 3 ángulos tarda ~11 s
  con Numba y 4 hilos (2 mecanismos); con NumPy ~1.5 min. A 7-10 MHz la malla crece
  mucho (varios minutos o más). La GPU sólo se ha medido con el OpenCL del procesador, donde no es más rápida
  que Numba; la aceleración en una tarjeta de verdad no está medida. Maxwell, resonancia, óptica, impedancia,
  calentamiento y el Monte Carlo de la luz y de los rayos X 2D no usan la GPU.
- **Red neuronal**: entrenada y medida sólo con imágenes sintéticas del mismo generador, sin cambio de
  distribución y sin ninguna imagen real. TAC: AUC 0.97 en clasificación y Dice 0.80 en segmentación; RM STIR:
  clasificación al 100 %, que es trivial (una sola estadística de la imagen ya da AUC 0.98: toda fractura lleva un edema
  brillante y nada más lo es). Una semilla, 160 muestras de validación, 3-16 por tipo de fractura; la contusión ósea no
  se ve en el TAC. No se ha entrenado con ecografías (~1 min por imagen)
  ([detalle](docs/validacion/red_neuronal.md)).
- **Comparación cruzada parcial**: hecha con k-Wave, Devito, gprMax, MCML, MCX,
  ASTRA, SpekPy, XCIST, pyEIT, Geant4 y MRzeroCore (ver arriba), y con los once programas del banco
  transcraneal; falta frente a SimSonic o Field II. El solver elástico 3D sólo se ha comparado con Devito (el mismo
  esquema: comprueba la implementación; k-Wave no tiene aquí solver elástico). La radiación dispersa de los
  rayos X no concuerda con XCIST, que no es una referencia física, y sí con Geant4, a un
  1.6-3.5 %. `ElasticSolver` corrige la dispersión numérica
  del tiempo salvo con no linealidad; `ElasticSolver3D` usado directamente no la corrige por defecto (en 2D, sin
  corregir, la forma de onda difiere de k-Wave un 6-8 % tras unos pocos centímetros y hasta un 32 % tras 40 mm). No
  hay validación revisada por pares.

## Próximos pasos posibles

- Completar la comparación cruzada del ultrasonido elástico con un programa que no comparta su esquema
  (SimSonic o k-Wave elástico): el solver 3D sólo se ha comparado con Devito, que usa la misma discretización.
- Medir la GPU en una tarjeta de verdad (`python benchmarks/gpu_timing.py`): hasta ahora sólo se ha ejecutado con el
  OpenCL del procesador.
- FEM en la EIT en 3D, que sólo compensa con un cuerpo dado como superficies y no en vóxeles.
- Anatomías de mujer y de niño hechas a partir de imágenes suyas (ahora se deforma
  la del hombre hasta las medidas de referencia).
- Datasets más difíciles para la red neuronal (lesiones que se parecen a una fractura, varios equipos, ecografía) y una
  prueba con imágenes reales, que el proyecto no tiene.
