# Entrenar una red neuronal con los datasets generados

Código: `wavesim/datasets/train.py`. Ejemplo: `examples/16_entrenar_red.py`. Tests:
`tests/test_train.py` (11 tests; los 6 que no necesitan PyTorch corren siempre).

PyTorch es una dependencia **opcional** (`pip install -e ".[ml]"`, `torch>=2.1`): wavesim
sigue necesitando sólo NumPy y Matplotlib. Todo lo que no es la red (leer el
dataset, partirlo, las métricas) está en NumPy y se importa sin PyTorch; si falta
y se pide entrenar, el error dice qué instalar.

## Qué hace

```python
from wavesim.datasets import generate_dataset
from wavesim.datasets.train import load_dataset, train

generate_dataset("outputs/dataset_ct", 800, "ct", seed=11, verbose=False)
result = train(load_dataset("outputs/dataset_ct"), "classification", epochs=20, seed=0)
print(result.metrics)            # sobre las muestras de validación, que la red no ve
result.save("red.pt")            # y `load_model("red.pt").predict(imagen)` en cualquier unidad
```

- **Datos** (`load_dataset`): lee `index.json` y los `.npz` de `generate_dataset`.
  Las imágenes de un dataset no miden lo mismo (cambia el grosor de las partes
  blandas); se recortan o rellenan sin reescalar, alineadas por arriba (la piel) y
  centradas a lo ancho, hasta el mayor alto, múltiplo de 4. Cada imagen se
  normaliza con su mediana y su rango entre los percentiles 1 y 99: la red no ve
  la unidad (HU, señal de RM, presión).
- **Partición**: validación estratificada por la etiqueta (20 % por defecto, con
  la semilla). Cada muestra es un cuerpo y una fractura sorteados por separado,
  así que ninguna muestra comparte paciente con otra.
- **Clasificación** (`"classification"`, ¿hay fractura?): tres bloques
  convolucionales con normalización por lotes y un agrupado máximo + medio
  (18 329 parámetros con `width=8`). Pérdida: entropía cruzada binaria.
- **Segmentación** (`"segmentation"`, ¿dónde?): U-Net de tres niveles (29 641
  parámetros). Pérdida: entropía cruzada + Dice suave. Se cuenta «hay fractura» si
  se marca algún píxel con probabilidad > 0.5.
- **Entrenamiento**: Adam, 20 épocas, lote de 16, tasa 2·10⁻³, volteo horizontal
  aleatorio como único aumento. Se evalúa en cada época (`history`).
  La misma semilla da la misma red en el mismo equipo (lo comprueba un test).

## Resultados medidos

Cuatro entrenamientos (CPU, 2 hilos, una semilla cada uno): 800 muestras de la
tibia con `generate_dataset(..., seed=11)` (TAC) y `seed=12` (RM STIR), con el modo
realista y las complexiones por defecto, ~50 % con fractura; 640 para entrenar y
160 de validación (80 con fractura). Imágenes de 260 × 192 (TAC) y 84 × 60 (RM).

| Modalidad y tarea | Resultado en validación | Tiempo (equipo compartido) |
|---|---|---|
| TAC, clasificación | exactitud 0.919, AUC 0.967, sensibilidad 0.925, especificidad 0.913 | 5.5 min |
| TAC, segmentación | Dice 0.799 (en las que tienen fractura), sensibilidad 0.863, especificidad 0.988 | 12.5 min |
| RM STIR, clasificación | exactitud 1.000, AUC 1.000, sensibilidad 1.000, especificidad 1.000 | 1 min |
| RM STIR, segmentación | Dice 0.667, sensibilidad 0.838, especificidad 1.000 | 2 min |

Sensibilidad por tipo de fractura (aciertos / muestras de validación de ese tipo):

| Tipo | TAC, clasificación | TAC, segmentación | RM, clasificación | RM, segmentación |
|---|---|---|---|---|
| conminuta | 3 / 3 | 3 / 3 | 9 / 9 | 9 / 9 |
| desplazada | 6 / 6 | 6 / 6 | 10 / 10 | 10 / 10 |
| transversal | 10 / 10 | 10 / 10 | 6 / 6 | 6 / 6 |
| incompleta | 16 / 16 | 16 / 16 | 11 / 11 | 11 / 11 |
| fisura | 7 / 7 | 7 / 7 | 9 / 9 | 8 / 9 |
| oblicua | 8 / 11 | 10 / 11 | 8 / 8 | 7 / 8 |
| intracortical | 11 / 11 | 9 / 11 | 9 / 9 | 8 / 9 |
| de estrés | 9 / 9 | 8 / 9 | 10 / 10 | 7 / 10 |
| contusión ósea | 4 / 7 | 0 / 7 | 8 / 8 | 1 / 8 |

(Las muestras de validación del TAC son las mismas en las dos tareas, porque la
partición sólo depende de las etiquetas y la semilla. Los conteos del TAC en
clasificación se deducen de las fracciones guardadas y de los conteos de la
segmentación; el entrenamiento de clasificación del TAC se hizo antes de que
`metrics` incluyera `samples_by_kind`.)

## Qué no dicen

- **Son imágenes simuladas por el propio wavesim.** Una buena métrica dice que la
  red aprende lo que el simulador dibuja. No dice nada de imágenes de pacientes: la
  validación sale del mismo generador que el entrenamiento, sin cambio de
  distribución (otro equipo, otro protocolo, otra anatomía). La precisión de las
  propias imágenes, y lo que simulan mal, está en el resto de `docs/validacion/`.
- **El 100 % en la RM STIR es trivial.** En el dataset todas las fracturas llevan
  un edema brillante en STIR y nada más es brillante: el percentil 99.5 de la
  imagen normalizada, por sí solo, ya da AUC 0.98. Que la red lo acierte todo mide
  que el dataset es fácil, no que la red sea buena. No hay en él tumores,
  inflamaciones, vasos brillantes ni otros edemas que se confundan con una fractura.
- **En el TAC, ninguna estadística simple basta**, pero tampoco es difícil: el
  percentil 99.5 solo da AUC 0.77 (con el signo invertido: una grieta rompe la
  cortical brillante) y la altura o el ancho de la imagen no delatan la etiqueta
  (0.50). La red llega a 0.967.
- **Una sola semilla y 160 muestras de validación.** El intervalo binomial del 95 %
  de una exactitud de 0.92 con 160 muestras es de ±4 puntos, y los conteos por tipo
  son de 3 a 16 muestras: 3 / 3 y 16 / 16 no distinguen un 100 % de un 80 %. No se
  han repetido con otras semillas ni con validación cruzada.
- **La contusión ósea no se ve en el TAC** (no hay línea de fractura que
  dibujar; en el TAC la clasificación acierta 4 de 7 y la segmentación 0 de 7, que es
  lo esperable de una lesión sin contraste). En la RM la clasificación la detecta
  (8 / 8) pero la segmentación sólo la marca en 1 de 8; no se ha investigado por
  qué (lo probable es que su máscara sea una región difusa que el umbral de 0.5 no
  reproduce).
- **Sin buscar hiperparámetros ni parar con criterio.** Son los valores por
  defecto a las 20 épocas. En el TAC el Dice de validación se estabilizó hacia 0.8 desde la
  época 14 (con altibajos de ±0.1 antes: 0.77, 0.69, 0.78); en la RM seguía subiendo
  (0.61 en la época 15, 0.67 en la 20), así que ese 0.667 no es el techo de la arquitectura.
- **Ecografía: no se ha entrenado.** Cada imagen de ecografía de este simulador
  tarda ~1 min; un dataset de 800 son unas 13 horas.
- Los valores son de PyTorch 2.16 en CPU. En otro dispositivo o versión saldrá
  algo distinto aunque se fije la semilla.

## Cómo repetirlo

```
pip install -e ".[fast,ml]"
python examples/16_entrenar_red.py --generar 800 --modalidad ct --tarea classification --semilla 0
python examples/16_entrenar_red.py --generar 800 --modalidad mri --tarea segmentation --epocas 30
python examples/16_entrenar_red.py --dataset outputs/dataset_ct --tarea segmentation   # con un dataset ya hecho
```

El ejemplo usa la misma semilla para generar y para entrenar (`--semilla`), así que
con `--semilla 0` los datasets no son los de la tabla de arriba (11 y 12); da
resultados parecidos, no idénticos. Para repetir la tabla, genere con
`generate_dataset(..., seed=11)` (TAC) y `seed=12` (RM, `sequence="STIR"`), y entrene con
`train(load_dataset(carpeta), tarea, epochs=20, seed=0)`.
