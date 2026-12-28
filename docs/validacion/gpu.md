# Cálculo en la tarjeta gráfica

Cuatro cálculos pesados pueden ir en la tarjeta con OpenCL, que sirve para NVIDIA, AMD e Intel:

| cálculo | cómo se pide | núcleo |
|---|---|---|
| ultrasonido 3D | `ElasticSolver3D(..., backend="gpu")` | `wavesim/ultrasound/_opencl_elastic3d.py` |
| ultrasonido 2D y ecografía en modo B | `ElasticSolver(..., backend="gpu")`, `simulate_bmode`, `simulate_scan` y `acquire_fmc` con `backend="gpu"` | `wavesim/ultrasound/_opencl_elastic2d.py` |
| radiografía y TAC de haz cónico | `cbct_scan(..., backend="gpu")`, `radiograph`, `cone_project`, `fdk` | `wavesim/em/_opencl_cone.py` |
| dosis de fotones, electrones, positrones y protones | `simulate_dose(..., backend="gpu")` | `wavesim/particles/transport.cl` |

Hace falta el controlador OpenCL de la tarjeta (suele venir con el gráfico) y `pip install "wavesim[gpu]"`, que instala
`pyopencl`. Es opcional: sin él todo funciona en el procesador. En el lenguaje de escenas, `calculo: grafica` lo pide en
`onda`, `ecografia`, `onda_3d`, `ecografia_3d`, `radiografia_3d`, `tac_3d` y `dosis`.

La GPU sólo se usa si se pide. Con varios dispositivos, la variable `WAVESIM_GPU` elige uno por su número o por parte de
su nombre:

    python -c "from wavesim.core.gpu import devices; print(devices())"
    WAVESIM_GPU=RTX python mi_simulacion.py

## Qué está comprobado

`tests/test_gpu.py` compara cada cálculo con el de la CPU:

| cálculo | diferencia máxima medida |
|---|---|
| ultrasonido 3D, 260 pasos, con hueso anisótropo o isótropo, con CPML o M-PML | 2·10⁻⁶ del máximo de cada campo |
| ultrasonido 2D, 300 pasos, con hueso que cruza la CPML (con y sin M-PML), con y sin atenuación, hueso anisótropo, corrección de dispersión, fuentes de presión y de fuerza con una celda repetida, receptores, presión máxima, calor y snapshots | 2·10⁻⁶ del máximo (las pruebas aceptan 2·10⁻⁵) |
| ultrasonido 2D no lineal, y una ecografía en modo B entera (la señal y la imagen) | 2·10⁻⁵ del máximo de la señal y 10⁻⁴ del de la envolvente |
| amplitud, fase y calor de una onda continua en 3D | menos de 10⁻⁶ del máximo |
| haz cónico, proyección y reconstrucción | menos de 10⁻⁵ del máximo |
| fotones, electrones y positrones en doble precisión, historia a historia | 3·10⁻¹³ del máximo |
| protones en doble precisión, historia a historia | 2·10⁻⁹ del máximo |
| dosis total en float32, lo normal en la tarjeta | 10⁻⁴ como mucho |

En un tratamiento de próstata con cuatro haces y dos millones de fotones, la dosis media de la próstata difiere un 0,007 %
con un error estadístico del 0,6 %.

Con 800 pasos en 600×400 celdas la diferencia del 2D llega a 3·10⁻⁵. Se supone que es el redondeo de float32, que se
acumula con los pasos; no se ha comprobado en doble precisión, que la tarjeta no ofrece en este código.

**No está medido en una tarjeta gráfica de verdad.** Estas pruebas se hicieron con pocl, que ejecuta OpenCL en el
procesador. Comprueban que el resultado es correcto, pero no dicen cuánto acelera una tarjeta. En ese mismo procesador de
cuatro hilos, y con los tamaños medianos de `benchmarks/gpu_timing.py`, OpenCL queda entre ×0.5 y ×1.2 de lo que hace
Numba (×1.2 el ultrasonido 3D de 96³ celdas, ×0.6 el 2D de 600×400, ×0.5 el haz cónico, ×0.8 un millón de fotones), que
es lo esperable de un procesador usado de dos maneras; no dice nada de lo que hará una tarjeta. Para medir la tuya:

    python benchmarks/gpu_timing.py              # tamaños medianos, ~2 min
    python benchmarks/gpu_timing.py --size large # mallas mayores, donde una tarjeta debería ganar
    pytest tests/test_gpu.py                     # y que el resultado es el del procesador

El script imprime una tabla en Markdown con el tiempo en el procesador y en la tarjeta, la aceleración, los millones de
celdas·paso por segundo (para comparar tarjetas) y la diferencia con el procesador. Si en una tarjeta de verdad la
aceleración sale menor que 1 o la diferencia pasa de 10⁻⁴, conviene avisar.

Sin tarjeta se puede repetir lo mismo con `pip install pyopencl pocl-binary-distribution` y
`WAVESIM_GPU=0 pytest tests/test_gpu.py`.

## Límites

- La memoria de la tarjeta limita la malla. El ultrasonido 3D guarda unos cuarenta valores por celda con dos mecanismos de
  atenuación, y OpenCL no admite un bloque mayor que una parte de la memoria (`CL_DEVICE_MAX_MEM_ALLOC_SIZE`).
- El 2D guarda unos 200 B por celda con dos mecanismos de atenuación (104 B de ellos son los mapas completos de la
  CPML, uno por derivada: a cambio el núcleo no tiene casos de franja ni de esquina) y, además, 4 B por celda con la
  presión máxima y unos 40 B con el calor (dos acumuladores y cuatro coeficientes por mecanismo). Sin
  calor, una malla de 4000×3000 celdas ocupa unos 2.4 GB.
- Cada emisión de una ecografía crea su solver y sube los datos a la tarjeta: con pocos pasos el tiempo se va en eso y
  en compilar el núcleo (pyopencl guarda la compilación en disco, así que sólo cuesta la primera vez). Para mallas
  pequeñas el procesador puede ser más rápido.
- Siguen en el procesador Maxwell (2D y 3D), la resonancia, la óptica, la impedancia, el calor y el Monte Carlo de la
  luz y de la radiografía 2D.
