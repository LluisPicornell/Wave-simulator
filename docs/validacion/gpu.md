# Cálculo en la tarjeta gráfica

Tres cálculos pesados pueden ir en la tarjeta con OpenCL, que sirve para NVIDIA, AMD e Intel:

| cálculo | cómo se pide | núcleo |
|---|---|---|
| ultrasonido 3D | `ElasticSolver3D(..., backend="gpu")` | `wavesim/ultrasound/_opencl_elastic3d.py` |
| radiografía y TAC de haz cónico | `cbct_scan(..., backend="gpu")`, `radiograph`, `cone_project`, `fdk` | `wavesim/em/_opencl_cone.py` |
| dosis de fotones, electrones, positrones y protones | `simulate_dose(..., backend="gpu")` | `wavesim/particles/transport.cl` |

Hace falta el controlador OpenCL de la tarjeta (suele venir con el gráfico) y `pip install "wavesim[gpu]"`, que instala
`pyopencl`. Es opcional: sin él todo funciona en el procesador.

La GPU sólo se usa si se pide. Con varios dispositivos, la variable `WAVESIM_GPU` elige uno por su número o por parte de
su nombre:

    python -c "from wavesim.core.gpu import devices; print(devices())"
    WAVESIM_GPU=RTX python mi_simulacion.py

## Qué está comprobado

`tests/test_gpu.py` compara cada cálculo con el de la CPU:

| cálculo | diferencia máxima medida |
|---|---|
| ultrasonido 3D, 260 pasos, con hueso anisótropo o isótropo, con CPML o M-PML | 2·10⁻⁶ del máximo de cada campo |
| amplitud, fase y calor de una onda continua en 3D | menos de 10⁻⁶ del máximo |
| haz cónico, proyección y reconstrucción | menos de 10⁻⁵ del máximo |
| fotones, electrones y positrones en doble precisión, historia a historia | 3·10⁻¹³ del máximo |
| protones en doble precisión, historia a historia | 2·10⁻⁹ del máximo |
| dosis total en float32, lo normal en la tarjeta | 10⁻⁴ como mucho |

En un tratamiento de próstata con cuatro haces y dos millones de fotones, la dosis media de la próstata difiere un 0,007 %
con un error estadístico del 0,6 %.

**No está medido en una tarjeta gráfica de verdad.** Estas pruebas se hicieron con pocl, que ejecuta OpenCL en el
procesador. Comprueban que el resultado es correcto, pero no dicen cuánto acelera una tarjeta. En el mismo procesador,
OpenCL va más o menos como Numba en ultrasonido y a la mitad de velocidad en fotones. Para comprobar la tuya:

    pytest tests/test_gpu.py

Sin tarjeta se puede repetir lo mismo con `pip install pyopencl pocl-binary-distribution` y
`WAVESIM_GPU=0 pytest tests/test_gpu.py`.

## Límites

- La memoria de la tarjeta limita la malla. El ultrasonido 3D guarda unos cuarenta valores por celda con dos mecanismos de
  atenuación, y OpenCL no admite un bloque mayor que una parte de la memoria (`CL_DEVICE_MAX_MEM_ALLOC_SIZE`).
- Los cálculos 2D siguen en el procesador: son pequeños y tardan poco.
