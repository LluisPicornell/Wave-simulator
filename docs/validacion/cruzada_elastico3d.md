# Comparación cruzada del solver elástico 3D con Devito

Scripts: `benchmarks/cross_elastico3d.py` (solver Devito 3D, los dos montajes y
las tablas). Datos de referencia: `benchmarks/data/cross_elastico3d/devito.npz`
(64 kB, las trazas de Devito de orden 4 y 8). Test rápido sin instalar Devito:
`tests/test_cross_elastico3d.py` (4 tests, ~35 s con Numba).

Hasta ahora el solver 3D (`ElasticSolver3D`) sólo se había contrastado con
fórmulas cerradas, con el solver 2D y con el banco de pruebas transcraneal
([elastico3d](elastico3d.md), [cruzada_transcraneal](cruzada_transcraneal.md)).
El 2D sí tenía una comparación con otro código ([cruzada_ultrasonido](cruzada_ultrasonido.md)).
Esta página es la del 3D.

## 1. Qué es y qué no es

| Herramienta | Versión | Instalación | Uso |
|---|---|---|---|
| Devito | 4.8.23 (NumPy 2.4.3) | `pip install devito`, gcc del sistema, `DEVITO_LANGUAGE=openmp` con 2 hilos | esquema velocidad-tensión 3D propio (abajo) |

**SimSonic y k-Wave elástico no se han podido usar.** k-wave-python 0.6.2 no trae
solver elástico (ver [cruzada_ultrasonido](cruzada_ultrasonido.md) §1) y SimSonic
no se instala aquí: la comparación con un programa de ultrasonido elástico en
3D hecho por otros es **sólo esta, con Devito**.

Lo que Devito ofrece es **otra implementación del mismo esquema**, no otro
método numérico: el de Virieux en malla escalonada. Por eso:

- Con el orden 4 (el estencil 9/8, −1/24 de wavesim) debe reproducir wavesim,
  hasta el redondeo y el borde absorbente. Eso comprueba que la implementación
  de wavesim (los kernels Numba, las posiciones de la malla, los coeficientes
  y el orden de las fuentes) hace lo que dice, con código escrito de otra manera.
- **No comprueba que el esquema sea el adecuado ni que los materiales sean los
  correctos.** Eso es lo que miran las fórmulas cerradas y los bancos de pruebas
  de arriba, y la literatura de materiales.

### Solver Devito (`DevitoElastic3D`)

Se escribe con `VectorTimeFunction`, `TensorTimeFunction`, `div` y `grad` (no con
los estencils de wavesim) y recibe lo mismo que wavesim:

- los mismos mapas `rho`, `cp`, `cs` y el mismo `dt` (CFL 0.9 del límite 3D de
  wavesim: 3.82·10⁻⁸ s), sin atenuación;
- las mismas posiciones: tensiones normales en los nodos, `vx`, `vy`, `vz`
  desplazadas media celda en su eje y las tres cizallas en las aristas;
- la misma discretización del medio: densidad media aritmética en los nodos de
  velocidad y `mu` media armónica de 4 celdas en los de cizalla (nula si alguna
  es fluida), con las funciones de wavesim (`_shift`, `_harmonic`);
- las mismas fuentes y en el mismo orden: las de fuerza tras actualizar las
  velocidades y antes de las tensiones, las de presión tras actualizar las
  tensiones. Con dos operadores de Devito (uno para v y otro para las tensiones)
  se evita el desfase de medio paso que tenía el comparador 2D, y las trazas
  se comparan paso a paso.

Lo que cambia, a propósito: las derivadas las genera Devito; **no tiene la
corrección de deslizamiento** de la interfaz fluido-sólido (la tiene wavesim); y
usa una **esponja** (atenuación exponencial de todos los campos, perfil
cuadrático, reflejo teórico 10⁻⁴) en una franja de 2 longitudes de onda P, en lugar de la CPML de 12
celdas. Para ver qué hace la corrección se añade una variante, **wavesim sin
corrección** (`interface_correction=False`).

## 2. Montajes

Los dos a 0.5 MHz con malla de 0.3 mm (10 puntos por longitud de onda en el agua,
12 en la onda S de la cortical y 23 en la P) y pulso gaussiano de ancho de banda
60 %. Cortical isótropa (1908 kg/m³, 3500 m/s, 1800 m/s) y agua (1000 kg/m³,
1500 m/s), sin atenuación. Los receptores están fuera de la capa absorbente
de wavesim.

1. **Fuerza puntual en un sólido homogéneo** (80³ celdas): fuerza en z en una
   celda central, y velocidades en cuatro puntos a 5.4 mm: sobre los ejes z, x e y
   y sobre la diagonal. Ejercita las seis componentes del tensor en un medio sin
   interfaces. 366 pasos (14 µs).
2. **Fuente de presión en agua sobre un semiespacio sólido** (96 × 96 × 80
   celdas): fuente de una celda a 6 mm de la interfaz plana; presión y `vz` en
   dos puntos del agua y `vz` en tres del sólido, uno bajo la fuente y dos
   oblicuos. Ejercita la reflexión, la transmisión de P y S y la corrección de
   interfaz. También 366 pasos.

## 3. Resultados

Diferencia máxima entre las trazas de dos códigos, **en % del mayor máximo de
la traza de Devito de orden 8 en su punto y para su magnitud** (presión o
velocidad). Con el máximo de cada traza como denominador, las componentes que por
simetría valen casi cero (columnas `vx` del eje z, de 10⁻⁴ frente a 10⁻³) darían
un porcentaje sin sentido.

### Fuerza puntual en un sólido homogéneo

| receptor | máx. (orden 8) | wavesim sin corrección − Devito 4 | wavesim − Devito 4 | Devito 4 − Devito 8 | wavesim − Devito 8 |
|---|---|---|---|---|---|
| eje z / vx | 2.77e-4 | 0.01 % | 0.01 % | 0.08 % | 0.08 % |
| eje z / vy | 2.77e-4 | 0.01 % | 0.01 % | 0.08 % | 0.08 % |
| eje z / vz | 1.82e-3 | 0.06 % | 0.06 % | 0.51 % | 0.52 % |
| eje x / vx | 2.39e-4 | 0.00 % | 0.00 % | 0.02 % | 0.02 % |
| eje x / vy | 7.12e-6 | 0.00 % | 0.00 % | 0.00 % | 0.00 % |
| eje x / vz | 9.14e-3 | 0.01 % | 0.01 % | 0.64 % | 0.64 % |
| eje y / vx | 7.12e-6 | 0.00 % | 0.00 % | 0.00 % | 0.00 % |
| eje y / vy | 2.39e-4 | 0.00 % | 0.00 % | 0.02 % | 0.02 % |
| eje y / vz | 9.14e-3 | 0.01 % | 0.01 % | 0.64 % | 0.64 % |
| diagonal / vx | 3.27e-3 | 0.00 % | 0.00 % | 0.12 % | 0.12 % |
| diagonal / vy | 3.27e-3 | 0.00 % | 0.00 % | 0.12 % | 0.12 % |
| diagonal / vz | 6.22e-3 | 0.02 % | 0.02 % | 0.22 % | 0.22 % |

wavesim reproduce a Devito de orden 4 a ≤ 0.06 % en las doce trazas, y con
y sin la corrección es lo mismo (no hay interfaz). El orden 8 se separa del 4
hasta el 0.64 %: es el error de discretización del estencil de 4.º orden con 10-12
puntos por longitud de onda, y wavesim lo tiene igual que el orden 4 de Devito.

### Fuente de presión en agua sobre un semiespacio sólido

| receptor | máx. (orden 8) | wavesim sin corrección − Devito 4 | wavesim − Devito 4 | Devito 4 − Devito 8 | wavesim − Devito 8 |
|---|---|---|---|---|---|
| agua, cerca / p | 5.60e-3 | 0.01 % | 0.32 % | 0.96 % | 0.99 % |
| agua, cerca / vz | 1.74e-9 | 0.01 % | 0.62 % | 1.27 % | 1.76 % |
| agua, lejos / p | 3.85e-3 | 0.03 % | 0.54 % | 2.32 % | 2.32 % |
| agua, lejos / vz | 6.06e-10 | 0.07 % | 1.68 % | 2.28 % | 3.34 % |
| sólido, bajo la fuente / vz | 3.45e-10 | 0.05 % | 2.02 % | 1.54 % | 3.14 % |
| sólido, oblicuo / vz | 4.19e-10 | 0.18 % | 1.29 % | 1.91 % | 3.06 % |
| sólido, lejos / vz | 3.12e-10 | 0.14 % | 1.61 % | 1.31 % | 2.85 % |

## 4. Lectura

- **Sin la corrección, wavesim y Devito de orden 4 coinciden a ≤ 0.18 %** en las
  siete trazas, con una interfaz fluido-sólido, ondas P y S transmitidas y un
  absorbente distinto (CPML de wavesim, esponja de Devito). Es lo que se espera
  de dos implementaciones del mismo esquema: el redondeo en float32 y el borde.
- **La corrección de interfaz cambia las trazas un 0.3-0.6 % en el agua y un
  1.3-2.0 % en el sólido.** Es la diferencia de wavesim con Devito 4 y no existe
  sin interfaz. Es lo que hace la corrección, y que Devito no la tenga es la
  razón de que no se pueda decir con esta comparación quién está más cerca de la
  solución exacta.
- **El error de discretización es del mismo orden que el efecto de la
  corrección.** Devito 4 − Devito 8 vale 1.0-2.3 % en este montaje a 10 puntos
  por longitud de onda en el agua. Pasar al orden 8 no resuelve la interfaz
  (hay un salto de `mu` que ningún estencil central reproduce), así que el orden 8
  no es un «valor verdadero» y el 3.1 % de wavesim − Devito 8 (mayor que el 1.5 %
  de Devito 4 − Devito 8 en el sólido) **no** se debe leer como que la corrección
  empeora la solución. Lo que sí la contrasta con la analítica es el |R(45°)| de
  [elastico3d](elastico3d.md) (parte `oblicua`).

## 5. Lo que no se ha hecho

- No se ha hecho convergencia en malla (hacerla dirá si wavesim, con la
  corrección, converge más deprisa que sin ella; con 10 ppw no se puede ver).
- Sin atenuación ni anisotropía (Devito no trae los mecanismos GSLS de wavesim
  ni la cortical transversalmente isótropa: habría que escribirlos), sin
  celdas mezcladas ni M-PML, y sin la no linealidad. Sólo se contrasta el esquema
  elástico isótropo con la corrección de interfaz.
- Un solo medio (cortical isótropa) y una sola frecuencia; no se ha probado la
  tibia tubular ni el cráneo con Devito.
- El tiempo de Devito (23-31 s con 2 hilos, incluida la compilación del operador)
  frente a los 5-15 s de wavesim con Numba no es una comparación de rendimiento:
  el equipo estaba compartido con otros procesos.

## 6. Cómo repetirlo

```
pip install devito                       # y un compilador de C
DEVITO_LANGUAGE=openmp python benchmarks/cross_elastico3d.py            # las dos tablas (~3 min)
python benchmarks/cross_elastico3d.py --caso interfaz --orden 4         # un solo caso y un orden
python benchmarks/cross_elastico3d.py --guardar                          # regenera devito.npz
python -m pytest tests/test_cross_elastico3d.py                          # sin Devito, con las trazas guardadas
```
