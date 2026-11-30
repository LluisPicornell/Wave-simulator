# EIT 3D (cuasi-estático) sobre fantomas 3D

Módulo `wavesim.em.eit3d` (kernels Numba en `wavesim/em/_numba_eit3d.py`). Equivalente 3D de `quasistatic` + `eit`
(ver `eit.md`): `div(sigma* grad phi) = -s` con `sigma* = j w eps0 eps` por tejido (`quasistatic.admittivity`), a 50 kHz.
Tablas generadas por `benchmarks/eit3d_validation.py` (cifras medidas, 50 kHz, 4 hilos compartidos).

## Método

- **Solver**: volúmenes finitos de 7 puntos, conductancia de cara = media armónica de las admitividades por `dx`
  (S); flujo nulo hacia agua/aire. COCG con producto bilineal. Precondicionador: SSOR simétrico en Numba (por defecto) o
  Jacobi (backend `numpy`); mismas soluciones a la tolerancia pedida (test).
- **Electrodos**: `ring_electrodes_3d(phantom, n, width, height, x_center)`: anillo de `n` electrodos en el plano
  `x = x_center` (eje del hueso = x), repartidos por ángulo desde el centroide, celdas de piel de altura `height`.
  Se pueden apilar anillos (el protocolo adyacente recorre los electrodos en el orden dado).
- **CEM** (`simulate_eit_3d`): impedancia de contacto `z_c` (ohm·m²) por complemento de Schur sobre las tensiones de
  electrodo, igual que el 2D; protocolo adyacente de `n(n-3)` datos.
- **Jacobiano** (`sensitivity_matrix_3d`): por reciprocidad, producto de los gradientes de dos campos de inyección
  (más el término de contacto), agrupado en bloques gruesos 3D. Comprobado frente a diferencias finitas.
- **Reconstrucción** (`reconstruct_difference_3d`): un paso Tikhonov (`W = I`) o NOSER (`W = diag J'J`), con `reg`
  adimensional. Gauss-Newton 3D **no** está implementado.

## A. Caja homogénea frente a solución analítica

Caja de músculo con paredes aislantes (Neumann en las seis caras), fuente `+1 A` y sumidero `-1 A` en la cara superior.
Solución: método de imágenes (`box_dipole_potential`): `phi = I / (4 pi sigma r)` por carga y una pared aislante equivale a
una imagen especular del mismo signo (resultado estándar de Neumann; la red `u = 2nL ± u0` por eje y la suma sobre
`n = -8..8` son implementación propia, verificada por esta misma tabla). Error en diferencias de potencial entre 60
puntos al azar a >= 3 celdas de los electrodos, normalizado por el rango analítico.

| dx (mm) | malla | iteraciones | t solve (s) | error medio (%) | error máx (%) | error máx a >= 6 celdas (%) |
|---|---|---|---|---|---|---|
| 4 | 24x24x16 | 82 | 0.18 | 0.06 | 0.56 | 0.35 |
| 2 | 48x48x32 | 159 | 0.52 | 0.02 | 0.15 | 0.15 |

El error baja con `dx` (la fuente en una celda sólo es puntual en el límite). Test: tolerancia 3 %.

## B. Corte extruido en x frente a la EIT 2D

Antebrazo (`cross_section_limb`, dx = 2 mm, 16 electrodos de 8 mm, `z_c = 0.02` ohm·m², 1 mA/m) extruido en x y electrodos
del mismo ancho que cubren toda la longitud `L` con `I3D = I2D · L`:

| L (mm) | error relativo máximo de V3D frente a V2D |
|---|---|
| 8 | 5.9e-08 |
| 24 | 6.2e-08 |

Coinciden a precisión de resolución del solver (mismas celdas de electrodo, mismo CEM). Con electrodos de altura finita
`h = 10 mm` (`I3D = I2D · h`) el campo se abre en x y el 2D deja de valer (efecto de borde, tensión menor que la 2D):

| L/h | mediana V3D/V2D | error relativo mediano (%) | error relativo máx (%) |
|---|---|---|---|
| 1 | 1.000 | 0.0 | 0.0 |
| 2 | 0.501 | 49.9 | 50.3 |
| 4 | 0.260 | 74.0 | 75.0 |
| 8 | 0.197 | 80.3 | 85.2 |

Es decir: el 2D sólo equivale al 3D si los electrodos cubren la longitud del miembro; con electrodos anulares
reales de pocos mm de altura, la escala absoluta de las tensiones 2D no es utilizable.

## C. Error del 2D ante un hematoma de longitud finita

Pierna (`limb_3d`, 80 mm, dx = 3 mm), fractura transversal con hematoma de espesor 3 mm y longitud `L`; anillo de 16
electrodos de 10 x 10 mm en el plano del hematoma. Se compara el cambio relativo `dV/V` sano frente a fracturado (3D) con
el del corte 2D de ese plano (que supone el hematoma infinito en x).

| hematoma L (mm) | celdas | mediana de dV/V en 3D (%) | mediana de dV/V en 2D (%) | factor 2D/3D (mediana) | correlación 2D-3D |
|---|---|---|---|---|---|
| 6 | 66 | 13.35 | 43.29 | 4.46 | 0.64 |
| 12 | 114 | 14.70 | 43.29 | 3.84 | 0.65 |
| 24 | 198 | 15.96 | 43.29 | 3.25 | 0.72 |

El 2D sobrestima el efecto 3.3-4.5 veces y pierde parte del patrón (correlación 0.64-0.72); el 2D no depende de `L`
porque el corte sólo ve la sección del hematoma. Caso de un solo fantoma y semilla (`seed = 0`): es un orden de magnitud, no una
estadística.

## D. Localización del hematoma por diferencias

Pierna sana (dx = 3 mm, 80 mm de largo, malla 33x33x27), bloques de 3x3x3 celdas (9 mm), Tikhonov. Hematomas esféricos de
radio 8 mm (sangre en músculo) en cuatro posiciones; error = distancia entre el máximo de `|imagen|` y el centroide
verdadero (la resolución de bloque es 9 mm, así que ~4.5 mm es el piso).

| anillos | reg | error medio (mm) | errores por posición (mm) | error x medio (mm) |
|---|---|---|---|---|
| 1 (x = x_hematoma) | 0.01 | 6.4 | 9.5, 7.4, 2.5, 6.1 | 4.9 |
| 1 (x = x_hematoma) | 0.1 | 10.5 | 9.5, 7.4, 18.9, 6.1 | 4.9 |
| 1 (x = x_hematoma) | 1 | 11.6 | 9.5, 7.4, 16.0, 13.7 | 4.1 |
| 2 (x ± 8 mm) | 0.01 | 4.6 | 3.0, 6.9, 2.5, 6.1 | 2.6 |
| 2 (x ± 8 mm) | 0.1 | 7.7 | 3.0, 6.9, 7.1, 13.7 | 1.9 |
| 2 (x ± 8 mm) | 1 | 17.4 | 3.0, 19.1, 19.3, 28.0 | 4.1 |

El mejor caso (2 anillos, reg 0.01) localiza a 4.6 mm de media; la elección de `reg` cambia mucho el resultado y aquí
se barrió sobre las mismas posiciones, así que 4.6 mm es optimista. Con NOSER, en una prueba preliminar (no incluida en el
benchmark) el máximo caía en el borde de la malla a 40-50 mm: la diagonal de `J'J` casi nula lejos del anillo apenas
regulariza, por eso el valor por defecto es Tikhonov.

Hematoma realista de una fractura transversal (`Fracture3D`, 12 mm de largo, 3 mm de espesor, centroide verdadero
(0.1, 0.0, 21.2) mm): el máximo reconstruido cae en (-9.0, 0.0, 12.0) mm, **error 12.9 mm** (9.1 mm en x), igual con 1 o 2 anillos
y con reg 0.01 o 0.1. El hematoma es una capa fina de 3 mm alrededor del hueso profundo y el cambio es no lineal (hasta
100 % en medidas sueltas), así que un paso linealizado con bloques de 9 mm no la localiza bien.

## Coste

Pierna de 60 mm, 33x33x20 celdas (21.8k celdas, dx = 3 mm), 16 electrodos, `z_c = 0.02`: CEM completo (16 campos) 1.7 s con 94
iteraciones SSOR; jacobiano (208 datos x 275 bloques) 0.35 s. Memoria `(7 + n) · 16 B` por celda (n = electrodos): 8 MB
aquí. SSOR frente a Jacobi: 66 frente a 173 iteraciones en el antebrazo extruido. En la caja homogénea: 82 iteraciones SSOR a 4 mm y 159 a 2 mm.

## Limitaciones

- Sin Gauss-Newton 3D ni regularización TV; un solo paso linealizado.
- Sólo electrodos CEM (sin modo de electrodo ideal); sólo patrón adyacente.
- Sin multigrid 3D: las iteraciones crecen ~ 1/dx (82 a 159 al pasar de 4 a 2 mm).
- La malla de la pierna a 3 mm es gruesa para la piel (<= 2 mm): los electrodos caen en celdas de grasa y piel.
- Cifras de conductividad de tejido: las de `materials.dielectric` (no se han vuelto a verificar aquí).
