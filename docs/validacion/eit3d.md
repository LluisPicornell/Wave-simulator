# EIT 3D (cuasi-estático) sobre fantomas 3D

Módulo `wavesim.em.eit3d` (kernels Numba en `wavesim/em/_numba_eit3d.py`). Equivalente 3D de `quasistatic` + `eit`
(ver `eit.md`): `div(sigma* grad phi) = -s` con `sigma* = j w eps0 eps` por tejido (`quasistatic.admittivity`), a 50 kHz.
Tablas generadas por `benchmarks/eit3d_validation.py` (cifras medidas, 50 kHz, 4 hilos compartidos).

## Método

- **Solver**: volúmenes finitos de 7 puntos, conductancia de cara = media armónica de las admitividades por `dx`
  (S); flujo nulo hacia agua/aire. COCG con producto bilineal. Precondicionador: multigrid 3D de agregación
  (`wavesim/em/multigrid3d.py`, por defecto con Numba), SSOR simétrico en Numba o Jacobi (backend `numpy`); mismas soluciones
  a la tolerancia pedida (test). Las tablas A y D de abajo se midieron con SSOR (anteriores al multigrid); el resultado
  no depende del precondicionador, sólo las iteraciones (tabla E).
- **Electrodos**: `ring_electrodes_3d(phantom, n, width, height, x_center)`: anillo de `n` electrodos en el plano
  `x = x_center` (eje del hueso = x), repartidos por ángulo desde el centroide, celdas de piel de altura `height`.
  Se pueden apilar anillos (el protocolo adyacente recorre los electrodos en el orden dado).
- **CEM** (`simulate_eit_3d`): impedancia de contacto `z_c` (ohm·m²) por complemento de Schur sobre las tensiones de
  electrodo, igual que el 2D; protocolo adyacente de `n(n-3)` datos.
- **Jacobiano** (`sensitivity_matrix_3d`): por reciprocidad, producto de los gradientes de dos campos de inyección
  (más el término de contacto), agrupado en bloques gruesos 3D. Comprobado frente a diferencias finitas.
- **Reconstrucción** (`reconstruct_difference_3d`): un paso Tikhonov (`W = I`) o NOSER (`W = diag J'J`), con `reg`
  adimensional.
- **Multigrid** (`Multigrid3D`): V-ciclo con agregados 2x2x2, interpolación constante a trozos, operador de Galerkin de 7
  puntos (cara gruesa = suma de 4 caras finas, diagonal = suma menos el doble de las interiores), Gauss-Seidel rojo-negro
  simétrico (1 pre + 1 post), sobrecorrección `over = 1.8` y pseudoinversa densa en el nivel de <= 512 celdas. Coeficientes
  complejos, celdas sin tejido (`diag = 0`, fuera del operador) y derivación del contacto CEM entran sin cambios. Barrido de
  `over` a dx = 1 mm: 1.6 -> 20 iteraciones, 1.8 -> 18, 2.0 -> 20.
- **Gauss-Newton** (`EIT3DModel` + `gauss_newton_3d`, que llama a `eit.gauss_newton`): parámetros `p` = log del factor de
  admitividad por bloque de `factor`³ celdas; jacobiano recalculado en cada iteración por reciprocidad; Tikhonov,
  Laplaciano (grafo de 6 vecinos; `eit._edge_operator` ahora vale en n-D con el 2D idéntico), NOSER, TV; `lam` numérico,
  curva L o discrepancia; imagen absoluta o de diferencias (`data_ref`). NOSER lleva un suelo `noser_floor = 0.05` (fracción
  de la media de `diag J'J`, sólo 3D; en 2D es 0 como antes).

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
regulariza, por eso el valor por defecto es Tikhonov. Con `noser_floor` (GN 3D) el borde queda arreglado (tabla F).

Hematoma realista de una fractura transversal (`Fracture3D`, 12 mm de largo, 3 mm de espesor, centroide verdadero
(0.1, 0.0, 21.2) mm): el máximo reconstruido cae en (-9.0, 0.0, 12.0) mm, **error 12.9 mm** (9.1 mm en x), igual con 1 o 2 anillos
y con reg 0.01 o 0.1. El hematoma es una capa fina de 3 mm alrededor del hueso profundo y el cambio es no lineal (hasta
100 % en medidas sueltas), así que un paso linealizado con bloques de 9 mm no la localiza bien.

## E. Precondicionador: multigrid frente a SSOR

Pierna de 40 mm, anillo de 16 electrodos de 10 x 10 mm, inyección entre dos electrodos (Neumann), tolerancia 1e-8, 1 hilo
(`benchmarks/eit3d_validation.py precond`):

| dx (mm) | malla | celdas | niveles | it SSOR | t SSOR (s) | it MG | t MG (s) | setup MG (s) | t SSOR / t MG |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 25x25x10 | 6250 | 3 | 48 | 0.01 | 15 | 0.01 | 0.01 | 1.9 |
| 2 | 50x50x20 | 50000 | 4 | 97 | 0.21 | 17 | 0.05 | 0.01 | 3.9 |
| 1 | 100x100x40 | 400000 | 5 | 203 | 4.46 | 18 | 0.52 | 0.04 | 8.5 |

SSOR duplica las iteraciones al bajar `dx` a la mitad (48, 97, 203); el multigrid las deja casi constantes (15, 17, 18) y a 1
mm es 8.5 veces más rápido. Tiempos con 1 hilo de BLAS y de Numba (`OPENBLAS_NUM_THREADS=1`): con la máquina cargada, el
BLAS multihilo de `np.linalg` en el jacobiano/Gauss-Newton multiplicó los tiempos por ~30.

## F. Gauss-Newton 3D frente a un paso (esferas)

Pierna sana (dx = 3 mm, 80 mm, bloques de 9 mm = 836 parámetros), esferas de hematoma de 8 mm, 2 anillos de 16 electrodos
(x ± 8 mm del centroide), ruido gaussiano de 60 dB (SNR sobre las tensiones) en sano y enfermo, datos y modelo en la misma
malla (crimen inverso: la diferencia cancela parte, pero no se ha probado con otra malla). Error = distancia del máximo
de `|p|` al centroide verdadero. **Validación cruzada**: `lam` se elige en 3 posiciones de entrenamiento y se evalúa en 4
posiciones distintas; "1 paso" es una iteración de GN, "GN" hasta 4 con jacobiano recalculado
(`benchmarks/eit3d_validation.py gn`, ~45 min).

| reg | lam elegido en entreno (1 paso / GN) | error prueba 1 paso (mm) | error prueba GN (mm) | errores por posición con GN (mm) |
|---|---|---|---|---|
| tikhonov | 1e-3 / 1e-3 | 4.8 | 4.8 | 3.0, 7.6, 2.5, 6.1 |
| laplaciano | 1e-3 / 1e-2 | 9.9 | 9.3 | 3.0, 7.6, 2.5, 24.1 |
| noser (suelo 0.05) | 0.1 / 0.1 | 6.5 | 6.5 | 9.5, 8.1, 2.5, 6.1 |

Elección automática (sin entrenar), GN de 4 iteraciones, posiciones de prueba:

| reg | criterio | error medio (mm) | errores por posición (mm) | lam medio |
|---|---|---|---|---|
| tikhonov | curva L | 4.6 | 3.0, 6.9, 2.5, 6.1 | 0.028 |
| tikhonov | discrepancia | 19.5 | 3.0, 6.9, 7.1, 61.2 | 100 |
| laplaciano | curva L | 13.1 | 10.8, 7.6, 9.9, 24.1 | 4.5 |
| laplaciano | discrepancia | 32.1 | 9.5, 6.9, 50.9, 61.2 | 100 |
| noser | curva L | 9.6 | 21.6, 8.1, 2.5, 6.1 | 0.048 |
| noser | discrepancia | 27.9 | 21.6, 7.4, 21.3, 61.2 | 51 |

Conclusiones medidas (no maquilladas):
- **GN no mejora la posición del máximo respecto a un paso** en estas esferas (4.8 frente a 4.8 mm en Tikhonov): el
  linealizado ya acierta el bloque y GN rebaja el coste (p. ej. 0.18 a 0.002 en la prueba preliminar) y la amplitud, no el
  argmax. El piso es medio bloque (4.5 mm); Tikhonov con la curva L (sin ajustar nada) llega a 4.6 mm.
- **Laplaciano** peor que Tikhonov para localizar el pico (9-13 mm), pese a un residuo menor: alisa y desplaza el máximo.
- **Discrepancia** falla aquí: elige `lam` enorme (50-100) y la imagen sale casi nula (61 mm = máximo aleatorio) porque el
  nivel de ruido supuesto (60 dB sobre la señal) deja el residuo del modelo nulo ya bajo el umbral en hematomas
  débiles/profundos. Úsese la curva L.
- **NOSER en el borde**: sin suelo el máximo cae a 42 mm en x de la verdad (error medio 51 mm); con `noser_floor = 0.05`
  el error medio baja a 6.5 mm (3.0 mm en x), `lam = 1e-2`, un paso. Arreglado con el suelo; la identidad (Tikhonov) sigue
  siendo mejor o igual.
- La mejor `lam` del entreno no coincide con la de la prueba (p. ej. Tikhonov: 1e-2 es mejor en prueba, 1e-3 en entreno) y
  los errores por posición varían 2.5-24 mm: con 3-4 casos las diferencias de ~1 mm no son significativas.

## G. Hematoma realista de fractura y bloque de 6 mm

Fractura transversal (hematoma de 12 mm x 3 mm, centroide verdadero (0.1, 0.0, 21.2) mm), dx = 3 mm, 2 anillos, 60 dB,
`lam` por regularizador el elegido con las esferas (Tikhonov 1e-3, Laplaciano 1e-2), sin reajustar
(`benchmarks/eit3d_validation.py gnfrac`, 4 iteraciones; 1 hilo):

| bloque (celdas / mm) | parámetros | reg | error 1 paso (mm) | error GN (mm) | t GN (s) |
|---|---|---|---|---|---|
| 3 / 9 | 836 | tikhonov | 9.0 | 0.2 | 20 |
| 3 / 9 | 836 | laplaciano | 40.4 | 9.1 | 20 |
| 2 / 6 | 2658 | tikhonov | 9.0 | 9.1 | 23 |
| 2 / 6 | 2658 | laplaciano | 40.0 | 2.8 | 24 |

Antes (un paso, bloque de 9 mm, `reg` 0.01/0.1): 12.9 mm. Aquí GN mejora claramente el caso realista (de 9-40 mm a 0.2-9 mm),
pero el resultado es **errático**: Tikhonov acierta a 0.2 mm con 9 mm y falla a 9.1 mm con 6 mm; el máximo salta de bloque
(el hematoma es una capa fina de 3 mm y un bloque abarca 6-9 mm). Un solo fantoma y semilla: es un orden de magnitud, no
una estadística. Bloque de 6 mm viable: 2658 parámetros, 24 s por reconstrucción de 4 iteraciones (el jacobiano denso
`J'J` de 2658² y las 32 resoluciones CEM por iteración).

## Coste

Pierna de 60 mm, 33x33x20 celdas (21.8k celdas, dx = 3 mm), 16 electrodos, `z_c = 0.02`: CEM completo (16 campos) 1.7 s con 94
iteraciones SSOR; jacobiano (208 datos x 275 bloques) 0.35 s. Memoria `(7 + n) · 16 B` por celda (n = electrodos): 8 MB
aquí. SSOR frente a Jacobi: 66 frente a 173 iteraciones en el antebrazo extruido. En la caja homogénea: 82 iteraciones SSOR a 4 mm y 159 a 2 mm.
Con el multigrid (tabla E): 15-18 iteraciones desde 4 hasta 1 mm; memoria extra del multigrid ~ 5.7 vectores complejos
por celda fina (5 por nivel, niveles 1/8 de las celdas), es decir ~ 90 B/celda. Un GN de 4 iteraciones con 32 electrodos: 20-25 s.

## Limitaciones

- Gauss-Newton 3D disponible pero sin mejora medida del argmax frente a un paso en esferas (tabla F); el caso realista es
  errático (tabla G). Sin validar con datos en otra malla (crimen inverso) ni con ruido de posición de electrodos. TV 3D
  implementada por reutilización del 2D pero no medida aquí.
- La curva L funciona (4.6 mm, Tikhonov); la discrepancia no, con el ruido supuesto. La resolución es de 1 bloque (6-9 mm).
- Sólo electrodos CEM (sin modo de electrodo ideal); sólo patrón adyacente.
- Con SSOR las iteraciones crecen ~ 1/dx (48, 97, 203 de 4 a 1 mm); el multigrid por defecto las mantiene en 15-18. El
  multigrid necesita Numba (sin él, Jacobi) y el precondicionador usa interpolación constante a trozos (`over` empírico).
- La malla de la pierna a 3 mm es gruesa para la piel (<= 2 mm): los electrodos caen en celdas de grasa y piel.
- Cifras de conductividad de tejido: las de `materials.dielectric` (no se han vuelto a verificar aquí).
