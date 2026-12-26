# Rendimiento de los solvers electromagnéticos

Tiempos medidos con `NUMBA_NUM_THREADS=1` en una máquina de 4 núcleos compartida con otros procesos (la carga
añade ruido de ±30 %). Se reproducen con `benchmarks/rendimiento_em.py --case fdtd`. La física no cambia: los
tests de `tests/test_em_performance.py` comprueban la igualdad de resultados.

## 1. Maxwell FDTD: NumPy frente a Numba (float64, 1 hilo, Numba ya compilado)

`backend="auto"|"numpy"|"numba"` en `MaxwellTMSolver` y `BroadbandMaxwellTMSolver`; kernels fusionados con CPML y
polos de Debye en `wavesim/em/_numba_fdtd.py`.

| caso | NumPy (s) | Numba (s) | aceleración | discrepancia relativa |
|---|---|---|---|---|
| onda plana en músculo 2.45 GHz (`test_em.py`) | 0.8 | 0.2 | 3.5x | 0 |
| losa banda estrecha 2.45 GHz, dx 0.25 mm | 1.4 | 0.3 | 4.7x | 0 |
| losa banda ancha 0.1-10 GHz, dx 0.25 mm | 4.8 | 1.2 | 4.0x | 1.6e-13 |
| Mie banda estrecha 2.45 GHz (a = 20 mm, 15 ppw) | 6.9 | 2.7 | 2.6x | 0 |
| Mie banda ancha 0.5-3 GHz | 28.0 | 13.7 | 2.0x | 5.8e-26 |

La aceleración baja en mallas grandes porque el coste pasa a ser el de la DFT por bloques y el de los monitores,
que siguen en NumPy. No se midió con 4 hilos (la máquina no estaba libre). Compilar la primera vez cuesta ~5 s
(`cache=True` lo evita después).

## 2. EIT (COCG cuasi-estático): pierna de 16 electrodos, 200x200 celdas (dx 0.5 mm), tol 1e-10

Dónde se iba el tiempo: 922 iteraciones de COCG con Jacobi, y el 90 % del tiempo estaba en `np.linalg.norm`
(`dot` de OpenBLAS multihilo con la CPU compartida: ~10 ms por norma frente a ~0.1 ms de una suma de NumPy). Se
sustituye por `norm2` y se añade un multigrid de agregación 2x2 (Galerkin, Gauss-Seidel rojo-negro, ciclo en V con
sobrecorrección 1.8 y 2+2 suavizados, `wavesim/em/multigrid.py`) como precondicionador; la jerarquía se construye una
vez por solver y las 16 inyecciones la reutilizan.

| configuración | iteraciones | tiempo por inyección | 16 inyecciones |
|---|---|---|---|
| antes (Jacobi, `np.linalg.norm`) | 922 | 16 s | ~255 s |
| Jacobi con `norm2` (OpenBLAS a 1 hilo) | 922 | ~1.1 s | ~18 s |
| multigrid (nuevo por defecto con Numba) | 13-16 | 0.044 s | 0.7 s |

La solución coincide con la de Jacobi en 3e-12 (relativo). Robustez probada en pierna 0.5 y 1 mm, con fractura,
antebrazo, 50 kHz-1 MHz, electrodo ideal y CEM: 12-16 iteraciones siempre. Hace falta regularizar el nivel grueso del
caso de Neumann puro (singular) con un término a tierra de 1e-8 de la diagonal; sin él, sobrecorrección >1 diverge.

No se ha medido el benchmark `eit_validation.py leg` completo (30 min antes) ni el ejemplo 10 de punta a punta;
la mejora por solve anterior es la medida disponible.

## 3. Difusión óptica, proyectores de rayos X y Monte Carlo (4 hilos, Numba ya compilado)

Medido con la máquina libre (4 núcleos). "Antes" es el código anterior con Numba instalado; el resultado sólo cambia
en el redondeo.

| caso | antes (s) | ahora (s) | aceleración | discrepancia relativa |
|---|---|---|---|---|
| TAC de haz paralelo, 400x400 (`xray.ct_scan`) | 28.1 | 0.66 | 43x | 2e-13 |
| abanico: proyección + FBP + OS-SART, 200x200 | 4.4 | 0.13 | 34x | 6e-14 |
| difusión, 590x400 celdas (1087 -> 39 iteraciones) | 5.3 | 0.52 | 10x | ver abajo |
| difusión, 265x200 celdas, 3 longitudes de onda | 0.68 | 0.18 | 3.8x | 1e-13 |
| Monte Carlo de luz, 100 000 fotones | 9.7 | 2.6 | 3.7x | 0 (idéntico) |

- **Rayos X** (`em/_numba_proj.py`): NumPy creaba por vista una docena de matrices de `n_det x n_muestras`. El kernel
  recorre cada rayo sin temporales, salta las muestras de fuera de la malla y reparte los rayos entre hilos.
- **Difusión**: usa el multigrid del apartado 2 como precondicionador (`preconditioner="auto"`). Frente a una LU
  dispersa el error de la fluencia es ~5e-14 del máximo con multigrid y con Jacobi, y la luz transmitida coincide.
- **Monte Carlo** (luz y dispersión de rayos X): las tandas (o vistas) ya eran independientes y con semilla propia;
  ahora se reparten entre hilos. Salen los mismos fotones, sea cual sea el número de hilos.

Se probó a paralelizar también el suavizador del multigrid: gana 2-3x en el nivel fino pero nada en la EIT completa
(mallas de ~200x200), así que sigue en un hilo. Portar los kernels a C++ (OpenMP, `-O3 -march=native`) se midió en el
de tensiones del solver elástico, el más caro: empata con Numba a 4 hilos y gana un 25-30 % con uno, lo que no
compensa añadir un paso de compilación a la instalación.
