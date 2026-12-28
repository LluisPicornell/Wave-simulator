# No linealidad acústica

`ElasticSolver(nonlinear=True)`, `simulate_scan(harmonic=True)` y, en el lenguaje, `onda { no_lineal: verdadero }` y
`ecografia { armonico: verdadero }`. En volumen, `ElasticSolver3D(nonlinear=True)`, `simulate_volume(harmonic=True)` y
`ecografia_3d { armonico: verdadero }`.

Se repite con (el caso C, por defecto, contra los datos guardados de k-Wave):

```
PYTHONPATH=. python benchmarks/nonlinear_validation.py
PYTHONPATH=. python benchmarks/nonlinear_validation.py --case kwave
PYTHONPATH=. python benchmarks/nonlinear_validation.py --case 3d
```

`tests/test_nonlinear.py` comprueba una parte en cada ejecución de la suite.

## Modelo

En los fluidos (tejidos blandos, agua, sangre) la ecuación de la presión del solver pasa a ser

    d/dt [p − (β/K) p²] = −K ∇·v        β = 1 + B/2A,   K = ρc²

Con la ecuación del movimiento es la de Westervelt:
`∇²p − (1/c²) ∂²p/∂t² = −(β/ρc⁴) ∂²p²/∂t²`. En cada paso se calcula primero la presión lineal `p*` (con su
atenuación) y se le suma `(β/K)(p*² − p²)`, que es de segundo orden en el tiempo.

Qué deja fuera:

- **Efectos locales**: la forma de Westervelt recoge los que se acumulan al avanzar. Los de los puntos donde se
  cruzan ondas intensas, como delante de un reflector, se desprecian.
- **Hueso**: es lineal. Su no linealidad es de otro tipo (con histéresis) y sus B/A publicados dispersan mucho.
- **Choques**: cuando el frente se hace vertical hay más armónicos de los que caben en la malla. El lenguaje avisa si
  la presión y la distancia pueden llegar a eso.
- **2D**: el haz no se abre ni se enfoca fuera del plano, así que la presión en el foco es menor que la de un
  transductor real con lente.
- **3D**: es el mismo término, en el procesador y en la tarjeta gráfica. La onda continua de `onda_3d` sigue siendo
  lineal, porque se calcula a una sola frecuencia.

## El paso de tiempo

El 2.º armónico se genera a lo largo de todo el camino y sólo se acumula si viaja en fase con la fundamental. En la
malla las dos frecuencias llevan errores de velocidad distintos: `(ωΔt)²/24` por el paso de tiempo (adelanta) y
`−3(kΔx)⁴/640` por la malla (retrasa). Con `c·Δt/Δx = (3/4)·k·Δx` los dos errores suman lo mismo a f0 y a 2f0. Ése es
el paso que usa el solver en modo no lineal, salvo que el estable sea menor (hay hueso) o que la malla sea tan fina
que ya no importe (suelo en CFL 0.3).

Error del 2.º armónico en músculo a 16 celdas por longitud de onda:

| Distancia | Paso máximo estable (CFL 0.9) | Paso igualado |
|---|---|---|
| 10 mm | −1.5 % | +0.3 % |
| 20 mm | −3.7 % | +0.1 % |
| 40 mm | −12.6 % | −0.1 % |
| 60 mm | −26.6 % | −0.5 % |

Cuesta 1.9 veces más pasos. Lograr algo parecido refinando la malla costaría más de 8 veces (con 32 celdas y CFL 0.9
aún quedaba un −5.9 % a 60 mm).

## A. Onda plana sin pérdidas: Fubini

Agua (β = 3.5), 1 MHz, 5 MPa: la onda formaría un choque a `x_s = ρc³/(βωp0) = 30.7 mm`. Antes de ahí la solución
exacta es `B_n = 2/(nσ) J_n(nσ)`, con `σ = x/x_s`. Error de cada armónico:

| Celdas por λ | σ | Fundamental | 2.º | 3.º | 4.º |
|---|---|---|---|---|---|
| 16 | 0.4 | 0.0 % | +0.7 % | +5.4 % | −0.2 % |
| 16 | 0.8 | +0.1 % | +2.0 % | +22 % | −38 % |
| 24 | 0.4 | 0.0 % | +0.2 % | +1.2 % | +3.7 % |
| 24 | 0.8 | 0.0 % | +0.4 % | +2.8 % | +14 % |
| 32 | 0.4 | 0.0 % | +0.2 % | +0.6 % | +1.5 % |
| 32 | 0.8 | 0.0 % | +0.1 % | +0.7 % | +2.9 % |

La malla que eligen `onda` y `ecografia` (8 celdas por longitud de onda a 2f0, 16 a f0) vale para el 2.º armónico.
Para el 3.º o para la forma exacta de la onda cerca del choque hay que afinarla.

## B. Segundo armónico con atenuación

Onda plana débil (200 kPa, 1 MHz) en músculo y en grasa, con su atenuación y su dispersión. La solución cuasilineal es
`P2 = (βωp0²/2ρc³)·|(e^{−2K1x} − e^{−K2x})/(K2 − 2K1)|`, con `K = α + iω/c` a f0 y a 2f0. Con 16, 24 y 32 celdas por
longitud de onda, entre 10 y 60 mm, el error es de −0.7 a +0.5 %.

## C. Haz enfocado a través de capas, frente a k-Wave

Emisor de 16 mm enfocado a 30 mm, pulso de 1 MHz y 1 MPa, a través de agua, 10 mm de grasa y músculo, cada uno con su
B/A y sin atenuación. k-Wave 0.6.2 (pseudoespectral, dx = 0.1 mm) resuelve la misma física con otro método. La
fundamental y el 2.º armónico se separan con dos emisiones de signo contrario. Mayor diferencia entre 6 y 40 mm de
profundidad en el eje:

| | dx = 0.10 mm (15 celdas por λ) | dx = 0.05 mm |
|---|---|---|
| Pico de presión positivo | 3.1 % | 0.9 % |
| Pico de presión negativo | 3.0 % | 0.5 % |
| Fundamental | 5.0 % | 1.2 % |
| 2.º armónico | 4.9 % | 1.5 % |

A lo ancho del foco las diferencias son de hasta un 3.0 % del máximo con 0.10 mm y de un 0.7 % con 0.05 mm. El 2.º
armónico llega a ser un 22 % de la fundamental.

## D. En volumen

La onda plana de Fubini a lo largo de cada uno de los tres ejes, con 24 celdas por longitud de onda, da los mismos
errores en los tres, que son los del caso A:

| σ | Fundamental | 2.º | 3.º | 4.º |
|---|---|---|---|---|
| 0.2 | 0.0 % | +0.4 % | +1.6 % | +4.8 % |
| 0.4 | 0.0 % | +0.2 % | +1.2 % | +3.7 % |
| 0.6 | 0.0 % | +0.2 % | +1.3 % | +5.5 % |
| 0.8 | 0.0 % | +0.4 % | +2.8 % | +14 % |

Después, un haz enfocado como el del caso C: emisor cuadrado de 9 mm enfocado a 14 mm, pulso de 1 MHz y 1 MPa, a través de
agua, grasa y músculo sin atenuación. En el foco hay 5.4 MPa. wavesim lleva 16 celdas por longitud de onda y k-Wave 8, que
con derivadas espectrales le bastan. Los emisores, los bordes de las capas y los receptores están en los mismos puntos.

| Diferencia con k-Wave | En el eje, de 2 a 21 mm | A lo ancho del foco, sobre el máximo |
|---|---|---|
| Pico de presión positivo | −1.2 a +1.0 % | ≤ 0.3 % |
| Pico de presión negativo | +0.1 a +1.5 % | ≤ 1.1 % |
| Fundamental | −1.2 a +0.9 % | ≤ 0.4 % |
| 2.º armónico, de 8 a 21 mm | −0.9 a +3.7 % | ≤ 0.9 % |
| 2.º armónico, a menos de 8 mm | −7.1 a −1.3 % | |

Cerca del emisor el 2.º armónico es una décima parte de lo que llega a ser en el foco, donde es un 18 % de la
fundamental. Los datos de k-Wave están guardados: rehacerlos lleva una hora.

## Valores de B/A

Están en `wavesim/materials/acoustic.py` con sus fuentes. Los de piel, músculo, grasa y sangre son los de la tabla 1 de
Conti et al. (Med Phys 53:e70520, 2026), y concuerdan con las medidas ex vivo de Fernandes et al. (Bioengineering
12:946, 2025), de donde salen los de fascia, periostio y callo blando (tendón, ligamento y cartílago). Los de médula,
hematoma y edema son estimaciones. La variación entre medidas publicadas es del 10-15 %, que pasa tal cual a la
amplitud del 2.º armónico.
