# No linealidad acústica (B/A) e imagen armónica de tejido

Guion: `benchmarks/nonlinear_validation.py` (`NUMBA_NUM_THREADS=1`, ~3 min). Tests rápidos:
`tests/test_nonlinear.py`. Ejemplo: `examples/17_armonica.py`.

## Modelo

`ElasticSolver(nonlinear=True)` y `ElasticSolver3D(nonlinear=True)` sustituyen, sólo en las celdas fluidas
(tejidos blandos y agua, `c_s = 0`), la ecuación de estado lineal por la cuadrática

    dp/dt = -K (1 + 2 beta p / K) div(v),     K = rho c²,   beta = 1 + B/(2A).

La velocidad local de la onda es `c sqrt(1 + 2 beta p/K) ≈ c + beta u` (con `u = p/(rho c)`), la de las
ecuaciones de Westervelt y Burgers para una onda progresiva. El término convectivo (el "1" de beta) va dentro del
coeficiente en lugar de añadir `(v·∇)v` a la ecuación del movimiento: es la aproximación habitual de los modelos
de tipo Westervelt, que desprecian los efectos locales (no acumulativos) de segundo orden. El hueso y demás sólidos
siguen lineales: su no linealidad elástica tiene constantes de tercer orden que no se modelan.

Implementación: las deformaciones normales se escalan por `1 + (2 beta/K) p` antes de actualizar las tensiones,
de modo que la parte relajada de la atenuación GSLS ve la misma deformación. `p` se estima en t + dt/2 con el
incremento lineal del paso (`p(t) - dt K div/2`): con `p(t)` el término no lineal iría medio paso retrasado y
sería de primer orden en el tiempo. Mismo orden de operaciones float32 en NumPy y en los kernels Numba 2D y 3D.

Compatibilidad: con `nonlinear=False` (defecto) el código sigue exactamente el camino lineal. Comprobado bit a bit
contra la versión anterior (campos finales `sxx, szz, sxz, vx, vz` tras 300 pasos en la tibia con fractura, cortical
isótropa y anisótropa, NumPy y Numba, 2D; y lo mismo en 3D con la tibia extruida, 150 pasos): 20 + 24 arrays
idénticos. Los tests existentes de ultrasonido 2D/3D y Numba (38) pasan sin cambios.

## Datos: B/A por tejido (`materials.acoustic.B_OVER_A`)

| tejido | B/A | fuente |
|---|---|---|
| agua | 5.0 | 4.96 a 20 °C, 5.38 a 40 °C (revisiones que citan a Duck 2002) |
| sangre | 6.1 | a 26 °C (ídem) |
| grasa, médula amarilla | 10.0 | grasa 9.6-11.3 (ídem); médula por analogía (no verificado) |
| hígado | 7.6 | 7.6 ± 0.8 hígado humano (ídem) |
| músculo | 7.4 | (no verificado) |
| resto de blandos | 7.0 | centro de 6.3-8.0 de los no grasos (no verificado) |
| aire | 0.4 | gas ideal, gamma - 1 |

Las cifras "comprobadas" lo están sólo a través de resúmenes y revisiones encontradas en la web (Duck, Ultrasound
Med. Biol. 28:1, 2002; Frizzell 1984: "la mayoría entre 7 y 8, salvo la grasa, ~11"), no contra el original. La
base de datos IT'IS no era accesible desde la sesión.

## 1. Onda plana en agua sin pérdidas frente a Fubini

Franja 2D de 26 columnas con la fuente de presión en todas ellas: el campo es exactamente invariante en x (las
derivadas en x son nulas, también en la CPML lateral) y el problema es 1D. Tren de 12 ciclos a 1 MHz y 2 MPa
(beta = 3.5, x_sh = 7.67 cm); armónicos medidos en 6 periodos de la parte estacionaria. `sigma` se cuenta desde la
fuente con la amplitud medida a 0.15 mm de ella. Columna Burgers: referencia propia (`nonlinear.burgers_march`,
pasos de Strang con RK4 espectral, 600 pasos) desde la traza medida junto a la fuente; coincide con Fubini a
< 0.3 % en B2 (comprueba la referencia y que la fuente emite un seno limpio).

| ppw | sigma | B2 sim | B2 Fubini | B2 Burgers | error B2 | B3 sim | B3 Fubini | error B3 | error B4 |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.50 | 0.2150 | 0.2301 | 0.2300 | -6.6 % | 0.0625 | 0.0815 | -23 % | +9 % |
| 20 | 0.50 | 0.2250 | 0.2300 | 0.2300 | -2.2 % | 0.0684 | 0.0814 | -16 % | -32 % |
| 30 | 0.50 | 0.2288 | 0.2297 | 0.2296 | -0.4 % | 0.0775 | 0.0812 | -4.6 % | -17 % |
| 40 | 0.50 | 0.2293 | 0.2298 | 0.2297 | -0.2 % | 0.0799 | 0.0812 | -1.7 % | -6.8 % |
| 60 | 0.50 | 0.2298 | 0.2298 | 0.2301 | +0.0 % | 0.0807 | 0.0813 | -0.8 % | -3.2 % |
| 15 | 0.90 | 0.2964 | 0.3403 | 0.3405 | -12.9 % | 0.0662 | 0.1884 | -65 % | +7 % |
| 20 | 0.90 | 0.3523 | 0.3402 | 0.3403 | +3.6 % | 0.1249 | 0.1883 | -34 % | -59 % |
| 30 | 0.90 | 0.3578 | 0.3401 | 0.3401 | +5.2 % | 0.1898 | 0.1881 | +0.9 % | -30 % |
| 40 | 0.90 | 0.3492 | 0.3402 | 0.3402 | +2.7 % | 0.1992 | 0.1882 | +5.8 % | -1.9 % |
| 60 | 0.90 | 0.3427 | 0.3401 | 0.3401 | +0.7 % | 0.1932 | 0.1881 | +2.7 % | +5.0 % |

(ppw: puntos por longitud de onda a f0; el guion imprime también sigma = 0.25 y 0.75.) Con 80 ppw (prueba aparte
con el backend Numba) el error de B2 a sigma = 0.9 frente a Burgers baja a +0.3 % y el de B3 a +1.1 %.

Lectura: el error lo domina la dispersión numérica de los armónicos altos (el armónico n se propaga con 15/n
... 60/n puntos por longitud de onda y se desfasa del término que lo genera). Lejos del choque (sigma <= 0.5) el
2.º armónico está dentro del 1 % con 30 ppw; cerca del choque (sigma = 0.9) hacen falta >= 60 ppw para el 1 %,
porque la forma de onda tiene ya muchos armónicos y los altos realimentan a los bajos. Regla práctica: para el
2.º armónico de imagen (sigma típica < 0.5 en tejido) bastan 15-20 puntos por longitud de onda del armónico
(30-40 a f0) para un 1-2 %.

## 2. Onda plana con atenuación (Burgers generalizada)

Hígado (0.5 dB/(cm·MHz^1.1), beta = 4.8, x_sh = 7.26 cm, alpha(f0)·x_sh = 0.42, número de Gol'dberg ~2.4) con
GSLS de 3 mecanismos. Referencia: Burgers con la propagación lineal exacta del mismo modelo GSLS (`k(f)` de
`attenuation.model_wave`: atenuación y dispersión causales), desde la traza medida a 0.15 mm. "B2 lineal" es la
misma referencia con beta = 0 (el armónico que ya trae la fuente: < 0.5 % del no lineal). Antes se comprobó que
el solver lineal da la atenuación del modelo (1-5 MHz, 40 ppw: 5.67/12.49/18.03/21.73/24.08 Np/m frente a
5.69/12.49/18.09/21.85/24.29 del modelo).

| ppw | z/x_sh | B1 sim/ref | B2 sim/ref | B3 sim/ref | B4 sim/ref | B2 ref (MPa) | B2 lineal (MPa) |
|---|---|---|---|---|---|---|---|
| 20 | 0.50 | 1.0027 | 0.9762 | 0.816 | 0.505 | 0.3047 | 0.0029 |
| 20 | 1.00 | 1.0204 | 0.9291 | 0.429 | 0.215 | 0.3485 | 0.0021 |
| 40 | 0.50 | 1.0003 | 0.9956 | 0.966 | 0.889 | 0.3038 | 0.0014 |
| 40 | 1.00 | 1.0034 | 1.0069 | 0.940 | 0.702 | 0.3474 | 0.0009 |
| 80 | 0.50 | 1.0001 | 0.9995 | 0.994 | 0.979 | 0.3041 | 0.0015 |
| 80 | 1.00 | 1.0006 | 1.0024 | 0.997 | 0.973 | 0.3474 | 0.0011 |

Convergencia de segundo orden aproximada en B2 y B3. Mismo comportamiento que sin pérdidas: el 2.º armónico está
dentro del 2.5 % con 20 ppw y del 0.7 % con 40.

## 3. 3D

`ElasticSolver3D(nonlinear=True)` en una franja 4 × 4 sin CPML lateral (`npml=(10, 0, 0)`) con el mismo dt que
el 2D reproduce la traza no lineal del 2D a < 2e-4 del pico (test `test_3d_igual_a_2d`); Numba = NumPy a 1e-4
en la tibia extruida con fractura.

## 4. Coste (ns por celda y paso, 1 hilo, máquina compartida)

| caso | backend | celdas | lineal | no lineal | extra |
|---|---|---|---|---|---|
| 2D pierna (3 MHz, atenuación) | NumPy | 685 584 | 67.2 | 69.7 | +4 % |
| 2D pierna | Numba | 685 584 | 20.6 | 21.0 | +2 % |
| 3D músculo 96³ | NumPy | 884 736 | 60.5 | 69.5 | +15 % |
| 3D músculo 96³ | Numba | 884 736 | 21.1 | 29.0 | +38 % |

Memoria: un array float32 más (`nl_coef`) y, con NumPy, dos temporales. La inversión de pulso duplica el número de
simulaciones. Medidas con otro proceso de 2 hilos en la máquina: orden de magnitud, no cifras finas.

## 5. Imagen armónica (`examples/17_armonica.py`)

Sonda lineal de 2.5 MHz, onda plana a 0°, ~1 MPa en la cara de la sonda (`array.amplitude`), propagación no
lineal con la B/A de cada tejido, dx = 36 µm (8 puntos por longitud de onda del 2.º armónico en la grasa). De las
mismas simulaciones (dos polaridades) salen tres imágenes: fundamental (ecos sin filtrar), filtro gaussiano a
2 f0 (ancho relativo 0.6) e inversión de pulso (suma de polaridades + el mismo filtro). Misma TGC
(1.25 dB/cm) en las tres. 6 simulaciones FDTD (puntos en agua, tibia sana y tibia con fractura desplazada
1 mm, cada una con las dos polaridades): 130 s de FDTD con 2 hilos.

| imagen | FWHM lateral a 8 mm | a 14 mm | lóbulo lateral a 14 mm | grasa - cortical | cambio en la fractura |
|---|---|---|---|---|---|
| fundamental | 1.53 mm | 1.48 mm | -36.0 dB | -21.2 dB | 14.2 dB |
| filtro 2 f0 | 1.24 mm | 1.17 mm | -37.7 dB | -22.9 dB | 12.8 dB |
| inversión de pulso | 0.90 mm | 0.90 mm | -43.6 dB | -30.2 dB | 10.8 dB |

- Resolución lateral: la inversión de pulso la mejora un 40 % (1.48 → 0.90 mm), algo menos que el factor 2 de
  la longitud de onda porque el haz de emisión es una onda plana (sin foco, el estrechamiento del haz armónico en
  emisión no actúa: lo que gana es la recepción a 2 f0). El filtro solo gana un 20 %: con ancho 0.6 la cola del
  filtro deja pasar parte de la fundamental, que domina en amplitud.
- Lóbulos laterales: -7.6 dB con inversión de pulso. En cambio aparecen ecos laterales nuevos en la imagen de
  puntos (ondas de borde de la apertura de emisión, que también generan armónicos).
- Capa grasa (hipoecoica, entre la piel y la cortical; la tibia anterior no tiene músculo encima): 9 dB menos
  de nivel medio respecto al eco de la cortical con inversión de pulso. Parte es reducción de clutter cercano
  (el armónico apenas existe en los primeros mm, así que las reverberaciones de la piel aportan poco) y parte es
  que el speckle propio de la grasa también baja. No se separan las dos contribuciones.
- Fractura: la diferencia media sana-fracturada en la zona del foco **baja** (14.2 → 10.8 dB). La imagen
  armónica es más limpia, pero el cambio que produce la fractura (sombra y escalón de la cortical) se ve igual o
  menos, porque el haz armónico es más débil detrás del hueso (2 f0 se atenúa más) y la referencia sana también
  tiene menos señal. Con esta métrica la THI no mejora la detección de la fractura en este montaje.

Limitaciones del ejemplo: una sola onda plana (sin compuesto ni foco), un solo caso de fractura y una semilla;
las cifras son ilustrativas, no una estadística.

## Limitaciones

- Sólo no linealidad cuadrática y acumulativa (Westervelt): sin efectos locales de segundo orden ni no
  linealidad de los sólidos (hueso lineal); la onda S no tiene término no lineal.
- Esquema sin captura de choques: más allá de sigma ≈ 1 sin pérdidas aparece Gibbs y la dispersión numérica
  domina los armónicos altos. Para imagen diagnóstica (sigma < 0.5) no importa.
- B/A depende de la temperatura y de la composición (±10 %); los valores no verificados están marcados.
- La fuente de presión aditiva es lineal; a amplitudes de MPa genera armónicos propios despreciables (< 0.5 % del
  2.º armónico a sigma = 0.5, tabla 2).
