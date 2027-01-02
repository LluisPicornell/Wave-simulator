# Validación del transporte de luz por Monte Carlo

Módulo: `wavesim/em/montecarlo.py` (backend NumPy vectorizado y kernel Numba opcional en
`wavesim/em/_numba_mc.py`). Benchmark que genera estas tablas:

```
NUMBA_NUM_THREADS=1 python benchmarks/optics_validation.py          # completo, ~10 min
NUMBA_NUM_THREADS=1 python benchmarks/optics_validation.py --quick  # ~1.5 min
```

Tests rápidos (umbrales de la forma `k·sem` con semilla fija): `python -m pytest tests/test_montecarlo.py`.

La versión en tres dimensiones tiene [su propio documento](optica3d.md).

## Modelo

Algoritmo MCML/MCX (Wang, Jacques & Zheng 1995): paquetes con peso, paso libre exponencial con `mu_s`,
Henyey-Greenstein con `g`, Fresnel (no polarizado) en cada cambio de índice, ruleta rusa (w < 1e-4,
supervivencia 1/10) y semilla reproducible. El fantoma 2D (x, z) se extruye infinitamente en y: los fotones
se mueven en 3D, la malla sólo discretiza (x, z).

- **Absorción continua** (no `mu_a/mu_t` por interacción): el peso decae `exp(-mu_a l)` en cada segmento. Misma
  esperanza que MCML con menos varianza; la fluencia sale del estimador de longitud de traza, válido con
  `mu_a = 0`. Por eso el paso libre se muestrea con `mu_s` (con `mu_t` la atenuación balística sería errónea;
  fue un error real durante el desarrollo, detectado por el test de atenuación).
- **Agua y aire = exterior** transparente: cruzarlos es salir (con Fresnel).
- **Normal de las superficies curvas** (`smooth_normals`, por defecto): la normal de Fresnel sale del gradiente del
  índice de refracción suavizado (gaussiana de 2 celdas, aplicada como `2G - GG` para no encoger lo curvo), como en
  3D, y no de la cara de la celda, que en una escalera es siempre un eje. Sin gradiente claro, o si apunta hacia atrás
  de la cara, se usa la de la cara: en una losa plana da lo mismo que antes (el test lo comprueba a un 0.2 %). Con
  `smooth_normals=False` se tiene la de antes.
- **Índice**: el de cada tejido (`materials.optical.refractive_index`), con reflexión y refracción en cada cambio, y en
  el exterior, el de fondo. `n_by_tissue` lo cambia.
- **g y mu_s**: la `g` de cada tejido (`OpticalComposition.anisotropy`) y `mu_s = mu_s'/(1-g)`, que reproduce la tabla
  de `mu_s'` por construcción. De dónde sale cada valor, y cuáles son una suposición, está en
  [propiedades](propiedades.md).
- **Normalización**: por fotón incidente. Haz ancho `"top"`: fluencia adimensional (W/m² por W/m² incidentes,
  igual que `solve_diffusion`); fuente fina (`"pencil"`, `"isotropic"`): m⁻¹ (por W/m de línea en y).
  Exitancias por columna: su media sobre el haz es la reflectancia/transmitancia total. La reflexión
  especular de entrada se da aparte (`specular`).
- Error estándar: 20-40 tandas independientes, `std/sqrt(K)`.
- Resolución temporal opcional (`time_bins`, `t_max`): `fluence_t`, `reflectance_t`, `transmittance_t` con
  tiempo = camino óptico `sum(n l)/c`.

## (a) Losa de van de Hulst, índice ajustado (n = 1)

mu_a = 10 cm⁻¹, mu_s = 90 cm⁻¹, g = 0.75, d = 0.02 cm (tau = 2, albedo 0.9). Referencia: van de Hulst (1980),
tabla 35, R = 0.09739, T = 0.66096 (verificada por búsqueda: la reproducen un modelo MC
publicado y los resultados de MCML).

| magnitud | MC (± e.e.) | referencia | diferencia |
|---|---|---|---|
| R difusa (Numba, 4·10⁶ fotones) | 0.09758 ± 0.00012 | 0.09739 | +1.6 σ |
| T total (Numba, 4·10⁶) | 0.66084 ± 0.00014 | 0.66096 | -0.9 σ |
| R difusa (NumPy, 10⁶, 2 corridas) | 0.09759, 0.09744 (± 0.00022) | 0.09739 | +0.9 σ, +0.2 σ |
| T total (NumPy, 10⁶, 2 corridas) | 0.66070, 0.66088 (± 0.00026) | 0.66096 | -1.0 σ, -0.3 σ |

Balance `R + T + A + laterales + especular = 1` hasta 1e-7 (el resto es la ruleta rusa).

## (b) Desajuste de índice (n = 1.5 en la losa, 1 fuera)

- **Caso exacto verificable**: losa sin dispersión (mu_a = 4 mm⁻¹, d = 1 mm). En incidencia normal las
  reflexiones múltiples tienen serie cerrada, `T = (1-R)² e^{-μd} / (1 - R² e^{-2μd})`, `R = 0.04`:

| magnitud | MC | exacto | diferencia |
|---|---|---|---|
| T | 0.6182114 | 0.6182114 | 4e-8 |
| R difusa | 0.0165761 | 0.0165760 | 1e-7 |
| R especular | 0.0400000 | 0.0400000 | 1e-15 |

- **Losa dispersiva con n = 1.5 (mismos mu_a, mu_s, g, d que (a))**: R especular 0.04000, R difusa
  0.08676 ± 0.00011, T 0.49297 ± 0.00021, absorbida 0.38027 ± 0.00019. **Sin referencia verificada**: no
  encontré tablas publicadas (Prahl, MCML) con esta combinación exacta (las de Prahl que mencionan las
  búsquedas usan losa 1.4 entre vidrios de 1.5, o semi-infinito isótropo) y no pude comprobar cifras de memoria.
  Sólo se comprueba balance, Fresnel de entrada y el sentido físico (menos T y más A que con índice ajustado).

## (c) Atenuación balística

Transmitancia de fotones que nunca se dispersaron (incluye reflexiones múltiples de Fresnel) frente a
`(1-R)² e^{-μ_t d}/(1 - R² e^{-2 μ_t d})`, 10⁶ fotones:

| n | mu_a, mu_s [m⁻¹], d | MC | referencia | diferencia |
|---|---|---|---|---|
| 1.0 | 300, 500, 2 mm | 0.201652 ± 0.000290 | 0.201897 | -0.8 σ |
| 1.0 | 50, 2000, 2 mm | 0.016559 ± 0.000114 | 0.016573 | -0.1 σ |
| 1.5 | 300, 500, 2 mm | 0.186350 ± 0.000231 | 0.186080 | +1.2 σ |
| 1.5 | 50, 2000, 2 mm | 0.015365 ± 0.000117 | 0.015273 | +0.8 σ |

## (d) Frente a la difusión (`solve_diffusion`), 800 nm, losa semi-infinita de 100 mm, dx = 0.5 mm

Pendiente de log(fluencia) promediada en 40 columnas centrales, relativa a `mu_eff = sqrt(3 mu_a (mu_a+mu_s'))`
(5·10⁵ fotones; la variación entre ventanas es ruido estadístico de la cola profunda):

| tejido | mu_a/mu_s' | ventana [mm] | MC / mu_eff - 1 | difusión / mu_eff - 1 |
|---|---|---|---|---|
| grasa | 0.022 | 8-18 | -0.2 % | -0.1 % |
| grasa | 0.022 | 10-25 | -0.4 % | -0.1 % |
| grasa | 0.022 | 15-30 | +0.3 % | -0.1 % |
| músculo | 0.056 | 8-18 | -1.5 % | -0.1 % |
| músculo | 0.056 | 10-25 | -0.9 % | -0.1 % |
| músculo | 0.056 | 15-30 | -0.4 % | -0.1 % |

**Cerca de la cara iluminada** (grasa, haz ancho), fluencia del Monte Carlo entre la de la difusión:

| profundidad [mm] | 0.25 | 0.75 | 1.25 | 3.25 | 5.25 | 10.25 |
|---|---|---|---|---|---|---|
| MC / difusión | 1.344 | 0.969 | 0.990 | 0.991 | 1.002 | 1.016 |

Coinciden a un 1-3 % desde el primer milímetro. Más cerca la difusión se queda corta, porque la luz todavía va en línea
recta: la fluencia en la propia piel, que es lo que importa para la dosimetría, está un 34 % por encima. Una versión
anterior de la difusión daba un 7 % de más en el interior. Eran tres cosas: el foco equivalente se redondeaba a la celda
más cercana, no se descontaba la reflexión especular de entrada, y la reflexión interna salía de un ajuste empírico en
vez de la integral exacta (Haskell et al. 1994). Reflectancia difusa MC 0.4597 ± 0.0005, absorbida 0.4815.

**Cerca de una fuente puntual** (fibra isótropa a 10 mm de profundidad en grasa, 5·10⁵ fotones): MC / difusión
= 1.014 (0.5 mm), 0.976 (1 mm), 0.988 (2 mm), 0.995 (3 mm), 0.994 (5 mm), 0.994 (8 mm), 1.013 (12 mm),
con errores estándar del MC de 0.2-1.9 %. La celda mide 0.5 mm y el recorrido libre de transporte, 0.8 mm; no se ha
probado con medios que dispersen menos ni con malla más fina, donde cabe esperar más discrepancia.

## (e) Un círculo: la normal de la cara no es una aproximación que mejore con `dx`

Un disco sin dispersión de 10 mm de radio, n = 1.4, mu_a = 50 m⁻¹, con una fuente isótropa en el centro, en el vacío.
Cada fotón va y viene por un diámetro, así que su coseno de incidencia es el de su proyección en el plano,
`c = sqrt(1 - uy²)`, y la absorción exacta es `1 - media[(1-R) e^{-mu_a r/c} / (1 - R e^{-2 mu_a r/c})]` (con
`R = 1` donde hay reflexión total):

| normal | Numba, 2·10⁴ fotones | NumPy, 4·10³ fotones | exacto |
|---|---|---|---|
| de la cara de la celda | 0.6727 ± 0.0020 | 0.6770 ± 0.0044 | 0.6054 |
| del contorno suavizado | 0.6054 ± 0.0019 | 0.6102 ± 0.0046 | 0.6054 |

La escalera da un 11 % de más. Y no es un error de malla que se quite afinando: un disco de 20 mm de radio con
n = 1.4, mu_a = 30 m⁻¹, mu_s = 1000 m⁻¹, g = 0.9 y haz ancho (3·10⁵ fotones) da

| `dx` [mm] | absorbida, cara | absorbida, suavizada | transmitida, cara | transmitida, suavizada |
|---|---|---|---|---|
| 1 | 0.6856 | 0.7398 | 0.0399 | 0.0232 |
| 0.5 | 0.6823 | 0.7389 | 0.0412 | 0.0229 |
| 0.25 | 0.6820 | 0.7399 | 0.0419 | 0.0225 |

Los dos resultados casi no cambian con `dx`, pero no son el mismo: el de la cara converge a otro valor, porque un eje
nunca es la normal de un círculo (la afirmación de que «mejora con `dx`» que había en el módulo era falsa). La
suavizada ya está donde estará con celdas más finas.

## (f) La pierna (`cross_section_limb("pierna")`) a 800 nm, dx = 1 mm, 10⁷ fotones en 5 corridas

Transmisión por la cara inferior, media de la exitancia sobre las columnas con tejido (como
`DiffusionResult.transmission`):

| columnas (espesor de tejido) | MC (± e.e. entre corridas) | difusión | MC / difusión |
|---|---|---|---|
| todas (91) | 2.48e-3 ± 1.7e-5 | 6.62e-4 | 3.75 |
| 0-5 mm (2) | 1.13e-1 ± 8.0e-4 | 3.01e-2 | 3.76 |
| 5-20 mm (2) | 2.4e-5 ± 3.2e-6 | 3.5e-5 | 0.69 |
| 20-40 mm (6) | 1.85e-6 ± 2.3e-7 | 3.02e-6 | 0.61 |
| > 40 mm (81) | 1.45e-8 ± 3.5e-9 | 1.84e-8 | 0.79 |

La transmisión media difiere en un factor 3.8, **pero ese factor lo domina casi por completo una columna del borde de
2 mm de espesor**, donde la difusión no es aplicable: el espesor es menor que dos recorridos libres de transporte. En
las filas de 5 a 40 mm el Monte Carlo queda un 30-40 % por debajo de la difusión (la de 20-40 mm, a 5 errores estándar
de 5 corridas, que con tan pocos fotones llegando son una medida tosca) y en la parte gruesa coinciden a un error
estándar: pasan unas quince partes en mil millones y esa fila sólo da el orden de magnitud. Con 2·10⁶ fotones
salían 0.58, 0.82 y 0.30 en las tres filas de abajo, con más ruido. El balance: reflejada 29 %, luz que sale por los
lados 15 %, absorbida 53 % y especular 2.8 %.

Estas cifras son con la absorción de los tejidos tomada de los espectros de OMLC (la piel absorbe un 16 % más a 800 nm,
por la melanina). Antes, con 2·10⁶ fotones, el balance era reflejada 30 %, laterales 15 % y absorbida 51 %, y las filas
daban 3.7, 0.79, 0.79 y 1.34 veces la difusión.

Con la normal de la cara de la celda (la de antes de `smooth_normals`) el balance era reflejada 33 %, laterales 20 %,
absorbida 44 %, y las filas gruesas (5-20, 20-40 y > 40 mm) daban 5.6e-5, 2.9e-6 y 1.1e-8 (cocientes 1.4, 0.8 y 0.5): la
escalera de la sección circular dejaba salir por los lados un 5 % más de luz de la que sale. Limitaciones: con
dx = 1 mm la grasa y la piel (1-5 mm) se resuelven con pocas celdas, y la entrada del haz ancho es siempre a
incidencia normal sobre la primera celda de cada columna, también donde la superficie está inclinada: la reflexión
especular de entrada (2.8 %) no depende de la normal suavizada.

## (g) Rendimiento (un hilo, `NUMBA_NUM_THREADS=1`, CPU compartida)

| caso | NumPy | Numba |
|---|---|---|
| losa van de Hulst (40 celdas, periódica) | 30 000 fotones/s | 540 000 fotones/s |
| pierna 800 nm (100x100, dx = 1 mm) | 98 fotones/s | 10 600 fotones/s |

El backend NumPy es muy lento en medios donde las historias son largas (pocas absorciones): el número de
iteraciones vectoriales lo fija el fotón más longevo. Numba es ~18x (losa) a ~100x (pierna) más rápido. Las
medidas se hicieron con otros agentes usando la CPU: son cotas inferiores aproximadas.

## (h) Reducción de varianza: dividir los fotones por importancia (`importance`, sólo Numba)

Para medir poca luz (la que atraviesa un cuerpo grueso: una parte en 10⁸) sin tantos fotones, `simulate(...,
importance=...)` da a cada celda una importancia: al pasar a una celda más importante el fotón se divide en tantos
como la razón de importancias (cada uno con el peso entre la razón), y al pasar a una menos importante juega a la
ruleta con la razón como probabilidad. Cada paso conserva el peso esperado, así que todas las magnitudes (reflectancia,
absorción, fluencia...) siguen teniendo la misma media; sólo cambia dónde está el ruido. `importance="bottom"` (o
`"top"`) la calcula con `importance_toward`: `exp(-strength · tau)`, con `tau` la profundidad óptica de difusión
(`mu_eff = sqrt(3 mu_a (mu_a + mu_s'))`) hasta la frontera de ese lado, por un barrido rápido de menor coste; con
`columns=` se apunta sólo a la luz que sale por ciertas columnas.

**Sin sesgo.** Una losa de 70 mm (`mu_a` = 10 /m, `mu_s'` = 1010 /m, T de unas 2·10⁻⁶): 10⁷ fotones sin dividir dan
2.36·10⁻⁶ ± 2.5 % y 10⁵ con importancia, 2.38·10⁻⁶ ± 3.3 %. Los tests lo comprueban a 50 mm (T = 8·10⁻⁵, con 4·10⁵
fotones sin dividir y 4·10⁴ con importancia) y con una importancia uniforme, que da el mismo resultado bit a bit.

| losa | método | fotones | T | error relativo | s | llegó al tope | figura de mérito |
|---|---|---|---|---|---|---|---|
| 70 mm | sin dividir | 10⁷ | 2.358e-6 | 2.5 % | 65 | 0 % | 25 |
| 70 mm | importancia automática | 10⁵ | 2.379e-6 | 3.3 % | 5 | 0 % | 183 |
| 100 mm | sin dividir | 2·10⁷ | 1.184e-8 | 6.4 % | 102 | 0 % | 2.4 |
| 100 mm | strength 0.25 | 10⁶ | 1.142e-8 | 7.1 % | 13 | 0 % | 14.7 |
| 100 mm | strength 0.5 | 2·10⁵ | 1.161e-8 | 3.8 % | 12 | 0 % | 57.6 |
| 100 mm | strength 0.75 | 5·10⁴ | 6.30e-9 (mal) | 2.3 % | 18 | 3.2 % | no vale |
| 100 mm | strength 1 | 2·10⁴ | 4.6e-10 (mal) | 2.5 % | 11 | 9.0 % | no vale |

La figura de mérito es `1 / (error relativo² · segundos)`, con 4 hilos. La ganancia crece con la atenuación: unas 7
veces a 70 mm y unas 24 a 100 mm.

**El tope de copias y por qué hay un aviso.** Un fotón fuente deja a lo sumo 5000 copias; pasado eso, sigue sin
dividirse y con su peso. Eso no cambia la media esperada, pero deja unos pocos pesos enormes y la media medida sale **por
debajo de lo cierto con un error estimado pequeño** (las dos últimas filas: 2 y 25 veces por debajo, con un error
aparente del 2 %). Por eso `MonteCarloResult.capped` da la fracción
de fotones fuente que llegaron al tope y `simulate` avisa (`RuntimeWarning`, y en el lenguaje, un aviso de la
simulación) si no es cero. Sin `strength`, `importance_toward` toma 0.5 o lo que haga falta para que la importancia suba
a lo sumo 3000 veces de punta a punta, y con eso no se llegó al tope en ninguna de las medidas de arriba. Una
importancia que sube más deprisa de lo que cae la luz (`strength` > 1, o un mapa propio muy empinado) dispara el número
de copias (con 3 por celda, un fotón que llega al fondo pide 3¹⁹), y el tope acota el trabajo por fotón.

**La pierna a 800 nm** (5 corridas por fila; se apunta a las columnas indicadas):

| columnas | método | fotones por corrida | T | s | difusión |
|---|---|---|---|---|---|
| 40-50 mm (6) | sin dividir | 4·10⁵ | 7.2e-8 ± 3.0e-8 (41 %) | 68 | 2.07e-7 |
| 40-50 mm (6) | importancia hacia ellas | 10⁵ | 3.4e-8 ± 1.0e-8 (31 %) | 33 | 2.07e-7 |
| 40-50 mm (6) | importancia hacia ellas | 10⁶ | 1.46e-7 ± 2.8e-8 (19 %) y 1.89e-7 ± 4.0e-8 (21 %), dos juegos de semillas | 327 y 362 | 2.07e-7 |
| 60-70 mm (10) | sin dividir | 4·10⁵ | 0 fotones | 70 | 3.09e-9 |
| 60-70 mm (10) | importancia hacia ellas | 10⁵ | 1.81e-9 ± 2.5e-10 (14 %) | 36 | 3.09e-9 |
| 60-70 mm (10) | importancia hacia ellas | 10⁶ | 2.90e-9 ± 5.4e-10 (19 %) y 3.93e-9 ± 1.2e-9 (31 %) | 338 y 359 | 3.09e-9 |

Con 10⁶ fotones por corrida la importancia y la difusión coinciden a menos de un error estándar en tres de las cuatro
medidas (0.71, 0.91, 0.94 y 1.27 veces la difusión). Con 10⁵ el resultado sale 6 y 1.7 veces por debajo de la difusión, con un error
estimado del 31 y 14 %: en una cola así el error estándar de cinco corridas se queda corto y la media de pocas
corridas sale baja, porque lo que aporta es raro y de peso grande. Es el mismo aviso que en el tope: **un error pequeño
no basta cuando llegan pocos fotones**, y por eso la tabla de la losa de arriba (un solo número por fila, con muchos
fotones) es la que valida la ausencia de sesgo. Lo que sí se ve es el coste: sin dividir, 4·10⁵ fotones por corrida no
llegan a las columnas de 60-70 mm ni una vez en 5 corridas y a las de 40-50 mm las miden con un 41 % de error; la
importancia con 10⁵, en la mitad de tiempo, las mide con un 14 y un 31 % (aunque bajo). Lo que no alcanza: el centro de
la pierna (80-95 mm de tejido, T ~ 10⁻¹¹ según la difusión) pide una importancia que sube más de e²⁰, muy por encima del
tope, y con la automática no mide nada ahí (0 fotones).

**El aviso de pocos fotones fuente.** Con división, `simulate` calcula a cuántos fotones fuente equivale lo que sale,
`(Σx)² / Σx²`, donde `x` es lo que saca cada fotón fuente con todas sus copias; queda en `sources`, en total y columna
a columna. Avisa (`RuntimeWarning`) en el lado que favorece la importancia si el total equivale a menos de 30 o si en
alguna columna con tejido equivale a menos de 5. El total solo no basta: en la pierna lo dominan las partes finas y vale
unos 330 tanto cuando las columnas gruesas salen bien como cuando salen 6 veces bajas. Por columnas sí se separa: con
10⁵ fotones la mediana de las columnas apuntadas está entre 0 y 3, y en una corrida de 10⁶ hacia las de 40-50 mm sube a
3.7. En la pierna casi siempre hay columnas gruesas por debajo del umbral (81 de 91 con 10⁶), así que el aviso hay que
leerlo junto a `sources` para saber si las que interesan llegan. Los umbrales salen de estas medidas y de las losas
(con 2 fotones equivalentes, 7 veces bajo; con 14, 1.4 veces alto con un error estimado del 29 %); no garantizan que no
haya sesgo.

Límites: sólo el backend Numba y sólo el Monte Carlo 2D (no el 3D); cada fotón fuente cuesta de 2 a 12 veces más (deja
muchas historias); lo que sale lejos del lado favorecido sale más ruidoso; el mapa de importancia es el de la difusión y no
sirve para fuentes o superficies donde la difusión no se aplica (cerca de la fuente, con poca dispersión). Desde el
lenguaje: `luz { metodo: montecarlo, importancia: abajo }` (o `arriba`).

## Tiempos

El benchmark completo (`benchmarks/optics_validation.py`) tardó 611 s con Numba y un hilo antes de añadir los casos
(e) y (h); el (h) sólo tarda unos 10 min con 4 hilos. `--quick` usa una décima parte de los fotones. Tests: ver informe.
