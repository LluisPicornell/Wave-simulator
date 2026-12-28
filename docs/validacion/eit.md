# Validación de la EIT: modelo completo de electrodo y reconstrucción Gauss-Newton

Código: `wavesim/em/quasistatic.py` (problema directo, CEM, jacobiano), `wavesim/em/eit.py`
(soluciones analíticas del disco, `EITModel`, `gauss_newton`, regularizadores, curva L, discrepancia, GREIT y sus
métricas). Tests rápidos: `tests/test_eit_cem.py`. En 3D: [impedancia3d](impedancia3d.md). Tablas: `python benchmarks/eit_validation.py [analytic|disc|leg|greit]`
(5, 50, 40 y 10 s con Numba y un hilo; sin el multigrid de `wavesim/em/multigrid.py` el caso de la pierna tardaba ~30 min,
porque la piel, con conductividad 10⁻³ veces la del músculo, empeora mucho el condicionamiento de COCG).

Con los parámetros por defecto nada cambia: `simulate_eit` sigue usando electrodos ideales
(`contact_impedance=None`) y la suite anterior pasa sin modificar.

## 1. Modelo completo de electrodo (CEM)

**Formulación** (Cheng et al. 1989; Somersalo, Cheney e Isaacson 1992). Bajo el electrodo `l`,
`sigma* dphi/dn = (U_l - phi) / z_c`; fuera de los electrodos, flujo nulo; cada electrodo impone su corriente
total `I_l = (1/z_c) ∫_{E_l} (U_l - phi) ds`. Las incógnitas son `phi` y las tensiones `U_l`.

**Unidades.** `z_c` se da en ohm·m² (resistencia × área de piel, como se tabulan los contactos). El corte es 2D
con corrientes por metro de profundidad: un tramo de electrodo de longitud `l` tiene área `l · 1 m` y conductancia
`l / z_c` (S por metro de profundidad), la misma unidad que las admitividades de cara. Se usa el ancho nominal
del electrodo (repartido a partes iguales entre sus celdas), no la longitud en escalera de las celdas de piel. A
`z_c` se suma el camino del centro de la celda a la superficie, `(dx/2)/sigma*`: así `z_c → 0` es un electrodo
ideal en la superficie. Consecuencia: la caída medida entre el metal y el potencial medio de las celdas es
`I (z_c + dx/(2 sigma*)) / w`, no `I z_c / w`; lo que sí escala exactamente como `I/w` es su pendiente respecto a
`z_c` (test `test_contact_drop_scales_with_current_times_zc_over_width`).

**Solución numérica.** Con `U` fijas, `(A + G) phi = G U` es un problema de Robin bien planteado (COCG). Se
resuelve un campo `psi_l` por electrodo y la matriz de transferencia `S` (simétrica, filas de suma nula); para
cualquier patrón de corrientes, `S U = I` con `sum U = 0` y `phi = sum U_l psi_l`. Coste: igual que el modo ideal
(un COCG por electrodo). El jacobiano reutiliza los campos de inyección (reciprocidad) y añade el término de las
celdas de contacto `-dg/dd (phi_p - U_p)(phi_q - U_q)`; coincide con la diferencia finita al 7·10⁻⁵ (test, bloques que
tocan electrodos).

**Serie del CEM en el disco** (`disc_cem_series`; derivación completa en su docstring). Con `u = a0 + sum r^n (a_n cos nt + b_n sin nt)`,
flujo `sigma du/dr = sigma sum n R^{n-1}(...)`, se multiplica la condición de contorno por cada función de la base y se
integra sobre el borde (`ds = R dt`). Por ortogonalidad: `sigma n pi c_k = (R/z_c) sum_l [U_l ∫_{E_l} phi_k − sum_j c_j ∫_{E_l} phi_k phi_j]`,
con `c_k = a_n R^n` (coeficientes del potencial de borde, para evitar desbordar `R^n`), más `L` ecuaciones de corriente
por electrodo y `c_0 = 0` como referencia. Las integrales sobre arcos se hacen con Gauss-Legendre por tramos; el
sistema es cuadrado. Las esquinas del electrodo dan una singularidad integrable y la serie converge como `1/N`
(tabla abajo).

### Resultados (disco homogéneo R = 20 mm, músculo a 50 kHz, `I` = 1 mA/m, 16 electrodos, trama 0, 13 medidas)

Electrodos ideales frente a electrodos puntuales (fórmula cerrada `V = (I/pi sigma*) [...]` con la función de Green de Neumann):

| dx (mm) | ancho (mm) | error máx. por dato (%) | error de norma (%) |
|---|---|---|---|
| 2.00 | 2 | 6.29 | 5.33 |
| 1.00 | 2 | 5.31 | 2.55 |
| 0.50 | 2 | **1.33** | 0.97 |
| 0.50 | 1 | 4.39 | 2.09 |

Se cumple el objetivo (< 2 %) sólo con dx = 0.5 mm y electrodos de 2 mm (4 celdas); con electrodos de una celda domina
la escalera del borde y el modelo de electrodo (corriente uniforme, no puntual), no la discretización del interior.

CEM (diferencias finitas, dx = 0.5 mm, electrodos de 2 mm) frente a la serie de Fourier (200 modos):

| z_c (ohm·m²) | error máx. (%) | error de norma (%) | pendiente de la caída / (I/w) |
|---|---|---|---|
| 0.003 | 1.39 | 0.67 | – (caída = 1.235 I z_c/w por el término dx/2σ) |
| 0.03 | 1.48 | 0.67 | caída 1.024 I z_c/w |
| 0.3 | 1.49 | 0.67 | caída 1.002 I z_c/w |

Convergencia de la serie (z_c = 0.03; |U₀ − U₁| en mV): 35.1207 (50 modos), 35.1547 (100), 35.1681 (200), 35.1719 (400),
35.1728 (800): convergida al 10⁻⁴ con 200 modos.

Límite `z_c → 0`: `max|V(z_c) − V(0)| / max|V(0)|` = 1.0·10⁻⁵ (1e-6), 6.6·10⁻³ (1e-3), 1.6·10⁻² (1e-2), 1.9·10⁻² (1e-1),
2.0·10⁻² (1): el límite existe y se alcanza de forma monótona. Con `z_c` pequeño, `V(0)` frente al electrodo puntual
analítico queda al 5 % (test). Que el contacto cambie las tensiones sólo un 2 % entre 0 y 1 ohm·m² en este disco
indica que, con electrodos de 2 mm y músculo, la tensión de las medidas lejanas depende poco del contacto; en cambio la caída en
los electrodos que inyectan sí (I z_c/w).

## 2. Reconstrucción Gauss-Newton

`EITModel`: parámetros por bloques de 3×3 celdas, `y = y0 exp(p)`; el jacobiano se recalcula en cada iteración con
`sensitivity_matrix` (y su término de contacto). `gauss_newton` minimiza `|W(d − F(p))|² + λ pen(p − p_ref)` con
búsqueda de línea; regularizadores Tikhonov, Laplaciano de grafo (`L'L`, como `laplace` de EIDORS), NOSER y variación
total (difusividad retardada, β = 10⁻²); `λ` adimensional (1 = igual a la media de la diagonal de `J'J`), por valor, por
curva L (máxima curvatura, primer paso) o por discrepancia de Morozov (si el error de modelo impide llegar al nivel de
ruido, como aquí, recurre a la curva L). Modo de diferencias: el objetivo es `F(p0) + (d − d_ref)`.

Protocolo de validación (sin crimen inverso): datos en malla de 0.5 mm con CEM (z_c = 0.02 ohm·m², electrodos de 3 mm) y
ruido gaussiano complejo de SNR 70 dB (rms|V|); reconstrucción en una malla de 1 mm con otros electrodos en escalera.
Inclusión de sangre (r = 4 mm, σ×2) en un disco de músculo R = 20 mm; 3 posiciones × 5 realizaciones de ruido.
Métricas GREIT (Adler et al. 2009): posición (centro de gravedad de la región ≥ 25 % del máximo), AR, RES, SD, ringing.

Promedio sobre posiciones y realizaciones:

| método | error de posición (mm) | \|1 − AR\| | RES | SD | ringing |
|---|---|---|---|---|---|
| un paso (NOSER, λ=1e-2) | 3.20 | 1.20 | 0.140 | 0.08 | 0.72 |
| un paso (NOSER, λ=1e-1) | 2.38 | 0.68 | 0.188 | 0.06 | 0.23 |
| GN diferencias NOSER (3e-2) | 2.31 | 0.49 | 0.163 | 0.09 | 0.23 |
| GN diferencias Tikhonov | 0.33 | 0.24 | 0.310 | 0.10 | 0.23 |
| GN diferencias Laplaciano | 0.18 | 0.15 | 0.280 | 0.11 | 0.24 |
| GN diferencias TV | **0.08** | **0.10** | 0.240 | 0.11 | 0.10 |
| GN diferencias NOSER, curva L | 2.23 | 0.48 | 0.151 | 0.05 | 0.24 |
| GN absoluto NOSER | 3.16 | 0.59 | 0.148 | 0.24 | 0.30 |

Lectura. Frente al paso lineal, Gauss-Newton mejora el error de posición y, sobre todo, la amplitud (AR en el centro:
0.41–0.63 del paso lineal frente a 0.76–0.84 de GN; en posición intermedia 0.57–0.60 frente a 0.88–0.91). Los promedios
de NOSER (incluidos GN) los dominan los fallos en la **periferia** (inclusión a 14 mm del centro, rozando el borde): con
NOSER el máximo cae en un píxel de la piel (6.08 mm de error, AR 2–3.6), sea paso lineal o GN. Tikhonov, Laplaciano y TV no
fallan ahí (0.04–0.58 mm). Con NOSER y λ = 1e-2 el GN oscilaba entre iteraciones (un píxel caliente), por lo que el valor
por defecto es 3e-2. El criterio de discrepancia no es aplicable aquí (el error de modelo entre mallas es mayor que el
ruido); la curva L da λ ≈ 1.8e-2 (adimensional) y resultados equivalentes a λ = 3e-2. La imagen absoluta (arranque
homogéneo) funciona pero es la peor en posición y deformación (SD 0.24): depende del error de modelo (geometría y
electrodos). Las diferencias entre
regularizadores de esta tabla son a 70 dB y con λ fijado a mano (3e-2), sin ajustar cada uno; con otros ruidos y tamaños,
en el apartado 6.

## 3. Caso de la pierna (`cross_section_limb`, fractura anular con hematoma y edema)

Datos en 0.5 mm (200×200), 16 electrodos de 8 mm, SNR 70 dB, 10 realizaciones de ruido; reconstrucción en 1 mm
(fantoma submuestreado), mismo protocolo de diferencias, λ = 3e-2 (NOSER) o 3e-2 (Laplaciano), 8 iteraciones. Hematoma real: centro (−3.2, −38.9) mm,
12.2 mm² (≈ 4 mm de diámetro). Cambio máximo de una tensión por la fractura: 41 %.

| datos (electrodo) | modelo | método | error del píxel máximo (mm): mediana (percentil 90) | AR | RES |
|---|---|---|---|---|---|
| ideal | ideal | un paso | 7.2 (7.2) | 0.00 | 0.149 |
| ideal | ideal | GN NOSER | 8.4 (8.4) | 0.85 | 0.084 |
| ideal | ideal | GN Laplaciano | 4.3 (4.3) | 0.08 | 0.184 |
| CEM 0.003 | CEM 0.003 | un paso | 7.2 (7.2) | 0.00 | 0.141 |
| CEM 0.003 | CEM 0.003 | GN NOSER | 8.4 (8.4) | 0.88 | 0.084 |
| CEM 0.003 | CEM 0.003 | GN Laplaciano | 4.3 (4.3) | 0.08 | 0.180 |
| CEM 0.03 | CEM 0.03 | un paso | 7.2 (7.2) | 0.00 | 0.141 |
| CEM 0.03 | CEM 0.03 | GN NOSER | 8.4 (8.4) | 0.88 | 0.084 |
| CEM 0.03 | CEM 0.03 | GN Laplaciano | 4.3 (4.3) | 0.07 | 0.180 |
| CEM 0.03 | ideal (desajuste) | un paso | 27.4 (27.4) | 0.01 | 0.107 |
| CEM 0.03 | ideal (desajuste) | GN NOSER | 27.4 (27.4) | 0.85 | 0.085 |
| CEM 0.03 | ideal (desajuste) | GN Laplaciano | 4.3 (4.3) | 0.08 | 0.184 |

Lectura honesta:

- **Contacto.** Con z_c = 0.003 y 0.03 ohm·m² (0.03–0.3 kΩ·cm²) la imagen no cambia entre sí, y apenas respecto del
  electrodo ideal: explicación probable (no medida aparte): la capa de piel del fantoma (σ ≈ 3·10⁻⁴ S/m a 50 kHz, espesor de
  ~mm) ya pone en serie una resistencia por área del orden de ohm·m², muy superior a z_c. Lo medido en personas con
  electrodos de 1 cm² es 0.05 ohm·m² a 10 kHz y 0.01 a partir de 100 kHz
  ([PMC5249181](https://pmc.ncbi.nlm.nih.gov/articles/PMC5249181/)), en el mismo intervalo. Además,
  un modelo de reconstrucción ideal con datos CEM falla en el máximo del paso lineal y del NOSER (27 mm, un artefacto de borde), mientras
  que el Laplaciano resiste (4.3 mm).
- **Localización del hematoma.** El paso lineal da 7.2 mm de error del píxel máximo (el ejemplo `10_impedancia_eit.py`
  daba ~6 mm con otra malla); GN con NOSER no mejora (8.4 mm: el máximo cae en el borde). GN con Laplaciano da 4.3 mm, mejor, y
  en los diez ruidos (el percentil 90 coincide con la mediana: aquí no decide el ruido, sino el modelo). Una versión
  anterior de esta tabla, con un solo ruido, daba 2.0 mm con electrodos ideales. Con el hematoma de ~4 mm y celdas de
  reconstrucción de 3 mm, el límite físico es de unos pocos mm.
- **Métricas GREIT en este caso.** El «objetivo» (todas las celdas que cambian de tejido: hematoma, edema, hueco de la
  fractura) tiene contrastes de signos mezclados y el AR (0.00–0.88) y el error GREIT que imprime el benchmark no son
  interpretables como en el disco; por eso la tabla sólo recoge el error del píxel máximo, el AR y RES.

## 4. GREIT entrenado con el cuerpo (`greit_matrix`)

GREIT (Adler et al. 2009, Physiol. Meas. 30 S35) no invierte el jacobiano: busca la matriz que convierte las tensiones
de muchos objetivos pequeños, repartidos por todo el cuerpo, en discos iguales centrados en cada uno. Aquí los objetivos
se simulan con el jacobiano del cuerpo sano, así que la matriz ya cuenta con su forma, sus huesos y sus electrodos. La
regularización se fija con la cifra de ruido (definición en la docstring, comprobada con ruido sintético en los tests).

En el disco, el mismo cambio puesto a distintas profundidades (hasta el 88 % del radio) sale con una intensidad que varía
menos de 3 veces; con el paso NOSER, más de 5 (junto a la piel, hasta 17). En el último décimo del radio ninguno de los
dos es fiable. La comparación con el GREIT de pyEIT está en [cruzada_eit](cruzada_eit.md).

En la pierna fracturada del apartado 3 (datos en 0.5 mm, modelo en 1 mm), con 20 realizaciones de ruido, mediana y entre
paréntesis percentil 90:

| datos | SNR (dB) | método | error del máximo (mm) | mayor mancha a más de 15 mm / máximo |
|---|---|---|---|---|
| ideal | 80 y 70 | un paso | 7.3 (7.3) | 2.8 (2.8) |
| ideal | 60 | un paso | 7.3 (27.6) | 2.8 (2.9) |
| CEM 0.03, modelo ideal | 80, 70 y 60 | un paso | 27.6 (27.6) | 1.2 (1.4) |
| los dos | 80, 70 y 60 | GREIT | 2.2 (2.2) | 0.27 (0.27) |

GREIT señala la fractura siempre, también cuando el modelo ignora la impedancia de contacto, y la mayor mancha falsa se
queda en un cuarto del máximo; con NOSER hay manchas falsas más intensas que la fractura. A cambio, la imagen es más
borrosa: la fractura de 4 mm sale como una mancha de unos 17 mm a media altura. Por eso el lenguaje de escenas usa GREIT por defecto
(`metodo: noser` vuelve al paso lineal). Es una sola fractura en una sola pierna, y los datos salen del mismo programa.

## 5. Elementos finitos (`wavesim/em/fem.py`, `calculo: elementos`)

Segunda forma de resolver la misma ecuación, con el mismo CEM y el mismo patrón adyacente. La malla son triángulos
equiláteros del tamaño de un píxel; los nodos cercanos al contorno se mueven hasta él y los triángulos que lo cruzan se
recortan (*isosurface stuffing*, Labelle y Shewchuk 2007, en dos dimensiones). El contorno de un fantoma es el de la
máscara de tejido suavizada un píxel, y cada triángulo toma la media geométrica de la admitividad en siete de sus puntos.
El sistema se resuelve de forma directa, por bloques tridiagonales, sólo con NumPy: en la pierna de 100 mm (29 000 nodos)
tarda unos 2 s y sirve para todos los electrodos a la vez.

**Contorno exacto.** En el disco homogéneo del apartado 1, con electrodos de 2 mm y z_c entre 0.003 y 0.3, el error de la
norma frente a la serie del CEM es de 0.4-0.5 % con triángulos de 1 mm y 0.13-0.14 % con 0.5 mm (diferencias finitas:
0.67 % con 0.5 mm).

**Desde píxeles**, que es como se usa con los cuerpos (`python benchmarks/eit_validation.py elements`). Disco de 40 mm con
1.5 mm de piel, 16 electrodos de 8 mm sin impedancia; error de la norma de las tensiones frente a la serie exacta del
disco en dos capas (%):

| celda del fantoma o malla (mm) | diferencias finitas | elementos, contorno exacto | elementos desde píxeles |
|---|---|---|---|
| 1.00 | 2.55 | 0.87 | 1.85 |
| 0.50 | 1.43 | 0.30 | 1.59 |
| 0.25 | 0.80 | 0.22 | 1.16 |

La ventaja de los elementos finitos está en el contorno exacto. Con un cuerpo dibujado en píxeles **no son mejores**: la
forma de la piel ya está perdida antes de mallar. Con una malla del doble que la celda salen peor (1.6-2 %, y el cambio de
las tensiones por una fractura llegaba a diferir un 21 % entre los dos métodos), por eso la malla es del tamaño del píxel.

**Pierna fracturada** (datos en 0.5 mm, 16 electrodos de 8 mm): el cambio de las tensiones por la fractura difiere un 10 %
entre los dos métodos, con contacto de 0.03 ohm·m² o sin él. Es el orden del error de malla de esa cantidad, que es una
diferencia pequeña entre dos cálculos. GREIT señala la fractura a 2.4 mm en las ocho combinaciones de datos y
entrenamiento (un método u otro en cada lado), mediana de 20 ruidos a 70 dB.

Sólo hay elementos finitos en 2D. En 3D harían falta tetraedros y, con un cuerpo en vóxeles, el mismo resultado se
repetiría.

## 6. Ruido y tamaño de la inclusión

El disco del apartado 2 con inclusiones de sangre de 2, 4 y 6 mm de radio en tres posiciones (centro, intermedia y a
13 mm) y ruido de 60, 70 y 80 dB, media de 10 realizaciones en cada caso; los mismos λ y 8 iteraciones para todos
(`python benchmarks/eit_validation.py noise`). Error de posición en mm y, entre paréntesis, |1 − AR|:

| radio (mm) | SNR (dB) | GN Tikhonov | GN Laplaciano | GN TV | GN NOSER |
|---|---|---|---|---|---|
| 2 | 60 | 0.33 (0.33) | 0.57 (0.30) | 0.35 (0.28) | 4.14 (0.29) |
| 2 | 70 | 0.30 (0.32) | 0.58 (0.29) | 0.22 (0.27) | 2.89 (0.30) |
| 2 | 80 | 0.30 (0.32) | 0.58 (0.29) | 0.21 (0.27) | 2.83 (0.30) |
| 4 | 60 | 0.18 (0.27) | 0.34 (0.19) | 0.25 (0.12) | 2.67 (0.48) |
| 4 | 70 | 0.15 (0.27) | 0.33 (0.19) | 0.24 (0.12) | 2.63 (0.48) |
| 4 | 80 | 0.15 (0.27) | 0.33 (0.19) | 0.24 (0.12) | 2.62 (0.48) |
| 6 | 60 | 0.48 (0.22) | 0.29 (0.10) | 0.22 (0.05) | 2.58 (0.18) |
| 6 | 70 | 0.48 (0.22) | 0.26 (0.10) | 0.21 (0.05) | 2.60 (0.18) |
| 6 | 80 | 0.48 (0.22) | 0.24 (0.10) | 0.21 (0.05) | 2.57 (0.18) |

Tikhonov, Laplaciano y TV localizan a 0.15-0.6 mm en todos los casos y TV es la que mejor conserva la amplitud; NOSER se
queda en 2.6-4.1 mm, por los fallos de la periferia del apartado 2. De 60 a 80 dB apenas cambia nada: en este disco manda
el error de modelo entre las dos mallas, no el ruido.

## Limitaciones y pendientes

- Sólo electrodos de contacto con ancho nominal y patrón adyacente; los elementos finitos, sólo en 2D. En volumen:
  [impedancia3d](impedancia3d.md).
- El GN se prueba con λ fijo (3e-2); la elección automática del parámetro es la curva L y la discrepancia sólo aplica si
  el error de modelo es menor que el ruido.
- Caso de la pierna: una sola fractura en una sola pierna.
