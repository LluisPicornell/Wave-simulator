# Validación de la RM 3D

Resultados de `benchmarks/mri3d_validation.py` (completo: unos 15 s, un hilo; secciones sueltas con
`--only esfera cilindro corte quimico limb`). Código: `wavesim/mri/mri3d.py`. Tests rápidos (11, ~1 s):
`tests/test_mri3d.py`. El 2D (`mri_scan`, `bloch_scan`, `susceptibility`) no cambia; el 3D reutiliza de él las
ecuaciones de señal por tejido (`sequences.tissue_signal`), las tablas de `materials.mri` (χ, fracción y picos de
grasa), el motor de Bloch espacial (sólo para el perfil de corte) y la convención de lectura de `spatial.py`.

Convenciones: arrays `(nz, ny, nx)` de `Phantom3D`; x = eje del hueso, z = profundidad. Hay **dos motores**: el
**analítico** de `imaging.mri_scan` llevado a tres ejes (§1-§6, `mri3d.py`) y el **Bloch espacial 3D** por
isocromatos (§7, `bloch3d.py`, `benchmarks/mri3d_bloch_validation.py`). En el analítico, el simulador 2D sólo
aporta el perfil del pulso de selección de corte, y se contrasta con él el desplazamiento químico y la distorsión (§4).

## 1. Qué hay

| Pieza | Función | Qué hace |
|---|---|---|
| Campo de susceptibilidad | `dipole_field3d`, `field_map_hz3d` | ΔB/B0 = IFFT3[(1/3 - (k·b)²/k²) χ(k)], B0 en cualquier dirección, rellenado por replicación del borde (por eje) |
| Soluciones exactas | `sphere_field`, `cylinder_field3d` | esfera (0 dentro, dipolo fuera) y cilindro infinito de eje arbitrario con B0 oblicuo |
| Desplazamiento químico y distorsión | `MRI3DPhysics`, `displace_along_axis` | grasa (uno o seis picos) y ΔB0 desplazan la señal Δf/BW píxeles en la lectura (x, y, z o u, v), con la señal conservada y acumulación (pile-up) |
| Adquisición 3D | `mri_scan3d` | señal ideal 3D → FFT3 → recorte a la matriz (vóxel anisótropo posible) → ruido complejo → magnitud |
| Corte arbitrario | `slice_scan`, `resample_slice`, `slice_basis` | plano de orientación y centro arbitrarios, muestreo trilineal, promedio a lo largo de la normal con un perfil de corte, adquisición 2D del mismo k-space recortado que `mri_scan` |
| Perfil de corte | `ideal_slice_profile`, `bloch_slice_profile` | rectángulo ideal o respuesta de Bloch de un pulso sinc-Hamming con gradiente de selección |

## 2. Campo de susceptibilidad frente a las soluciones analíticas

Todo con Δχ = 1 (campo en unidades de Δχ), núcleo sin errores de tamaño de celda (sólo depende de `k̂`). «Fuera»:
1.5a–3a del centro (esfera) o del eje (cilindro); el error medio se da relativo al pico del campo analítico en esa
zona.

**Esfera** (`sphere_field`: 0 dentro, `Δχ/3 (a/r)³ (3cos²θ − 1)` fuera):

| a [celdas] | B0 | error medio fuera / pico | error máx fuera | máx dentro (ideal 0) |
|---|---|---|---|---|
| 4 | z | 0.49 % | 0.016 | 0.002 |
| 6 | z | 0.30 % | 0.006 | 0.015 |
| 8 | z | 0.19 % | 0.010 | 0.015 |
| 10 | z | 0.06 % | 0.004 | 0.016 |
| 6 | 30° de z | 1.14 % | 0.033 | 0.016 |
| 10 | 30° de z | 0.56 % | 0.018 | 0.040 |
| 10 | 45° en y-z | 0.68 % | 0.021 | 0.047 |

Con B0 a lo largo de un eje de la malla el error baja como el tamaño de la escalera de la esfera (a creciente).
Con B0 oblicuo a la malla el error es 3-10 veces mayor (la escalera del borde deja estrías, como en el 2D, ver
`rm.md`); dentro de la esfera el campo debería ser nulo y queda a ≤ 5 % de Δχ.

**Cilindro** (eje y, a = 6 celdas, 48 × 96 × 48, B0 en el plano x-y a un ángulo del eje; solución analítica general
`Δχ(1/3 − sin²θ/2)` dentro, `Δχ sin²θ/2 (a/ρ)² cos 2φ` fuera):

| ángulo B0-eje | error medio fuera / pico | error máx fuera | dentro 3D | dentro analítico |
|---|---|---|---|---|
| 90° | 0.51 % | 0.0165 | −0.1658 | −0.1667 |
| 75° | 0.47 % | 0.0153 | −0.1324 | −0.1332 |
| 60° | 0.35 % | 0.0119 | −0.0414 | −0.0417 |
| 45° | 0.51 % | 0.0083 | +0.0829 | +0.0833 |
| 30° | 1.69 % | 0.0050 | +0.2072 | +0.2083 |
| 0° | (exterior nulo) | 0.0018 | +0.3315 | +0.3333 |

**Cilindro inclinado respecto a la malla** (eje en el plano x-y a 30° de y, B0 = (0.6, 0, 0.8), 73° del eje): error
medio 2.2 % del pico (máximo 0.039, pico 0.199). El 2D no puede representar este caso (un cilindro que no es
perpendicular al corte).

### Qué mejora el 3D frente al 2D

1. **Objetos finitos.** El 2D supone el objeto invariante en la dirección del corte (hueso infinito). Cilindro finito
   (B0 ⟂ eje, a = 6) en su plano medio, error del campo del cilindro infinito (que es lo que da el 2D) frente al 3D:

| longitud / a | error medio del 2D | error máx del 2D |
|---|---|---|
| 2 | 12.2 % | 39.5 % |
| 4 | 8.6 % | 19.6 % |
| 8 | 4.7 % | 8.0 % |
| 16 | 2.0 % | 4.1 % |

   (referidos al pico exterior; es el error del *supuesto* de infinitud, no del núcleo). Un fragmento óseo o un
   hematoma de unos pocos radios de longitud tiene un campo muy distinto al del cilindro infinito.
2. **Orientación libre.** B0 con cualquier componente y objetos inclinados respecto al plano del corte (tabla anterior).
3. **Un volumen extruido da lo mismo que el 2D.** Cilindro extruido en y, B0 según x, error medio frente al analítico:
   2D 0.23 %, 3D 0.34 % del pico (el término `k = 0` difiere: 0 en 3D, frontera esférica; −(bx²+bz²)/2 + 1/3 en el 2D,
   cilíndrica; es una constante que fija la frecuencia central y el test lo comprueba: la diferencia entre los dos
   campos extruidos es constante a 1e-9).

Sobre el antebrazo de `limb_3d` (dx = 1 mm, ΔB0 en Hz a 1.5 T referido al agua, mediana [p5, p95]):

| tejido | B0 ∥ x (eje del hueso) | B0 ∥ y | B0 ∥ z |
|---|---|---|---|
| músculo | +0.3 [−0.8, +1.6] | +2.0 [−20.6, +13.2] | −2.3 [−13.2, +20.4] |
| grasa | +12.2 [+10.4, +13.5] | −4.5 [−29.2, +11.1] | −7.5 [−23.4, +17.1] |
| cortical | −47.5 [−55.2, −24.0] | +20.1 [−44.3, +85.6] | +26.4 [−37.6, +92.1] |
| médula | +10.3 [−14.3, +19.0] | −8.0 [−29.8, +15.3] | −1.7 [−24.3, +20.3] |

Con B0 a lo largo del hueso (túnel convencional) el campo es casi uniforme (el hueso es casi un cilindro paralelo
a B0); con B0 perpendicular aparecen ±20-90 Hz en el borde del hueso.

## 3. Cortes de grosor y orientación arbitrarios

| Prueba | Resultado |
|---|---|
| Volumen extruido cortado con normal y, T1/T2/DP, grosor 0 y 3 mm, perfil ideal y Bloch | `ideal` 3D − 2D ≤ 2.3e-15, imagen ≤ 1.4e-15 (**idéntico** a `mri_scan(texture=0, snr=0)`) |
| Cilindro (a = 10 celdas) con la normal inclinada θ de su eje: área de la elipse | +0.84 … +1.02 % respecto a πa²/cos θ para θ = 0, 20, 40, 55, 65° (sesgo común +0.9 %: escalera del círculo) |
| Campo lineal en un plano oblicuo (test) | exacto a 1e-9 |
| Promedio de s² en un grosor T (test) | T²/12 a 5 % (interpolación trilineal del cuadrático) |
| Antebrazo, sección de hueso de un corte oblicuo θ = 20, 40, 55° | área(θ)/área(0) = 1.056, 1.290, 1.730 frente a 1/cos θ = 1.064, 1.305, 1.743 (el hueso no es un cilindro perfecto) |

**Perfil de corte con el motor de Bloch** (pulso sinc-Hamming, producto tiempo-ancho de banda 4, 2 ms, 90°, isocromatos
a lo largo de la normal con el gradiente de selección y el lóbulo de reenfoque): la FWHM nominal (`BW_rf/(γ̄ G)`)
es 1.089 veces el grosor pedido; la respuesta de Bloch depende sólo de `γ G s`, por lo que se simula una vez y se
escala el eje para que la FWHM sea el grosor (equivale a elegir `G`). El perfil resultante, independiente del grosor,
tiene el 88.6 % del peso dentro de ±grosor/2 y el 0.11 % fuera de ±1.5 grosor (el ideal rectangular da 100 % y 0 %); el
resto del peso está en los flancos, es decir, un corte «de 5 mm» integra algo de señal de 2 mm más allá del borde
nominal. El perfil no depende del tejido (relajación despreciable durante el pulso). Es el del pulso de excitación de 90°;
un espín-eco real lo multiplica por el del pulso de 180°, que no se modela.

## 4. Desplazamiento químico y distorsión: 3D analítico frente al motor de Bloch 2D

Fantoma 2D (piel, grasa, músculo y cortical sobre agua) extruido en y y cortado en y, T1 a 1.5 T, 130 Hz/píxel,
lectura en x; frente a `bloch_scan` del 2D con la misma física (un pico de grasa, sin T2'). Desplazamiento esperado
de la grasa pura: Δf/BW = −3.4e-6 · γ̄ · 1.5 / 130 = −1.670 píxeles.

| artefacto | desplazamiento del perfil de la fila de grasa, 3D analítico | Bloch 2D | correlación de las imágenes |
|---|---|---|---|
| desplazamiento químico (1 pico) | −1.89 px | −1.92 px | 0.9978 |
| susceptibilidad, B0 en z | −0.02 px | −0.02 px | 0.9995 |

El desplazamiento medido (−1.9) es algo mayor que el −1.67 de la grasa pura porque la capa tiene 5 % de agua y la
métrica ajusta el perfil entero (incluidas las transiciones). Los dos motores coinciden entre sí a 0.03 px. El
test `test_desplazamiento_quimico_y_conservacion_de_la_senal` comprueba exactamente `−3.4 ppm · γ̄ B0 / BW` sobre el
momento de primer orden de la señal de grasa y que la suma de la señal no cambia.

## 5. Coste

| Caso | Malla | Tiempo | Memoria máx. |
|---|---|---|---|
| `dipole_field3d`, esfera a = 10 | 88³ (0.68 M) | 1.2 s | no medida (≈ 10 arrays de 8 B por vóxel rellenado) |
| `mri_scan3d` con toda la física, antebrazo dx = 1 mm | 70×70×60 (0.29 M) | 0.1 s (0.5 µs/vóxel) | no medida |
| ídem, dx = 0.5 mm | 140×140×120 (2.35 M) | 2.2 s (campo 1.4 s) | 0.96 GB (RSS máx. del proceso, con la generación del fantoma) |
| `bloch_slice_profile` | 481 isocromatos | 0.01 s | despreciable |

La FFT 3D con relleno de 0.5 por lado (2× por eje, 8× vóxeles) domina el coste y la memoria; `field_padding` y
`padding=(x, y, z)` permiten reducirlo (0 en un eje invariante).

## 6. Limitaciones

- El motor analítico (`mri_scan3d`, `slice_scan`) no es Bloch espacial: no modela la pérdida de señal intravóxel por
  T2* (sólo el desplazamiento de la señal); el Bloch 3D del §7 sí (ver sus limitaciones al final).
- Las lecturas de `mri_scan3d` son por eje de la malla; en `slice_scan` la lectura es u o v del plano.
  El desplazamiento de la señal en vóxeles de la malla no incluye el solapamiento entre vóxeles de la imagen
  (el k-space recortado después sí produce el volumen parcial y el Gibbs).
- Los bordes del volumen se prolongan (replicación) en el muestreo de cortes y en el relleno del campo: un corte
  que sale del volumen ve el borde repetido. El campo de un objeto que atraviesa el borde (una pierna cortada) se
  prolonga como un cilindro infinito.
- El perfil de corte es el de un solo pulso de 90°, el mismo para todos los tejidos.
- La susceptibilidad del hueso y los tejidos viene de `materials.mri` (ver `rm.md` y `tejidos_cuerpo.md` para su
  procedencia y sus incertidumbres); aquí sólo se valida el operador, no los valores de χ.

## 7. Bloch espacial 3D por isocromatos (`wavesim/mri/bloch3d.py`)

Resultados de `benchmarks/mri3d_bloch_validation.py` (completo: ~2 min con 4 hilos de Numba; secciones con
`--only perfil voxel extruido susceptibilidad coste`). Tests rápidos (9, ~6 s en total con los 11 anteriores): los
`test_bloch3d_*` de `tests/test_mri3d.py`.

**Modelo.** Un isocromato por vóxel del `Phantom3D` y por especie (agua; grasa de `FAT_FRACTION` si hay desplazamiento
químico, con uno o seis picos), con su `(Mx, My, Mz)`. Cada paso de la secuencia es una rotación exacta alrededor del
campo efectivo `(B1x, B1y, Δω + γ G·r)` (`Δω`: ΔB0 del campo de susceptibilidad 3D de `field_map_hz3d`, más el
desplazamiento químico) y la relajación (T2 transversal, T1 hacia `M0`). T2' se muestrea con `n_sub` cuantiles de una
lorentziana de semianchura `1/T2'` (T2* de la tabla). Convención de signos la de `spatial.py` (`M_xy` precesa como
`exp(-iωt)`; imagen = FFT inversa). El pulso selectivo es un sinc con ventana de Hamming (producto tiempo-ancho de
banda 4, 1 ms, 24 tramos) con gradiente de selección `G = tbw / (γ̄ espesor duración)` y lóbulo de reenfoque; los
cortes desplazados modulan el B1 con la frecuencia del corte. Secuencias: **GRE** (spoiled, `flip_deg`) y **SE**
(90°_y-180°_x). El Mz estacionario se obtiene por vóxel de forma exacta (la evolución de Mz entre TR es afín:
`Mz' = A Mz + B`, dos pasadas dan el punto fijo; el TR de `Sequence` y la `Mxy` destruida al final). Adquisición
cartesiana: lectura con muestras cada `1/(BW n)`, una o dos codificaciones de fase; **cada línea de k-space se simula
con su propio gradiente de fase** (el desfase por off-resonance sale de la física, no de una línea base). Modos:
`mode="slices"` (2D multicorte, un pulso selectivo por corte) y `mode="3d"` (pulso duro y fase en dos ejes).
Numba paralelo por bloques de vóxeles, con las matrices de rotación por paso precalculadas una vez por vóxel (las
líneas sólo repiten el producto 3×3) y respaldo numpy (`backend="numpy"`, mismas ecuaciones; coinciden a < 1e-3).

**Perfil de corte** (5 mm, sinc-Hamming tbw 4, 1 ms):

| comparación | resultado |
|---|---|
| 5° frente a la transformada de Fourier del pulso discretizado: error máx / pico | 5.4e-3 |
| FWHM del Bloch 3D (90°) / espesor nominal | 1.0841 |
| FWHM nominal del Bloch 2D (`bloch_slice_profile`, 128 tramos, 2 ms) / espesor | 1.0887 (0.4 % de diferencia) |
| perfiles 3D y 2D con FWHM = espesor: error máx / pico | 1.9e-3 |
| fracción del peso dentro de ±espesor/2 (90°) | 0.845 (con 24 tramos; 0.886 con los 128 del 2D) |

**Un vóxel, SE y GRE frente a `sequences.signal`** (T1 250-1800 ms, T2 60-120 ms, TR 20-4000 ms, TE 4-100 ms, flip
15-90°; 8 casos, ver el script): error relativo máximo **4.2e-4** (SE: ≤ 3e-5; GRE: ≤ 4.2e-4, el residuo de la
discretización del pulso duro de 50 µs con relajación).

**Fantoma extruido en y frente a `bloch_scan` 2D** (piel, grasa, músculo y cortical; 1.5 T; sin artefactos ni T2';
30×40 píxeles de 1 mm, 300 Hz/píxel):

| secuencia | adquisición 3D | factor de escala 3D/2D | residuo rms / media | correlación | grasa/músculo 3D | 2D |
|---|---|---|---|---|---|---|
| T1 (SE) | pulso duro, 8 planos | 1.0000 | 1.0e-4 | 1.00000 | 2.8926 | 2.8920 |
| GRE | pulso duro, 8 planos | 1.0001 | 1.0e-4 | 1.00000 | 2.3247 | 2.3251 |
| T1 (SE) | corte selectivo de 4 mm | 0.9567 | 5.7e-2 | 0.99952 | 3.1904 | 2.8920 |
| GRE | corte selectivo de 4 mm | 1.2641 | 1.6e-1 | 0.98574 | 1.9104 | 2.3251 |

Con excitación uniforme el 3D reproduce el 2D a 1e-4 (el criterio de «debe coincidir»). Con el corte selectivo el
resultado **difiere a propósito**: el 2D supone una lámina de excitación uniforme, el 3D integra el perfil real, cuyos
flancos tienen ángulos de giro menores y por tanto otra saturación (el contraste cambia hasta un 10 % en SE y un 18 %
en GRE de 20°). Es el efecto que el motor 2D no puede dar.

**Artefacto de susceptibilidad** (antebrazo `limb_3d`, 46×46×16 celdas de 1.5 mm, GRE TR 30/TE 10 ms 20°, 3 T,
100 Hz/píxel, B0 según x; |ΔB0| máx 142 Hz, p99 98 Hz: desplazamiento máximo 1.4 píxeles), 3D cartesiano con T2'
muestreado (6 cuantiles) frente al modelo analítico actual `mri_scan3d` (señal desplazada, sin pérdida intravóxel):

| comparación | resultado |
|---|---|
| correlación de las imágenes sin susceptibilidad (Bloch 3D, analítico) | 0.9989 |
| correlación de las imágenes con susceptibilidad | 0.9812 |
| Σ\|I_susc − I_0\| / Σ I_0: Bloch 3D / analítico | 0.0161 / 0.0203 |
| Σ I_susc / Σ I_0: Bloch 3D / analítico | 0.9993 / 0.9940 |
| correlación de los mapas de diferencia (susc. − sin susc.) | 0.353 |

El Bloch 3D y el modelo analítico dan una perturbación del mismo orden (1.6 % frente a 2.0 % de la señal), pero sus
mapas de diferencia sólo se parecen moderadamente (correlación 0.35): el analítico sólo desplaza la señal, el Bloch
añade el desfase de los isocromatos dentro de cada vóxel y el reparto por interferencia en la imagen. No hay una
referencia independiente de qué mapa es el correcto; la validación sólida de este artefacto sigue siendo la de §1-§4
(operador dipolar frente a soluciones analíticas y desplazamiento frente al 2D). Con celdas de 1.5 mm y ΔB0 < 150 Hz el
artefacto es pequeño; a 3 T con TE largos o fantomas más finos crece.

**Coste** (4 hilos, 4 núcleos compartidos; RSS máx. del proceso de la sesión, incluye el fantoma):

| caso | isocromatos | líneas | pasos | tiempo | µs / (isocromato·línea·paso) |
|---|---|---|---|---|---|
| GRE 3D 16³ | 4096 | 256 | 42 | 0.19 s | 0.0042 |
| GRE 3D 24³ | 13824 | 576 | 50 | 1.20 s | 0.0030 |
| SE 2D, 3 cortes de 16² | 11264 | 16 | 44 | 0.26 s | 0.033 (domina la precomputación por vóxel) |
| antebrazo 46×46×16, T2' 6 cuantiles, 2 adquisiciones | 203 136 | 736 | ~45 | 104 s | 0.0034 |

Es decir ~3 ns por isocromato, línea y paso (≈ 90 µs por vóxel de un 3D de 24³; 0.2 µs por isocromato y línea).
El coste crece como `N_isocromatos × N_líneas × N_pasos`; un 3D de 64³ (262 k vóxeles, 4096 líneas) tardaría unos
50 min (estimado, no medido), por eso la app no lo ofrece. Memoria: sólo `N × 5` flotantes más
`N_bloques × líneas × muestras` complejos de salida (< 10 MB en estos casos); el RSS máximo del benchmark fue 466 MB,
casi todo del fantoma y de numpy.

**Limitaciones.**

- Sólo GRE (spoiled) y SE; sin inversión-recuperación, saturación grasa, bobina de superficie, ruido ni sensibilidad
  de recepción (el 2D los tiene). Sin muestreo no cartesiano ni imagen paralela.
- Las secuencias suponen la destrucción ideal de la `Mxy` al final del TR; el estado estacionario de Mz es exacto bajo
  esa hipótesis (no hay coherencias de TR a TR: un SSFP no se puede simular).
- **El 180° de la SE es duro por defecto** (`refocus="hard"`, 50 µs, uniforme en el volumen): con un 180° selectivo
  del mismo espesor (`refocus="selective"`) los bordes del corte, donde el 180° es imperfecto, crean un FID con la Mz
  que quedó sin saturar, independiente de la fase codificada: una línea brillante central (≈ 15 % del eco en la
  prueba) en la imagen. Ni los crushers (2-8 ciclos por espesor) ni el promedio de fase del 180° (EXORCYCLE) la
  eliminaron en mis pruebas y no encontré el origen del término restante (par en la fase del 180° e insensible a la
  intensidad del crusher), así que no se ofrece por defecto. Consecuencia: en el modelo, un corte de SE se excita con
  perfil selectivo pero el 180° actúa sobre todo el volumen (no se pierde el reenfoque en los flancos).
- Los cortes múltiples se simulan por separado: no se modela la saturación cruzada entre cortes del mismo TR ni el
  entrelazado. Sólo se simulan los vóxeles a menos de `reach = 2.5` espesores del centro (lóbulos del sinc más allá
  < 1 %, no medido para todos los casos).
- Una celda por vóxel del fantoma: el perfil de corte se muestrea con `dx`; con celdas de 1 mm y cortes de 4-5 mm
  (4-5 muestras) el área del perfil varía del orden del 10 % (ver el factor 0.957 de la tabla).
- T2' con pocos cuantiles de la lorentziana (`n_sub`); con `n_sub = 1` no hay T2' (T2 en lugar de T2*). Con 16 cuantiles el
  FID de un músculo a TE = 6 ms sale al 5 % de la analítica (test).
- **App**: la modalidad RM de la app (`wavesim/app/modalities.py`, `simulate.py`) muestrea un corte 2D de una celda
  de grosor del cuerpo (`BodyModel.sample`), no un volumen. Integrar el Bloch 3D exigiría muestrear una losa
  (`Phantom3D`) del cuerpo, que la planificación y la caché de la app no soportan hoy; no se ha integrado.
