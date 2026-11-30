# Validación de la RM 3D

Resultados de `benchmarks/mri3d_validation.py` (completo: unos 15 s, un hilo; secciones sueltas con
`--only esfera cilindro corte quimico limb`). Código: `wavesim/mri/mri3d.py`. Tests rápidos (11, ~1 s):
`tests/test_mri3d.py`. El 2D (`mri_scan`, `bloch_scan`, `susceptibility`) no cambia; el 3D reutiliza de él las
ecuaciones de señal por tejido (`sequences.tissue_signal`), las tablas de `materials.mri` (χ, fracción y picos de
grasa), el motor de Bloch espacial (sólo para el perfil de corte) y la convención de lectura de `spatial.py`.

Convenciones: arrays `(nz, ny, nx)` de `Phantom3D`; x = eje del hueso, z = profundidad. Todo el motor 3D es el
**analítico** de `imaging.mri_scan` llevado a tres ejes. El simulador de Bloch espacial 2D no se ha llevado a 3D
(sería un volumen de isocromatos con codificación en tres ejes); sólo se usa para el perfil del pulso de selección
de corte, y se contrasta con él el desplazamiento químico y la distorsión (§4).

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

- No hay Bloch espacial 3D: las secuencias de eventos, la saturación espectral, el T2' y la bobina de superficie
  siguen siendo 2D (`bloch_scan` sobre un corte `slice_x/y/z`). `mri_scan3d` y `slice_scan` no modelan la pérdida de
  señal intravóxel por T2* (sólo el desplazamiento de la señal); sí lo hace `bloch_scan` sobre un corte.
- Las lecturas de `mri_scan3d` son por eje de la malla; en `slice_scan` la lectura es u o v del plano.
  El desplazamiento de la señal en vóxeles de la malla no incluye el solapamiento entre vóxeles de la imagen
  (el k-space recortado después sí produce el volumen parcial y el Gibbs).
- Los bordes del volumen se prolongan (replicación) en el muestreo de cortes y en el relleno del campo: un corte
  que sale del volumen ve el borde repetido. El campo de un objeto que atraviesa el borde (una pierna cortada) se
  prolonga como un cilindro infinito.
- El perfil de corte es el de un solo pulso de 90°, el mismo para todos los tejidos.
- La susceptibilidad del hueso y los tejidos viene de `materials.mri` (ver `rm.md` y `tejidos_cuerpo.md` para su
  procedencia y sus incertidumbres); aquí sólo se valida el operador, no los valores de χ.
