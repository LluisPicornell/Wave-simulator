# Validación de la óptica 3D

Resultados de `benchmarks/optics3d_validation.py` (completo: ~25 min con Numba y un hilo, CPU compartida;
`--quick` ~3 min; secciones con `--only mcml extruido radial difusion limb`). Código: `wavesim/em/optics3d.py`
(API, difusión), `_numba_mc3d.py` (kernel). Tests rápidos (11, ~13 s): `tests/test_optics3d.py`. El 2D
(`optics`, `montecarlo`) no cambia; el 3D reutiliza `materials.optical`, `optics.boundary_parameter`, la
selección de backend y `montecarlo.fresnel`.

## 1. Método

**Monte Carlo en vóxeles (`simulate_mc3d`).** Mismo transporte que el 2D (Henyey-Greenstein, absorción continua
con estimador de longitud de traza, ruleta rusa de MCML) con recorrido por paredes de vóxel (DDA, como MCX): en cada
pared se reevalúan `mu_s`, `g` y `n` del vóxel nuevo. Fresnel (luz no polarizada) en cada pared con salto de índice,
con la normal siempre según un eje (la superficie curva queda en escalera). Agua/aire y todo lo que queda fuera de la
malla es exterior transparente: el fotón de tejido que llega sale (`1 - R` se registra en la exitancia de la cara
por la que sale: seis mapas) y el resto se refleja. Fuentes: `top` (haz ancho colimado), `pencil`, `gaussian` (radio
1/e² dado), `plane` (disco uniforme) e `isotropic`, con posición y dirección arbitrarias; un haz que nace fuera del
tejido (o de la malla) viaja por el exterior hasta él y allí se divide en reflexión especular y transmitida
(un haz que no entra se cuenta como `missed`). Bordes periódicos en x e y opcionales. Sin resolución temporal.

**Difusión 3D (`solve_diffusion3d`).** Misma ecuación y contorno extrapolado (`z_b = 2AD`) que `optics.solve_diffusion`
con estencil de 7 puntos y gradiente conjugado con Jacobi. El multigrid de `em.multigrid` es de 5 puntos (2D) y no se
reutiliza; no se ha escrito uno 3D. Fuentes: `"top"`, `(x, y)` (haz fino, fuente isótropa a `1/mu_tr'`) o `(x, y, z)`.

## 2. Losas periódicas 3D frente a MCML (800 nm, 6 réplicas × 3·10⁵ fotones frente a 4 × 4·10⁶ de MCML)

Diferencia 3D − MCML en fracción de la potencia incidente (σ combinada de las réplicas):

| caso | especular | reflectancia | absorbida | transmitancia |
|---|---|---|---|---|
| a_semi (músculo, n = 1) | 0 | +0.00035 (+1.0σ) | −0.00035 (−1.0σ) | 0 |
| a_slab (1 cm) | 0 | +0.00031 (+1.7σ) | −0.00010 (−0.7σ) | −0.00021 (−5.7σ) |
| b_semi (grasa 4 mm + músculo) | 0 | +0.00006 (+0.1σ) | −0.00006 (−0.1σ) | 0 |
| b_slab | 0 | +0.00036 (+1.0σ) | −0.00033 (−0.9σ) | −0.00003 (−0.5σ) |
| c_semi (n = 1.4) | 0 (0.02778) | +0.00006 (+0.2σ) | −0.00006 (−0.2σ) | 0 |
| c_slab | 0 (0.02778) | +0.00022 (+1.5σ) | −0.00002 (−0.2σ) | −0.00020 (−4.3σ) |

Todo coincide a < 4·10⁻⁴ en valor absoluto. La transmitancia de las losas de 1 cm sale 0.9 % por debajo de MCML
(0.02397 frente a 0.02418; −5.7σ / −4.3σ): es el mismo signo y orden que el del Monte Carlo 2D frente a MCML
(`cruzada_optica.md`, −0.7 %), una diferencia de convención de MCML (generador de 24 bits, deposición discreta) o de
la ruleta rusa que no se ha aislado; comprobado que no depende de `dx` (dx = 0.1, 0.5, 2 mm dan T = 0.02401, 0.02416,
0.02401 ± 0.00004).

## 3. 3D de un fantoma 2D extruido frente al Monte Carlo 2D (piel 3 mm, grasa 3 mm, músculo 7 mm, x e y periódicas, 10⁶ fotones)

| total | MC 2D | MC 3D | 3D − 2D |
|---|---|---|---|
| especular | 0.02778 | 0.02778 | 0 |
| reflectancia | 0.45503 ± 0.00041 | 0.45576 ± 0.00023 | +0.00073 |
| transmitancia | 0.00263 ± 0.00002 | 0.00266 ± 0.00002 | +0.00003 |
| absorbida | 0.51457 ± 0.00041 | 0.51380 ± 0.00023 | −0.00077 |

Coinciden a ~1.5σ. Velocidad: 2D 8200, 3D 7660 fotones/s.

## 4. Haz fino 3D frente a MCML (losa de 1 cm, 10⁶ fotones, malla 40 × 161 × 161 de 0.25 mm)

Totales (MCML ± e.e. frente a 3D ± e.e.): n = 1: R 0.50119 / 0.50140 ± 0.00031, A 0.47463 / 0.47445 ± 0.00026,
T 0.02418 / 0.02394 ± 0.00010; n = 1.4: R 0.34058 / 0.34099 ± 0.00037, A 0.60972 / 0.60919 ± 0.00032,
T 0.02192 / 0.02169 ± 0.00009. Fuga lateral 2–4·10⁻⁴ (MCML es lateralmente infinito).

Reflectancia difusa integrada en y, `R2d(x)` (la magnitud `R2d` de `cross_optica.py`, semiperfil x ≥ 0), por
intervalo de x; la comparación usa la integral acumulada en los bordes de columna, que no depende de que las
columnas (0.25 mm 3D, 0.1 mm MCML) caigan en los mismos intervalos:

| x [mm] | n = 1: MCML | 3D / MCML − 1 | n = 1.4: MCML | 3D / MCML − 1 |
|---|---|---|---|---|
| 0–1 | 1.357e-1 | −0.4 % | 7.906e-2 | −0.3 % |
| 1–2 | 5.655e-2 | +0.5 % | 3.909e-2 | −0.0 % |
| 2–3 | 2.739e-2 | +0.5 % | 2.172e-2 | +0.7 % |
| 3–5 | 2.128e-2 | +0.7 % | 1.950e-2 | +1.2 % |
| 5–8 | 7.700e-3 | +1.1 % | 8.350e-3 | +1.2 % |
| 8–12 | 1.715e-3 | +1.2 % | 2.154e-3 | +0.3 % |
| 12–18 | 2.673e-4 | −0.2 % | 3.838e-4 | +1.7 % |

Errores ≤ 1.7 % en todos los intervalos (el ruido de 10⁶ fotones es del orden del 0.5–1 % en los exteriores).
Lanzar el haz con `position` justo en el plano de entrada (dentro de la malla) *no* aplica Fresnel de entrada: hay
que colocarlo fuera de la malla (`z = -dx`) para que haya reflexión especular.

## 5. Difusión 3D frente a la fuente puntual analítica en medio infinito

Músculo a 800 nm (`mu_a = 47.8 m⁻¹`, `mu_s' = 852 m⁻¹`, `1/mu_eff = 2.78 mm`), `Phi = P exp(−mu_eff r) / (4πD r)`,
comparación a 3–4 dx ≤ r ≤ 6 mm (el borde de la malla es de flujo nulo, dominio ≥ 4 longitudes de decaimiento):

| dx [mm] | malla | iteraciones | tiempo [s] | error medio | rms | máx |
|---|---|---|---|---|---|---|
| 0.6 | 41³ | 123 | 0.9 | −0.11 % | 0.95 % | 6.65 % |
| 0.4 | 61³ | 183 | 2.2 | +0.06 % | 0.44 % | 3.25 % |
| 0.3 | 81³ | 242 | 4.6 | +0.12 % | 0.31 % | 2.90 % |

El error converge con dx (el máximo está junto al límite interior, donde la fuente es un solo vóxel). Coste de
difusión: 8.6 µs/vóxel con 242 iteraciones; ~12 arrays float64 por vóxel.

## 6. Aplicación: antebrazo (`limb_3d("antebrazo")`, 800 nm, dx = 1 mm, 70 × 70 × 60)

Haz gaussiano (radio 1/e² = 3 mm) incidente sobre la piel encima del radio, 2·10⁶ fotones (107 s, 18 800 fotones/s):

| destino | fracción |
|---|---|
| especular | 0.0007 |
| reflectancia difusa (cara −z) | 0.4636 |
| transmitancia (cara +z) | ~0 |
| salida lateral | 0.2095 |
| absorbida | 0.3263 |
| balance | 1.00000 |

Absorbida por tejido: piel 0.2055, grasa 0.0828, músculo 0.0370, sangre 0.0010, cortical y médula < 5·10⁻⁵ (el
hueso, a ~2 cm bajo la piel, no recibe luz apreciable). Fluencia en el eje del haz, normalizada a la de 3 mm bajo la
piel (MC gaussiano frente a difusión del haz fino; la diferencia de fuente cuenta junto a la superficie):

| profundidad bajo la piel [mm] | MC | difusión | MC / difusión |
|---|---|---|---|
| 2 (grasa) | 1.87 | 2.08 | 0.90 |
| 5 (grasa) | 0.286 | 0.247 | 1.16 |
| 8 (músculo) | 5.9e-2 | 4.7e-2 | 1.26 |
| 14 | 2.7e-3 | 2.1e-3 | 1.32 |
| 20 (cortical) | 2.6e-4 | 1.9e-4 | 1.34 |

La difusión subestima ~25–35 % la luz profunda frente al MC con esta fuente (aunque dentro de un factor 1.4, del
orden de lo ya visto en 2D para la pierna): el haz de 3 mm no es una fuente puntual y la capa de piel/grasa tiene
anisotropía alta (`g = 0.9`) y poco espesor en recorridos libres. El 21 % de la luz sale lateralmente por la
sección curva del antebrazo. Fluencia media: cortical 9.1·10⁻² m⁻² por W, músculo 7.96.

## 7. Coste

| | MC 3D (Numba, 1 hilo) | Difusión 3D |
|---|---|---|
| tiempo | 7 700 fotones/s (losa 800 nm, vóxel 0.25 mm) a 18 800 fotones/s (antebrazo) | 8.6 µs/vóxel (242 it.) |
| memoria | 3 arrays float64 por vóxel (fluencia de la tanda, suma, suma de cuadrados) + 5 mapas de entrada ≈ 64 B/vóxel; 1.7 M vóxeles ≈ 110 MB | ~12 arrays float64 ≈ 100 B/vóxel |

## 8. Limitaciones

- El backend `"numpy"` es el mismo kernel en Python puro (~100× más lento): sólo para casos de juguete (no hay
  versión vectorizada 3D como en el 2D).
- Normal de Fresnel según ejes de malla (escalera); sin resolución temporal; sin polarización ni fluorescencia.
- La difusión no tiene multigrid 3D y, como en 2D, el borde de la malla es de flujo nulo: hay que dejar fondo
  alrededor del tejido; falla cerca de fuentes y superficies (espesores < 2 recorridos libres de transporte).
- La transmitancia de losas de 1 cm queda ~0.9 % por debajo de MCML (§2).
- No se ha estudiado la convergencia en dx del MC en fantomas heterogéneos curvos (el antebrazo a dx = 1 mm tiene
  la piel en 7 vóxeles).
