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

## (e) La pierna (`cross_section_limb("pierna")`) a 800 nm, dx = 1 mm, 2·10⁶ fotones en 5 corridas

Transmisión por la cara inferior, media de la exitancia sobre las columnas con tejido (como
`DiffusionResult.transmission`):

| columnas (espesor de tejido) | MC (± e.e. entre corridas) | difusión | MC / difusión |
|---|---|---|---|
| todas (91) | 2.51e-3 ± 1.3e-5 | 6.98e-4 | 3.59 |
| 0-5 mm (2) | 1.14e-1 ± 5.9e-4 | 3.17e-2 | 3.60 |
| 5-20 mm (2) | 5.6e-5 ± 1.1e-5 | 4.2e-5 | 1.34 |
| 20-40 mm (6) | 2.5e-6 ± 6.1e-7 | 3.6e-6 | 0.70 |
| > 40 mm (81) | 1.1e-8 ± 4.1e-9 | 2.2e-8 | 0.51 |

La transmisión media difiere en un factor 3.6, **pero ese factor lo domina casi por completo una columna del borde de
2 mm de espesor** (la "escalera" de la sección circular), donde la difusión no es aplicable: el espesor es menor que dos
recorridos libres de transporte. En las demás la diferencia va de 1.3 a 2.6 errores estándar. En la parte gruesa pasan
unas diez partes en mil millones, y con 2·10⁶ fotones llegan muy pocos: esa fila sólo da el orden de magnitud. La luz que
sale por los lados (20 %) y la reflejada (33 %) dominan el balance; la absorbida es el 44 %.
Limitaciones: la superficie curva en escalera hace que la normal de Fresnel sea siempre un eje, y con
dx = 1 mm la grasa/piel (1-5 mm) se resuelven con pocas celdas; no se ha estudiado la convergencia en dx del MC.

## (f) Rendimiento (un hilo, `NUMBA_NUM_THREADS=1`, CPU compartida)

| caso | NumPy | Numba |
|---|---|---|
| losa van de Hulst (40 celdas, periódica) | 30 000 fotones/s | 540 000 fotones/s |
| pierna 800 nm (100x100, dx = 1 mm) | 98 fotones/s | 10 600 fotones/s |

El backend NumPy es muy lento en medios donde las historias son largas (pocas absorciones): el número de
iteraciones vectoriales lo fija el fotón más longevo. Numba es ~18x (losa) a ~100x (pierna) más rápido. Las
medidas se hicieron con otros agentes usando la CPU: son cotas inferiores aproximadas.

## Tiempos

Benchmark completo: 611 s (Numba, 1 hilo); `--quick`: 99 s. Tests: ver informe.
