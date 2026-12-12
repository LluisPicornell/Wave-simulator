# Tejidos del cuerpo entero

Ampliación de `wavesim/materials/` con 20 tejidos para el atlas anatómico: `lung`, `brain_grey`, `brain_white`, `csf`, `liver`, `kidney`, `spleen`, `heart`, `stomach`, `intestine`, `bladder`, `cartilage`, `tendon`, `disc`, `vitreous`, `lens`, `tooth`, `nerve`, `red_marrow`, `fat_visceral`.

## Cómo leer este documento (importante)

La sesión que añadió estos tejidos **no tenía acceso de red** salvo a PyPI: ni la tabla de Gabriel (1996), ni IT'IS, ni NIST/ICRU, ni PubMed eran accesibles (los hosts no resolvían). Los valores se escribieron **de memoria** a partir de las fuentes que se citan. Por eso:

- **Las tablas de las secciones siguientes son los valores de la primera sesión (de memoria).** La sección «Verificación frente a fuentes» (al final) los contrasta con fuentes publicadas y lista lo corregido; donde difiere, esa sección manda y el código ya tiene el valor corregido. Lo marcado N allí sigue sin verificar.
- Los tests de 1 GHz comparan ahora con las filas de Gabriel (copia de IFAC, ver abajo) al 1 %; los de RM e ICRP 110 con Stanisz/de Bazelaire e ICRP al 3 %.
- Columnas de fiabilidad: **R** = fila recordada de la tabla/base (±3-5 % en lo físico, ±50 % la atenuación acústica), **E** = estimación por analogía con otro tejido (factor ~2), **S** = sustituto (otro tejido o mezcla, ver abajo).
- Pendiente: acústica (IT'IS/Duck), μ/ρ contra NIST y la mayor parte de la RM estimada; los hosts de IT'IS, NIST, PubMed y IFAC no resolvían en la segunda sesión (detalle abajo).
- No se cambió ningún valor de los 13 tejidos existentes (los tests de cobertura y el de no regresión del ajuste de Debye lo comprueban).

## Acústica / elástica (`materials/acoustic.py`)

| Tejido | ρ (kg/m³) | c_P (m/s) | c_S (m/s) | α₀ (dB/(cm·MHz^y)) | y | Z (MRayl) | Fiab. | Fuente |
|---|---|---|---|---|---|---|---|---|
| lung | 394 | 599 | 0 | 41 | 1 | 0.236 | R | IT'IS / Duck 1990 (inflado) |
| brain_grey | 1045 | 1560 | 0 | 0.6 | 1 | 1.630 | R | Duck 1990, IT'IS |
| brain_white | 1041 | 1550 | 0 | 0.8 | 1 | 1.614 | R | Duck 1990, IT'IS |
| csf | 1007 | 1504 | 0 | 0.0022 | 2 | 1.515 | S | como agua con sales (IT'IS) |
| liver | 1079 | 1595 | 0 | 0.5 | 1.1 | 1.721 | R | Duck 1990, IT'IS |
| kidney | 1050 | 1558 | 0 | 1 | 1 | 1.636 | R | Duck 1990, IT'IS |
| spleen | 1089 | 1567 | 0 | 0.5 | 1 | 1.706 | R | Duck 1990, IT'IS |
| heart | 1081 | 1576 | 0 | 0.52 | 1 | 1.704 | R | Duck 1990, IT'IS |
| stomach | 1088 | 1550 | 0 | 0.8 | 1 | 1.686 | E | analogía con músculo |
| intestine | 1030 | 1550 | 0 | 0.8 | 1 | 1.597 | E | analogía con músculo |
| bladder | 1040 | 1570 | 0 | 0.8 | 1 | 1.633 | E | analogía con músculo |
| cartilage | 1100 | 1665 | 400 | 1.5 | 1 | 1.831 | E | Duck 1990 (c_P); c_S estimada |
| tendon | 1142 | 1750 | 500 | 4.7 | 1 | 1.998 | E | Duck 1990 (1750 m/s a lo largo de fibras); c_S, α estimadas |
| disc | 1100 | 1620 | 0 | 1.5 | 1 | 1.782 | E | analogía con cartílago |
| vitreous | 1005 | 1532 | 0 | 0.1 | 1 | 1.540 | E | casi agua |
| lens | 1100 | 1640 | 0 | 2 | 1 | 1.804 | E | Duck 1990 aprox. |
| tooth | 2200 | 4000 | 2000 | 5 | 1 | 8.800 | E | dentina con algo de esmalte; c_S estimada |
| nerve | 1075 | 1600 | 0 | 1.5 | 1 | 1.720 | E | analogía con sustancia blanca |
| red_marrow | 1030 | 1500 | 0 | 0.8 | 1 | 1.545 | E | entre médula amarilla y edema |
| fat_visceral | 911 | 1450 | 0 | 0.6 | 1 | 1.321 | S | = grasa subcutánea |

Para los sólidos (`cartilage`, `tendon`, `tooth`) `alpha_s = alpha_p·c_P/c_S` (mismo Q para P y S, como el hueso). Las c_S de cartílago (400 m/s) y tendón (500 m/s) son **estimaciones**: la cizalla a MHz de estos tejidos no está medida de forma fiable; con dx = λ_agua/10 la onda S no está resuelta (el solver avisa) y se extingue en décimas de milímetro. Speckle (`SCATTER_STRENGTH` en `ultrasound/medium.py`): todos estimados, orden de magnitud.

### Pulmón con aire

Se modela como medio efectivo homogéneo con los valores del pulmón inflado (ρ = 394 kg/m³, c = 599 m/s, Z = 0.24 MRayl, α = 41 dB/(cm·MHz)), no como aire libre. La reflexión músculo→pulmón es R = -0.76 (cota inferior de la real, -0.9995 con aire libre) y la atenuación extingue el haz en ~1 mm a 3 MHz.

**Estabilidad del FDTD**: el paso de tiempo lo fija la velocidad más alta de la malla, no la del pulmón (la más baja), y los pesos GSLS de 41 dB/(cm·MHz) no desestabilizan el esquema: `tests/test_materials_body.py` corre 30 µs a 1 MHz con agua sobre pulmón (CPML y atenuación por defecto) y el pico de presión queda por debajo de 3× el de la misma simulación en agua; en una prueba a mano de 60 µs tampoco hubo NaN. Lo que sí ocurre es que con dx = λ_agua/10 sólo hay 4 puntos por longitud de onda dentro del pulmón (el solver lo avisa): hay dispersión numérica en la onda transmitida, que de todos modos está atenuada; la reflexión en la pleura, que es lo que cuenta, sí se resuelve bien. No se recortó la atenuación.

## Dieléctrica (`materials/dielectric.py`)

Cole-Cole de 4 polos de Gabriel, Lau & Gabriel (1996c). Valores a 100 MHz y 1 GHz calculados con los parámetros del código:

| Tejido | Origen | Fiab. | ε′ 100 MHz | σ 100 MHz (S/m) | ε′ 1 GHz | σ 1 GHz (S/m) | err. Debye ε′ | err. Debye σ |
|---|---|---|---|---|---|---|---|---|
| lung | Gabriel «Lung (Inflated)» | R | 31.6 | 0.306 | 21.8 | 0.474 | 0.13 % | 0.10 % |
| brain_grey | Gabriel «Brain (Grey Matter)» | R | 80.1 | 0.559 | 52.3 | 0.985 | 0.13 % | 0.10 % |
| brain_white | Gabriel «Brain (White Matter)» | R | 56.8 | 0.324 | 38.6 | 0.622 | 0.13 % | 0.11 % |
| csf | Gabriel «Cerebro Spinal Fluid» | R | 88.9 | 2.114 | 68.4 | 2.455 | 0.60 % | 0.58 % |
| liver | Gabriel «Liver» | R | 69.0 | 0.487 | 46.4 | 0.897 | 0.06 % | 0.10 % |
| kidney | Gabriel «Kidney» | R, dígitos no verificados | 98.1 | 0.811 | 57.9 | 1.450 | 0.11 % | 0.12 % |
| spleen | Gabriel «Spleen» | R, dígitos no verificados | 90.7 | 0.802 | 56.6 | 1.323 | 0.12 % | 0.10 % |
| heart | Gabriel «Heart» | R | 90.8 | 0.733 | 59.3 | 1.284 | 0.12 % | 0.12 % |
| stomach | Gabriel «Stomach» | R, dígitos no verificados | 77.9 | 0.900 | 64.8 | 1.232 | 0.15 % | 0.10 % |
| intestine | Gabriel «Small Intestine» | R dudosa: σ a 1 GHz = 2.2 S/m, IT'IS recordado ~3 | 96.5 | 1.655 | 58.9 | 2.218 | 0.12 % | 0.10 % |
| bladder | mezcla 25 % músculo + 75 % grasa | S: elegida para ε′ ≈ 18, σ ≈ 0.3 a 1 GHz | 21.0 | 0.204 | 17.8 | 0.285 | 0.29 % | 0.12 % |
| cartilage | Gabriel «Cartilage» | R, dígitos no verificados | 55.8 | 0.491 | 42.3 | 0.846 | 0.06 % | 0.05 % |
| tendon | = fila «Tendon» de Gabriel (la de la fascia) | S | 53.9 | 0.490 | 45.6 | 0.760 | 0.19 % | 0.09 % |
| disc | = cartílago | S | 55.8 | 0.491 | 42.3 | 0.846 | 0.06 % | 0.05 % |
| vitreous | Debye de agua salina a 37 °C, σ = 1.5 S/m | E, no es la fila de Gabriel | 69.0 | 1.502 | 68.9 | 1.663 | 0.70 % | 0.95 % |
| lens | = tendón | S | 53.9 | 0.490 | 45.6 | 0.760 | 0.19 % | 0.09 % |
| tooth | = hueso cortical | S | 15.3 | 0.064 | 12.4 | 0.156 | 0.16 % | 0.10 % |
| nerve | = sustancia blanca | S | 56.8 | 0.324 | 38.6 | 0.622 | 0.13 % | 0.11 % |
| red_marrow | 65 % médula amarilla + 35 % músculo | S | 27.2 | 0.260 | 22.7 | 0.367 | 0.30 % | 0.13 % |
| fat_visceral | = grasa | S | 6.1 | 0.036 | 5.4 | 0.054 | 0.25 % | 0.08 % |

Ajuste de Debye (`materials/dispersive.py`) en 0.1-10 GHz: 6 polos comunes, error máximo de todos los tejidos 0.95 % (tolerancia 1 %). Los polos se siguen optimizando con los 13 tejidos originales (`LEGACY_TISSUES`) y los nuevos se ajustan después con esos polos (sólo cambian amplitudes), de modo que el ajuste de los originales es idéntico al anterior (test de no regresión); el número de polos se elige para que todos, originales y nuevos, cumplan la tolerancia.

Referencias a 1 GHz que usan los tests (recordadas, no verificadas): materia gris 52.3 / 0.985, blanca 38.6 / 0.62, LCR 68.4 / 2.45, corazón 59.3 / 1.28, pulmón inflado 21.8 / 0.47, hígado 46.4 / 0.90, cartílago 42.3 / 0.85, tendón 45.6 / 0.76 (este último está citado en `dielectric.py`). Las comparaciones a 100 MHz son de regresión.

## Rayos X (`materials/xray.py`)

Composición elemental (% de masa) y densidad de ICRU 44 / ICRP 89 / Woodard & White (1986), para la descomposición agua + hueso existente. Fiab.: R = recordada de ICRU 44 (±0.5 % en H, C; ±2 % densidad), E = estimada.

| Tejido | ρ (g/cm³) | Composición (% masa) | Fiab. | μ/ρ 60 keV (cm²/g) | μ/ρ 100 keV (cm²/g) |
|---|---|---|---|---|---|
| lung | 0.26 | H 10.3, C 10.5, N 3.1, O 74.9, Na 0.2, P 0.2, S 0.3, Cl 0.3, K 0.2 | R | 0.2051 | 0.1695 |
| brain_grey | 1.04 | H 10.7, C 9.5, N 1.8, O 77.1, Na 0.2, P 0.3, S 0.2, Cl 0.3, K 0.3 | R | 0.2062 | 0.1701 |
| brain_white | 1.04 | H 10.6, C 19.4, N 2.5, O 66.1, Na 0.2, P 0.4, S 0.2, Cl 0.3, K 0.3 | R | 0.2044 | 0.1696 |
| csf | 1.007 | H 11.1, O 88.4, Na 0.2, Cl 0.3 | E | 0.2066 | 0.1707 |
| liver | 1.06 | H 10.2, C 13.9, N 3, O 71.6, Na 0.2, P 0.3, S 0.3, Cl 0.2, K 0.3 | R | 0.2046 | 0.1693 |
| kidney | 1.05 | H 10.3, C 13.2, N 3, O 72.4, Na 0.2, P 0.2, S 0.2, Cl 0.2, K 0.2, Ca 0.1 | R | 0.2046 | 0.1694 |
| spleen | 1.06 | H 10.3, C 11.3, N 3.2, O 74.1, Na 0.1, P 0.3, S 0.2, Cl 0.2, K 0.3 | R | 0.2050 | 0.1695 |
| heart | 1.05 | H 10.4, C 13.9, N 2.9, O 71.8, Na 0.1, P 0.2, S 0.2, Cl 0.2, K 0.3 | R | 0.2045 | 0.1695 |
| stomach | 1.04 | H 10.6, C 11.5, N 2.2, O 75.1, Na 0.1, P 0.1, S 0.1, Cl 0.2, K 0.1 | R | 0.2041 | 0.1696 |
| intestine | 1.03 | H 10.6, C 11.5, N 2.2, O 75.1, Na 0.1, P 0.1, S 0.1, Cl 0.2, K 0.1 | R | 0.2041 | 0.1696 |
| bladder | 1.04 | H 10.8, C 3.5, N 1.5, O 83, Na 0.2, P 0.1, S 0.2, Cl 0.3, K 0.2 | R | 0.2068 | 0.1705 |
| cartilage | 1.1 | H 9.6, C 9.9, N 2.2, O 74.4, Na 0.5, P 2.2, S 0.9, Cl 0.3 | R | 0.2084 | 0.1694 |
| tendon | 1.12 | = fascia | S | 0.2015 | 0.1677 |
| disc | 1.1 | = cartílago | S | 0.2084 | 0.1694 |
| vitreous | 1.005 | H 11.1, O 88.4, Na 0.2, Cl 0.3 | E | 0.2066 | 0.1707 |
| lens | 1.07 | H 9.6, C 19.5, N 5.7, O 64.6, Na 0.1, P 0.1, S 0.3, Cl 0.1 | R | 0.2008 | 0.1678 |
| tooth | 2.2 | H 2.5, C 10, N 3.6, O 43, P 12.9, Ca 27.9 | E | 0.3433 | 0.1907 |
| nerve | 1.07 | H 10.6, C 19.4, N 2.5, O 66.1, Na 0.2, P 0.4, S 0.2, Cl 0.3, K 0.3 | E | 0.2044 | 0.1696 |
| red_marrow | 1.03 | H 10.5, C 41.4, N 3.4, O 43.9, Na 0.1, P 0.1, S 0.2, Cl 0.2, K 0.2 | E | 0.1989 | 0.1683 |
| fat_visceral | 0.95 | = grasa | S | 0.1955 | 0.1686 |

El diente se deriva (70 % hidroxiapatita, 20 % colágeno, 10 % agua en masa; ρ = 2.2): no es una composición tabulada. No se pudo comprobar μ/ρ contra NIST para ningún tejido nuevo; el test se limita a exigir que los órganos blandos estén a ≤ 4 % del agua a 100 keV (Compton dominante) y a comprobar órdenes entre tejidos. La tabla NIST/XCOM de «Lung Tissue (ICRU-44)» y «Brain, Grey/White» sería la referencia a usar cuando haya red.

## Óptica (`materials/optical.py`)

Todo de **orden de magnitud** (factor ~2): composición (sangre B, saturación S, agua W, grasa F) y scattering a·(λ/500 nm)^-b representativos tipo Jacques (2013), recordados, no verificados. El índice de refracción n no forma parte del modelo de este módulo (el formato existente no lo tiene), así que no se añadió. μ_a y μ_s′ a 800 nm calculados:

| Tejido | B | S | W | F | a (cm⁻¹) | b | g | μ_a 800 nm (cm⁻¹) | μ_s′ 800 nm (cm⁻¹) |
|---|---|---|---|---|---|---|---|---|---|
| lung | 0.05 | 0.9 | 0.3 | 0 | 40 | 0.5 | 0.9 | 0.472 | 31.6 |
| brain_grey | 0.03 | 0.7 | 0.8 | 0.05 | 25 | 1 | 0.9 | 0.394 | 15.6 |
| brain_white | 0.02 | 0.7 | 0.7 | 0.15 | 60 | 1 | 0.85 | 0.349 | 37.5 |
| csf | 0 | 0.7 | 1 | 0 | 0 | 1 | 0.9 | 0.020 | 0.0 |
| liver | 0.1 | 0.7 | 0.7 | 0.05 | 17 | 1 | 0.9 | 0.691 | 10.6 |
| kidney | 0.15 | 0.7 | 0.78 | 0 | 18 | 1 | 0.9 | 0.907 | 11.2 |
| spleen | 0.2 | 0.7 | 0.75 | 0 | 20 | 1 | 0.9 | 1.120 | 12.5 |
| heart | 0.1 | 0.7 | 0.75 | 0.03 | 15 | 1 | 0.9 | 0.692 | 9.4 |
| stomach | 0.05 | 0.7 | 0.75 | 0 | 15 | 1 | 0.9 | 0.478 | 9.4 |
| intestine | 0.05 | 0.7 | 0.75 | 0 | 15 | 1 | 0.9 | 0.478 | 9.4 |
| bladder | 0.04 | 0.7 | 0.8 | 0 | 16 | 1 | 0.9 | 0.436 | 10.0 |
| cartilage | 0 | 0.7 | 0.7 | 0 | 20 | 1 | 0.9 | 0.263 | 12.5 |
| tendon | 0.01 | 0.7 | 0.65 | 0.02 | 46 | 1.421 | 0.9 | 0.305 | 23.6 |
| disc | 0 | 0.7 | 0.75 | 0 | 20 | 1 | 0.9 | 0.264 | 12.5 |
| vitreous | 0 | 0.7 | 1 | 0 | 0 | 1 | 0.9 | 0.020 | 0.0 |
| lens | 0 | 0.7 | 0.65 | 0 | 0.5 | 1 | 0.95 | 0.013 | 0.3 |
| tooth | 0 | 0.7 | 0.1 | 0 | 60 | 1 | 0.8 | 0.251 | 37.5 |
| nerve | 0.01 | 0.7 | 0.65 | 0.2 | 55 | 1 | 0.85 | 0.306 | 34.4 |
| red_marrow | 0.15 | 0.7 | 0.4 | 0.4 | 22 | 0.8 | 0.9 | 0.901 | 15.1 |
| fat_visceral | 0.01 | 0.8 | 0.15 | 0.8 | 18.4 | 0.672 | 0.9 | 0.299 | 13.4 |

## Resonancia magnética (`materials/mri.py`)

Fuentes en las que se basan (recordadas, no verificadas): Stanisz et al. 2005, de Bazelaire et al. 2004, Gold et al. 2004, Wansapura et al. 1999. R = recordado de esos estudios (±10-20 %), E = estimado (±30 % o peor). T2* sale de T2 y T2′ (∝ 1/B₀).

| Tejido | PD | T1 1.5 T | T1 3 T | T2 1.5 T | T2 3 T | T2* 1.5 T | T2* 3 T | Fiab. |
|---|---|---|---|---|---|---|---|---|
| lung | 0.25 | 1100 | 1200 | 40.0 | 35.0 | 1.9 | 1.0 | E |
| brain_grey | 0.8 | 1100 | 1820 | 95.0 | 99.0 | 28.1 | 16.6 | R |
| brain_white | 0.7 | 780 | 1084 | 72.0 | 69.0 | 25.7 | 15.5 | R |
| csf | 1 | 4000 | 4300 | 2000.0 | 1900.0 | 39.2 | 19.8 | R |
| liver | 0.8 | 586 | 809 | 46.0 | 34.0 | 21.4 | 12.6 | R |
| kidney | 0.85 | 1190 | 1350 | 87.0 | 76.0 | 27.4 | 15.8 | R, T2 estimado |
| spleen | 0.85 | 1057 | 1328 | 79.0 | 61.0 | 26.6 | 15.1 | R |
| heart | 0.8 | 1030 | 1470 | 45.0 | 46.0 | 21.2 | 13.9 | R |
| stomach | 0.8 | 1100 | 1400 | 45.0 | 40.0 | 21.2 | 13.3 | E |
| intestine | 0.8 | 900 | 1250 | 60.0 | 50.0 | 24.0 | 14.3 | E |
| bladder | 0.85 | 1000 | 1300 | 80.0 | 60.0 | 26.7 | 15.0 | E |
| cartilage | 0.75 | 1060 | 1240 | 42.0 | 27.0 | 20.5 | 11.5 | R |
| tendon | 0.6 | 600 | 690 | 7.0 | 5.0 | 2.9 | 1.7 | E |
| disc | 0.85 | 1000 | 1250 | 85.0 | 75.0 | 27.2 | 15.8 | E |
| vitreous | 0.98 | 3900 | 4000 | 1000.0 | 900.0 | 38.5 | 19.6 | E |
| lens | 0.7 | 800 | 1000 | 35.0 | 30.0 | 18.7 | 12.0 | E |
| tooth | 0.1 | 200 | 250 | 0.4 | 0.3 | 0.2 | 0.1 | E |
| nerve | 0.7 | 800 | 1000 | 70.0 | 60.0 | 25.5 | 15.0 | E |
| red_marrow | 0.7 | 550 | 600 | 50.0 | 45.0 | 8.3 | 4.5 | E |
| fat_visceral | 0.9 | 343 | 382 | 58.0 | 68.0 | 23.7 | 15.5 | R |

También se añadieron la susceptibilidad (agua+lípido; pulmón ≈ 25 % tejido + 75 % aire; diente como cortical), la fracción grasa (`fat_visceral` 0.95, `red_marrow` 0.4, estimadas) y los tejidos acuosos a la lista que usa `mri.spatial` para fijar la frecuencia central.

## Propiedades térmicas

El formato actual de `wavesim/materials/` no tiene propiedades térmicas, así que no se añadieron.

## Cambios en código existente

- `materials/tissues.py`: 20 claves nuevas **al final** (no cambian los índices de los 13 anteriores).
- `materials/dispersive.py`: `LEGACY_TISSUES` y la elección de polos (ver arriba); sin cambios para los 13 originales.
- `ultrasound/medium.py` (`SCATTER_STRENGTH`) y `mri/spatial.py` (`_WATER_TISSUES`): entradas nuevas, necesarias porque la cobertura de tablas se comprueba en `tests/test_materials.py`.

## Tests

`tests/test_materials_body.py` (240 casos, ~8 s): cobertura de todas las tablas, rangos físicos, Cole-Cole a 1 GHz y regresión a 100 MHz, error de Debye < 1 %, no regresión del ajuste de los 13 tejidos originales, rayos X, óptica, RM, y solver elástico 2D (con atenuación) y Maxwell 2D con cada tejido nuevo (incluido el pulmón) sin NaN y sin crecimiento.


## Verificación frente a fuentes

Segunda sesión, con red limitada. **Hosts bloqueados** (no resolvían, probados): `itis.swiss`, `niremf.ifac.cnr.it`, `physics.nist.gov`, `pmc.ncbi.nlm.nih.gov`/PubMed, `apps.dtic.mil`, `www.fcc.gov`, `omlc.org`, `mri-q.com`, `mriquestions.com`, `arxiv.org`, `dash.harvard.edu`, `journals.plos.org`. Accesibles: `raw.githubusercontent.com` / API de GitHub y la herramienta de búsqueda web (sólo fragmentos). Por tanto **ninguna fuente primaria se leyó directamente**; se usaron copias fieles en GitHub y fragmentos de búsqueda. Cada fila indica la fuente real consultada. Estados: **C** = confirmado (diferencia < ~5 % o redondeo), **X** = corregido, **N** = no confirmado (se deja marcado), **S** = sustituto/estimación sin fila publicada.

Fuentes usadas:

- **[G]** Gabriel, Lau & Gabriel 1996: parámetros de 4 Cole-Cole del apéndice C de IFAC-CNR (`niremf.ifac.cnr.it/docs/DIELECTRIC/AppendixC.html`), leídos en la copia `fsmMLK/openSAHE`, `forwardProblem/electricalProperties_tissues.csv` (cabecera: «source: niremf.ifac.cnr.it/…/AppendixC.html#C14»). Se recalcularon ε' y σ a 100 MHz y 1 GHz con la misma fórmula y se compararon con el código (script puntual, no versionado).
- **[P]** ICRP 89 (2002) / ICRP 110 (2009), composición y densidad de los fantomas adultos, en la copia `PenRed/PenRed`, `src/kernel/dataBases/compositions/{source/ICRP_AM.cpp, includes/ICRP_AM.hh}`.
- **[D]** `dcmri/dcmri`, `src/dcmri/lib.py` (`T1()`, tabla de T1 de Stanisz 2005 y otros).
- **[W]** fragmentos de búsqueda web: Stanisz 2005 (MRM 54:507, doi:10.1002/mrm.20605) y de Bazelaire 2004 (Radiology 230:652, doi:10.1148/radiol.2303021331) vía PubMed/arXiv 2306.02011 y la tabla de revisión PMC3958261; acústica: tablas secundarias (PMC4521448 tabla 3, PMC3233242 tabla 3).
- **[J]** Jacques 2013 (PMB 58:R37), tabla 2 (medias por grupo; a', f_Ray, b_Mie) vía `Nard248/spectral-select`, `tissue_optics.py` (copia de `table2_JacquesPMB2013.csv`).

### Dieléctrica ([G], 1 GHz; ε' / σ en S/m; diferencia = código antes → fuente)

Todas las filas de Gabriel con parámetros propios coinciden con la fuente a 100 MHz y 1 GHz (< 0.05 %, redondeo) salvo las indicadas. Un test (`test_gabriel_a_1ghz`) fija ahora ε' y σ de 18 tejidos al 1 % frente a estos valores.

| Tejido | Valor antes (ε' / σ) | Fuente [G] | Dif. | Estado |
|---|---|---|---|---|
| brain_grey | 52.3 / 0.985 | 52.3 / 0.985 | 0 | C |
| brain_white | 38.6 / 0.622 | 38.6 / 0.622 | 0 | C |
| csf | 68.4 / 2.455 | 68.4 / 2.455 | 0 | C |
| liver | 46.4 / 0.897 | 46.4 / 0.897 | 0 | C |
| kidney | 57.9 / 1.450 | 57.9 / 1.450 | 0 | C (quita «no verificado») |
| spleen | 56.6 / 1.323 | 56.6 / 1.323 | 0 | C (quita «no verificado») |
| heart | 59.3 / 1.284 | 59.3 / 1.284 | 0 | C |
| lung | 21.8 / 0.474 | 21.8 / 0.474 | 0 | C |
| stomach | 64.8 / 1.232 | 64.8 / 1.232 | 0 | C (quita «no verificado») |
| intestine | 58.9 / 2.218 | 58.9 / 2.218 | 0 | C: σ = 2.2 S/m es correcto, lo «recordado ~3» era falso |
| cartilage | 42.3 / 0.846 | 42.3 / 0.829 | σ +2 % (+3.5 % a 100 MHz) | **X**: polo 4 pasa de (1e7, 2.274 ms) a (4e7, 15.915 ms) |
| vitreous | 68.9 / 1.663 (Debye propio) | 68.9 / 1.667 | −0.2 % | **X**: usa la fila de Gabriel (con 2.º polo); era «E» |
| tendon | 45.6 / 0.760 | 45.6 / 0.760 (fila Tendon) | 0 | C (=fascia) |
| disc | = cartílago | — | — | S (hereda la corrección del cartílago) |
| bladder | 17.8 / 0.285 (mezcla 25 % músculo + 75 % grasa) | 18.9 / 0.397 | −6 % / −28 % | **X**: fila «Bladder» |
| lens | 45.6 / 0.760 (=tendón) | 46.4 / 0.824 (Lens Cortex) | −2 % / −8 % | **X**: fila «Lens Cortex» (el núcleo no se usa) |
| nerve | 38.6 / 0.622 (=sust. blanca) | 32.3 / 0.600 | **+20 %** / +4 % | **X**: fila «Nerve» |
| red_marrow | 22.7 / 0.367 (65 % méd. amarilla + 35 % músculo) | 11.2 / 0.239 («Bone Marrow (Infiltrated)») | **+103 %** / +54 % | **X**: fila infiltrada. Dudosa como «roja»: Gabriel no tiene fila de médula roja; la infiltrada es la única publicada |
| tooth | = cortical | — | — | S (Gabriel no tiene diente) |
| fat_visceral | = grasa | — | — | S |

Tras el cambio, ajuste de Debye 0.1-10 GHz: error máximo de todos los tejidos 0.85 % (< 1 %); vítreo 0.62/0.85 %, vejiga 0.03/0.06 %, cristalino 0.15/0.10 %, nervio 0.12/0.11 %, médula roja 0.17/0.14 %. Valores nuevos a 100 MHz y 1 GHz: vejiga 22.7 / 0.294 y 18.9 / 0.397, cristalino 55.1 / 0.600 y 46.4 / 0.824, nervio 47.3 / 0.338 y 32.3 / 0.600, médula roja 14.3 / 0.159 y 11.2 / 0.239, cartílago σ 0.475 y 0.829. **Límite**: [G] es una copia de la tabla de IFAC, no la tabla impresa; la coincidencia exacta con los valores recordados antes (a 3-4 cifras en 14 tejidos) hace improbable un error de transcripción en la copia.

### Rayos X ([P]; % de masa; ρ en g/cm³)

[P] da ICRP 89/110, no ICRU 44; las dos fuentes difieren hasta ±0.7 puntos en C y O. Se adoptó [P] allí donde existe fila (fuente leída, no recordada).

| Tejido | Antes | [P] | Dif. | Estado |
|---|---|---|---|---|
| liver | C 13.9, O 71.6, N 3.0, P 0.3 | C 13.2, O 72.3, N 3.1, P 0.2; ρ 1.06 | C −5 % | **X** (ρ C) |
| kidney | C 13.2, O 72.4; ρ 1.05 | C 12.6, O 72.9; ρ 1.053 | C −5 % | **X** |
| spleen | C 11.3, O 74.1, P 0.3 | C 11.2, O 74.3, P 0.2; ρ 1.06 | < 1 % | **X** (afinado) |
| heart | C 13.9, O 71.8 | C 13.5, O 72.2; ρ 1.051 | C −3 % | **X** (afinado) |
| stomach, intestine | C 11.5, N 2.2, O 75.1 | C 11.4, N 2.5, O 75.0 (pared; idénticas) | N +14 % | **X** (afinado); ρ no hallada: 1.04/1.03 N |
| bladder | H 10.8, C 3.5, N 1.5, O 83.0 | H 10.5, C 9.6, N 2.6, O 76.1; ρ 1.04 | **C ×2.7** | **X**: C estaba mal |
| cartilage | H 9.6, C 9.9, N 2.2, O 74.4, P 2.2, S 0.9; ρ 1.10 | idénticos; ρ 1.099 | 0 | C |
| disc | = cartílago | = «Cartilage_discs» (idéntico) | 0 | C |
| lens | H 9.6, C 19.5, N 5.7, O 64.6; ρ 1.07 | idénticos; ρ 1.06 | ρ −1 % | C |
| tooth | derivada: H 2.5, C 10, N 3.6, O 43, P 12.9, Ca 27.9; ρ 2.2 | H 2.3, C 9.5, N 2.9, O 42.6, Mg 0.7, P 13.5, Ca 28.5; ρ 2.688 | ρ **+22 %** | **X** (era «E») |
| nerve | = sust. blanca (C 19.4, O 66.1); ρ 1.07 | médula espinal: C 25.1, O 60.7, N 2.7; ρ 1.031 | C +29 % | **X** composición; se mantiene ρ 1.07 (nervio periférico, mielina) |
| brain_grey / brain_white | ICRU 44 recordado | [P] sólo da «Brain» medio: C 14.3, O 71.3, ρ 1.041 | media de gris (C 9.5) y blanca (C 19.4) = 14.5 ✓, ρ 1.04 ✓ | C (consistencia con la media; filas por separado N) |
| lung | ICRU 44 inflado ρ 0.26 | [P] pulmón con aire ρ 0.415 (ICRP 89, otra definición, incluye sangre) | — | N (0.26 sin fuente; ρ varía ±30 % con insuflación) |
| csf, vitreous | agua + 0.9 % de sal (est.) | no hay fila | — | S |
| red_marrow | ICRU 44 recordado (C 41.4, O 43.9) | no hay fila equivalente en [P] | — | N |
| fat_visceral | = grasa | — | — | S |

μ/ρ (cm²/g) tras el cambio a 60 / 100 keV: liver 0.2046 / 0.1693, kidney 0.2047 / 0.1694, spleen 0.2048 / 0.1694, heart 0.2046 / 0.1695, stomach e intestine 0.2040 / 0.1695, bladder 0.2057 / 0.1698, tooth 0.3474 / 0.1913, nerve 0.2024 / 0.1691 (cambios < 1 %, salvo el diente +1.2 % a 60 keV con ρ +22 %). **μ/ρ no se verificó contra NIST** (host bloqueado; la tabla de abajo de la sección anterior sigue sin comparar). Test: `test_composicion_icrp110`.

### Resonancia magnética (T1, T2 en ms; [D], [W])

| Tejido | Antes (T1 1.5 / 3 T; T2 1.5 / 3 T) | Fuente | Dif. | Estado |
|---|---|---|---|---|
| brain_white | 780 / 1084; 72 / 69 | Stanisz: T1 884 / 1084 [D]; T2 3 T 69 [W] | T1 1.5 T **−12 %** | **X** 884; resto C |
| brain_grey | 1100 / 1820; 95 / 99 | T1 1124 / 1820 [D]; T2 3 T 99 [W] | −2 % | C |
| csf | 4000 / 4300; 2000 / 1900 | Gach 2008: T1 4200, T2 1990 [D] | −5 % T1 | N (borderline, igual T1 a ambos campos en la fuente; se deja) |
| liver | 586 / 809; 46 / 34 | de Bazelaire 586±39, 809±71; 46±6, 34±4 [W] | 0 | C |
| spleen | 1057 / 1328; 79 / 61 | 1057±42, 1328±31; 79±15, 61±9 [W] | 0 | C |
| kidney | 1190 / 1350; 87 / 76 | 3 T: corteza 1142, médula 1545 (media 1344), T2 corteza 76 [W]; 1.5 T no hallado | 3 T < 1 % | C a 3 T; 1.5 T y T2 1.5 T N (marca «est.» queda) |
| heart | 1030 / 1470; 45 / 46 | Stanisz: 1030 / 1471 [D]; T2 40 / 47 [W] | T2 1.5 T +12 % | **X** T2 = 40 / 47; T1 C |
| cartilage | 1060 / 1240; 42 / 27 | Stanisz: T1 1024 / 1168 [D]; T2 1.5 T 42, 3 T: fuentes en conflicto (27 vs 43 [W]) | T1 3 T **+6 %** | **X** T1 = 1024 / 1168; T2 N |
| nerve | 800 / 1000; 70 / 60 | Stanisz n. óptico 815 / 1083, médula espinal 745 / 993 [D]; T2 3 T 78 [W] | T2 3 T **−23 %** | T1 C; **X** T2 3 T = 78; T2 1.5 T N |
| lung, stomach, intestine, bladder, tendon, disc, vitreous, lens, tooth, red_marrow | estimados | sin fuente accesible | — | N («est.» queda) |
| fat_visceral | 343 / 382; 58 / 68 | sin fuente accesible | — | N |

Cambios aplicados en `materials/mri.py`; test `test_mri_stanisz_bazelaire` (3 %).

### Óptica ([J], a 800 nm; μs' en cm⁻¹)

[J] sólo da medias por grupo (μs' = a'[f_Ray(λ/500)⁻⁴ + (1−f_Ray)(λ/500)^−b_Mie]), no por órgano; μs'(800 nm) de cada media: cerebro 12.6, otros tejidos blandos 10.1, fibrosos 13.2, grasos 13.4, hueso 12.9.

| Tejido | Código | [J] | Dif. | Estado |
|---|---|---|---|---|
| liver, kidney, spleen, heart, stomach, intestine, bladder (blandos) | 10.6, 11.2, 12.5, 9.4, 9.4, 9.4, 10.0 | 10.1 (media de 18 estudios) | −7 %…+24 % | C como orden de magnitud (media de grupo, no por órgano) |
| brain_grey / brain_white | 15.6 / 37.5 | cerebro 12.6 (media, 8 estudios) | media código 26.6: **×2.1** | N (sin separar gris/blanca; blanca > gris es cualitativamente correcto) |
| tendon | 23.6 (a = 46, b = 1.421, de la piel) | fibrosos 13.2 | **+79 %** | **X**: a = 29.2, b = 1.69 (ajuste a la media, 13.2 a 800 nm) |
| fat_visceral | 13.4 | grasos 13.4 | 0 | C |
| tooth | 37.5 | hueso 12.9 | ×2.9 | N (dentina no está en [J]; la media de hueso no aplica) |
| lung, cartilage, disc, nerve, red_marrow, lens, csf, vitreous | — | sin fila | — | N |
| μ_a (todos), g | composición (B, S, W, F) | sin acceso a [J] tabla 1 | — | N |

### Acústica (ρ, c, α; Duck 1990 / IT'IS v4.1)

`itis.swiss` está bloqueado: **ningún valor se pudo contrastar con IT'IS ni con Duck 1990**. Sólo fragmentos de tablas secundarias (PMC4521448/PMC3233242, apuntes de Stanford rad225): cerebro 1560 m/s, 1040 kg/m³, Z 1.62 MRayl (código gris: 1560, 1045, 1.63 → ✓); riñón 1560, 1040 (código 1558, 1050 ✓); bazo 1566 (código 1567 ✓); hígado 1570, Z 1.62 (código 1595, 1.72: +1.6 % en c, +6 % en Z, dentro del rango publicado 1555-1635 m/s); corazón sólo rango 1526-1623 m/s (código 1576 dentro); atenuación hígado 0.45 dB/(cm·MHz) (código 0.5, +11 %, mismo orden). Estado de todo el bloque: **N** (coherente con fuentes secundarias a ±5 %, no verificado contra la primaria; se mantienen las marcas R/E/S). No se cambió ningún valor acústico.

Revisión de dic. 2026 (PubMed, PMC y arXiv accesibles; IT'IS y editoriales, no): los tejidos de la extremidad
(piel, grasa, músculo, sangre, coágulo, médula, cortical, trabecular, cartílago) caen dentro de los intervalos publicados;
la cortical isótropa (3500 m/s) es un 6-9 % más rápida que la velocidad radial medida (3022-3374 m/s ex vivo, 3200 in vivo)
y la anisótropa la reproduce. Tabla, fuentes y estado en [verificacion_valores.md](verificacion_valores.md). Los órganos
del cuerpo entero no se revisaron.

### Resumen de la verificación

- Confirmados: dieléctrica 14 tejidos con fila de Gabriel + 4 sustitutos coherentes; rayos X 11; RM 8 (cerebro, hígado, bazo, corazón T1, riñón 3 T, nervio T1, cartílago); óptica 8 (como orden de magnitud).
- Corregidos: dieléctrica 6 (cartílago, vítreo, vejiga, cristalino, nervio, médula roja); rayos X 9 composiciones (vejiga, diente, nervio los mayores); RM 4 (T1 sust. blanca, T1 cartílago, T2 corazón, T2 nervio); óptica 1 (tendón).
- Sin confirmar: toda la acústica, μ/ρ vs NIST, RM estimada («est.»), óptica por órgano, pulmón y médula roja en rayos X.
