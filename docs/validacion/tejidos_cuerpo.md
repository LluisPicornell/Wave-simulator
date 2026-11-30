# Tejidos del cuerpo entero

Ampliación de `wavesim/materials/` con 20 tejidos para el atlas anatómico: `lung`, `brain_grey`, `brain_white`, `csf`, `liver`, `kidney`, `spleen`, `heart`, `stomach`, `intestine`, `bladder`, `cartilage`, `tendon`, `disc`, `vitreous`, `lens`, `tooth`, `nerve`, `red_marrow`, `fat_visceral`.

## Cómo leer este documento (importante)

La sesión que añadió estos tejidos **no tenía acceso de red** salvo a PyPI: ni la tabla de Gabriel (1996), ni IT'IS, ni NIST/ICRU, ni PubMed eran accesibles (los hosts no resolvían). Los valores se escribieron **de memoria** a partir de las fuentes que se citan. Por eso:

- **Ninguna cifra de este documento está verificada contra la fuente primaria.** Se indican las fuentes en las que se basa cada bloque, no que se hayan comprobado.
- Los tests comparan los parámetros de Gabriel con los ε' y σ a 1 GHz que se recordaban de IT'IS/FCC: es una comprobación de **coherencia interna** (detecta un dígito mal copiado en un parámetro), no una validación independiente. No se pudo comprobar μ/ρ de NIST de ningún tejido nuevo.
- Columnas de fiabilidad: **R** = fila recordada de la tabla/base (±3-5 % en lo físico, ±50 % la atenuación acústica), **E** = estimación por analogía con otro tejido (factor ~2), **S** = sustituto (otro tejido o mezcla, ver abajo).
- Sigue pendiente contrastar todo con las fuentes (Gabriel 1996 AL/OE-TR-1996-0004, IT'IS v4.1 Hasgall et al. 2022, Duck 1990, ICRU 44/46/61, ICRP 89, Stanisz 2005, de Bazelaire 2004, Gold 2004, Jacques 2013).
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

