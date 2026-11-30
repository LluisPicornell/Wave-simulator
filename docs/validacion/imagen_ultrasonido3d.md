# Imagen de ultrasonido 3D: M-PML, sondas 3D, DAS 3D y tibia tubular

Código: `wavesim/ultrasound/{elastic3d,_numba_kernels3d}.py` (M-PML),
`transducer3d.py` (sondas), `beamforming3d.py` (DAS 3D), `scan3d.py`
(`simulate_scan_3d`, `simulate_bmode_3d`), `fmc3d.py` (FMC 3D),
`quality.py` (medios de prueba 3D). Tests rápidos:
`tests/test_ultrasound3d_imaging.py` (9 tests, ~12 s con Numba y 1 hilo).
Benchmark: `benchmarks/ultrasound3d_imaging.py` (partes `estabilidad`,
`reflexion`, `psf`, `matricial`, `extrusion`, `aplicacion`; cabecera de uso).
Todo medido con Numba, float32, en una máquina de 4 núcleos compartida.

## Qué se añadió

- **M-PML 3D** (`elastic3d.MPML3D`): cada derivada se amortigua también en las
  capas de los otros dos ejes con `p·d`, `d = d_propio + p (d_otro1 + d_otro2)`,
  con el `alpha` propio dentro de su capa y la suma de los ajenos fuera.
  `ElasticSolver3D(pml_ratio=None)` la activa con `p = 0.5` (`PML_RATIO` del
  2D) sólo si `_layer_crosses_pml_3d` encuentra, en alguna de las seis capas,
  una línea que entra en el sólido después de su primera celda y sale antes de
  la última (placa o pared de tubo entre fluidos); si no, la CPML clásica,
  idéntica bit a bit (test). `psi` y los coeficientes se guardan en la unión de
  las capas: filas enteras donde la fila corta una capa de z o de y, y sólo los
  tramos de x en el resto. Los kernels Numba reciben el mismo tipo de tupla para
  las dos capas. Con un medio extruido sin capa en y los coeficientes son los del
  2D: el 3D reproduce el 2D con M-PML (`test_elastic3d.py`, parametrizado).
- **Sondas** (`transducer3d.py`): `LinearArray3D` (los elementos de un
  `LinearArray` 2D con altura en elevación y lente de focal fija) y
  `MatrixArray` (N×M elementos). Pulso, `ElementResponse`, filtro de recepción
  y normalización son los de `LinearArray`: cada celda del elemento es una
  fuente de presión `amplitude·pulso` y el receptor promedia la presión sobre
  sus celdas. La lente se modela con sus retardos geométricos de lente delgada:
  la fila a la altura `y` emite con `(F − √(F² + y²))/c` respecto al centro
  (bordes antes; el centro sale `tx_offset` tarde) y en recepción se adelanta
  lo mismo antes de promediar las filas (`element_rf`, retardo fraccionario).
  Sin refracción ni atenuación de una lente real.
- **Imagen** (`beamforming3d.py`, `scan3d.py`): emisiones `Transmit3D` de onda
  plana con azimut y elevación (dirección `(sin a cos e, sin e, cos a cos e)`),
  focalizada (foco 3D, línea a línea) y de un elemento (STA); `das_3d` en
  puntos cualesquiera (volumen, plano B de azimut, plano de elevación,
  C-scan) con apertura dinámica F# (en x, y también en y en la matricial),
  factor de coherencia de Mallart-Fink; envolvente, TGC y compresión
  logarítmica (`BModeVolume.db`, `BModeVolume.plane`). `simulate_scan_3d` /
  `simulate_bmode_3d` son los equivalentes de `simulate_scan` /
  `simulate_bmode`: mismo borrado del pulso, misma duración, mismo TGC y
  mismos ejes.
- **FMC 3D** (`fmc3d.py`): `acquire_fmc_3d` (una simulación por emisor),
  `blank_direct_3d`, `sta_image_3d` (STA de cualquier subconjunto, con CF);
  `fmc.synthesize_rf` sirve tal cual para sintetizar emisiones simultáneas.
- Pequeños añadidos: `elastic3d.extrude_medium`, `quality.water_medium_3d` y
  `point_scatterer_medium_3d`, y `cfl` opcional en `scan.simulate_scan` (por
  defecto 0.9, el de siempre) para comparar 2D y 3D con el mismo `dt`.

## 1. M-PML 3D

**Estabilidad** (`--parte estabilidad --pasos 40000`): tubo pequeño de
`leg_segment` con fractura incompleta (malla 27×33×33, dx 0.3 mm, 1 MHz, CPML
de 6 celdas), **sin atenuación**, fuente puntual en el tejido; rms de la
velocidad cada 500 pasos.

| cortical | capa | p | rms(v) máx | paso 5000 | final (40 000) | final / mín. tardío | 2.ª mitad: final / inicio |
|---|---|---|---|---|---|---|---|
| isótropa | CPML clásica | 0 | 1.9e-11 | 3.9e-13 | 2.3e-12 | 5.8 (crece) | 3.2 |
| isótropa | automática | 0.5 | 8.7e-12 | 1.3e-13 | 4.2e-14 | 1 | 0.66 (decae) |
| isótropa | hueso acortado (`bone_length`) | 0 | 5.3e-11 | 1.4e-12 | 4.8e-14 | 1.3 | 0.73 |
| anisótropa | CPML clásica | 0 | 2.8e-3 | 9.5e-13 | 2.8e-3 | **2.9·10⁹** | 5.1·10⁴ |
| anisótropa | automática | 0.5 | 1.2e-11 | 2.4e-13 | 3.4e-14 | 1 | 0.63 (decae) |
| anisótropa | hueso acortado | 0 | 5.9e-11 | 3.1e-12 | 2.0e-13 | 1.4 | 0.37 |

La cortical anisótropa que entra en la capa, inestable con la CPML clásica
(×3·10⁹ en 40 000 pasos), decae con la M-PML automática, igual que la
isótropa (que con la clásica crecía despacio, ×5.8). Ya no hace falta
`bone_length`. Coste del tubo: 141-177 s frente a 90-107 s con la clásica
(en una malla tan pequeña casi todo es capa). Test rápido: placa de cortical
de 1.5 mm en agua que cruza las capas en x (la de `test_estabilidad.py`,
extruida en y): con la clásica ×4 cada 250 pasos, con la M-PML decae.

**Reflexión de la capa** (`--parte reflexion`): fuente puntual en el centro de
un cubo de 30 celdas interiores más 10 de capa, comparado con un dominio 3×
(agua) o 4× (cortical) mayor; error máximo en la banda de 10 celdas junto a la
capa (incluye aristas y esquinas) relativo al máximo de la referencia, 10 ppw.
La misma medida con el solver 2D (cuadrado, mismo dt) en la fila de debajo:

| medio | CPML (p = 0) | p = 0.2 | p = 0.5 |
|---|---|---|---|
| agua, presión, 3D | −76.5 dB | −41.6 dB | −33.7 dB |
| agua, presión, 2D (misma medida) | −72.3 dB | −44.6 dB | −35.9 dB |
| cortical, fuerza z, 3D | −70.8 dB | −34.2 dB | −27.9 dB |
| cortical, fuerza z, 2D (misma medida) | −66.2 dB | −32.4 dB | −25.9 dB |

El 3D refleja lo mismo que el 2D (±2-4 dB). Ojo: con esta medida (máximo en
toda la banda, esquinas incluidas, desde una fuente puntual cercana) el 2D da
−36 dB en agua con p = 0.5, no los −53 dB de `estabilidad.md`, que usa otra
geometría de medida; las cifras sólo son comparables dentro de la misma
tabla. Por eso la M-PML sólo se activa cuando hay una capa sólida en la CPML.

**Sin cambio por defecto**: en agua (ninguna capa sólida) la elección
automática da la CPML clásica y el campo es idéntico bit a bit al de
`pml_ratio=0` (test). Los 22 tests previos de `test_elastic3d.py` pasan; el
de extrusión se parametriza: 3D y 2D con la CPML clásica y 3D y 2D con la
M-PML automática coinciden a 1e-4 de tolerancia (tibia con fractura).

**Coste en memoria**: con la M-PML la capa guarda `psi`, `a` y `b` (float32)
en la unión de las capas para las 18 derivadas: 54 B/celda en la malla de la
tibia (192×137×275, CPML de 10), frente a ~10-15 B/celda de la clásica.

## 2. Sonda lineal con lente: PSF en agua (`--parte psf`)

Agua, 1.5 MHz (λ = 1 mm), dx = λ/10, malla 166×140×236 (5.48 Mceldas), sonda
de 24 elementos a λ/2 (12 mm) con altura 6 mm; lente con focal 15 mm o sin
lente; onda plana a 0°, recepción Hann con F# = 1. Dispersores de una celda
(densidad ×4) a 15 mm de la sonda, en x = −4, 0, 4 mm; una segunda
simulación los desplaza a y = 0.8, 1.6, 2.4 mm. Además se registra el campo
de ida en el plano x = 0.

| lente | FWHM lateral (mm) | teoría (mm) | error | FWHM axial (mm) | teoría h∗h / con f² (mm) | error de profundidad |
|---|---|---|---|---|---|---|
| sí | 1.93 | 2.14 | −9 % | 0.868 | 0.736 / 0.777 | −0.08 mm |
| no | 1.98 | 2.14 | −7 % | 0.871 | 0.736 / 0.777 | 0.00 mm |

- **Lateral**: −7 a −9 % frente al diagrama monocromático de la apertura
  dinámica (el 2D daba −6 a −10 %): dentro de ±10 %.
- **Axial**: +12 % sobre el pulso de ida y vuelta con el factor f² del
  dispersor puntual 3D (+18 % sobre h∗h). El 2D daba +9 a +17 % con su
  dispersor (factor f^1.5); en los dos la cadena de imagen no ensancha el
  pulso (en 2D, con una interfaz, +1.9 %). **El objetivo ≤ 10 % axial no se
  cumple** para el dispersor puntual, como en 2D.

Elevación (espesor de corte) a 15 mm:

| lente | FWHM de ida en y (mm) | FWHM de ida y vuelta (mm) | eco en y = 0.8 / 1.6 / 2.4 mm ÷ eco en y = 0 | predicho por el perfil de ida² |
|---|---|---|---|---|
| sí | 2.81 | 1.96 | 0.60 / 0.14 / 0.03 | 0.62 / 0.16 / 0.02 |
| no | 3.94 | 2.34 | 0.70 / 0.34 / 0.21 | 0.68 / 0.34 / 0.19 |

- Teoría de la lente en su focal (apertura de 60 filas = 6 mm, F#_elev = 2.5,
  monocromática): 3.19 mm de ida (medido 2.81, −12 %) y **1.90 mm de ida y
  vuelta (medido 1.96, +3 %)**.
- El eco de un dispersor desplazado en y cae como el cuadrado del perfil de ida
  (reciprocidad, misma lente en emisión y recepción): 0.60 frente a 0.62 y
  0.14 frente a 0.16.
- Efecto de la lente: con ella el eco en y = 0 sube **+3.5 dB** y el corte se
  estrecha (1.96 frente a 2.34 mm de ida y vuelta a 15 mm; a 2.4 mm del plano
  el eco cae a 0.03 frente a 0.21). Perfil de ida en elevación con lente: 2.05
  / 2.81 / 3.72 mm a 7.5 / 15 / 19 mm (sin lente 5.57 / 3.94 / 4.49 mm). El haz
  más estrecho está antes de la focal geométrica: con número de Fresnel
  h²/(4λF) = 0.6 el foco de una apertura poco enfocada se acerca a la sonda
  (desplazamiento focal; efecto conocido, no un error de los retardos, que el
  test comprueba).
- Coste: 60 s de FDTD por emisión con 1 hilo (agua sin cizalla: ~100
  Mceldas·paso/s), 474 MiB (90 B/celda sin atenuación ni sólido).

## 3. Sonda matricial: PSF volumétrica (`--parte matricial`)

Agua, 1.5 MHz, 16 × 16 elementos a λ/2 (8 × 8 mm), dx = λ/10, malla
136×136×156 (2.89 Mceldas, 254 MiB), dispersor (densidad ×11) en
(0.3, −0.4, 10) mm bajo la sonda, recepción Hann F# 1.5 en x y en y; volumen
de 6 × 6 × 5 mm alrededor del dispersor.

| emisión | emisiones | FWHM x (mm) | FWHM y (mm) | teoría (mm) | FWHM axial (mm) | error de posición (mm) | lóbulo máx. (dB) | CF máx. | FDTD (s) |
|---|---|---|---|---|---|---|---|---|---|
| onda plana (0°, 0°) | 1 | 2.98 | 3.02 | 3.13 / 3.14 | 0.718 | (−0.1, 0.0, −0.1) | −28 | 0.99 | 20 |
| 5 ondas planas (0°, ±6° azimut, ±6° elevación) | 5 | 2.52 | 2.56 | (3.13, sólo recepción) | 0.763 | (0.0, −0.1, −0.1) | −32 | 0.99 | 116 |
| focalizada en el dispersor (F# 2, una línea) | 1 | 1.58 | 1.58 | 2.50 (ida y vuelta) | 0.782 | (−0.1, −0.1, 0.0) | −28 | 0.99 | 24 |
| STA dispersa (FMC de 4 × 4 emisores, 256 receptores) | 16 | 1.98 | 1.98 | — | 0.812 | (0.0, −0.1, 0.0) | −30 | 0.57 | 417 |

- Onda plana: lateral = elevación (2.98 / 3.02 mm) y −5 % frente a la teoría
  (λ·F# con Hann: 3.13 mm). El dispersor se localiza a ≤ 0.1 mm (un píxel) en
  las tres coordenadas.
- La composición en azimut y elevación estrecha el lóbulo en las dos
  direcciones (2.5 mm) y baja los lóbulos de −28 a −32 dB.
- **Focalizada: el ancho medido no es comparable con la teoría.** Con una sola
  emisión el DAS de fuente virtual (`t_ida = t_foco ± |r − foco|/c`) da tiempos
  de ida erróneos fuera del eje cerca del foco y estrecha artificialmente la
  imagen (1.58 frente a 2.50 mm). Un barrido línea a línea (cada punto con su
  línea, `focus_lines`) mediría el haz de emisión; con la matricial sería un
  barrido 2D de líneas (N² emisiones) y no se hizo.
- STA dispersa: un emisor de cada 4 en x y en y (16 emisiones, 7 min con 1
  hilo); CF máximo 0.57 (con 16 emisores la suma por receptor es menos
  coherente).
- Tests: con una matricial 3 × 3 la onda plana con azimut 10° y elevación −8°
  sintetizada de la FMC 3D coincide con la simulada directamente (error
  relativo 5.3e-5; tolerancia 3e-4), la FMC es recíproca (1.0e-5) y STA y DAS
  de ondas planas sintetizadas localizan el dispersor a ≤ 1 píxel (λ/8).

## 4. Igualdad con el 2D (`--parte extrusion` y test)

Tibia 2D con fractura desplazada (`longitudinal_limb`, 2 MHz, dx = λ/8,
132×177; sin speckle, que el 3D extruido no tiene), extruida en 4 celdas en y
sin CPML en y; sonda de 26 elementos sin lente con altura = toda la malla;
ondas planas −8°, 0°, +8°; mismo dt (`cfl = 0.6` en el 2D). La cortical cruza
la CPML en x: la M-PML 0.5 se activa en los dos.

| magnitud | valor |
|---|---|
| máx |Δrf| / máx |rf| | 4.2e-7 |
| máx |Δenvolvente| / máx | 3.6e-7 |
| máx |ΔdB| en píxeles > −40 dB | 5.9e-5 dB |
| tiempo 2D / 3D | 6 / 37 s |

`simulate_bmode_3d` reproduce `simulate_bmode` salvo redondeo float32 (el test
lo comprueba en agua con un hilo dispersor, 2.0e-7).

## 5. Caso de aplicación: tibia de `limb_3d` (`--parte aplicacion`)

`limb_3d("pierna")` (tibia y peroné, cuerpo normal, semilla 0) recortado a
14 (x, eje del hueso) × 10 (y) × 20 (z) mm alrededor del foco (malla
192×137×275 = 7.23 Mceldas, dx = 73 µm, 10 ppw de la S transversal de la
cortical), **2 MHz**, cortical anisótropa, 1 mecanismo de atenuación, CPML de
10 celdas: la tibia cruza las capas en x y la M-PML 0.5 se activa sola (con la
CPML clásica y cortical anisótropa sería inestable, §1). Casos: sana, fractura
desplazada (1 mm, hueco 0.5 mm, completa) y fisura de 0.15 mm (30 % de la
cortical, arco de 120° hacia la sonda, mínimo una celda). Onda plana a 0°.
Sondas: lineal de 26 elementos (λ/2, 10 mm) con altura 6.9 mm y lente
enfocada en la superficie del hueso (8.0 mm), y matricial 17 × 17 (λ/2,
6.5 × 6.5 mm). 2D: el corte y = 0 del mismo fantoma con la sonda lineal 2D
equivalente (`simulate_bmode`). Ninguno tiene speckle (el fantoma 3D es de
capas). Figura: `docs/img/ultrasonido3d.png` (2D, 3D lineal, plano B de la
matricial y C-scan de la matricial a la profundidad del eco del hueso).

| caso | imagen | cambio medio en la ROI (dB) | razón de energía | sombra (dB) | bajo la fractura − sana (dB) |
|---|---|---|---|---|---|
| sana | 2D | — | — | −31.9 | — |
| sana | 3D lineal | — | — | −40.3 | — |
| sana | 3D matricial | — | — | −38.0 | — |
| desplazada | 2D | 14.6 | 0.28 | −20.6 | −0.5 |
| desplazada | 3D lineal | 13.9 | 0.24 | −29.4 | −2.6 |
| desplazada | 3D matricial | 13.0 | 0.20 | −31.1 | −2.1 |
| fisura | 2D | 4.9 | 0.05 | −31.9 | −2.2 |
| fisura | 3D lineal | 2.9 | 0.01 | −39.9 | −3.4 |
| fisura | 3D matricial | 2.7 | 0.01 | −37.3 | −1.6 |

ROI: fractura + hematoma del corte y = 0 en profundidad aparente, dilatada
4 px. Sombra: media en dB (imagen normalizada a su máximo) en |x| ≤ 5 mm desde
4.5 mm bajo la superficie del hueso (médula) menos la media en ±0.5 mm de la
superficie. «Bajo la fractura»: lo mismo en |x| ≤ 1 mm, fracturada menos sana
con la normalización de la sana.

Lectura:

- **La sombra del hueso es más profunda en 3D**: −40 dB (lineal) y −38 dB
  (matricial) frente a −32 dB en el corte 2D. En 2D la cortical es una placa
  infinita en y y la fuente una línea; el tubo, curvo en y, desvía lo que
  atraviesa la cortical (actúa como lente cilíndrica) y vuelve menos energía
  coherente de la médula. El 2D sobrestima en 6-8 dB lo que se ve bajo el hueso.
- **Fractura desplazada**: igual de visible en 2D y 3D (cambio medio
  13-15 dB en la ROI, razón de energía 0.20-0.28). En 2D el hueco deja pasar
  mucho más (sombra de −32 a −21 dB) que en 3D (−40 a −29 dB lineal, −38 a
  −31 matricial): en 2D la rendija es un plano infinito en y; en 3D es una
  rendija en un tubo. El C-scan de la matricial muestra el escalón como una
  línea a lo largo de y, algo que el 2D no puede dar.
- **Fisura de 0.15 mm**: menos visible en 3D (2.7-2.9 dB, razón de energía
  0.01) que en 2D (4.9 dB, 0.05). Parte es física (en 3D la fisura es un arco
  de 120°, la fuente no es una línea y el corte de la lente promedia ~2 mm en
  y) y parte del montaje (sin speckle ni ruido: «visible» sólo significa que la
  imagen cambia; no hay observador). El C-scan de la matricial no la muestra
  con 50 dB de rango.
- Lineal con lente y matricial dan métricas parecidas en el plano B (≤ 3 dB de
  diferencia); la matricial tiene menos apertura en x (6.5 frente a 10 mm).

Coste por emisión con 2 hilos (máquina compartida con otro proceso): 660-790 s
de FDTD para 3170-3200 pasos (~32 Mceldas·paso/s), solver 1.55 GB (224
B/celda: 130 del solver con 1 mecanismo, 54 de la M-PML, 40 del medio
anisótropo con atenuación), pico del proceso 2.4-3.0 GB (construcción del
medio en float64 y DAS de la matricial). Las 6 simulaciones 3D: 71 min; el 2D
de cada corte, 2 s. A 2.5 MHz la misma caja necesitaría ~3 GB sólo de solver
(~4.5 GB de pico): no cabe en 3 GB. Lo que cabe es 2 MHz en ~1.4 × 1 × 2 cm.

## 6. Memoria y tiempo por celda

| caso | B/celda (solver + medio + capa) | Mceldas·paso/s |
|---|---|---|
| agua, sin atenuación, CPML clásica (PSF lineal, 5.5 Mceldas) | 91 | ~90-100 con 1 hilo |
| agua, matricial (2.9 Mceldas) | 92 | ~110 con 1 hilo |
| tibia, cortical anisótropa, 1 mecanismo, M-PML (7.2 Mceldas) | 224 | ~32 con 2 hilos |

En agua el kernel se salta la cizalla. El DAS 3D tarda segundos en planos y
~1 min en volúmenes de ~10⁵ puntos con 289 elementos.

## Limitaciones y pendientes

- La M-PML refleja más que la CPML (−34 dB en agua y −28 dB en cortical con
  la medida de §1, como el 2D): por eso sólo se usa con sólido en la capa.
- Lente: retardos geométricos de lente delgada, sin refracción, atenuación ni
  reverberaciones; con la lineal la reconstrucción no focaliza en elevación.
- PSF axial del dispersor puntual +12 % sobre la teoría con f² (objetivo
  ≤ 10 % no cumplido, como en 2D). El ancho de la focalizada de una sola
  emisión no mide la resolución de un barrido (§3).
- Fantoma 3D sin speckle: no hay «ruido» de referencia para un CNR como en 2D;
  la visibilidad se mide sólo como cambio de la imagen.
- Sin STA completa de la matricial (256 emisiones, ~1.7 h) ni barrido
  focalizado 2D de líneas; la FMC 3D se validó en una matricial 3 × 3 y con 16
  emisores de la 16 × 16.
- Sin factor de coherencia en la tibia (disponible con
  `simulate_scan_3d(coherence=True)`).
