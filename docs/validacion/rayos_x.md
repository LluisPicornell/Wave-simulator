# Validación de rayos X / TAC

Resultados de `benchmarks/xray_validation.py` (completo: unos 5.5 minutos con Numba y un hilo; las secciones
`hvl` y `fan` tardan unos 20 s). Código: `wavesim/em/xray.py` (espectro, `acquire`, `ct_scan`),
`fanbeam.py` (abanico, FBP, SART), `conebeam.py` (haz cónico, FDK), `xray_phantoms.py` (Shepp-Logan exacto), `xray_scatter.py` y
`_numba_xray.py` (Monte Carlo), `xray_detector.py` (detector, MTF, NPS) y
`materials/xray_processes.py` (secciones eficaces por proceso). Tests rápidos: `tests/test_xray_*.py`.

`ct_scan`, `radiograph` y `acquire` usan por defecto un tubo clínico (`xray.CLINICAL_TUBE`: líneas K y ánodo de
12°); antes era el espectro de Kramers sin más, que da HVL un 13-30 % más bajas que SpekPy. `tube_spectrum()` sin
opciones sigue siendo Kramers. El resto son opciones (`cu_filter_mm`, `geometry`, `short_scan`, `method`, `scatter`,
`scatter_correction`, `detector`).

**Qué no se pudo verificar.** La sesión no tenía acceso a la base NIST (XCOM, tablas de coeficientes) ni a
las páginas de la norma; la lista de abajo dice qué cifras salen de memoria.

- Tablas de Cu y de $\mu_{en}/\rho$ del aire (NIST 126, recordadas) y de W (estimación aproximada, error
  esperado ~10 %): no verificadas. Líneas K del W (energías 59.318, 57.982, 67.245 y 69.067 keV; intensidades
  relativas 1, 0.58, 0.22, 0.08) y borde K 69.525 keV: recordadas del *X-Ray Data Booklet*, no verificadas.
- Las HVL de las calidades RQR sí salen de una búsqueda web (presentación del IAEA que reproduce IEC 61267 y
  TRS-457), pero la edición vigente (IEC 61267:2025/2026) puede haberlas cambiado y no se pudo consultar.
- SpekPy 2.5.4 se instaló con pip y se ejecutó en la sesión (valores reales, no recordados).
- Los valores de SPR de la literatura que aparecen abajo vienen de un snippet de búsqueda y no se pudieron
  contrastar con el artículo original.

## 1. Espectro del tubo

Modelo: Kramers $(E_0-E)/E$ en fotones, con (opcional) las cuatro líneas K, la autoabsorción en el ánodo de
W con una corrección de forma del continuo, y filtración de Al y Cu. Las constantes son un ajuste a 15 espectros de
SpekPy 2.5.4 (50-150 kVp, 1-10 mm Al, 0-1 mm Cu, ánodo de 10-20°); otros 14 se reservaron para comprobarlo
([cruzada_xray](cruzada_xray.md) §2).

- Líneas K: sólo si `kvp > 69.525`. Los fotones de línea por electrón crecen como $(U-1)^{1.764}$, con
  $U = kVp/69.525$, y valen el 2.1 % de los del continuo a 100 kVp. Es una calibración, no un modelo de ionización.
- Ánodo: los fotones de energía $E$ nacen a profundidad uniforme entre 0 y $f\,[R_{KO}(E_0)-R_{KO}(E)]$, con
  $f = 0.342\,(kVp/100)^{-0.657}$ ($R_{KO}$ = alcance de Kanaya-Okayama), y salen con ángulo de despegue
  `anode_angle_deg - takeoff_offset_deg`; `takeoff_offset_deg > 0` reproduce el efecto talón (haz más duro hacia el
  lado del ánodo).
- Forma del continuo: Kramers se multiplica por $1 - 0.865\,u + 0.832\,u^2$, con $u = E/E_0$. Sólo se aplica con
  ánodo, porque se ajustó junto con la autoabsorción.
- HVL: bisección sobre el kerma en aire $\sum w_i E_i (\mu_{en}/\rho)_{aire,i}\,e^{-\mu_{Al,i} t}$.

**Calidades IEC 61267 (RQR).** Se ajusta sólo el espesor total de Al hasta obtener la HVL de la norma (error de
la HVL resultante < 0.1 % por construcción); la validación es si el espesor ajustado es físicamente razonable
para un tubo diagnóstico (2.5-5 mm) y cómo cambia con el modelo:

| calidad | kVp | HVL norma (mm Al) | Al ajustado, Kramers | Al ajustado, ánodo 12° | Al ajustado, líneas K + ánodo 12° |
|---|---|---|---|---|---|
| RQR3 | 50 | 1.78 | 3.20 | 2.59 | 2.59 |
| RQR5 | 70 | 2.58 | 3.65 | 2.85 | 2.85 |
| RQR6 | 80 | 3.01 | 3.93 | 3.03 | 2.96 |
| RQR7 | 90 | 3.48 | 4.25 | 3.25 | 3.09 |
| RQR8 | 100 | 3.97 | 4.58 | 3.48 | 3.22 |
| RQR9 | 120 | 5.00 | 5.21 | 3.94 | 3.53 |
| RQR10 | 150 | 6.57 | 6.03 | 4.52 | 4.06 |

Sin ánodo el modelo necesita más filtración que la real a bajo kV (Kramers sin autofiltración es demasiado
blando) y menos a 150 kV; con ánodo y líneas K los espesores van de 2.6 a 4.1 mm. No se pudo verificar la
filtración total que usa un laboratorio para cada RQR, así que esta tabla no es una validación frente a la
norma más allá de la HVL.

**Frente a SpekPy 2.5.4** (`Spek(kvp, th=12).filter("Al", t)`, HVL1 en mm Al / energía media en keV; entre
paréntesis, error relativo de la HVL; sin filtración inherente). Objetivo orientativo ±5 %:

| kVp | Al (mm) | SpekPy | Kramers | ánodo 12° | líneas K + ánodo 12° |
|---|---|---|---|---|---|
| 50 | 2.5 | 1.750 / 32.2 | 1.528 (-12.7 %) / 31.0 | 1.747 (-0.2 %) / 32.2 | 1.747 (-0.2 %) / 32.2 |
| 70 | 2.5 | 2.397 / 39.4 | 1.996 (-16.7 %) / 37.5 | 2.402 (+0.2 %) / 39.4 | 2.402 (+0.2 %) / 39.4 |
| 80 | 2.5 | 2.734 / 42.9 | 2.199 (-19.6 %) / 40.4 | 2.713 (-0.8 %) / 42.6 | 2.742 (+0.3 %) / 42.9 |
| 100 | 2.5 | 3.458 / 49.1 | 2.584 (-25.3 %) / 45.7 | 3.334 (-3.6 %) / 48.5 | 3.471 (+0.4 %) / 49.3 |
| 120 | 2.5 | 4.219 / 54.4 | 2.964 (-29.7 %) / 50.6 | 3.978 (-5.7 %) / 54.0 | 4.222 (+0.1 %) / 54.6 |
| 120 | 4.0 | 5.305 / 57.1 | 4.201 (-20.8 %) / 54.3 | 5.039 (-5.0 %) / 56.9 | 5.307 (+0.0 %) / 57.2 |

Con líneas K y ánodo la HVL queda a ±0.4 % y la energía media a ±0.4 % en estos seis casos (antes de recalibrar: −6.6 a
+4.3 % y hasta 2.2 %). Tres de los seis entraron en el ajuste; en los 14 casos reservados el error medio de la HVL es del
0.4 % y el máximo del 1.2 %. SpekPy es otro modelo, no una medida: la concordancia es con él.

## 2. Haz en abanico y reconstrucción

Geometría: fuente puntual a `sid` del isocentro, detector a `sdd` de la fuente, curvo equiangular o plano.
Proyector: muestreo bilineal a lo largo del rayo; `fan_back` es su adjunto exacto (test: $\langle Ax,y\rangle =
\langle x,A^Ty\rangle$ a 1e-10). FBP de abanico (ponderación de coseno, rampa con la corrección $(\gamma/\sin\gamma)^2$
en el detector curvo, retroproyección con $1/L^2$), elegida frente al *rebinning* porque no remuestrea los datos y
sirve igual para curvo y plano. Los ángulos son uniformes en 360° o, con `short_scan`, en 180° más el abanico
(`FanGeometry.short_scan_deg`), con los pesos de Parker para los rayos que se miden dos veces.

Rejilla 128x128 de 1.56 mm, sinogramas analíticos exactos de elipses (no se genera con el proyector que reconstruye), RMSE en 1/m dentro del objeto:

| método | RMSE disco | RMSE Shepp-Logan | valor del disco (exacto 20) | cerebro SL (exacto 4) |
|---|---|---|---|---|
| paralelo (360 vistas / 180°) | 0.016 | 0.793 | 19.99 | 3.98 |
| abanico curvo (720 vistas / 360°) | 0.015 | 0.782 | 20.00 | 3.98 |
| abanico curvo (*short scan*, 415 vistas / 207°) | 0.015 | 0.784 | 20.00 | 3.98 |
| abanico plano (720 vistas / 360°) | 0.014 | 0.759 | 20.00 | 3.98 |
| abanico plano (*short scan*, 415 vistas / 207°) | 0.014 | 0.760 | 20.00 | 3.98 |

El abanico iguala al haz paralelo (el RMSE del Shepp-Logan, 0.76-0.79 de 20, está dominado por el
suavizado de los bordes por la ventana y la malla, igual en todos). El *short scan* da la misma imagen con un 42 %
menos de vistas y de dosis; sin los pesos de Parker su RMSE casi se duplica (1.42-1.43).

**SART/OS-SART frente a FBP** (Shepp-Logan, rejilla 64x64, 10 iteraciones, subconjuntos de 5 vistas entrelazadas,
no negatividad; el ruido es gaussiano aditivo con desviación típica relativa al máximo del sinograma; TV con
peso 1e-3):

| ruido | vistas | FBP | OS-SART | OS-SART + TV |
|---|---|---|---|---|
| 0 % | 30 | 1.98 | 1.47 | 1.57 |
| 0 % | 45 | 1.56 | 1.13 | 1.26 |
| 0 % | 60 | 1.39 | 0.95 | 1.02 |
| 0 % | 180 | 1.34 | 1.19 | 0.94 |
| 1.7 % | 30 | 2.03 | 1.51 | 1.59 |
| 1.7 % | 45 | 1.60 | 1.17 | 1.27 |
| 1.7 % | 60 | 1.43 | 1.01 | 1.05 |
| 1.7 % | 180 | 1.36 | 1.24 | 0.95 |

OS-SART gana a FBP con 30-60 vistas en un 25-32 % de RMSE, también con ruido. Con 180 vistas ya no gana
(1.19 frente a 1.34 sin TV; la TV es lo que ayuda ahí). Con pocas vistas la TV de peso 1e-3 empeora un poco la
reconstrucción sin ruido (la TV sirve sobre todo a ruido alto o muchas vistas). Hace falta ajustar el peso
a cada problema; el valor 1e-3 es heurístico. SART de una sola vista por subconjunto con relajación 1 fue peor
que FBP en varios casos (1.65 con 30 vistas y 1.93 con 180), por eso el recomendado es OS-SART con subconjuntos.

## 3. Radiación dispersa

Física en `materials/xray_processes.py` (el módulo documenta el origen de cada magnitud):

- Total: el de `linear_attenuation`. Los tres procesos suman exactamente ese total.
- Compton: Klein-Nishina por la función de dispersión incoherente $S(x,Z)$ de cada átomo, por elementos de la composición
  ICRU-44. Sin ensanchamiento Doppler.
- Rayleigh: $(1+\cos^2\theta)F^2(x,Z)$ con $F$ de orbitales de Slater (analítico, aproximado).
  La tabla de ángulos estaba corrida media celda hacia delante y daba un 10 % de dispersa de más en haces finos; lo
  descubrió la comparación con Geant4 (§6) y las cifras de esta sección ya están corregidas.
- Fotoeléctrico: el resto hasta el total (con suelo del 0.1 %). Sin fluorescencia ni transporte de electrones.

Control del modelo (agua; $\mu/\rho$ en cm²/g, XCOM recordado, no verificado): a 100 keV el modelo da incoherente
0.1629, coherente 0.0054 y fotoeléctrico 0.0025, frente a total 0.1707; el fotoeléctrico residual cae como
E^-3 y la suma Compton+Rayleigh queda por debajo del total en todos los tejidos entre 10 y 200 keV (test). No se
pudo comprobar contra XCOM; el factor de forma hidrogenoide-Slater es aproximado y la fracción coherente puede
errar decenas por ciento (<= ~1 % del total).

Transporte 3D (delta tracking) por el corte extruido sin límite en $y$, fuente colimada a un grosor de corte y
detector de altura igual al haz proyectado. La luz dispersa se registra por elemento: primaria, dispersa
(Compton o sólo Rayleigh) y energía.

**(a) Primaria frente a Beer-Lambert** (cilindro de agua de 18 cm, 100 kVp con 3 mm Al, 2e7 fotones, 11 s con
Numba, 1.8e6 fotones/s). Esperado: Beer-Lambert exacto sobre el mismo mapa de vóxeles (la discretización del cilindro
cambia la cuerda hasta 1.8 cm en algunos rayos respecto al círculo ideal):

| región | contados | esperados | (obs-esp)/sqrt(esp) |
|---|---|---|---|
| centro (21 elementos) | 42467 | 42878 | -1.99 |
| borde interior (20) | 117960 | 117289 | +1.96 |
| fuera del cilindro (20) | 2237446 | 2237281 | +0.11 |

**(b) Distribuciones angulares** (agua, 60 keV, medio tenue para una sola interacción; 3e7 fotones):

| magnitud | Monte Carlo | esperado |
|---|---|---|
| ⟨cos θ⟩ Compton (KN × S) | 0.0573 | 0.0583 (443460 colisiones) |
| ⟨cos θ⟩ Compton, KN libre (sin S) | - | 0.0786 (S la baja un 26 %) |
| energía media cedida (keV) | 5.712 | 5.739 |
| ⟨cos θ⟩ Rayleigh | 0.8938 | 0.8950 |
| Rayleigh / (Rayleigh + Compton) | 0.0736 | 0.0731 |

**(c) Balance** (caso a): fotones, 0 de diferencia; energía, -2.2e-14 relativo (emitida = fotoeléctrico +
electrones Compton + fuera del detector + detectada).

**(d) SPR en el eje** (11 elementos centrales) de cilindros de agua infinitos en $y$; `sid` 1 m, `sdd` 1.5 m; espectro con
líneas K y ánodo 12° con 2.5 mm Al; 1.2e7 fotones por celda; la rejilla antidispersora enfocada acepta
±1.5°:

| kVp | diámetro | corte 1 cm | 1 cm + rejilla | corte 4 cm | 4 cm + rejilla |
|---|---|---|---|---|---|
| 80 | 16 cm | 0.037 | 0.006 | 0.147 | 0.013 |
| 80 | 20 cm | 0.066 | 0.007 | 0.254 | 0.016 |
| 100 | 16 cm | 0.035 | 0.006 | 0.132 | 0.012 |
| 100 | 20 cm | 0.062 | 0.007 | 0.226 | 0.015 |
| 120 | 16 cm | 0.032 | 0.005 | 0.122 | 0.011 |
| 120 | 20 cm | 0.052 | 0.006 | 0.204 | 0.012 |

Losa de agua de campo ancho (infinita en $x$ e $y$, campo de 40 cm en $y$ a 1 m, sin rejilla), 125 kVp:

| espesor | SPR en el eje |
|---|---|
| 10 cm | 0.77 |
| 20 cm | 2.46 |
| 30 cm | 5.24 |

Comparación con la literatura: una búsqueda web devolvió, para un haz cónico abierto de 125 kVp sobre agua de 10, 20 y
30 cm, SPR de 0.94, 3.0 y 7.6 (no se pudo abrir el artículo, así que ni la cita ni el tamaño de campo están
confirmados). Nuestros 0.77, 2.46 y 5.24 son un 18-31 % menores. La comparación que vale es la de Geant4 (§6), con la
misma geometría en los dos programas. Para cortes colimados de TAC no se encontró ningún valor
verificable (un snippet daba SPR 4 y otro 0.59-3.00 con otras definiciones y rejillas, que no son comparables), así que los SPR de
la tabla anterior (0.06 para 20 cm y corte de 1 cm a 100 kVp) son sólo lo obtenido. Tendencia: el SPR baja
ligeramente con el kVp y sube con el diámetro y con la apertura del corte, como se espera.

**(e) Efecto en el TAC** (abanico, cilindro de músculo de 18 cm con insertos de hueso cortical y grasa, 100 kVp con 3 mm Al,
sin ruido; con corrección de endurecimiento del agua):

| corte | caso | HU centro | HU borde | *cupping* (borde-centro) | HU hueso | HU grasa | contraste hueso-músculo | contraste músculo-grasa |
|---|---|---|---|---|---|---|---|---|
| 1 cm | sin scatter | 45.1 | 47.1 | 2.0 | 1947 | -117 | 1902 | 162 |
| 1 cm | con scatter | 18.1 | 39.1 | 21.0 | 1763 | -127 | 1745 | 145 |
| 1 cm | corregido (2 pasadas) | 41.1 | 47.1 | 6.1 | 1950 | -118 | 1909 | 159 |
| 4 cm | sin scatter | 45.1 | 47.1 | 2.0 | 1947 | -117 | 1902 | 162 |
| 4 cm | con scatter | -37.6 | 18.4 | 55.9 | 1387 | -156 | 1425 | 119 |
| 4 cm | corregido (2 pasadas) | 43.8 | 47.2 | 3.3 | 1967 | -117 | 1923 | 160 |

El scatter produce *cupping* (+21 y +56 HU) y reduce el contraste hueso-músculo un 8 % (corte de 1 cm) y un 25 %
(4 cm), y el músculo-grasa un 10 % y un 27 %.

La corrección (`ct_scan(scatter_correction=2)`) segmenta la imagen en cinco tejidos, estima su scatter por Monte
Carlo con otra semilla, lo resta y repite. Deja el *cupping* en 3-6 HU y los contrastes a menos del 2 % de los
ideales. Es un caso favorable: estima el scatter el mismo Monte Carlo que lo generó y el objeto se compone de tejidos de
la segmentación. Con una pasada sobrecorrige; con tres no mejora.

## 4. Detector y calidad de imagen

`DetectorModel`: desenfoque gaussiano, apertura de píxel (sinc) y ruido electrónico, aplicado al valor esperado
antes del Poisson (no reproduce la correlación espacial del ruido en el centelleador).

MTF por el método del borde (borde inclinado o circular), con compensación de la respuesta del binning y de la
derivada. Test con un borde gaussiano de $\sigma$ conocido: error máximo < 0.04 hasta MTF > 0.05; con una apertura de
píxel cuadrada el error contra $|\mathrm{sinc}|$ es < 0.06.

**(a) Radiografía de un borde** con desenfoque del detector $\sigma$ (MTF medida / MTF sin desenfoque frente a la teórica):

| σ del detector | error máx. de la MTF (hasta MTF≈0.6) | f50 medida (ciclos/m) | f50 teórica |
|---|---|---|---|
| 0.5 mm | 0.009 | 380.6 | 374.8 |
| 1.0 mm | 0.027 | 197.2 | 187.4 |

**(b) MTF del TAC** de abanico (cilindro de agua de 6 cm, 720 vistas; $\sigma_{det}$ = 0.8 mm en el detector, 0.4 mm en el isocentro por
`sid/sdd` = 0.5):

| f (ciclos/m) | MTF ideal | MTF con detector | cociente | teórica del detector en el isocentro |
|---|---|---|---|---|
| 200 | 0.894 | 0.813 | 0.910 | 0.881 |
| 400 | 0.584 | 0.371 | 0.635 | 0.603 |
| 600 | 0.311 | 0.118 | 0.380 | 0.321 |
| 800 | 0.110 | 0.027 | 0.245 | 0.132 |

El cociente coincide con la teoría dentro del 3-5 % hasta MTF ideal ≈ 0.3; a 800 ciclos/m la MTF ideal es 0.11 y el
cociente es poco fiable (ruido de la MTF). La pequeña diferencia es esperable: la ampliación del detector varía con la posición del
borde respecto al isocentro (el borde del cilindro está a 3 cm del eje).

**(c) Ruido del TAC** (cilindro de agua de 6 cm, ROI central de 20 mm; fotones por elemento y vista):

| fotones | σ de la ROI (HU) | √∫NPS (HU) | NPS radial a 0.19 / 0.44 / 0.69 / 0.94 de la frecuencia máxima (HU² m²) |
|---|---|---|---|
| 2e4 | 33.6 | 33.5 | 2.8e-4 / 5.6e-4 / 3.7e-4 / 2.5e-4 |
| 8e4 | 16.3 | 16.3 | 6.1e-5 / 1.0e-4 / 1.2e-4 / 6.2e-5 |

Parseval se cumple al 0.3 % y el cociente de varianzas con 4 veces más fotones es 4.25 (esperado 4). La forma del
NPS (sube con la frecuencia, ramp, y cae por la ventana de Shepp-Logan y el *interpolation* de la retroproyección)
es la típica del FBP; no hay una referencia verificada con la que compararla cuantitativamente.

## 5. Haz cónico

`conebeam.py`: radiografías de un volumen 3D (`radiograph`) y TAC de haz cónico con detector plano (`cbct_scan`,
reconstrucción FDK). El volumen es un `Phantom3D`, por ejemplo `leg_segment`, y la órbita gira alrededor del hueso.
Tablas de `benchmarks/xray_validation.py --only cone` (~1 min).

En un objeto que no cambia a lo largo del eje, todas las filas de la proyección y todas las rebanadas de la FDK
coinciden con el abanico 2D de §2 a 1e-11 (en los tests). Donde sí cambia:

**(a) Proyección de una bola de 8 mm descentrada** frente a la cuerda exacta de cada rayo:

| celda (mm) | error RMS / diámetro | suma / suma exacta |
|---|---|---|
| 1 | 2.17 % | 1.0314 |
| 0.5 | 1.03 % | 1.0070 |
| 0.25 | 0.47 % | 1.0006 |

**(b) HU medias en una tibia tubular** (celda de 0.25 mm, 360 vistas, sin ruido):

| tejido | valor a 50 keV | cono a 50 keV | cono a 90 kVp | abanico 2D a 90 kVp |
|---|---|---|---|---|
| médula | -104 | -104 | 30 | 30 |
| cortical | 2590 | 2590 | 2646 | 2646 |
| músculo | 47 | 47 | 54 | 54 |
| grasa | -126 | -126 | -174 | -174 |

Con una sola energía cada tejido sale en su valor. A 90 kVp la médula lee 134 HU de más por el endurecimiento del haz
en el anillo de hueso, que la corrección para agua no quita; el abanico da lo mismo. Los valores son iguales en la
rebanada central y en la del extremo.

**(c) Fractura transversal completa de 1 mm** (celda de 0.5 mm, fuente a 40 cm), a varias distancias del plano central:

| distancia (mm) | ángulo del cono (°) | contraste / contraste real |
|---|---|---|
| 0 | 0.0 | 0.75 |
| 10 | 1.4 | 0.75 |
| 20 | 2.9 | 0.74 |
| 30 | 4.3 | 0.70 |
| 40 | 5.7 | 0.66 |

En el centro ya se pierde un 25 % porque la grieta ocupa dos celdas. A 40 mm se pierde otro 12 %: una órbita circular
no mide bien las caras perpendiculares al eje fuera de su plano. Es un límite de la medida, no de la FDK; al
planificar, conviene centrar la fractura.

**(d) Tiempo**: 152 × 148 × 120 celdas y 360 vistas de 129 × 213 píxeles, 35 s con un hilo.

No incluye el desenfoque del detector. Los segmentos 3D son tubos de capas homogéneas. La radiación dispersa se pide
aparte y está en la sección siguiente.

## 6. Radiación dispersa en 3D

`em/cone_scatter.py` sigue los fotones con el núcleo de `wavesim.particles` ([radiación](particulas.md)) desde el foco
hasta un detector plano. `radiograph`, `acquire` y `cbct_scan` la suman con `scatter=ConeScatter(...)`.

**(a) Frente a Geant4 11.5** (`benchmarks/cross_dispersa.py`; `G4EmStandardPhysics_option4`, las mismas composiciones y de
2 a 6·10⁷ fotones por caso). Bloques vistos por un foco a 1 m, con el detector a 1.2 m, y un haz fino de 3.6 cm con el
foco a 60 cm. Fotones que llegan, por cada uno que llegaría sin cuerpo:

| caso | directos: Geant4 / 3D / 2D | dispersados: Geant4 / 3D / 2D | dispersados, 3D | 2D |
|---|---|---|---|---|
| 20 cm de agua, 60 keV | 0.0227 / 0.0225 | 0.0347 / 0.0338 | −2.7 % | |
| 20 cm de agua, 100 keV | 0.0420 / 0.0417 | 0.0660 / 0.0649 | −1.6 % | |
| músculo, hueso y pulmón, 80 keV | 0.0946 / 0.0943 | 0.0725 / 0.0713 | −1.6 % | |
| 16 cm de agua sin bordes, 60 keV | 0.0365 / 0.0360 / 0.0362 | 0.0638 / 0.0624 / 0.0634 | −2.2 % | −0.7 % |
| la misma, haz fino | 0.0373 / 0.0369 / 0.0370 | 0.00227 / 0.00222 / 0.00234 | −2.1 % | +3.0 % |

Por anillos alrededor del eje, entre −1.3 y −3.0 %. Parte de la diferencia es la atenuación: por los fotones directos,
Geant4 ve el agua un 0.3 % menos opaca que las tablas del NIST, y en 20 cm eso es un 1 % más de fotones. El código 2D
de la sección 3 es otro programa, con sus propias tablas.

**(b) Cuánta hay.** Cociente dispersa / directa en el centro del detector, con el cuerpo entero, 90 kV y el detector a
medio metro del centro del cuerpo:

| región | sin rejilla | con rejilla de relación 10 |
|---|---|---|
| tórax, de frente | 1.8 | 0.23 |
| abdomen, de frente | 1.3 | 0.22 |
| cabeza, de frente | 0.55 | 0.22 |

Con el detector pegado es mayor: 3.1 detrás de 20 cm de agua con 10 cm de aire. La rejilla es ideal, no frena el haz
directo; una real le quita alrededor de un tercio (valor recordado, sin contrastar).

**(c) TAC.** `scatter_correction` segmenta la imagen, simula ese cuerpo y quita de cada radiografía la fracción que la
simulación da como dispersa. Error en el centro de un abdomen (celdas de 1 cm, 60 radiografías, 90 kV, 10⁶ fotones por
vista):

| | HU de más o de menos |
|---|---|
| sin corregir | −344 |
| 1 pasada | −120 |
| 2 pasadas | −52 |
| 3 pasadas | −55 |

Restar la cantidad en vez de la fracción, como hace el código 2D, no converge en un cuerpo tan grueso: daba +501, −162 y
+189. En las rodajas finas de la sección 3 sí funciona, porque hay poca. Lo que queda tras dos pasadas es sobre todo
ruido del Monte Carlo. Como en 2D, es un caso favorable: corrige el mismo cálculo que generó la dispersa.

## Pendientes y limitaciones

- El Monte Carlo trata el objeto como infinito en $y$ y no incluye fluorescencia, transporte de electrones,
  ensanchamiento Doppler ni interferencia molecular en Rayleigh. Las secciones coherente/incoherente son modelos
  (no XCOM) y no pueden contrastarse con NIST desde esta sesión.
- El scatter de un TAC completo se calcula en pocas vistas y se interpola y suaviza (`ScatterOptions`): válido
  para componentes de baja frecuencia, no resuelve estructura fina del scatter.
- La corrección de scatter usa el mismo Monte Carlo que lo genera, así que no mide el error que tendría un escáner
  real por no conocer bien la física o la geometría; sólo el de segmentar mal el objeto y el ruido de la estimación.
- Haz cónico (§5 y §6): sin modelo de detector; sólo órbita circular y FDK. El cuerpo acaba en el borde de la malla para
  los fotones dispersados, así que falta lo que dispersaría el resto del paciente.
- El tiempo del benchmark completo y de los tests se recoge en el informe final de la sesión.
