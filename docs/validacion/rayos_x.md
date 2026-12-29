# Validación de rayos X / TAC

Resultados de `benchmarks/xray_validation.py` (completo: unos 5.5 minutos con Numba y un hilo; las secciones
`hvl` y `fan` tardan unos 20 s). Código: `wavesim/em/xray.py` (espectro, `acquire`, `ct_scan`),
`fanbeam.py` (abanico, FBP, SART), `conebeam.py` (haz cónico, FDK), `xray_phantoms.py` (Shepp-Logan exacto), `xray_scatter.py` y
`_numba_xray.py` (Monte Carlo), `xray_first_order.py` y `_numba_first_order.py` (dispersión de primer orden),
`xray_detector.py` (detector, MTF, NPS) y
`materials/xray_processes.py` (secciones eficaces por proceso). Tests rápidos: `tests/test_xray_*.py`.

`ct_scan`, `radiograph` y `acquire` usan por defecto un tubo clínico (`xray.CLINICAL_TUBE`: líneas K y ánodo de
12°); antes era el espectro de Kramers sin más, que da HVL un 13-30 % más bajas que SpekPy. `tube_spectrum()` sin
opciones sigue siendo Kramers. El resto son opciones (`cu_filter_mm`, `geometry`, `short_scan`, `method`, `scatter`,
`scatter_correction`, `detector`).

**De dónde salen los coeficientes.** De los datos atómicos de `particles` (fotoeléctrico, Compton y Rayleigh de cada
elemento, de hidrógeno a uranio) sumados según la composición en masa. Frente a las tablas del NIST (SRD 126), de 10 keV a
1 MeV difieren un 0.4 % como máximo en todos los elementos, con el salto del borde K en su sitio. Antes había tablas
transcritas para agua, músculo y hueso, y las demás composiciones se descomponían en agua y hueso: grasa y médula erraban
hasta un 7 % a 20 keV, el wolframio de −6 a +27 % y, entre los nodos de la tabla, los tejidos blandos hasta un 4 %. El
$\mu_{en}/\rho$ del aire coincide con el del NIST. Las líneas K del wolframio (59.318, 57.981, 67.244, 66.950 y 69.077 keV;
1, 0.576, 0.215, 0.111 y 0.077 de intensidad) son las de xraylib; antes faltaba la Kβ3.

**Qué no se pudo verificar.**

- Las HVL de las calidades RQR sí salen de una búsqueda web (presentación del IAEA que reproduce IEC 61267 y
  TRS-457), pero la edición vigente (IEC 61267:2025/2026) puede haberlas cambiado y no se pudo consultar.
- SpekPy 2.5.4 se instaló con pip y se ejecutó en la sesión (valores reales, no recordados).
- Los valores de SPR de la literatura que aparecen abajo vienen de un snippet de búsqueda y no se pudieron
  contrastar con el artículo original.

## 1. Espectro del tubo

Modelo: Kramers $(E_0-E)/E$ en fotones, con (opcional) las cinco líneas K, la autoabsorción en el ánodo de
W con una corrección de forma del continuo, y filtración de Al y Cu. Las constantes son un ajuste a 15 espectros de
SpekPy 2.5.4 (50-150 kVp, 1-10 mm Al, 0-1 mm Cu, ánodo de 10-20°); otros 14 se reservaron para comprobarlo
([cruzada_xray](cruzada_xray.md) §2).

- Líneas K: sólo si `kvp > 69.525`. Los fotones de línea por electrón crecen como $(U-1)^{1.718}$, con
  $U = kVp/69.525$, y valen el 1.7 % de los del continuo a 100 kVp. Es una calibración, no un modelo de ionización.
- Ánodo: la profundidad a la que nacen los fotones de energía $E$ sigue una exponencial (la de Philibert en microanálisis)
  de media $f\,[R_{KO}(E_0)-R_{KO}(E)]$, con $f = 0.288\,(kVp/100)^{-0.391}$ y $R_{KO}$ el alcance de Kanaya-Okayama. Con
  la profundidad uniforme de antes faltaban fotones de 12 a 20 keV y con sólo 1 mm de Al la HVL erraba un 2.7 %. Salen con
  ángulo de despegue
  `anode_angle_deg - takeoff_offset_deg`; `takeoff_offset_deg > 0` reproduce el efecto talón (haz más duro hacia el
  lado del ánodo).
- Forma del continuo: Kramers se multiplica por $1 - 1.239\,u + 1.026\,u^2$, con $u = E/E_0$. Sólo se aplica con
  ánodo, porque se ajustó junto con la autoabsorción. El ajuste se repite con `cross_xray.py --only ajuste`.
- HVL: bisección sobre el kerma en aire $\sum w_i E_i (\mu_{en}/\rho)_{aire,i}\,e^{-\mu_{Al,i} t}$.

**Calidades IEC 61267 (RQR).** Se ajusta sólo el espesor total de Al hasta obtener la HVL de la norma (error de
la HVL resultante < 0.1 % por construcción); la validación es si el espesor ajustado es físicamente razonable
para un tubo diagnóstico (2.5-5 mm) y cómo cambia con el modelo:

| calidad | kVp | HVL norma (mm Al) | Al ajustado, Kramers | Al ajustado, ánodo 12° | Al ajustado, líneas K + ánodo 12° |
|---|---|---|---|---|---|
| RQR3 | 50 | 1.78 | 3.16 | 2.58 | 2.58 |
| RQR5 | 70 | 2.58 | 3.63 | 2.85 | 2.85 |
| RQR6 | 80 | 3.01 | 3.91 | 3.02 | 2.96 |
| RQR7 | 90 | 3.48 | 4.24 | 3.23 | 3.09 |
| RQR8 | 100 | 3.97 | 4.56 | 3.45 | 3.22 |
| RQR9 | 120 | 5.00 | 5.20 | 3.88 | 3.52 |
| RQR10 | 150 | 6.57 | 6.03 | 4.41 | 4.02 |

Sin ánodo el modelo necesita más filtración que la real a bajo kV (Kramers sin autofiltración es demasiado
blando) y menos a 150 kV; con ánodo y líneas K los espesores van de 2.6 a 4.0 mm. No se pudo verificar la
filtración total que usa un laboratorio para cada RQR, así que esta tabla no es una validación frente a la
norma más allá de la HVL.

**Frente a SpekPy 2.5.4** (`Spek(kvp, th=12).filter("Al", t)`, HVL1 en mm Al / energía media en keV; entre
paréntesis, error relativo de la HVL; sin filtración inherente). Objetivo orientativo ±5 %:

| kVp | Al (mm) | SpekPy | Kramers | ánodo 12° | líneas K + ánodo 12° |
|---|---|---|---|---|---|
| 50 | 2.5 | 1.750 / 32.2 | 1.539 (-12.1 %) / 31.0 | 1.749 (-0.1 %) / 32.2 | 1.749 (-0.1 %) / 32.2 |
| 70 | 2.5 | 2.397 / 39.4 | 2.007 (-16.3 %) / 37.5 | 2.397 (+0.0 %) / 39.4 | 2.397 (+0.0 %) / 39.4 |
| 80 | 2.5 | 2.734 / 42.9 | 2.211 (-19.1 %) / 40.3 | 2.710 (-0.9 %) / 42.6 | 2.738 (+0.2 %) / 42.9 |
| 100 | 2.5 | 3.458 / 49.1 | 2.596 (-24.9 %) / 45.7 | 3.339 (-3.4 %) / 48.5 | 3.463 (+0.1 %) / 49.2 |
| 120 | 2.5 | 4.219 / 54.4 | 2.975 (-29.5 %) / 50.6 | 3.996 (-5.3 %) / 54.0 | 4.210 (-0.2 %) / 54.6 |
| 120 | 4.0 | 5.305 / 57.1 | 4.208 (-20.7 %) / 54.2 | 5.077 (-4.3 %) / 56.8 | 5.313 (+0.2 %) / 57.2 |

Con líneas K y ánodo la HVL queda a ±0.3 % y la energía media a ±0.4 % en estos seis casos. Tres de los seis entraron en el
ajuste; en los 14 casos reservados el error medio de la HVL es del 0.2 % y el máximo del 0.7 %. SpekPy es otro modelo, no
una medida: la concordancia es con él.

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
- Rayleigh: $(1+\cos^2\theta)F^2(x,Z)$. $F$ y $S$ son los tabulados de cada elemento, los mismos que usa `particles`.
  La tabla de ángulos estaba corrida media celda hacia delante y daba un 10 % de dispersa de más en haces finos; lo
  descubrió la comparación con Geant4 (§6) y las cifras de esta sección ya están corregidas.
- Fotoeléctrico: el de cada elemento. Sin fluorescencia ni transporte de electrones: lo que absorbe un átomo se
  queda donde está. Cuánto se pierde con eso, calculado con xraylib a partir de la misma composición ICRU-44, con el
  rendimiento de fluorescencia K de cada elemento:

  | tejido | 40 keV | 60 keV | 120 keV | hasta dónde llega el Kα del calcio (3.69 keV) |
  |---|---|---|---|---|
  | hueso cortical | 1.29 % | 0.78 % | 0.17 % | 0.031 mm |
  | tejido blando | 0.11 % | 0.04 % | 0.002 % | 0.094 mm |

  Es la parte de la energía absorbida que un átomo reemite como fotón de fluorescencia; con los tejidos del
  diccionario, el más pesado es el calcio y su fotón se queda dentro de la misma celda, así que darlo por absorbido
  en el sitio es exacto al 1 % en el peor caso y no mueve la imagen. Con un contraste yodado (K a 33.2 keV,
  rendimiento 0.88, Kα de 28.6 keV, que sí recorre centímetros) dejaría de serlo, y haría falta seguirlo; no hay
  ningún material así en el diccionario.

Hasta esta versión los factores de forma eran de orbitales de Slater y el fotoeléctrico, lo que faltaba hasta el total de
la tabla. Con los datos tabulados la dispersa del código 2D baja entre un 2 y un 6 % (§6).

Transporte 3D (delta tracking) por el corte extruido sin límite en $y$, fuente colimada a un grosor de corte y
detector de altura igual al haz proyectado. La luz dispersa se registra por elemento: primaria, dispersa
(Compton o sólo Rayleigh) y energía.

**(a) Primaria frente a Beer-Lambert** (cilindro de agua de 18 cm, 100 kVp con 3 mm Al, 2e7 fotones, 12 s con
Numba, 1.7e6 fotones/s). Esperado: Beer-Lambert exacto sobre el mismo mapa de vóxeles (la discretización del cilindro
cambia la cuerda hasta 1.8 cm en algunos rayos respecto al círculo ideal):

| región | contados | esperados | (obs-esp)/sqrt(esp) |
|---|---|---|---|
| centro (21 elementos) | 42846 | 43181 | -1.61 |
| borde interior (20) | 118851 | 118137 | +2.08 |
| fuera del cilindro (20) | 2236740 | 2237286 | -0.36 |

**(b) Distribuciones angulares** (agua, 60 keV, medio tenue para una sola interacción; 3e7 fotones):

| magnitud | Monte Carlo | esperado |
|---|---|---|
| ⟨cos θ⟩ Compton (KN × S) | 0.0545 | 0.0555 (442521 colisiones) |
| ⟨cos θ⟩ Compton, KN libre (sin S) | - | 0.0786 (S la baja un 29 %) |
| energía media cedida (keV) | 5.729 | 5.756 |
| ⟨cos θ⟩ Rayleigh | 0.8849 | 0.8866 |
| Rayleigh / (Rayleigh + Compton) | 0.0727 | 0.0725 |

**(c) Balance** (caso a): fotones, 0 de diferencia; energía, -4.8e-14 relativo (emitida = fotoeléctrico +
electrones Compton + fuera del detector + detectada).

**(d) SPR en el eje** (11 elementos centrales) de cilindros de agua infinitos en $y$; `sid` 1 m, `sdd` 1.5 m; espectro con
líneas K y ánodo 12° con 2.5 mm Al; 1.2e7 fotones por celda; la rejilla antidispersora enfocada acepta
±1.5°:

| kVp | diámetro | corte 1 cm | 1 cm + rejilla | corte 4 cm | 4 cm + rejilla |
|---|---|---|---|---|---|
| 80 | 16 cm | 0.037 | 0.006 | 0.141 | 0.012 |
| 80 | 20 cm | 0.064 | 0.008 | 0.240 | 0.017 |
| 100 | 16 cm | 0.034 | 0.006 | 0.125 | 0.011 |
| 100 | 20 cm | 0.054 | 0.006 | 0.214 | 0.014 |
| 120 | 16 cm | 0.031 | 0.005 | 0.117 | 0.011 |
| 120 | 20 cm | 0.051 | 0.006 | 0.198 | 0.013 |

Losa de agua de campo ancho (infinita en $x$ e $y$, campo de 40 cm en $y$ a 1 m, sin rejilla), 125 kVp:

| espesor | SPR en el eje |
|---|---|
| 10 cm | 0.76 |
| 20 cm | 2.41 |
| 30 cm | 5.17 |

Comparación con la literatura: una búsqueda web devolvió, para un haz cónico abierto de 125 kVp sobre agua de 10, 20 y
30 cm, SPR de 0.94, 3.0 y 7.6 (no se pudo abrir el artículo, así que ni la cita ni el tamaño de campo están
confirmados). Nuestros 0.76, 2.41 y 5.17 son un 19-32 % menores. La comparación que vale es la de Geant4 (§6), con la
misma geometría en los dos programas. Para cortes colimados de TAC no se encontró ningún valor
verificable (un snippet daba SPR 4 y otro 0.59-3.00 con otras definiciones y rejillas, que no son comparables), así que los SPR de
la tabla anterior (0.06 para 20 cm y corte de 1 cm a 100 kVp) son sólo lo obtenido. Tendencia: el SPR baja
ligeramente con el kVp y sube con el diámetro y con la apertura del corte, como se espera.

**(e) Efecto en el TAC** (abanico, cilindro de músculo de 18 cm con insertos de hueso cortical y grasa, 100 kVp con 3 mm Al,
sin ruido; con corrección de endurecimiento del agua):

| corte | caso | HU centro | HU borde | *cupping* (borde-centro) | HU hueso | HU grasa | contraste hueso-músculo | contraste músculo-grasa |
|---|---|---|---|---|---|---|---|---|
| 1 cm | sin scatter | 45.0 | 47.2 | 2.2 | 1938 | -100 | 1893 | 145 |
| 1 cm | con scatter | 18.7 | 39.5 | 20.8 | 1766 | -111 | 1748 | 129 |
| 1 cm | corregido (2 pasadas) | 41.7 | 47.3 | 5.6 | 1946 | -100 | 1905 | 142 |
| 4 cm | sin scatter | 45.0 | 47.2 | 2.2 | 1938 | -100 | 1893 | 145 |
| 4 cm | con scatter | -35.5 | 19.8 | 55.3 | 1395 | -140 | 1431 | 104 |
| 4 cm | corregido (2 pasadas) | 43.6 | 47.2 | 3.6 | 1946 | -98 | 1903 | 141 |

El scatter produce *cupping* (+21 y +55 HU) y reduce el contraste hueso-músculo un 8 % (corte de 1 cm) y un 24 %
(4 cm), y el músculo-grasa un 11 % y un 28 %.

La corrección (`ct_scan(scatter_correction=2)`) segmenta la imagen en cinco tejidos, estima su scatter por Monte
Carlo con otra semilla, lo resta y repite. Deja el *cupping* en 3-6 HU y los contrastes a menos del 2 % de los
ideales. Es un caso favorable: estima el scatter el mismo Monte Carlo que lo generó y el objeto se compone de tejidos de
la segmentación. Con una pasada sobrecorrige; con tres no mejora. La sección 3b mide qué pasa cuando la estimación es
otro cálculo.

## 3b. Dispersión de primer orden: un estimador que no es el Monte Carlo

`em/xray_first_order.py` (con el núcleo `_numba_first_order.py`, que necesita Numba) suma, sin números aleatorios y para
cada elemento del detector, la señal de los fotones que dispersan **una sola vez** (Compton con $S(x,Z)$ y Rayleigh) y
llegan sin otra interacción: para cada punto de la sección, el flujo que le llega de la fuente (atenuado por lo que
atraviesa), la sección eficaz por la densidad angular del proceso, el ángulo sólido del elemento y la atenuación hasta él,
ésta con la energía ya rebajada por el Compton. Es el modelo de un escáner (que no puede tirar fotones, ni conoce al
paciente más que por la imagen) y deja fuera la dispersión múltiple. Los datos atómicos son los mismos que los del
Monte Carlo, así que no es independiente en eso; sí lo es el cálculo.

Convenios de geometría, detector y normalización: los del Monte Carlo, de modo que el resultado es comparable con
`ScatterResult.single_scatter_rel`, que cuenta los fotones del Monte Carlo con una sola interacción. Muestreo: el
espectro en 12 partes de igual probabilidad (`n_energies`), 3 puntos a lo largo del eje del escáner por 3 en la altura del
elemento (`n_y`: la dispersión de Rayleigh cae en pocos grados y el elemento abarca uno o dos, así que con sólo su centro el
Rayleigh salía un 4-6 % alto) y, como mucho, 6000 puntos de dispersión en la sección (el tejido con tres cuartas partes,
y el aire de alrededor, que por celda dispersa mil veces menos pero ocupa mucho más, con el resto).

**(a) Frente al Monte Carlo.** Cilindro de agua de 12 cm con un inserto de hueso cortical, a 25° (`--only first_order`):

| geometría | espectro | MC una vez | primer orden | cociente | mitad central | ruido MC | una vez / total MC | tiempo FO |
|---|---|---|---|---|---|---|---|---|
| paralelo | 60 keV | 0.313 | 0.3128 | 1.000 | 1.000 | 0.34 % | 0.67 | 0.73 s |
| paralelo | tubo 100 kVp | 0.2152 | 0.214 | 0.994 | 0.995 | 0.41 % | 0.70 | 2.78 s |
| abanico curvo | 60 keV | 0.1057 | 0.106 | 1.003 | 1.007 | 0.48 % | 0.73 | 0.57 s |
| abanico curvo | tubo 100 kVp | 0.07355 | 0.07217 | 0.981 | 0.983 | 0.57 % | 0.76 | 1.72 s |
| abanico plano | 60 keV | 0.1045 | 0.1044 | 0.999 | 1.008 | 0.48 % | 0.74 | 0.59 s |
| abanico plano | tubo 100 kVp | 0.07214 | 0.07103 | 0.985 | 0.987 | 0.58 % | 0.74 | 1.58 s |
| abanico curvo + rejilla 5° | 60 keV | 0.07839 | 0.07879 | 1.005 | 1.007 | 0.55 % | 0.85 | 0.36 s |
| abanico curvo + rejilla 5° | tubo 100 kVp | 0.05492 | 0.05344 | 0.973 | 0.977 | 0.66 % | 0.86 | 1.19 s |

Con un solo color coincide con el Monte Carlo a menos del 1 % (el ruido es de 0.3-0.5 %); con el espectro de tubo sale un
1.5-3 % por debajo, que es lo que cuesta discretizarlo: con 48 energías en vez de 12 la diferencia baja a la mitad (0.987
con hueso, 0.995 sin él) y el tiempo se cuadruplica. Compton y Rayleigh por separado (apagando uno en las tablas de los
dos cálculos, agua de 12 cm, 60 y 100 keV): Compton 0.997-0.999 y Rayleigh 1.007-1.011, con ruido de 0.15-0.4 %.
Lo que se midió para llegar a estos valores: sin el aire de alrededor, que dispersa un 4 % de lo que dispersa un
cilindro de agua de 2 cm, salía un 9 % bajo. Con `object_length` el primer orden sólo recorta el haz en el eje del
escáner y no modela que un rayo oblicuo salga por los extremos del objeto (el Monte Carlo sí lo hace): con un cilindro de
agua de 12 cm a 60 keV queda a 0.986-0.999 del Monte Carlo (ruido 0.5 %) con largos de 2 a 10 cm.
Los fotones de una sola interacción son 0.67-0.76 de la dispersa total del Monte Carlo en la tabla (0.63 con un cuerpo
de 22 × 18 cm) y 0.85 con la rejilla; el resto, que el estimador no cuenta, es dispersión múltiple.

**(b) Como corrección del TAC.** Cilindro de músculo con un inserto de hueso, abanico, 100 kVp con el tubo clínico, corte
de 4 cm y 120 vistas; error medio frente al TAC sin dispersa, en HU (`first_order_ct` de `--only first_order`):

| diámetro | corrección | centro | hueso | tiempo |
|---|---|---|---|---|
| 14 cm | sin corregir | -55.3 | -323.6 | 2.8 s |
| 14 cm | Monte Carlo (2 pasadas, 10⁶ fotones × 6 vistas) | -0.7 | +1.6 | 8.5 s |
| 14 cm | primer orden (2 pasadas) | -19.9 | -109.7 | 4.9 s |
| 18 cm | sin corregir | -71.7 | -509.1 | 2.4 s |
| 18 cm | Monte Carlo (2 pasadas) | +2.2 | +25.5 | 8.0 s |
| 18 cm | primer orden (2 pasadas) | -32.8 | -237.1 | 8.4 s |

Esto es lo que se pierde al no conocer la física exacta: un modelo de una sola dispersión quita el 64-66 % del error
en 14 cm y el 53-54 % en 18 cm; el resto es la dispersión múltiple, que en un cuerpo más ancho pesa más. La segunda pasada
casi no cambia nada (con una sola: -19.3 y -105.6 HU a 14 cm) porque la estimación depende poco de la imagen que se
segmenta. Se activa con `ct_scan(..., correction_estimator="first_order")` o `scatter_sinogram(..., estimator=
"first_order")`, y en el lenguaje con `estimador_dispersa: primer_orden` en el `tac` (con `corregir_dispersa:
verdadero`). Lo que gana frente al Monte Carlo es no tener ruido y ser otro cálculo, no la velocidad: con 12 energías
tarda entre 0.4 y 2.8 s por vista (un hilo; las vistas van en paralelo), parecido a unos pocos millones de fotones. No hay
versión de haz cónico (que sigue usando el Monte Carlo de `cone_scatter`) ni de objetos 3D.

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

**(c) Panel plano del haz cónico** (`conebeam.acquire(..., detector=...)`): el desenfoque se aplica a las filas y a
las columnas, que llevan el mismo píxel. Con una lámina de hueso de 1 cm de borde inclinado, píxel de 0.8 mm y
$\sigma$ = 0.4 mm, la f50 del sistema baja de 218 a 193 ciclos/m, y la suma en cuadratura con la f50 del panel
solo (404 ciclos/m) da 192: el panel y el muestreo geométrico se combinan como deben. Donde la señal es
prácticamente nula, el cambio de signo de la MTF de la apertura dejaría intensidades negativas: se les pone el
mismo suelo que a una cuenta del camino con ruido.

**(c) Ruido del TAC** (cilindro de agua de 6 cm, ROI central de 20 mm; fotones por elemento y vista):

| fotones | σ de la ROI (HU) | √∫NPS (HU) | NPS radial a 0.19 / 0.44 / 0.69 / 0.94 de la frecuencia máxima (HU² m²) |
|---|---|---|---|
| 2e4 | 32.9 | 32.8 | 3.9e-4 / 4.3e-4 / 4.2e-4 / 2.7e-4 |
| 8e4 | 16.8 | 16.8 | 8.6e-5 / 1.3e-4 / 9.8e-5 / 5.7e-5 |

Parseval se cumple al 0.3 % y el cociente de varianzas con 4 veces más fotones es 3.84 (esperado 4). La forma del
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
| médula | -88 | -88 | 54 | 54 |
| cortical | 2586 | 2587 | 2642 | 2642 |
| músculo | 47 | 47 | 54 | 54 |
| grasa | -111 | -111 | -150 | -150 |

Con una sola energía cada tejido sale en su valor. A 90 kVp la médula lee 142 HU de más por el endurecimiento del haz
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
| 20 cm de agua, 60 keV | 0.0227 / 0.0225 | 0.0347 / 0.0338 | −2.6 % | |
| 20 cm de agua, 100 keV | 0.0420 / 0.0417 | 0.0660 / 0.0649 | −1.6 % | |
| músculo, hueso y pulmón, 80 keV | 0.0946 / 0.0943 | 0.0725 / 0.0713 | −1.6 % | |
| 16 cm de agua sin bordes, 60 keV | 0.0365 / 0.0360 / 0.0361 | 0.0638 / 0.0624 / 0.0622 | −2.2 % | −2.5 % |
| la misma, haz fino | 0.0373 / 0.0369 / 0.0369 | 0.00227 / 0.00224 / 0.00219 | −1.6 % | −3.5 % |

Por anillos alrededor del eje, entre −1.2 y −2.9 %. Parte de la diferencia es la atenuación: por los fotones directos,
Geant4 ve el agua un 0.3 % menos opaca que las tablas del NIST, y en 20 cm eso es un 1 % más de fotones. El código 2D
de la sección 3 es otro programa, con los mismos datos atómicos.

**(a bis) Cuerpos cortos: el largo a lo largo del eje.** El código 2D extruye el corte, y si lo hace sin fin recoge
dispersa que en un cuerpo de verdad se habría escapado por los extremos. Con `object_length` (en el lenguaje, `largo`)
el objeto se corta a su medida. Bloques de 16 cm de agua, haz de 18 cm, 60 keV, 2·10⁶ fotones, frente al cono en 3D,
que ve el bloque entero (`benchmarks/cross_dispersa.py --estrecho`):

| ancho del bloque | dispersados: 3D | 2D sin largo | 2D con el largo |
|---|---|---|---|
| 40 cm | 0.03106 | 0.03085 (−0.7 %) | 0.03083 (−0.7 %) |
| 16 cm | 0.02509 | 0.02731 (+8.9 %) | 0.02492 (−0.7 %) |
| 8 cm | 0.00847 | 0.01517 (+79.0 %) | 0.00853 (+0.6 %) |

Los fotones directos no cambian (0.3 % entre los tres casos): el haz primario va por el plano. En los bloques de 30 y
72 cm de Geant4 la diferencia es menor que el ruido, así que las tablas de arriba son las mismas con o sin largo.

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

- El Monte Carlo del corte extruye el objeto a lo largo del eje: sin `largo` lo supone infinito, y entonces la
  dispersa sale alta en un cuerpo corto (+9 % con 16 cm, +79 % con 8). No incluye transporte de electrones,
  ensanchamiento Doppler ni interferencia molecular en Rayleigh. La fluorescencia se da por absorbida en el sitio,
  lo que con estos tejidos vale (§5: 1 % de la energía en hueso a 40 keV, y el fotón no sale de la celda).
- El scatter de un TAC completo se calcula en pocas vistas y se interpola y suaviza (`ScatterOptions`): válido
  para componentes de baja frecuencia, no resuelve estructura fina del scatter.
- La corrección de scatter usa por defecto el mismo Monte Carlo que lo genera, así que no mide el error que tendría un
  escáner real por no conocer bien la física o la geometría; sólo el de segmentar mal el objeto y el ruido de la
  estimación. Con `correction_estimator="first_order"` (§3b) la estimación es otro cálculo, sin la dispersión múltiple, y
  quita sobre la mitad o las dos terceras partes del error; esa opción sólo existe para el corte 2D y comparte los
  datos atómicos con el Monte Carlo. Ninguna de las dos se ha comparado con un escáner real.
- Haz cónico (§5 y §6): sin modelo de detector; sólo órbita circular y FDK. El cuerpo acaba en el borde de la malla para
  los fotones dispersados, así que falta lo que dispersaría el resto del paciente.
- El tiempo del benchmark completo y de los tests se recoge en el informe final de la sesión.
