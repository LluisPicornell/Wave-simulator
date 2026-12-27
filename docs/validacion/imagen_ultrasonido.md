# Cadena de imagen de ultrasonido: validación

Código: `wavesim/ultrasound/{transducer,beamforming,scan,quality}.py`. Tests rápidos (~12 s):
`tests/test_ultrasound_imaging.py`. Benchmark: `benchmarks/ultrasound_imaging.py`
(`NUMBA_NUM_THREADS=1`; todo salvo la tibia ~10 min, `--parte fractura` aparte).

## Qué se añadió (todo opcional, salvo la corrección de la dispersión numérica)

- Respuesta del elemento (`ElementResponse`, aplicada en emisión y como convolución centrada en recepción), kerf/ancho, ventanas de apodización.
- `simulate_scan`: onda plana, emisión focalizada línea a línea (foco fijo) y STA (un FDTD por emisión).
- Formadores de haz sobre datos de canal: DAS, factor de coherencia (CF), DMAS complejo, SLSC; `TwoLayerSpeed` (Snell/Fermat) para plano y STA.
- Ruido electrónico por canal (`simulate_scan(noise_db=...)`), en dB respecto al pulso emitido que registra la sonda.
- Corrección de la dispersión numérica del FDTD, activada por defecto (`dispersion_correction`).
- Métricas (`quality.py`): FWHM, teoría de apertura y de pulso, SNR de speckle, grano, CNR, contraste, gCNR.
- Referencias: Mallart y Fink (JASA 96:3721, 1994), Matrone et al. (IEEE TMI 34:940, 2015), Lediju et al. (IEEE TUFFC 58:1377, 2011; [PMC3172134](https://pmc.ncbi.nlm.nih.gov/articles/PMC3172134/)) y Rodriguez-Molares et al. (IEEE TUFFC 67:745, 2020; [PMC8354776](https://pmc.ncbi.nlm.nih.gov/articles/PMC8354776/)).

## Método

Agua (c = 1500), 2 MHz, 10 puntos/λ, 24×30 mm, 46 elementos a λ/2, pulso de 2 ciclos con ventana de Hann, sin TGC.
Dispersor puntual = una celda con densidad ×4; speckle = ruido de densidad (σ = 5 %) por celda.
Teoría lateral: diagrama monocromático de la apertura dinámica (rect → 1.206·λ·F#; ida y vuelta en STA y focalizada).
Teoría axial: envolvente del pulso de ida y vuelta (h∗h).

En los cuerpos, el speckle tiene desde entonces la ley de frecuencia de cada tejido ([ecografia3d](ecografia3d.md)), con el nivel de
siempre a 3 MHz. Ese nivel se ajustó a la vista: la retrodispersión que se mide en el laboratorio es de un volumen, y un corte 2D
no tiene una equivalente. Frente a una interfaz plana, el fondo sale unos 15 dB más claro de lo que daría la medida en 3D; se
puede bajar con `scattering`, o con la `ecogenicidad` de un material.

## PSF (FWHM a -6 dB de amplitud, mm)

| Modo | Ventana | Lateral medido / teoría | Error | Axial medido (z = 8/14/20) | Error vs h∗h (0.478) |
|---|---|---|---|---|---|
| Onda plana | rect | 1.31 / 1.39 (z = 14) | -6 % | 0.523/0.524/0.524 | +9/+10/+10 % |
| Onda plana | Hann | 2.12 / 2.29 | -7 % | 0.522/0.521/0.523 | +9/+9/+9 % |
| STA completa | rect | 0.93 / 1.01 | -8 % | 0.506/0.541/0.537 | +6/+13/+12 % |
| STA completa | Hann | 1.49 / 1.65 | -10 % | 0.534/0.534/0.535 | +12/+12/+12 % |
| Focalizada F#2 @14 | Hann | 1.68 / 1.86 | -10 % | 0.533 (en el foco) | +12 % |
| Interfaz plana, PW | Hann | — | — | 0.481 | **+0.7 %** |

Lateral: dentro de 13 % en todas las filas (≤ 10 % salvo STA-Hann a 8 mm: -12.7 %); el medido sale ~7 % más estrecho porque el
dispersor 2D (campo ∝ k^1.5) eleva la frecuencia efectiva (centroide 2.16 frente a 2.0 MHz en una medida de control).
Axial: **el dispersor puntual 2D da +6 a +13 % sobre h∗h**, por la física 2D del dispersor (con el factor f^1.5 el teórico
sube a 0.515 mm y el error queda en -2 a +5 %). Con una interfaz plana, que no tiene esa física, el error es +0.7 %: la cadena de
formación de imagen no ensancha el pulso. El objetivo ≤ 10 % axial para el dispersor puntual se cumple con onda plana, pero **no con STA ni
focalizada** a 2 MHz.
La anchura axial ya no crece con la profundidad y el sesgo de posición es el mismo a 8, 14 y 20 mm (+0.04 mm, menos de un píxel de 0.06 mm).
Sin la corrección de la dispersión del FDTD (`dispersion_correction=False`) la anchura crecía de +7 a +17 % y el sesgo llegaba a -0.24 mm
a 20 mm ([cruzada_ultrasonido](cruzada_ultrasonido.md) §4).
STA completa ≈ 0.7× el lóbulo lateral de onda plana, como predice el diagrama sinc².

## Speckle (onda plana, 5 realizaciones)

| Ventana | SNR (Rayleigh 1.913) | Grano axial medido/predicho (mm) | Grano lateral medido/predicho (mm) |
|---|---|---|---|
| Hann | 1.847 ± 0.100 (-3.4 %) | 0.497 / 0.479 (+3.8 %) | 1.383 / 1.498 (-7.7 %) |
| rect | 1.784 ± 0.044 (-6.7 %) | 0.511 / 0.409 (+25 %) | 0.922 / 0.585 (+58 %) |

La predicción del grano con ventana rectangular no es fiable (colas del sinc recortadas en la imagen finita); con Hann coincide a ≤ 8 %.

## Quiste anecoico (3.5 mm de radio, Hann)

| Secuencia | Formador | Contraste (dB) | CNR | gCNR |
|---|---|---|---|---|
| PW 1 ángulo | DAS | -19.8 | 1.79 | 0.91 |
| PW 1 ángulo | CF | -49.7 | 0.68 | 0.78 |
| PW 1 ángulo | DMAS | -19.6 | 1.04 | 0.79 |
| PW 1 ángulo | SLSC | -38.6 | 0.79 | 0.71 |
| PW 5 ángulos | DAS | -25.8 | 1.88 | 0.96 |
| Focalizada F#2 | DAS | -26.6 | 1.77 | 0.96 |
| STA | DAS | -28.3 | 1.97 | 0.97 |
| STA | CF | -55.0 | 1.21 | 0.95 |
| STA | DMAS | -36.3 | 1.59 | 0.96 |
| STA | SLSC | -28.7 | 2.68 | 0.96 |

CF oscurece mucho más el quiste (contraste), y DMAS sólo con STA, pero **no mejoran CNR ni gCNR**: aumentan la varianza del fondo. Sólo SLSC en STA sube el CNR (su imagen no es de amplitud).

## Corrección de dos capas (grasa 1450 sobre 1580, dispersor a 21 mm)

| Reconstrucción | Error z (mm) | Error z menos el del control (+0.10) |
|---|---|---|
| 1540 fijo | +0.60 | +0.50 |
| 1500 fijo | +0.10 | +0.00 |
| Dos capas | -0.09 | -0.19 |

El control es el mismo dispersor en músculo homogéneo, con el mismo gel (a 1500 m/s) que la reconstrucción no modela.
Con una capa de 11 mm la mejora sobre 1540 es real pero modesta (0.50 → 0.19 mm) y un c0 fijo bien elegido (1500) hace igual; no se ha verificado con capas inclinadas ni más de dos.

## Coste (malla 400×320, 1 hilo): ~2 s por emisión; onda plana 2 s, STA de 46 elementos 85 s, focalizada de 46 líneas 85 s.


## Tibia a 3 MHz (24×22 mm): fractura desplazada y fisura (`--parte fractura --rapido`)

STA con un elemento de cada 4 (17 emisiones; **no** es la STA completa de 70), ondas planas -8/0/+8°. Mismo fantoma y semilla en sana y fracturada.
ROI = fractura + hematoma en profundidad aparente, dilatada 4 px. «Ruido» = cambio medio entre la sana y la misma sana con otro speckle (dB).
Tiempo FDTD (1 hilo): 102 s (ondas planas) y 519 s (STA, 5 fantomas). Figura: `imagen_ultrasonido_fractura.png`.

| Caso | Método | Cambio medio ROI (dB) | Ruido (dB) | CNR | Razón de energía |
|---|---|---|---|---|---|
| desplazada | PW×3 DAS | 10.3 | 1.7 | 5.92 | 0.16 |
| desplazada | PW×3 CF | 9.1 | 0.2 | 42.24 | 0.14 |
| desplazada | PW×3 DMAS | 10.4 | 1.0 | 10.43 | 0.16 |
| desplazada | STA DAS | 10.8 | 1.8 | 5.91 | 0.18 |
| desplazada | STA CF | 10.1 | 0.6 | 15.94 | 0.16 |
| fisura | PW×3 DAS | 5.1 | 1.1 | 4.82 | 0.04 |
| fisura | PW×3 CF | 3.6 | 0.3 | 11.47 | 0.03 |
| fisura | PW×3 DMAS | 4.6 | 0.8 | 6.11 | 0.03 |
| fisura | STA DAS | 5.1 | 1.3 | 3.85 | 0.04 |
| fisura | STA CF | 3.6 | 0.5 | 7.47 | 0.03 |

Lectura honesta: el **cambio absoluto** en la ROI apenas cambia con STA (10.8 frente a 10.3 dB, 5.1 frente a 5.1 dB) y baja con CF (9.1 y 3.6 dB).
El CNR sube con CF (fisura 4.8 → 11.5) sólo porque CF reduce el «ruido» entre realizaciones de speckle (0.2-0.3 dB); es un cociente sensible
a esa estimación (una sola realización alternativa, imagen en dB recortada a 50 dB), por lo que no demuestra mejor detección. STA (submuestreada) no mejora sobre
ondas planas compuestas en la fisura (3.85 frente a 4.82). Sin observador ni ruido electrónico, la conclusión prudente es: ninguna variante mejora de forma clara
la visibilidad de la fisura de 0.15 mm; CF/DMAS podrían ayudar frente al speckle, a falta de más realizaciones.
