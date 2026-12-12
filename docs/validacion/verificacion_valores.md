# Verificación de valores frente a fuentes (ultrasonido)

Revisión de dic. 2026 de los valores que el código y la documentación marcaban como «sin verificar», «supuesto» o
«sólo por resúmenes», con prioridad en lo que usa el dataset de ecografía y de transmisión axial (adulto y
pediátrico). Rayos X, EIT y RM no se revisaron en esta pasada.

## Cómo se buscó y qué significa cada estado

Esta vez la red llegaba a PubMed (E-utilities), PMC/Europe PMC (texto completo de los artículos de acceso abierto),
arXiv y Zenodo. **No** llegaba a la base de datos de IT'IS (`itis.swiss`), a las editoriales (ScienceDirect,
pubs.aip.org) ni a HAL, así que Duck (1990), IT'IS v4.1, ICRU 44/46 y Mast (ARLO 2000) siguen sin leerse en el
original. Los ficheros descargados quedan en `outputs/fuentes/` (no versionados).

| Estado | Significado |
|---|---|
| **texto completo** | cifra leída en el artículo original (PMC o arXiv) |
| **resumen** | cifra leída en el resumen de PubMed del artículo original (no en un buscador) |
| **secundaria** | cifra leída en texto completo, pero en una tabla que recopila otras fuentes (IT'IS, Duck, Mast, Culjat); no es la medida original |
| **sin verificar** | no se encontró fuente accesible; estimación o valor recordado |

«Compatible» quiere decir que el valor del código cae dentro del intervalo publicado (o a menos de 1 DT de la media).

## Tejidos del ultrasonido (`wavesim/materials/acoustic.py`)

ρ en kg/m³, c en m/s, α en dB/(cm·MHz^y) (y = 1 salvo indicación).

| Valor | Código | Publicado | Fuente | Estado |
|---|---|---|---|---|
| piel, c | 1615 | epidermis 1645, dermis 1595 (ex vivo, 24 °C, 20-30 MHz) | Moran, Bush y Bamber, Ultrasound Med Biol 21:1177 (1995), PMID 8849832 | resumen; compatible |
| piel, c | 1615 | 1537-1720 | tabla 1 de Fernandez et al., Adv Sci 11:e2400271 (2024), PMC11165531, que cita IT'IS | secundaria; compatible |
| piel, ρ | 1109 | 1100-1130 | ídem (IT'IS) | secundaria; compatible |
| piel, α | 1.8 | 0.44-1.84 (recopilación); Moran 1995: epidermis α1 = 0.44 ± 0.26 dB/cm con n = 1.55, dermis 0.264 ± 0.17 con n = 1.69 (medido a 20-30 MHz) | PMC11165531; PMID 8849832 | secundaria + resumen; en el borde alto. A 3 MHz el código da 5.4 dB/cm y la ley de Moran extrapolada 1.7-2.4: ~3 veces más, pero en 1-2 mm de piel es < 1 dB de ida y vuelta. **No se cambia** |
| grasa, c | 1450 | 1450-1478 (recopilación); 1478 (grasa abdominal, Mast et al. 1998); «valor nominal 1440» | PMC11165531; tabla 1 de Gray et al., Int J Hyperthermia 39:918 (2022), PMC9612938; Ruby et al., Medicine 100:e23576 (2021), PMC7982197 | secundaria; compatible (borde bajo, a 37 °C) |
| grasa, ρ | 911 | 810-960 | PMC11165531 (IT'IS) | secundaria; compatible |
| grasa, α | 0.6 | 0.29-0.48 (Culjat 2010, Mast 2000); 0.59 (Mast 1998); 7 Np/(m·MHz) = 0.61 (Szabo 2004 / NCRP 74) | PMC11165531; PMC9612938; tabla 3 de Kyriakou et al., J Ther Ultrasound 3 (2015), PMC4521448 | secundaria; compatible con la dispersión entre recopilaciones (0.29-0.61), en el borde alto |
| músculo, c | 1580 | 1547-1616 (recopilación); in vivo, pantorrilla entera (grasa + músculo) 1560-1571 ± 5 en 2 voluntarios sanos | PMC11165531; Ruby et al. 2021, PMC7982197 | secundaria + texto completo; compatible |
| músculo, ρ | 1090 | 1040-1180 | PMC11165531 (IT'IS) | secundaria; compatible |
| músculo, α | 1.09 | 0.23-1.09 | PMC11165531 (Culjat, Keshavarzi) | secundaria; compatible (borde alto) |
| sangre, c / α | 1578 / 0.2 (y = 1.2) | 1575 m/s y 1.7 Np/(m·MHz) = 0.15 dB/(cm·MHz); 1570-1584 m/s | Kyriakou et al. 2015, PMC4521448 (Szabo/NCRP); Moyano et al., Healthcare 10:423 (2022), PMC8954895 | secundaria; compatible |
| hematoma (coágulo), α | 0.3 (y = 1.2) | pendiente 0.43 dB/(cm·MHz) en trombos de 12 h, 3-8 MHz | Shung, Fei y Ballard, J Clin Ultrasound 14:269 (1986), PMID 3084583 | resumen; compatible (el código da 1.12 dB/cm a 3 MHz y 3.6 a 8 MHz; la pendiente publicada, 1.29 y 3.4) |
| hematoma (coágulo), α | 0.3 (y = 1.2) | 0.09-0.23 Np/cm en coágulos humanos entre 120 kHz y 3.5 MHz, 20 °C (el código: 0.15 Np/cm a 3.5 MHz) | Nahirnyak, Yoon y Holland, J Acoust Soc Am 119:3766 (2006), PMID 16838520 | resumen; compatible |
| hematoma, ρ | 1060 | 1080 kg/m³ (densidad de la sangre que usa un estudio de coágulos, citada) | Auboire et al., Pharmaceutics 13 (2021), PMC8537785 | secundaria; compatible (−1.9 %) |
| hematoma, c; edema | 1580; 1500, 1010 | — | — | sin verificar (estimación) |
| médula amarilla, c | 1450 | 1430 (capa de médula del modelo in vivo de la tibia); médula bovina 1372 a 37 °C (750 kHz) | Laloy-Borgna et al., IEEE TMI 45:2443 (2026), arXiv 2512.18793; El-Sariti et al., Ultrasound Med Biol 32:985 (2006), PMID 16785020 | texto completo + resumen; compatible con el humano in vivo (+1.4 %); la bovina es un 5 % más lenta |
| cortical isótropa, c_p | 3500 | **radial**: 3022-3374 (fémur de ancianos ex vivo, 2.5 MHz, imagen intracortical); 3300 con 5 % de porosidad → 2900 con 20 % (velocidad medida por espectroscopía de resonancia, Peralta et al., Ultrasound Med Biol 47:799, 2021, según lo cita el anterior); 3200 en el modelo in vivo de la tibia. **Axial**: 3950 (ídem); pico del SOS axial Omnisense en tibia 3928-3939 y en radio 4161-4169 | Dia et al., arXiv 2502.08824 (2025); Laloy-Borgna et al. 2026 (arXiv 2512.18793); Weiss et al., Osteoporos Int 11:688 (2000), PMID 11095172; Drake et al., J Clin Densitom 4:239 (2001), PMID 11740066 | texto completo + resumen. Compatible como valor isótropo intermedio (3200-3950), pero un 6-9 % más rápido que la velocidad **radial**, que es la que recorre el haz de la ecografía. No se cambia (cambiaría todo el 2D adulto); para la ecografía es más fiel `anisotropic_bone` |
| cortical anisótropa (`CORTICAL_STIFFNESS`), c radial / axial | 3221 / 4024 | 3200 / 3950 in vivo (tibia); 3300 radial con 5 % de porosidad | Laloy-Borgna et al. 2026; Dia et al. 2025 (Peralta) | texto completo; compatible (+0.7 % y +1.9 %) |
| cortical, α | 5.0 | 6.7 ± 2.2 dB/(MHz·cm) in vivo (radio, 1/3 distal, eco de impulsos a 3.5 MHz, 5 sujetos, «aparente») | Minonzio et al., Phys Med Biol 66 (2021), PMID 34192679 | resumen; compatible (−25 %, dentro de 1 DT) |
| cortical, ρ y c_s | 1908; 1800 | densidad aparente 1.90 ± 0.07 g/cm³ (1.80-1.96 según la altura; 1.91-1.94 en la diáfisis media); C44 = 6.2 ± 0.4, C55 = 5.6 ± 0.8 y C66 = 4.5 ± 0.7 GPa → ondas S de 1806, 1717 y 1539 m/s; C11 = 16.8, C22 = 19.7 y C33 = 27.3 GPa → P de 2974 (radial), 3220 (circunferencial) y 3791 m/s (axial); fémur humano, transmisión ultrasónica a lo largo de toda la diáfisis | Espinoza Orías et al., J Mech Behav Biomed Mater 2:255 (2009), PMC2702870 | texto completo; compatibles (ρ +0.4 %; c_s entre C55 y C44). La c_p isótropa (3500) queda entre la radial y la axial, como arriba |
| trabecular, c | 2100 | 1961 ± 239 (fémur proximal humano, 15 muestras, toneburst de 300 kHz) | Pollintine, Haddaway y Davie, Phys Med Biol 45:1941 (2000), PMID 10943930 | resumen; compatible (+7 %, dentro de 1 DT). ρ = 1178 y α = 15: sin verificar |
| cartílago epifisario, c | 1630 | «típicamente 1630 m/s» en cartílago articular normal; atenuación 1-147 dB/mm a 5-100 MHz | Nieminen et al., Crit Rev Biomed Eng 37:461 (2009), PMID 20565380 | resumen (antes, sólo buscador); compatible |
| fisis, c, ρ, α | 1600, 1080, 1.0 | — | — | sin verificar (no hay medida del cartílago de crecimiento) |
| fascia y periostio | 1120, 1650, 2.5 | — | — | sin verificar (estimación entre piel y tendón) |
| B/A (no linealidad) | tabla `B_OVER_A` | — | — | no revisado en esta pasada |

## Pediátrico (`wavesim/phantoms/pediatric.py`, [pediatrico.md](pediatrico.md))

| Valor | Código | Publicado | Fuente | Estado |
|---|---|---|---|---|
| mineralización de la matriz | 0.944 (2-12 años) | CaMean −5.6 % (trabecular, 54 sujetos de 1.5-23 años, sin dependencia de la edad); la cortical, otro −3.1 % respecto a la trabecular del mismo niño | Fratzl-Zelman et al., Bone 44:1043 (2009), PMID 19268565 | resumen (antes, buscador). Compatible con la trabecular; la cortical infantil podría estar algo menos mineralizada que el 0.944 del modelo (la comparación con la cortical adulta no está en el resumen) |
| cortical infantil frente a adulta | módulo ∝ (fracción mineral)^2.2 | módulo de Young −34 %, densidad de ceniza −17 % (12 niños de 4-15 años frente a 12 adultos, compresión) | Öhman et al., Bone 49:769 (2011), PMID 21763479 | resumen; compatible |
| velocidad cortical relativa al adulto | 0.877 a 8 años, 0.835 a 0.5 años (c_p de volumen) | SOS axial del radio a ~8 años: 3588 ± 128 m/s (104 controles, Sudáfrica, Mini-Omnisense) frente a 4161-4169 de pico adulto → 0.86; tibia al nacer 2968 ± 100 m/s (65 a término, Omnisense 7000S) frente a 3928-3939 → 0.75 | Roberts et al., PLoS One 17:e0276290 (2022), PMC9576091; Chen et al., PLoS One 11:e0166434 (2016), PMC5104474; Weiss 2000; Drake 2001 | texto completo + resumen. A 8 años, compatible (−2 %). En el lactante el SOS axial cae más que la c_p del modelo, como se espera de una onda guiada en una cortical de 0.5 mm (más fina que la longitud de onda); no se comparan directamente |
| cierre de la fisis tibial proximal | 15.9 (F) / 16.9 (M) | 15.9 y 16.9 años; la niña más joven cerrada, 12 años | Xiao et al., Medicine 102:e35028 (2023), PMC10637532 | texto completo (antes, resumen) |
| grosor del periostio infantil | 2.0 → 0.5 mm | — (J Anat 224:142, 2014 no es de acceso abierto; no se encontró medida infantil) | — | sin verificar |

## Imitadores ([negativos_dificiles.md](negativos_dificiles.md))

| Valor | Código | Publicado | Fuente | Estado |
|---|---|---|---|---|
| inclinación del canal nutricio | **70-85°** (antes 45-70°) | longitud del canal tibial entre sus dos orificios 37 ± 12 mm (hombres, dcha.) y 31 ± 13 (mujeres), 106 pacientes; 51 ± 9 mm a lo largo del eje (tibias con un foramen), 41 ± 10 y 26 ± 11 (principal y accesorio con dos) | Almansour et al., J Clin Med 9:1135 (2020), PMC7230153; Li et al., Biomed Res Int 2015:171672, PMC4692976 | texto completo. Con una cortical de 4-7 mm (grosor supuesto: ninguno de los dos lo mide) da atan(20-50 / 4-7) ≈ 70-85°. **Corregido** |
| diámetro del foramen | 0.4-1.2 mm | Li et al. no lo miden (bordes poco definidos en TAC) | — | sin cambios (orden de magnitud, resúmenes) |
| callo, espículas de la entesis | — | — | — | sin verificar |

Efecto medido del cambio de inclinación: ver «Medidas» abajo.

## Transmisión axial: asimetría bilateral ([transmision_axial.md](transmision_axial.md))

| Valor | Código | Publicado | Fuente | Estado |
|---|---|---|---|---|
| asimetría bilateral del SOS del radio (QUS de transmisión axial; el resumen no nombra el aparato) | `asym_quality_sigma` = 1 % (calidad) y `asym_sigma` = 3 % (grosores) | SOS del radio derecho 4047.5 ± 121.0 frente a izquierdo 4026.3 ± 113.4 m/s (p < 0.001); diferencia absoluta media entre lados 1.94 % (IC 95 % 1.73-2.15), 260 mujeres sanas diestras de 60 ± 7 años | Vrahoriti et al., Eur Radiol 14:953 (2004), PMID 14605842 | resumen |
| asimetría bilateral de la cortical (HR-pQCT) | `asym_sigma` = 3 % | diferencias **medias** dominante − no dominante: tibia −1.51 % de grosor cortical, −1.05 % de área, −0.77 % de densidad; radio +2.11 % de área cortical (100 sanos de 31 ± 12 años); la dispersión individual no está en el resumen | Hildebrandt et al., J Clin Densitom 19:250 (2016), PMID 25863722 | resumen; orden compatible, sigma no verificable |
| precisión a corto plazo del SOS (mismo observador) | — | radio 0.76 %, tibia 0.47 %; entre observadores 0.77-2.39 % | Damilakis et al., Invest Radiol 38:207 (2003), PMID 12649644 | resumen |
| ganancia, inclinación y posición de los elementos | 2 dB, 0.3°, 0.05 mm | — | — | sin verificar |
| tendencia y variación a lo largo del hueso, recolocación | 5 %/100 mm, 1.5 %, 2 mm | — | — | sin verificar |

Una diferencia absoluta media de 1.94 % con una media de +0.53 % corresponde a una diferencia entre lados con
desviación típica ≈ 2.3-2.4 % (para una normal, E|d| ≈ σ·√(2/π) si la media es pequeña). Quitando el error de medida
de los dos lados (√2 · 0.76 % ≈ 1.1 %) queda una asimetría propia del hueso de ≈ 2.1 %. Es el radio de mujeres
mayores diestras (el brazo dominante pesa); para la tibia no se encontró dato.

En el modelo, 1 % de mineralización cambia la c_p cortical un 1.46 % (`porous.acoustic_effective`, 5 % de
porosidad) y la porosidad (2.5 × la sigma) apenas la mueve (−0.12 % por +2.5 %): con `asym_quality_sigma` = 1 % la
c_p del lado contrario difiere con DT ≈ 1.5 %, y con 1.5 % ≈ 2.2 %.

## Medidas

### Inclinación del canal nutricio (45-70° → 70-85°)

Mismo protocolo que `benchmarks/hard_negatives.py --parte imitadores` (3 MHz, modo realista, gemelo sano, mismas semillas
de paciente y de imitador: con el sorteo nuevo cambian el ángulo y, por la mayor extensión del canal, la posición),
sólo el foramen, n = 3 pacientes por población (los 3 primeros de la tabla de [negativos_dificiles.md](negativos_dificiles.md);
CPU compartida). Resultados en `benchmarks/data/visibilidad/foramen_70_85.jsonl`. Δ en dB, mediana (mín. a máx.):

| Población | Medida | 45-70° (antes) | 70-85° (ahora) | Δ pareado mediano |
|---|---|---|---|---|
| adulto (tibia) | ROI | 3.3 (2.8 a 4.7) | 4.1 (3.4 a 5.0) | +0.6 |
| adulto | registrada | 5.7 (4.6 a 6.6) | 6.6 (5.5 a 6.6) | +0.9 |
| adulto | registrada con ruido | 3.3 (1.9 a 5.8) | 4.5 (2.4 a 7.1) | +1.1 |
| niño (radio distal) | ROI | 3.7 (3.5 a 4.4) | 4.1 (4.1 a 4.9) | +0.5 |
| niño | registrada | 5.1 (5.1 a 5.5) | 6.0 (5.5 a 6.9) | +0.9 |
| niño | registrada con ruido | 2.9 (2.4 a 6.1) | 3.1 (2.7 a 6.3) | +0.2 |

El canal más tumbado recorre más cortical en el plano de la imagen y cambia algo más la imagen frente al gemelo
(+0.5 a +0.9 dB sin ruido): el foramen pasa a ser un negativo **algo más difícil**, del orden de una fractura transversal
(5.2-7.7 dB registrada). Con n = 3 la diferencia es una tendencia, no una cifra firme. Tests: `tests/test_negativos.py`
28 pasan. Sólo cambia el sorteo de `random_mimic`/`random_ring_mimic` (los imitadores son opcionales): el dataset por
defecto, sin imitadores, no cambia.

### Asimetría bilateral en la transmisión axial (1 % → 1.5 % de calidad ósea)

`benchmarks/asimetria_bilateral.py` (resultados en `benchmarks/data/transmision_axial/asimetria_bilateral.json`):
50 tibias de adulto con cuerpos sorteados (semilla 51, fracturas 50 %, 1 emisor, 0.5-1 MHz), sólo el protocolo
contralateral (`ReferenceProtocol(scan_refs=0)`), con `asym_quality_sigma` = 1 % (valor por defecto) y 1.5 % (lleva la
asimetría de la c_p del modelo de ~1.5 % a ~2.2 %, la publicada para el radio). La medida principal es la misma en las dos
variantes (comparación pareada); regresión logística con validación cruzada por paciente como en
`transmision_axial.py`, IC por bootstrap pareado. n = 50: 24 fracturas, 11 visibles.

| Medida | 1 % | 1.5 % | Δ (IC 95 %) |
|---|---|---|---|
| DT robusta de Δ tiempo apilado (principal − contralateral) en las 26 sanas | 383 ns | 630 ns | +65 % |
| AUC «visible», protocolo contralateral completo | 0.64 | 0.52 | −0.12 (−0.26 a 0.00) |
| AUC «visible», 4 rasgos relativos (Δ tof por receptor, retraso, decorrelación, Δ energía) | 0.61 | 0.52 | −0.08 (−0.28 a +0.04) |
| AUC «visible», sólo Δ tof por receptor (sin ajustar) | 0.74 | 0.64 | — |
| AUC «presente», 4 rasgos relativos | 0.71 | 0.60 | −0.10 (−0.22 a −0.01) |

Con la asimetría del radio publicada, la ventaja del contralateral se reduce a la mitad o desaparece: el retraso que
mide el protocolo (0.4-0.45 µs de mediana en las fracturas visibles, [transmision_axial.md](transmision_axial.md)) queda
por debajo de la dispersión entre lados sanos (0.63 µs). Las cifras absolutas de AUC con 11 positivos visibles son
ruidosas (IC de ±0.15); lo robusto es el sentido y el tamaño del cambio en la dispersión de las sanas.

**No se cambia el valor por defecto** (1 %): el dato publicado es del radio de mujeres diestras de 60 años, donde la
dominancia pesa; en la tibia las diferencias medias entre lados por HR-pQCT son menores (−0.8 a −1.5 %, Hildebrandt et al.
2016) y no se encontró la dispersión individual del SOS tibial. Para el radio (niños con `child_fraction`) el 1 % se
queda corto. Quien entrene con `reference=ReferenceProtocol()` debería probar también `asym_quality_sigma=0.015`.

## Resumen

- 37 filas revisadas: 8 con alguna fuente leída en **texto completo** (cortical radial/axial, densidad y onda S de la
  cortical, médula, músculo in vivo, canal nutricio, SOS pediátrico, cierre de la fisis tibial), 12 sólo en **resumen de
  PubMed**, 9 sólo en tablas **secundarias** (IT'IS, Duck, Mast citados por otros artículos) y 8 **sin verificar** (fisis,
  fascia y periostio, edema y c del hematoma, grosor del periostio infantil, callo y entesis, sigmas del aparato y de la
  colocación en la transmisión axial, B/A).
- Corregido: inclinación del canal nutricio 45-70° → 70-85° (efecto medido arriba).
- Fuera de rango pero no cambiado, con motivo: cortical isótropa 3500 m/s frente a 3022-3374 radial (cambiaría todo el
  2D adulto; la opción anisótropa la reproduce); atenuación de la piel a 3 MHz (~3 veces la de Moran 1995, < 1 dB en
  total); asimetría bilateral del radio (1.5 % frente a ~2.1 %; sensibilidad medida).
- Referencias de imagen comprobadas en PubMed: Matrone 2015, Lediju 2011, Rodriguez-Molares 2020 (Mallart-Fink 1994,
  no).

