# Fantomas pediátricos: hueso en crecimiento y fracturas infantiles

`wavesim.phantoms.pediatric` genera el corte longitudinal de la extremidad de un niño de 0.5 a 16 años
(`pediatric_spec(preset, edad, sexo)`, `random_pediatric_spec`) y sus fracturas típicas
(`random_pediatric_fracture`). El generador de datasets lo usa con `body="nino"`, un preset pediátrico o
`child_fraction` (ver [docs/dataset.md](../dataset.md)). Benchmark: `benchmarks/pediatric_visibility.py`.
Tests: `tests/test_pediatric.py`.

**Qué está verificado.** La red de estas sesiones no llegaba a PubMed, PMC, Nature, HAL, core.ac.uk, Springer, Europe
PMC, OpenAlex ni Semantic Scholar (reintentado en dic. 2026: las API REST también están bloqueadas): las fuentes se
consultaron **sólo a través de los resúmenes y fragmentos que devuelve un buscador web** (nov.-dic. 2026), no en el
original. Se marca "verificado (resumen)" lo que aparece con cifras en esos resúmenes; "no verificado" lo recordado
de libros de texto o tablas sin poder comprobarlo; "estimación" lo que no tiene fuente y se eligió por plausibilidad.
Ninguna cifra de esta página se ha medido contra datos pediátricos reales de ecografía.
En dic. 2026 se pudo llegar a PubMed, PMC y arXiv: las cifras revisadas entonces (mineralización, Öhman, cierre de
la fisis tibial, cartílago, SOS pediátrico) están en [verificacion_valores.md](verificacion_valores.md) con su estado
(texto completo o resumen de PubMed); lo demás de esta página sigue como estaba.

## Qué se modela

| Aspecto | Modelo | Fuente / fiabilidad |
|---|---|---|
| Tamaño | talla relativa al adulto `s` (percentil 50 OMS/CDC) escala el diámetro del hueso, la epífisis y la metáfisis (∝ s), la cortical (∝ s^1.5), el músculo (∝ s^1.2), la piel (∝ 0.6 + 0.4 s) y la grasa (∝ 0.8 s^0.5: menos grasa) | tallas: no verificado (±2 cm); exponentes: estimación |
| Mineralización de la matriz | `mineralization` 0.92 (lactante) → 0.944 (2-12 años) → 1 (18 años) | −5.6 % de calcio medio de la matriz en niños sanos de 1.5-23 años, sin dependencia de la edad: Fratzl-Zelman et al., Bone 44:1043 (2009), PMID 19268565, verificado (resumen de PubMed; la cortical, otro −3.1 % respecto a la trabecular). Lactante y subida puberal: estimación |
| Matriz → acústica | `porous.mineralization_factors`: el mineral que falta lo ocupa agua; módulos ∝ (fracción de volumen de mineral)^2.2 | exponente de Öhman et al., Bone 49:769 (2011): cortical infantil con módulo de Young −34 % y densidad de ceniza −17 % frente al adulto, verificado (resumen); aplicarlo a la matriz sin poros es una suposición |
| Porosidad cortical (modo realista) | ×2.5 (0.5 años) → ×2.0 (13 años) → ×1 (18 años) sobre el 5 % del adulto joven | «Pore network microarchitecture influences human cortical bone elasticity during growth and aging» (peroné; HAL hal-01468858, resumen): la fracción de poros de niños de 13 ± 4 años no difiere de la de adultos de 75 ± 13; valores concretos: estimación |
| Periostio | explícito, 2.0 mm (0.5 años) → 0.5 mm (14 años) → 0.2 mm (18 años) | "grueso y celular en el niño, fino y fibroso en el adulto" (Dumitriu et al., Pediatr Radiol 52:1392, 2022; Moraux et al., J Ultrasound Med 2019; resumen, sin cifras). Adulto: ~0.1 mm en total, capa cambial de 29 ± 3 µm (tibia) y 23 ± 3 µm (fémur), donantes de 68-99 años (Moore, Milz y Knothe Tate, J Anat 224:142, 2014): verificado (resumen). Grosor infantil: **no verificado** (estimación dentro del 0.5-2 mm del encargo; la neoformación ósea subperióstica fisiológica del lactante, ≤ 1.8 mm y 0.7-0.9 mm de media en radiografías post mortem de 101 lactantes, es otra cosa) |
| Fisis | banda de cartílago (`physis`) ondulada (0.2-0.6 mm, periodo 3-5 mm), 2.5 mm (0.5 años) → 1.0 mm (16 años), abierta hasta la edad de cierre | grosor por edad: estimación. **Contraste (verificado, resumen)**: anchura ecográfica de la fisis en niños sanos (hueco entre el hueso de la metáfisis y el de la epífisis) de 2.7 mm en el radio distal (IC 95 % 2.4-3.0; tibia 3.3, peroné 3.1, cúbito 3.2; 0-12 años; Ng, Martin y Lewiss, Crit Ultrasound J 4(S1):A17, 2012) y de 3.2 ± 0.9 mm en el radio y 3.9 ± 0.9 en la tibia (95 niños, sin diferencias por edad ni sexo; Pediatr Emerg Care 30(12):871, 2014). En el fantoma ese hueco es la fisis más el cartílago hasta el núcleo: 3.7 mm a los 2 años, 3.1 a los 6 y 2.1 a los 12 (del orden medido, pero con una tendencia con la edad que esos estudios no ven) |
| Médula | roja (`red_marrow`) en la diáfisis hasta los 5.5 años, amarilla (`marrow`) después | grasa en la diáfisis femoral desde los 3 meses y habitual (heterogénea) a los 12; amarilla homogénea hacia los 10 años según datos anteriores (RM de 81 niños, Radiology 1993; resumen). Fracción roja lineal de 1 (1 año) a 0 (10 años) y umbral en 0.5: estimación. La metáfisis (trabecular) no cambia |
| Epífisis | cartílago hialino (`epiphyseal_cartilage`) con núcleo de osificación secundario (elipse trabecular con ribete cortical) de tamaño 0 antes de aparecer, 0.25 al aparecer y 0.92 al cerrar | edades: ver abajo; curva de crecimiento: estimación |
| Metáfisis | médula → hueso trabecular junto a la fisis, cortical adelgazada al 50 %, hueso ensanchado (`flare`) | estimación (forma) |

No se modela: la mezcla de médula roja y amarilla (cada fantoma tiene un solo tejido en la cavidad; la diferencia
acústica es pequeña: impedancia 1.55 frente a 1.42 MRayl, reflexión de ~4 % entre ambas, y la cortical refleja
igual), la grasa relativamente mayor del lactante, la menor adherencia del periostio salvo a través del
hematoma subperióstico, la mineralización en rayos X, RM y electromagnetismo (sólo la usa la acústica) y el 3D
(`limb_3d` sigue siendo adulto: añadir fisis y núcleo en 3D no era directo).

## Tabla por edad (radio distal, niña)

`pediatric_spec("radio_distal_pediatrico", edad, "F")`. Grosores en mm. c_p y ρ: cortical efectiva del modo
realista (porosidad media = 5 % × factor, poros de sangre) a 3 MHz con `porous.acoustic_effective`; el adulto da
3500 m/s y 1908 kg/m³.

| edad | talla rel. | piel | grasa | cortical | diámetro del hueso | periostio | fisis | núcleo | mineralización | porosidad | c_p (m/s) | ρ (kg/m³) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.40 | 1.0 | 1.3 | 0.51 | 5.6 | 2.00 | 2.5 | 0.00 | 0.920 | 12.5 % | 2923 | 1750 |
| 1 | 0.45 | 1.0 | 1.3 | 0.61 | 6.3 | 1.87 | 2.4 | 0.26 | 0.928 | 12.4 % | 2960 | 1759 |
| 2 | 0.52 | 1.1 | 1.4 | 0.76 | 7.3 | 1.60 | 2.3 | 0.34 | 0.944 | 12.1 % | 3035 | 1779 |
| 4 | 0.63 | 1.1 | 1.6 | 1.00 | 8.8 | 1.35 | 2.1 | 0.46 | 0.944 | 11.5 % | 3048 | 1784 |
| 6 | 0.70 | 1.1 | 1.7 | 1.18 | 9.9 | 1.10 | 1.9 | 0.57 | 0.944 | 11.0 % | 3062 | 1788 |
| 8 | 0.78 | 1.2 | 1.8 | 1.37 | 10.9 | 0.95 | 1.8 | 0.66 | 0.944 | 10.7 % | 3069 | 1791 |
| 10 | 0.85 | 1.2 | 1.8 | 1.56 | 11.9 | 0.80 | 1.6 | 0.75 | 0.944 | 10.4 % | 3076 | 1793 |
| 12 | 0.93 | 1.3 | 1.9 | 1.78 | 13.0 | 0.65 | 1.3 | 0.84 | 0.944 | 10.1 % | 3083 | 1795 |
| 14 | 0.98 | 1.3 | 2.0 | 1.94 | 13.7 | 0.50 | 1.1 | 0.92 | 0.963 | 9.0 % | 3198 | 1827 |
| 16 | 1.00 | 1.3 | 2.0 | 1.99 | 13.9 | 0.35 | cerrada | — | 0.981 | 7.0 % | 3344 | 1867 |

La cortical infantil sale un 12-17 % más lenta que la adulta. Es coherente con Öhman et al. (−34 % de módulo y una
densidad algo menor dan c ≈ √(0.66/0.95) ≈ 0.83, −17 %; resumen de PubMed, PMID 21763479). **Comparación con el QUS
pediátrico (dic. 2026, [verificacion_valores.md](verificacion_valores.md))**: el SOS axial del radio en 104 niños sanos de
~8 años es 3588 ± 128 m/s (Roberts et al., PLoS One 2022, PMC9576091, texto completo) frente a 4161-4169 m/s de pico
adulto (Weiss et al. 2000; Drake et al. 2001; resúmenes): 0.86 del adulto, frente a 0.877 del modelo a 8 años. En la
tibia al nacer, 2968 ± 100 m/s (Chen et al., PLoS One 2016, PMC5104474) frente a 3928-3939: 0.75, por debajo del 0.835
del modelo a 0.5 años, como se espera de una onda guiada en una cortical de 0.5 mm, más fina que la longitud de onda.
La onda axial del QUS no es la velocidad de volumen del modelo: la comparación es sólo de orden (Zadik et al. 2003 y
Scherrer et al. 2014 no dan cifras en m/s en el resumen).

En el modo básico (sin mapa de porosidad) la cortical y el trabecular del niño toman el medio efectivo en la
porosidad (5 %) y la BV/TV (20 %) de referencia de la tabla: sólo cambia la matriz.

## Edad de aparición del núcleo y de cierre de la fisis

| Hueso (preset) | Núcleo (F / M, años) | Cierre (F / M, años) | Fuente |
|---|---|---|---|
| radio distal (`radio_distal_pediatrico`) | 0.9 / 1.2 | 15 / 17 | núcleo a los 5-17 meses (niñas) y 6-22 (niños); cierre ~15 y ~17 (POSNA; RM de 22 mujeres: 15-18 años): verificado (resumen) |
| tibia distal (`tibia_distal_pediatrica`) | 0.5 / 0.6 | 14.5 / 16.5 | núcleo ~6 meses ("durante el primer año"); cierre a los 12-17 (niñas) y 15-20 (niños), "completo a los 14-15": verificado (resumen, rangos) |
| tibia proximal (`tibia_proximal_pediatrica`) | 0 / 0 | 15.9 / 16.9 | núcleo presente al nacer: no verificado (textos de anatomía). Cierre: 15.9 (niñas) y 16.9 años (niños) de media en una serie de RM de rodilla de 99 niños de 4-18 años («How to predict the dimensions of anterior cruciate ligament in children based on MRI?», Xiao et al., Medicine 2023; PMC10637532, texto completo), con la niña más joven cerrada a los 12; un estudio sueco de RM (Kvist et al., Acta Paediatr 2021, 958 sujetos de 14-21.5 años) ve el cierre ~2 años antes en mujeres y la tibia proximal después de la distal: verificado (resumen). Antes 15.5 / 17.5, de memoria |

Los grosores del adulto equivalente de cada preset (dorso del radio distal con los tendones extensores como
"músculo"; cara anteromedial de la tibia) son estimaciones de anatomía ecográfica.

## Acústica del cartílago

| Tejido | ρ (kg/m³) | c (m/s) | α (dB/(cm·MHz)) | Fuente |
|---|---|---|---|---|
| `epiphyseal_cartilage` | 1100 | 1630 | 1.5 | velocidad "típicamente 1630 m/s" en cartílago articular normal y atenuación de 1-147 dB/mm entre 5 y 100 MHz (revisión de Nieminen et al., resumen; ~2 dB/(cm·MHz) a 5 MHz); cartílago bovino a 30 MHz: 1758 ± 107 m/s perpendicular y 1617 ± 55 paralelo (resumen). Densidad: ICRU 44 (la de la tabla de rayos X). Atenuación tomada algo menor: estimación |
| `physis` | 1080 | 1600 | 1.0 | **no verificado**: no hay medida revisada por pares del cartílago de crecimiento (vuelto a buscar en dic. 2026; sólo patentes de edad ósea por ecografía con ~1700 m/s, sin fuente primaria). Cartílago articular, para comparar: 1650 ± 79 y 1642 ± 78 m/s in situ en rodilla humana (RM + ecografía), 1658 ± 185 m/s a 25 MHz en fémur humano normal, 1518-1701 m/s en rótula bovina a 50 MHz según la orientación (resúmenes). 1600 m/s cae en ese intervalo; estimación entre el cartílago hialino y el agua, más hidratado y celular; hipoecoico |

Los dos se tratan como fluidos (c_s = 0): la onda S del cartílago a MHz se extingue en micras y con c_s > 0 la malla
λ/8 del ecógrafo no la resolvería. El tejido `cartilage` del atlas (c_s = 400 m/s) no cambia. En dieléctrica, rayos X,
óptica y RM son alias del cartílago (la fisis con T2 algo más largo, estimación).

## Fracturas pediátricas y sus máscaras

Tipos separados de los del adulto (`PEDIATRIC_FRACTURE_KINDS`; `FRACTURE_KINDS` no cambia). Rangos en
`random_pediatric_fracture`; la posición se sortea respecto a la fisis del fantoma.

| Tipo | Geometría | Máscara `fracture` |
|---|---|---|
| `rodete` (torus) | las dos corticales se abomban hacia fuera 0.5-2 mm en 3-8 mm, en la metáfisis a 3-12 mm de la fisis; sin grieta | **convención**: la cortical (cercana y lejana) del tramo abombado |
| `tallo_verde` | arqueamiento de 0.5-2.5 mm (cuerda 25-50 mm) + grieta de 0.1-0.4 mm en la cortical **convexa** (la cercana si el arco mira a la sonda); la cóncava, intacta y arqueada | la grieta |
| `deformacion_plastica` | arqueamiento de 0.8-3 mm (cuerda 30-60 mm), sin grieta | **convención**: la cortical convexa en el 30 % central del arco |
| `salter_harris_1` | fisis ensanchada 0.5-2 mm (relleno de hematoma), epífisis desplazada 0-1.5 mm | la fisis entera (plano de separación) |
| `salter_harris_2` | + trazo desde la fisis por la metáfisis hasta la cortical (fragmento de Thurston Holland, que va con la epífisis) | trazo + fisis |
| `salter_harris_3` | trazo por la epífisis (cartílago y núcleo) hasta la superficie articular; sólo se desplaza una parte | trazo + fisis del fragmento |
| `salter_harris_4` | trazo oblicuo por metáfisis, fisis y epífisis | trazo + fisis ±1.5 mm alrededor del cruce |
| `salter_harris_5` | compresión: fisis un 30-60 % más fina, sin desplazamiento | la fisis entera |
| `nino_que_empieza_a_andar` | grieta espiroidea (oblicua 35-60° en el corte) de 0.05-0.2 mm, no desplazada, en la diáfisis distal de la tibia (0.75-4 años) | la grieta |
| `hematoma_subperiostico` | periostio elevado 1-4 mm por un hematoma de 8-20 mm sobre una fisura cortical oculta | la fisura (el hematoma, en `hematoma`) |

Los tipos de Salter-Harris (el 70 % con hematoma subperióstico de 0.5-2.5 mm) necesitan una fisis abierta; la
fisis sana no se etiqueta nunca. Las máscaras `hematoma` y `edema` siguen el mismo convenio que en el adulto.

## Visibilidad en ecografía medida

Medido con `benchmarks/pediatric_visibility.py --n 6` (resultados en `benchmarks/data/visibilidad/pediatrico.jsonl`):
seis niños al azar (radio distal de 2-13 años; tibia distal de 0.75-4 años para la fractura del niño que empieza a
andar), cada uno con todos los tipos y un gemelo sano. Ecografía del generador (3 MHz, ondas planas (-8, 0, 8)°,
modo realista). Cada imagen se mide **sin ruido** y **con el ruido de canal calibrado** y el posprocesado de un
ecógrafo aleatorio (realizaciones independientes en el caso y en el gemelo; `benchmarks/_visibilidad.py`). Medidas:

- **ROI**: RMS de |dB(fractura) − dB(sano)| en la ROI de la máscara (±2 mm, ±1.5 mm) menos el RMS fuera (la de
  siempre).
- **registrada** (nueva): en cada ventana de 4 × 3 mm, el menor RMS de la diferencia desplazando el gemelo hasta
  ±1 mm en x y ±2 mm en z; máximo menos mediana sobre las ventanas. No usa la máscara (encuentra el escalón de un
  Salter-Harris desplazado lejos del trazo) y descuenta los desplazamientos rígidos.
- **suelo**: la misma medida entre dos exploraciones con ruido del gemelo sano. Con ruido, el umbral es el
  percentil 95 del suelo (2.6 dB para la ROI, 4.2 dB para la registrada; un 4 dB fijo cae dentro del suelo).

Mediana (mín. a máx.) en dB; n = 6 salvo el tallo verde (3 con la grieta cercana y 3 con la lejana):

| Tipo | ROI | ROI con ruido | registrada | registrada con ruido | ≥ umbral (ROI / reg. / reg. con ruido) | criterio |
|---|---|---|---|---|---|---|
| rodete (abombamiento 0.55-1.4 mm) | 2.9 (1.8 a 3.8) | 1.9 (1.0 a 4.4) | 5.1 (3.9 a 5.9) | 3.6 (2.3 a 6.5) | 0 / 5 / 2 | visible |
| tallo verde, grieta cercana | 4.6 (3.8 a 5.4) | 2.2 (0.4 a 3.1) | 5.0 (4.4 a 5.5) | 2.9 (2.1 a 4.3) | 2 / 3 / 1 | visible |
| tallo verde, grieta lejana | −3.3 (−4.4 a −2.2) | 0.5 (−1.2 a 2.1) | 5.7 (5.0 a 6.3) | 4.6 (3.8 a 5.3) | 0 / 3 / 2 | invisible |
| deformación plástica | −3.2 (−6.4 a 6.3) | −1.3 (−3.4 a 0.8) | 6.4 (5.2 a 7.9) | 5.4 (2.4 a 7.1) | 1 / 6 / 4 | invisible |
| Salter-Harris I | 2.7 (1.9 a 4.8) | 2.0 (1.1 a 4.6) | 5.0 (2.2 a 9.4) | 4.1 (1.9 a 9.7) | 1 / 3 / 2 | visible |
| Salter-Harris II | 0.8 (−2.0 a 3.3) | 1.3 (−0.4 a 4.3) | 8.7 (5.4 a 12.0) | 5.9 (3.6 a 8.1) | 0 / 6 / 5 | visible |
| Salter-Harris III | 2.1 (−2.5 a 6.8) | 1.5 (−1.4 a 6.5) | 11.2 (7.0 a 14.6) | 7.8 (2.1 a 12.8) | 3 / 6 / 5 | visible |
| Salter-Harris IV | 3.7 (1.3 a 4.7) | 2.3 (1.4 a 4.8) | 7.2 (4.9 a 11.2) | 5.8 (2.8 a 9.9) | 3 / 6 / 4 | visible |
| Salter-Harris V | 2.3 (1.8 a 2.7) | 1.6 (0.5 a 2.8) | 2.8 (2.1 a 3.4) | 2.4 (1.3 a 3.4) | 0 / 0 / 0 | invisible |
| niño que empieza a andar (grieta 0.12-0.20 mm) | 1.0 (−2.3 a 2.7) | −0.3 (−0.8 a 0.0) | 4.8 (2.9 a 8.6) | 2.7 (1.3 a 6.8) | 0 / 3 / 1 | visible ≥ 0.15 mm |
| hematoma subperióstico (1.1-2.5 mm) | 5.6 (3.4 a 9.3) | 2.5 (−0.2 a 5.6) | 10.1 (5.6 a 18.4) | 5.6 (1.2 a 10.2) | 5 / 6 / 5 | visible ≥ 1 mm |
| **fisis normal** (frente al mismo niño sin fisis) | 9.8 (6.8 a 12.6) | 6.3 (4.6 a 10.0) | 7.1 (5.7 a 8.5) | 6.1 (5.0 a 7.2) | 6 / 6 / 6 | imitador |

Acuerdo del criterio con cada medida (casos con la máscara dentro de la imagen; criterio final):

| medida | sin ruido (≥ 4 dB) | con ruido (≥ p95 del suelo) |
|---|---|---|
| ROI | 30/57 | 29/57 |
| registrada | **45/60** | 38/60 |

- **Salter-Harris desplazados**: la ROI los infravaloraba (0-3 de 6 con ≥ 4 dB); la registrada los ve todos (6/6
  en II, III y IV; 4-5/6 con ruido). Salter-Harris V queda por debajo en las dos (2.1-3.4 dB): invisible,
  confirmado.
- **Criterio ajustado (medido)**: el hematoma subperióstico de 1.1-1.4 mm da 5.6-8.6 dB registrada (ROI 3.4-7.7
  dB) en los 4 niños que lo tienen; el umbral baja de 1.5 a 1.0 mm (sólo afecta a la etiqueta `visible` de las
  muestras pediátricas). Con ese cambio el acuerdo de la registrada pasa de 41/60 a 45/60. Los demás umbrales no
  cambian.
- **Desacuerdos que quedan, y por qué no se tocan**: la deformación plástica y el tallo verde con la grieta lejana
  dan 5-8 dB registrada: el arco cambia la inclinación de la cortical y con ella el eco especular (−4 dB a 5°, ver
  abajo), lo que ninguna ventana desplazada compensa. Es un cambio que sólo se ve **comparando** con el gemelo (en
  clínica, con el lado contralateral); en una imagen sola no hay nada local, y se mantienen invisibles. El
  Salter-Harris I sin hematoma (ensanchamiento 0.8-1.5 mm) da 2.2-3.3 dB registrada porque la fisis ensanchada
  mueve la epífisis entera en x, que la registrada descuenta; la medida por ventanas sin registrar sí lo ve
  (4.2-11.8 dB). Se mantiene visible (ensanchamiento ≥ 0.5 mm), con esa salvedad.
- **Con ruido** casi todo baja 1-3 dB y el suelo de la registrada varía mucho con el ecógrafo sorteado (0.9-4.6
  dB): las fracturas finas (rodete, tallo verde cercano, niño que empieza a andar) quedan en el límite. El criterio
  describe la imagen limpia; el ruido es una dificultad añadida del dataset, no un cambio de etiqueta.
- **La fisis normal cambia la imagen más (6.8-12.6 dB ROI) que casi cualquier fractura**: es el imitador que el
  dataset pone en los negativos.

Muestra de 6 niños por tipo, 3 MHz, un solo corte: el criterio es una guía, como el del adulto.

## Figuras

Ecografía simulada (3 MHz, ondas planas (-8, 0, 8)°, modo realista, sin ruido) de una niña de 7 años en el radio
distal (`benchmarks/pediatric_visibility.py --figuras`):

![Fisis normal](../img/pediatrico_fisis_normal.png)

La fisis es la banda hipoecoica vertical (línea de puntos) que interrumpe el hueso; la metáfisis ensanchada sube
hacia ella y su cortical inclinada refleja fuera de la apertura, así que el eco del hueso se apaga hacia la fisis.
Δ frente al gemelo sano en las figuras: rodete de 1.5 mm, 1.8 dB (su pico en ángulo refleja fuera de la sonda:
menos que los rodetes de 0.6-0.7 mm de la tabla); tallo verde, 4.4 dB; Salter-Harris II, 0.7 dB (el desplazamiento
de 1.5 mm cambia toda la epífisis, ver arriba).

![Rodete frente al gemelo sano](../img/pediatrico_rodete.png)

![Tallo verde frente al gemelo sano](../img/pediatrico_tallo_verde.png)

![Salter-Harris II frente al gemelo sano](../img/pediatrico_salter_harris_2.png)

## Eco de la cortical en la metáfisis: ¿físico?

En las figuras el eco del hueso se apaga al subir por la metáfisis hacia la fisis. Medido con
`benchmarks/metaphysis_echo.py` (3 MHz, ondas planas (-8, 0, 8)°, modo realista, sin ruido; eco = máximo de la
envolvente en ±1.5 mm alrededor del periostio):

| Inclinación del hueso (tibia de adulto, |x| < 3 mm) | 0° | 5° | 10° | 15° | 20° | 25° |
|---|---|---|---|---|---|---|
| eco (dB, relativo a 0°) | 0 | −4.2 | −6.6 | −8.4 | −11.3 | −12.3 |

| Niña de 7 años, radio distal: tramo (distancia a la fisis) | pendiente del periostio | eco (dB, rel. a la diáfisis) | sin ensanchamiento (`flare = 0`) | sin adelgazar la cortical |
|---|---|---|---|---|
| 9-14 mm | 0° | 0 | +0.9 | +0.6 |
| 6-9 mm | 0° | −3.4 | +0.6 | −3.4 |
| 3-6 mm | 13° | −7.0 | +0.6 | −7.9 |
| 1.5-3 mm | 5° | −4.4 | +1.2 | −3.3 |

Sin el ensanchamiento el eco no cae; sin adelgazar la cortical cae igual: **lo que apaga el eco es la inclinación de
la superficie, no la cortical fina**. Es físico: la superficie del hueso es casi especular a 3 MHz (rugosidad de
decenas de µm frente a λ ≈ 0.5 mm), el eco de una superficie inclinada θ sale desviado 2θ y sólo una parte de la
apertura lo recoge, y el formador de haz suma de forma coherente un frente que no viene de un punto. Que el eco
óseo cae al alejarse de la incidencia normal («drop-off» de una reflexión especular) es la descripción habitual
(patentes de guiado por ecografía y un preprint de imagen de muñeca, resúmenes); no se encontró una curva medida en
dB por grado para compararla, así que la magnitud (−8 dB a 15°) es la del modelo, no una medida. La parte difusa
de una superficie real más rugosa que la del fantoma haría la caída algo más lenta. El ecografista inclina la sonda
para recuperar el eco; el dataset no lo hace (sonda paralela al eje del hueso).

## El adulto no cambia

Con los valores por defecto (`physis=None`, `mineralization=1`, `periosteum=0`) todo es idéntico bit a bit: medido con
88 fantomas adultos (4 presets × 2 modos × 11 casos) y sus medios elásticos frente al código anterior, y con muestras
del generador (4 de TAC, 4 de RM y 1 de ecografía con `randomize`). `tests/test_pediatric.py` lo comprueba en cada
ejecución.

Cambios de esta revisión que tocan las etiquetas o los fantomas, todos fuera del adulto por defecto: la médula roja
(sólo niños de menos de 5.5 años), el umbral del hematoma subperióstico (1.5 → 1.0 mm, medido; sólo la etiqueta
`visible` pediátrica) y las fracturas pediátricas e imitadores del corte transversal (sólo con `age` o
`mimic_fraction > 0`). La colocación de los imitadores (`draw_mimic(..., fit_view=True)`) sí cambia las muestras
**con imitador** también en el adulto: es una corrección medida (fracción de la máscara en la imagen 0.38 → 0.60).
Huella del adulto (fantomas longitudinales con imitadores dados, transversales de todos los tipos y muestras del
generador de TAC, RM y ecografía) idéntica antes y después: `41a50369…`.
