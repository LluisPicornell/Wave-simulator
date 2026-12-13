# Datasets para ML

`wavesim.datasets.generate_dataset` escribe muestras etiquetadas (imagen + máscara + metadatos) de ecografía, TAC y RM.
CLI: `python examples/09_generar_dataset.py --modalidad ultrasound --n 200 --workers 4 --randomize`. Trazas de
transmisión axial de un aparato de cribado sin imagen: `--modalidad axial`, ver
[Transmisión axial](#transmisión-axial-aparato-de-cribado-sin-imagen).

## Formato

Por muestra `<modalidad>_<k:05d>.npz` y un `<...>.json` de una línea (su registro del índice). `index.json` e
`index.jsonl` se reconstruyen con `wavesim.datasets.rebuild_index(dir)`.

| Campo | Contenido |
|---|---|
| `image` | float32 (nz, nx). Ecografía: dB en `[-rango dinámico, 0]`; TAC: HU; RM: magnitud |
| `mask` | uint8, fractura en la malla de la imagen; vacía si `label == 0` |
| `mask_present` | uint8, máscara geométrica aunque la modalidad no la vea |
| `label` | etiqueta de entrenamiento según `label_mode` |
| `present`, `visible` | hay fractura en el fantoma / la modalidad puede verla (y cae en la imagen) |
| `x_mm`, `z_mm`, `pixel_mm` | coordenadas de los píxeles; `pixel_mm = (dz, dx)` |
| `fracture_kind`, `body_type`, `modality`, `split` | cadenas |
| `seed`, `sample_index`, `patient_id` | semilla base, índice y paciente simulado |
| `gap_mm`, `displacement_mm`, `angle_deg`, `length_mm` | severidad (NaN sin fractura) |
| `bbox_px` = (col0, row0, col1, row1), `bbox_mm` = (x0, z0, x1, z1) | caja de `mask_present` (-1/NaN sin fractura) |
| `meta_json` | anatomía, fractura y parámetros del ecógrafo sorteados |
| `view` | `"longitudinal"` o `"transverse"` (ver [Vista transversal](#vista-transversal-eje-corto)) |
| `mask_mimic`, `mimic_kind`, `mimic_in_view`, `healing`, `hard_negative` | imitador de fractura (ver [Negativos difíciles](#negativos-difíciles-imitadores-de-fractura)) |
| `age`, `physis_in_view` | niños (ver [Niños](#niños)) |
| `iq`, `iq_noise`, `rf`, `rf_dt`, `element_x_mm`, `angles_deg` | con `save_raw` (ecografía): IQ complejo sin TGC y RF de canal (n_ondas, n_elementos, nt) con el mismo ruido que la imagen; `iq_noise` es la parte de ruido de `iq` (con ruido electrónico activo) |
| `iq_angles`, `iq_noise_angles` | con `save_raw` y composición incoherente: lo mismo para cada onda plana, (n_ondas, nz, nx) |

`label_mode="visible"` (por defecto): `label = visible`; las fracturas que la ecografía no ve quedan con `label=0`,
`present=1`. `"present"`: `label = present`. `only_visible=True` no sortea fracturas invisibles.

## Reproducibilidad, paralelismo, reanudación

- Muestra `k`: `SeedSequence(seed, spawn_key=(1, k))`; paciente `k // images_per_patient`: `(0, p)`. El resultado no
  depende de `workers` ni de `n` (test).
- `workers=N`: procesos `spawn` con `NUMBA_NUM_THREADS=OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`. Si se usa desde un
  script, protegerlo con `if __name__ == "__main__":`.
- Reanudar: se salta toda muestra cuyo `.json` tiene el mismo hash de configuración y cuyo `.npz` abre. Se escribe el
  `.npz` y, al final, el `.json` (atómico). Una muestra de una versión anterior del formato (sin `age`,
  `physis_in_view`, `view`, `mask_mimic`, `mimic_kind`, `mimic_in_view`, `healing`, `hard_negative`; su hash es el
  mismo porque esas opciones, en su valor por defecto, no entran en él) se completa con el valor por defecto cuando
  la configuración no pudo producir otro (sin niños, sin imitadores, sin vista transversal; `hard_negative` se
  recalcula con su definición) y, si no, se rehace (test).
- Particiones train/val/test por paciente (`splits`, `patient_split(seed, paciente)`), guardadas en cada registro.
  Con `images_per_patient > 1` las imágenes comparten anatomía y microestructura.

## Ecógrafo aleatorio (`randomize=True`)

Sortea (`wavesim/datasets/scanner.py`): f0 en 2.5-5 MHz (`f_range`), 1/3/5/7 ondas planas con abanico ±6-16°,
ancho de sonda (60-95 % del útil), profundidad extra 0-8 mm, TGC, ganancia -6..+12 dB, rango dinámico 40-70 dB,
curva gamma 0.7-1.4, ruido electrónico de canal (banda del transductor, **antes** del beamforming y la TGC; ver abajo),
suavizado de speckle, realce de bordes y velocidad del formador de haz ±3 % (la máscara usa esa velocidad). La malla es
λ/8 a la velocidad más lenta. Todo se guarda en `meta_json` y en el registro (`scanner`). Por defecto (sin `randomize`):
3 MHz, ángulos (-8, 0, 8), igual que antes. `scanner_ranges` (en `generate_sample` y `generate_dataset`) sustituye
rangos del sorteo (`scanner.SCANNER_RANGES`) sin cambiar el resto con la misma semilla; los ajustados a ecografías
reales de hueso y la comparación con ellas están en [validacion/sim_vs_real.md](validacion/sim_vs_real.md):
`REAL_LIKE_RANGES` (ajustado a UltraBones100k, Aixplorer con SL18-5: rango dinámico 62 dB y composición espacial
verificados en el artículo) y `UNSMOOTHED_REAL_RANGES` (ecógrafo sin reducción de speckle, como el de los volúmenes
de hombro in vivo de la segunda referencia; ganancia −6..6 dB y γ 1.0-1.3, ajustadas con el mismo encuadre que
las reales). Ninguno es el valor por defecto.

**Composición de las ondas planas** (`ScannerParams.compound`). Por defecto, `"coherent"`: se suma la señal
compleja de cada ángulo (enfoque sintético en emisión; speckle de Rayleigh). `"incoherent"` promedia las envolventes
de cada ángulo, como la composición espacial de los ecógrafos («SuperCompound» en el de UltraBones100k): suaviza el
speckle sin ensanchar el grano axial, a cambio de un grano lateral algo mayor. Se activa con el rango
`incoherent_prob` (probabilidad; 0 por defecto, sin cambiar el flujo aleatorio); con una sola onda plana se usan
tres. Con `save_raw` se guardan además `iq_angles` e `iq_noise_angles`. `reprocess_bmode` puede cambiar también la
TGC (vuelve a calibrar el ruido con ella).

**Nivel del ruido.** La primera versión fijaba la SNR de canal (15-45 dB) frente al valor eficaz de todo el RF,
dominado por el eco de la superficie del hueso: el ruido quedaba decenas de dB bajo el rango dinámico y el
40-64 % de cada imagen salía exactamente en el valor mínimo (una zona negra uniforme bajo el hueso que una red
puede usar como atajo). Ahora `noise_margin_db` (4-20 dB) fija dónde queda el ruido **en la imagen**: su nivel
eficaz en el 10 % más profundo, ya con TGC y ganancia, queda esos dB por encima del suelo del rango dinámico,
como en un escáner con la ganancia ajustada. El ruido sigue siendo de canal: se forma su imagen con el mismo DAS
y se suma a la IQ del eco (el DAS es lineal). La SNR de canal resultante se guarda en `scanner.channel_snr_db`
(9-36 dB en la medida de abajo). Medido con 6 tibias a 2.5 MHz, 1 onda plana, mismas semillas
(`noise_margin_db` 4-18 dB):

| | Imagen en el suelo del rango dinámico | Fondo (10 % más profundo) sobre el suelo | Desviación en el fondo |
|---|---|---|---|
| Sin ruido | 0-56 % (media 17 %) | 0.8-32 dB | 2.2-6.4 dB |
| Ruido calibrado | 0-8 % (media 4 %) | 9-34 dB | 3.7-9.0 dB |

Lo que sigue en el suelo son sombras intensas a media profundidad, donde la TGC aún es baja.

## Visibilidad en ecografía: criterio medido

Criterio (`fracture_visible`, sin simular): visible si la grieta parte de la cortical cercana (fracturas corticales) o
hay reacción perióstica (estrés perióstico). Invisibles: intracortical, cortical lejana, contusión ósea, estrés endóstico.
Medida (`|dB(fractura) − dB(gemelo sano)|`, mismo fantoma y semilla, 3 MHz, 27 muestras de 9 tipos; la cortical lejana
no entra en la imagen con profundidad `auto`, sin medir): RMS en la ROI de la máscara (±2 mm, ±1.5 mm) menos el RMS fuera.

| Grupo | n | Δ medio (dB) | rango |
|---|---|---|---|
| visibles según el criterio | 19 | 6.7 | 3.6 – 23 |
| invisibles | 8 | 2.2 | contusión 0.2; intracortical 2.7-3.7; estrés endóstico 3.1-4.3 |

Con umbral 4 dB coinciden 25/27 con el criterio (fallan un estrés endóstico y una fisura fina). La contusión
(0.2-0.3 dB) es invisible sin duda; la intracortical (3-4 dB) está al nivel de la fluctuación del speckle
(dB de Rayleigh ~5.6 dB) y sólo se vería comparando con un gemelo sano. Muestra pequeña, sin ruido, un solo cuerpo
(normal): el criterio es una guía, no un resultado definitivo. TAC y RM: `visible = present` (no medido).
Una grieta que, por su inclinación, queda fuera de la sonda se vuelve a sortear (`in_view`); si aun así la máscara
sale vacía, `visible=0`.

## Niños

Población pediátrica (anatomía, materiales y fuentes en [validacion/pediatrico.md](validacion/pediatrico.md)):

- `body="nino"` o un preset pediátrico (`radio_distal_pediatrico`, `tibia_distal_pediatrica`,
  `tibia_proximal_pediatrica`): todos los pacientes son niños, con edad uniforme en `age_range` (por defecto
  0.5-16 años) y sexo al azar. Con `body="nino"` un preset adulto pasa a su equivalente (`antebrazo` → radio
  distal, `tibia` → tibia distal, `tibia_metafisis` → tibia proximal).
- `child_fraction=p`: mezcla; cada paciente es un niño con probabilidad `p` y, si no, un adulto del `body` pedido.
  Con `child_fraction=0` y un preset adulto el dataset es idéntico bit a bit al de antes (también su hash de
  configuración, que sólo incluye `child_fraction` y `age_range` cuando hay niños).
- Fracturas por defecto en un niño: `CHILD_FRACTURE_KINDS` = las pediátricas (`PEDIATRIC_FRACTURE_KINDS`: rodete,
  tallo verde, deformación plástica, Salter-Harris I-V, del niño que empieza a andar, hematoma subperióstico) más
  las corticales del adulto. Se quitan las imposibles en ese niño: Salter-Harris sin fisis abierta y la del niño que
  empieza a andar fuera de la tibia distal de 0.75-4 años. Se colocan respecto a la fisis del fantoma.
- La fisis se coloca a 1-5.5 mm del centro, de modo que la **fisis normal aparece también en las muestras sin
  fractura** (`label=0`): es el imitador de fractura más importante en el niño (una interrupción hipoecoica de la
  cortical). Cada muestra guarda `physis_in_view` (la fisis cae dentro de la imagen) y `age` (años; NaN en un
  adulto); `meta_json` lleva además `sex`, `mineralization` y `physis_x`.
- Máscaras del rodete y de la deformación plástica (no hay línea de fractura): por convenio, la cortical del tramo
  abombado (cercana y lejana) y la cortical convexa en el 30 % central del arco. En Salter-Harris, el trazo más la
  parte de la fisis por la que pasa la separación; la fisis sana nunca se etiqueta.

Visibilidad de los tipos pediátricos (`fracture_visible`; tabla completa, con y sin ruido, en
[validacion/pediatrico.md](validacion/pediatrico.md#visibilidad-en-ecografía-medida); `benchmarks/pediatric_visibility.py
--n 6`): visibles el rodete ≥ 0.5 mm, la grieta del tallo verde en la cortical cercana, Salter-Harris I (fisis
ensanchada o epífisis desplazada ≥ 0.5 mm) y II-IV, la grieta del niño que empieza a andar ≥ 0.15 mm y el hematoma
subperióstico ≥ 1 mm (medido: 1.1-1.4 mm → 5.6-8.6 dB). Invisibles: la deformación plástica y el tallo verde con la
grieta lejana (arcos que sólo se ven comparando con el lado sano) y Salter-Harris V (2.1-3.4 dB). La medida por
ventanas con el gemelo desplazado (nueva) ve los Salter-Harris desplazados que la ROI infravaloraba (6/6 en II-IV) y
coincide con el criterio en 45/60 casos (ROI: 30/57). **La fisis normal cambia la imagen más (6.8-12.6 dB) que casi
cualquier fractura**: es el imitador que el dataset pone en los negativos.

## Negativos difíciles (imitadores de fractura)

Un detector entrenado sólo con huesos lisos aprende que cualquier interrupción o bulto de la cortical es una
fractura. `mimic_fraction=p` pone, con probabilidad `p`, un imitador en la muestra (vista longitudinal o
transversal), **haya o no fractura**, para que su presencia no sea un atajo hacia la etiqueta (`mimic_kinds` elige los tipos;
`wavesim.phantoms.MIMIC_KINDS` por defecto). Geometría en `wavesim/phantoms/mimics.py`:

| Tipo | Qué es | Modelo | Etiqueta |
|---|---|---|---|
| `foramen_nutricio` | canal de la arteria nutricia | canal oblicuo liso de 0.4-1.2 mm, a 70-85° de la perpendicular, lleno de sangre, sin escalón ni hematoma | 0 |
| `callo_remodelado` | fractura antigua consolidada | engrosamiento fusiforme de la cortical de 0.5-2 mm en 10-25 mm (más 0-1 mm endóstico) | 0 |
| `callo_en_consolidacion` | fractura de semanas en reparación | collar irregular de hueso inmaduro (trabecular) de 1-4 mm; la mitad, con la línea de fractura residual (0.1-0.4 mm, fibrocartílago) | 0, `healing=1` |
| `insercion` | entesis / cresta | 4-12 mm de cortical con espículas y muescas de 0.3-1 mm y un tendón oblicuo | 0 |
| fisis normal (niños) | cartílago de crecimiento | ya en los fantomas pediátricos (`physis_in_view`) | 0 |

Rangos de diámetro y alturas **sin verificar** (orden de magnitud; ver el docstring del módulo); la inclinación del
canal nutricio (70-85°) sale de la longitud del canal medida en TAC de tibias ([verificacion_valores.md](validacion/verificacion_valores.md)).
`label` sigue siendo «fractura aguda»: un callo en consolidación no lo es, y quien quiera tratarlo como positivo
puede usar `label | healing`. La máscara del imitador nunca entra en `mask` ni en `mask_present`.

- Colocación (`draw_mimic(..., fit_view=True)`): al menos la mitad del tramo de la máscara (y no menos de 2 mm)
  dentro de la imagen y a ≥ 2 mm de la fractura. En las muestras sin fractura se sortea una posición de fractura
  «virtual» con la misma distribución que la real y se aplica la misma regla, de modo que la posición del imitador
  no delata la etiqueta. En un niño, siempre del lado de la diáfisis y lejos de la fisis, con la longitud y la
  altura de callos e inserción escaladas con su talla relativa. Antes bastaban 2 mm en la imagen y el callo del niño
  (con tamaños de adulto) quedaba casi fuera: fracción media del callo en la imagen (300 sorteos) 0.26 → 0.61 en
  el niño y 0.38 → 0.60 en el adulto. Esto cambia los datasets con imitadores generados antes (no los que no
  tienen).
- Vista transversal: `transverse.draw_ring_mimic` pone el imitador cortado de través (`RingMimic`: el canal
  nutricio como un agujero elíptico en la cortical, los callos y la inserción como un arco del anillo cortical, el
  tendón como una elipse de colágeno) a ±35° de la vertical y a ≥ 2 mm (a lo largo de la superficie) de la grieta.
- Campos: `mask_mimic` (uint8, en la malla de la imagen; en ecografía, en profundidad aparente), `mimic_kind` (`""`
  sin imitador), `mimic_in_view`, `healing` (callo en consolidación en la imagen) y `hard_negative`
  (`label = 0` con un imitador o la fisis normal en la imagen; la fisis cuenta como negativo difícil).
- Reproducibilidad: el imitador se sortea con su propia semilla `(4, k)`; anatomía, fractura y microestructura de
  cada muestra son las mismas que sin imitadores. Con `mimic_fraction=0` el dataset es idéntico bit a bit al de
  antes (comprobado frente al commit anterior: imagen, máscaras y registro; sólo se añaden los campos nuevos) y el
  hash de configuración no cambia (test).

Medido frente al gemelo sano (`benchmarks/hard_negatives.py --n 6`, 3 MHz, sin ruido y con el ruido de canal
calibrado; tablas y figuras en [validacion/negativos_dificiles.md](validacion/negativos_dificiles.md)): los imitadores
cambian la imagen tanto o más que las fracturas reales (medida registrada: adulto, imitadores 4.2-9.6 dB frente a
fisuras y fracturas transversales 4.1-9.7 dB; niño, imitadores 3.0-7.6 dB frente a 2.4-7.7 dB; fisis normal 5.7-8.5
dB). Con la colocación `fit_view` el callo en consolidación sin línea ya no queda fuera de la imagen (registrada
3.5-8.4 dB).

## Vista transversal (eje corto)

`transverse_fraction=p`: cada muestra está en vista transversal con probabilidad `p` (semilla propia `(5, k)`;
`view` en el registro). `generate_sample(..., view="transverse")` para una sola. La sonda se apoya sobre la piel
perpendicular al hueso (`wavesim/datasets/transverse.py`): se toma la sección axial del preset
(`cross_section_limb`: tibia → pierna, antebrazo → antebrazo, muslo → muslo), con el hueso explorado escalado a la
cortical y el diámetro medular del paciente y colocado bajo su piel, grasa y músculo (`cross_spec_from_limb`: el
mismo `LimbSpec` que la vista longitudinal, así que las imágenes de un paciente son coherentes), girada para dejar
ese hueso bajo la sonda, y se recorta una ventana de la anchura y profundidad de la imagen con el gel delante de la
piel. Peroné o cúbito aparecen si caben en la ventana.

- Fracturas: `RingFracture` (grieta radial a ±45° de la vertical, intracortical, contusión ósea, estrés; la
  cortical lejana sólo si la profundidad llega). Si `fracture_kinds` pide fracturas corticales del corte
  longitudinal, se usa la grieta radial. Máscara, caja y visibilidad como en el longitudinal (`angle_deg` es la
  dirección de la grieta desde el centro del hueso; `displacement_mm` = NaN).
- Visibilidad (`fracture_visible` con una `RingFracture`): grieta que atraviesa la cortical, o estrés perióstico
  con reacción ≥ 0.5 mm, que sale por la cara que mira a la sonda (|ángulo| ≤ 50°). Internas y cortical lejana:
  invisibles.
- Niños: anatomía, mineralización, porosidad, periostio y médula roja del niño, corte de la diáfisis o metáfisis
  **sin fisis**; las fracturas de `RING_FRACTURE_KINDS` y las pediátricas con sección (`RING_PEDIATRIC_KINDS`:
  rodete, tallo verde, niño que empieza a andar y hematoma subperióstico; `random_pediatric_ring_fracture`).
  Salter-Harris y deformación plástica no tienen versión transversal: el corte es un plano perpendicular al eje y la
  fisis un disco de 1-2.5 mm en ese mismo plano (o no la toca o cae dentro del cartílago, sin cortical), y el arco
  de la deformación plástica no cambia nada local en una sección.
- Imitadores: los cuatro tipos (ver arriba), con `mimic_fraction` como en el longitudinal.
- Coste: la sección se genera entera a la `dx` de la ecografía y se recorta (pierna ~7 s, antebrazo ~2.5 s, muslo
  ~18 s con el modo realista); la simulación es la misma que en el longitudinal.

Medido frente al gemelo sano (`benchmarks/hard_negatives.py --n 6 --parte transversal`, medida registrada, sin
ruido): adulto, grieta radial a 0-45° → 4.6-7.8 dB, 60° → 3.0-3.9, 75° → 0.7-1.5; intracortical 3.0-5.1, contusión
0.4-0.5 dB; el criterio coincide en 45/48. Niño: rodete 4.7-7.7 dB, hematoma subperióstico 3.4-13.6, tallo verde con
la grieta cercana 2.7-5.1 y lejana 0.6-4.4; el criterio coincide en 27/36. Imitadores del corte transversal 2.7-8.2
dB. Con ruido sólo las grietas a 0° quedan claramente sobre el suelo. Detalle y figuras en
[validacion/negativos_dificiles.md](validacion/negativos_dificiles.md).

## Coste medido (4 núcleos, 1 imagen = 1 muestra)

| Caso | s/imagen | img/min |
|---|---|---|
| ecógrafo por defecto (3 MHz), `workers=1`, 4 hilos Numba (n=3) | 38 | 1.6 |
| una imagen a 3 / 4 / 5 / 7 MHz (4 hilos) | 57 / 82 / 150 / 352 | |
| `randomize`, `workers=1`, 4 hilos (n=4) | 78 | 0.77 |
| `randomize`, `workers=4`, 1 hilo c/u (n=8) | 58 | 1.03 |

El coste crece más despacio que f0³ (3→7 MHz: ×6) y por eso el rango por defecto llega a 5 MHz. Con `workers=4` el
rendimiento sube ×1.3 frente a 4 hilos Numba (n pequeño: incluye la compilación JIT). El ruido de canal y el
posprocesado cuestan una fracción despreciable frente al FDTD.

## Cargar en PyTorch (sin dependencia nueva)

```python
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class FractureSet(Dataset):
    def __init__(self, root, split="train"):
        self.root = Path(root)
        recs = json.loads((self.root / "index.json").read_text())["samples"]
        self.recs = [r for r in recs if r["split"] == split]

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        d = np.load(self.root / self.recs[i]["file"])
        img = torch.from_numpy(d["image"])[None]            # (1, nz, nx)
        mask = torch.from_numpy(d["mask"].astype(np.float32))[None]
        return img, mask, int(d["label"])
```

## Transmisión axial (aparato de cribado sin imagen)

`wavesim.datasets.axial.generate_axial_dataset` (CLI: `python examples/09_generar_dataset.py --modalidad axial --n 200
--workers 4`) escribe trazas de **transmisión axial** (AT): 1 o 2 emisores y 1-8 receptores sobre la piel, alineados
con el eje del hueso, a 0.5-1 MHz. Es la técnica que [el estudio de emisores y
receptores](estudio_emisores_receptores.md) encontró útil para un aparato barato (AUC 0.84-0.94 con 1 emisor + 1
receptor en fracturas que abren la cortical; sensible al ruido; no funciona en el cuerpo obeso). Misma maquinaria que el
de imagen: pacientes, particiones por paciente, semillas por muestra (el aparato con su propio flujo `(6, k)`),
reanudación, `workers`, niños (`child_fraction`, `body="nino"`), imitadores (`mimic_fraction`). Simulación 2D en el
corte longitudinal (como el estudio); el 3D costaría ~500 veces más y no se ofrece.

### Aparato y colocación (sorteados por muestra, `sample_device`, `place_probe`)

| Parámetro | Rango por defecto | Por qué |
|---|---|---|
| `f0` | U(0.5, 1) MHz (`f_range`; hasta 1.5 MHz con malla más fina) | banda del estudio; el coste crece como f0³ |
| emisores `n_tx` | 1 o 2 | 2 = uno en cada extremo, simétricos (cada uno registra en todos los receptores) |
| receptores `n_rx`, paso | 1, 2, 4 u 8; U(1, 4) mm | |
| separación emisor-primer receptor | U(35, 55) mm | el FAS sólo se separa de la onda directa en todas las piernas desde ~49 mm (estudio): incluye aparatos con receptores demasiado cerca |
| SNR por canal | U(20, 40) dB respecto al FAS de la tibia de referencia a 50 mm | 40 dB = «buena electrónica» del estudio; 20 dB = 1 receptor ya no basta |
| ganancia de acoplamiento | N(0, 2 dB) por elemento | supuesto, no medido |
| inclinación de la sonda en el plano | N(0, 0.3°) (altura de cada elemento en el gel) | supuesto |
| error de posición de cada elemento | N(0, 0.05 mm) | supuesto; la malla es de 0.1 mm |
| colocación | `entre` (fractura entre un emisor y su receptor más cercano, ≥ 3 mm de ambos) 50 %, `bajo` (bajo los receptores ±2 mm) 25 %, `fuera` (3-15 mm más allá de la sonda) 25 % | `placement_probs` |

La sonda se coloca respecto a una fractura sorteada **también en las muestras sanas** (que no se añade al fantoma): la
geometría y el tamaño de la malla no delatan la etiqueta. Las fracturas de la cortical lejana no se sortean por defecto (la malla
de la AT llega 8-12 mm bajo el endostio cercano); `far_cortex=True` las añade con una malla más profunda y se etiquetan
presentes y no visibles (medido 0/14).

**Ruido.** Las trazas se dividen por `REFERENCE_FAS(f0)`, la amplitud del FAS a 50 mm en una tibia sana de referencia
(cuerpo normal sin variación individual, hueso sin inclinar, medida con `reference_fas_amplitude`: 14.0 / 6.97 / 3.03 /
1.28 / 0.963 Pa por cada 10⁵ Pa de fuente a 0.5 / 0.75 / 1 / 1.25 / 1.5 MHz). En esas unidades el FAS de referencia
vale 1 y el ruido de canal (gaussiano filtrado a la banda, `band_noise` con ancho fraccional 1) tiene σ =
10^(−SNR/20): con el mismo aparato, una pierna obesa o un receptor lejano dan menos SNR, como en la realidad.

### Formato (`axial_<k:05d>.npz`)

| Campo | Contenido |
|---|---|
| `traces` | float32 (n_tx, n_rx, nt), presión con ganancias y ruido, unidades de la referencia; `fs` (Hz, 20 MHz); t = (1..nt)/fs desde el disparo |
| `traces_clean`, `traces_twin_clean` | con `save_clean`: sin ruido ni ganancias (y la gemela sana, con `twin_check`) |
| `tx_u_mm`, `rx_u_mm`, `offsets_mm` | posiciones nominales en el eje de la sonda (origen en el emisor 0, hacia los receptores) y distancias emisor-receptor (n_tx, n_rx) |
| `fas_tof_us`, `fas_amp_db` | primer arribo (FAS) por par emisor-receptor: tiempo y amplitud (dB); NaN = no detectado |
| `stack_tof_us`, `stack_n`, `velocity_ms`, `atten_db_cm` | por emisor: tiempo del FAS apilado (los `stack_n` receptores más lejanos con FAS), velocidad aparente (≥ 2 receptores) y pendiente de atenuación |
| `label`, `present`, `visible` | como en imagen; `visible` = detectable por la AT (criterio abajo) |
| `fracture_kind`, `gap_mm`, `displacement_mm`, `angle_deg`, `depth_fraction` | tipo y severidad |
| `placement`, `fracture_u_mm`, `in_path` | colocación, posición de la fractura en el eje de la sonda, dentro del tramo emisor-receptor ±3 mm |
| `fracture_u_mm_virtual` | posición de la fractura usada para colocar la sonda (también en las sanas; no usar como entrada) |
| `fas_separable`, `soft_mm` | separación máxima ≥ `min_separable_offset` (predicción del FAS separable de la onda directa); tejido blando sobre el hueso |
| `snr_db`, `f0_hz`, `n_tx`, `n_rx`, `body_type`, `age` | aparato y paciente |
| `mimic_kind`, `mimic_in_path`, `physis_in_path`, `hard_negative` | imitador o fisis dentro del tramo ±3 mm; `hard_negative = label == 0` con alguno de ellos |
| `twin_dprime`, `twin_rho`, `twin_dtof_ns`, `twin_damp_db`, `visible_measured`, `mimic_measured` | con `twin_check` (doble coste): medida frente a la gemela sana |
| `meta_json` | anatomía, fractura, imitadores, aparato completo y geometría real (posiciones x, z de cada elemento, malla) |

`nt` y `n_rx` cambian de una muestra a otra: para un lote, rellenar con ceros hasta el máximo (o recortar a una
ventana fija) y pasar una máscara de canales.

### Protocolo con referencias del propio paciente (`reference`)

Una sola medida absoluta no basta: el retraso de una fractura (cientos de ns) es menor que lo que cambia el tiempo del
FAS de una persona a otra (µs: grosor del tejido blando, inclinación del hueso, calidad ósea), y un detector sin
referencia da AUC ~0.5 ([validación](validacion/transmision_axial.md#5-protocolos-con-referencia-del-propio-paciente)).
`generate_axial_dataset(..., reference=ReferenceProtocol())` (o un dict con sus campos) añade, con el mismo aparato,
las medidas que haría el clínico para comparar con el propio paciente:

| Campo de `ReferenceProtocol` | Por defecto | Qué es |
|---|---|---|
| `scan_refs`, `scan_gap` | 2, 20 mm | secciones del mismo hueso a una longitud de sonda + 20 mm del punto doloroso (barrido): la fractura, a ≤ 15 mm de la sonda, nunca queda debajo. Adulto: una a cada lado; niño: las dos hacia la diáfisis, lejos de la fisis |
| `along_gradient`, `along_sigma`, `along_quality_sigma` | 5 %/100 mm, 1.5 %, 1 % | tendencia lineal de los grosores de cada capa a lo largo del hueso (propia del paciente) + variación de cada sección; calidad ósea (mineralización, y porosidad ×2.5) |
| `contralateral` | sí | la misma posición en el otro miembro |
| `asym_sigma`, `asym_quality_sigma`, `asym_tilt_deg`, `reposition_sigma` | 3 %, 1 %, 0.5°, 2 mm | asimetría bilateral de grosores, de calidad y de inclinación del hueso; error al recolocar la sonda con las marcas anatómicas |
| `gain_sigma_db`, `tilt_sigma_deg` | 2 dB, 0.3° | en cada colocación se sortean de nuevo el acoplamiento de cada elemento y la inclinación de la sonda |

Cada sección tiene su propia microestructura (otra semilla). Los imitadores locales no se repiten en las secciones; en
el contralateral sólo los bilaterales (`BILATERAL_MIMICS`: foramen nutricio, inserción), no el callo. Las sigmas son
supuestas salvo la de calidad ósea, que se contrastó con el SOS bilateral del radio (~2.1 % publicado frente a ~1.5 % del
modelo; con 1.5 % el AUC del contralateral baja de 0.64 a 0.52: [verificacion_valores.md](validacion/verificacion_valores.md)). Las referencias se sortean con su propio flujo `(7, k)`: la medida principal
es bit a bit la de siempre, y sin `reference` el hash de configuración no cambia. Cuesta (1 + `scan_refs` + 1) veces
la muestra. Campos añadidos al `.npz`:

| Campo | Contenido |
|---|---|
| `ref_traces` | float32 (n_ref, n_tx, n_rx, nt), como `traces` (`ref_traces_clean` con `save_clean`) |
| `ref_kind` | `"barrido,barrido,contralateral"`: tipo de cada referencia |
| `ref_move_mm` | desplazamiento de la sonda sobre el hueso (barrido) o error de recolocación (contralateral) |
| `ref_fas_tof_us`, `ref_fas_amp_db`, `ref_stack_tof_us`, `ref_stack_n`, `ref_velocity_ms`, `ref_atten_db_cm` | rasgos de cada referencia, como los de la principal |
| `ref_soft_mm` | tejido blando bajo cada referencia (no usar como entrada) |

Para entrenar, usar la principal *relativa* a las referencias (diferencias de tiempo y de amplitud, retraso y
decorrelación de la forma de onda en la ventana del FAS: `benchmarks/transmision_axial.py`, `_compare`); en las
secciones del barrido, la recta frente a `ref_move_mm` evaluada en 0 quita la tendencia del hueso.

### Visibilidad para la AT: criterio medido frente a la gemela sana

`visible = axial_visible(...)` (sin simular): la fractura cae en el tramo de algún par emisor-receptor con 3 mm de
holgura (`in_path`) y su tipo cambia el FAS (`kind_detectable`): todas las que cortan o deforman la cortical cercana
o la fisis, también la deformación plástica, el estrés endóstico y los Salter-Harris (a diferencia de la ecografía
de reflexión), y la intracortical sólo si se abre a la médula. No: contusión ósea, intracortical cerrada, rodete
< 1 mm y hematoma subperióstico < 3 mm (umbrales aproximados: con n = 14 por tipo el tamaño no los confirma,
7/14 de acierto en el hematoma, 10/14 en el rodete; ver el documento de validación).

Medida (`twin_check=True`, `measure_against_twin`): la misma pierna sin la fractura, con el mismo aparato. En la
ventana del FAS de cada par (hasta el límite de la onda directa) se mide d' (filtro adaptado de la diferencia frente al
ruido de canal) y ρ = ‖Δ‖/‖gemela‖. Visible medida si algún emisor tiene d' ≥ 5 y ρ ≥ 0.2. Con 120 fracturas al azar
(25 % niños, todos los cuerpos y tipos, aparato y colocación sorteados; `benchmarks/transmision_axial.py`):

| Grupo | n | Visible (criterio) | Visible (medida) | Acuerdo |
|---|---|---|---|---|
| Todas | 120 | 67 % | 67 % | **90 %** (6 criterio sí / medida no; 6 al revés) |
| Fractura entre emisor y receptor | 70 | 87 % | 86 % | 96 % |
| Bajo los receptores | 23 | 83 % | 65 % | 83 % |
| Fuera de la sonda (3-15 mm) | 27 | 0 % | 19 % | 81 % |
| Contusión ósea | 5 | 0 % | 0 % | 100 % |
| Intracortical (abierta a la médula 5/5 medidas visibles; cerrada 1/5) | 13 | 38 % | 46 % | 92 % |

Dentro del tramo el cambio es grande (ρ mediana 0.72; retraso del FAS apilado mediana 276 ns). Los imitadores
(callo, canal nutricio, inserción) cambian el FAS tanto como las fracturas (85-100 % medibles dentro del tramo): para
esta técnica son negativos muy difíciles. El FAS con ruido se detecta en el 100 % de las piernas delgadas, normales,
musculosas y con sobrepeso, el 80 % de los niños, el 65 % de las obesas y el 62 % de las osteoporóticas.

Detalle, desacuerdos, imitadores y figuras en [validacion/transmision_axial.md](validacion/transmision_axial.md).
Un clasificador logístico simple sin gemela (200 muestras, CV por paciente) da AUC 0.55 [0.46-0.63] frente a
«visible» (0.74 en cuerpo normal con n = 9/11): la visibilidad es una cota, no la dificultad real. La visibilidad
frente a la gemela no cambia con ganancia 0-6 dB, inclinación 0-3° ni error de posición ≤ 0.05 mm (0 de 24; 1 de 24
con 1 mm). Las fracturas de la cortical lejana (opción `far_cortex=True`) miden 0/14 visibles.
La «visibilidad» es frente a la gemela: dice que la información está en la señal, no que un detector sin gemela la
encuentre (el estudio midió AUC 0.84-0.94 con 1 emisor + 1 receptor y 40 dB en las fracturas superficiales, y casi
nada en el cuerpo obeso).

### Coste medido (AT)

| Caso | s/muestra |
|---|---|
| 1 núcleo, sin gemela (n = 6, con JIT) | 29 (8-16 con 1 emisor, 40-52 con 2) |
| `workers=4`, 1 hilo c/u, sin gemela (n = 40) | 6.3 (9.5 muestras/min) |
| `workers=4`, con gemela (`twin_check`, n = 120) | 14.9 |

Unos 18 s de núcleo por disparo; el coste crece con el ancho de la sonda y con f0³. Una muestra pesa ~20-60 kB.

### Cargar en PyTorch (AT)

```python
class AxialSet(Dataset):
    """Rellena con ceros hasta (2, 8, nt) y devuelve la máscara de canales y las distancias emisor-receptor."""

    def __init__(self, root, split="train", nt=1024):
        self.root, self.nt = Path(root), nt
        recs = json.loads((self.root / "index.json").read_text())["samples"]
        self.recs = [r for r in recs if r["split"] == split]

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        d = np.load(self.root / self.recs[i]["file"])
        tr = d["traces"][:, :, : self.nt]
        x = np.zeros((2, 8, self.nt), np.float32)
        x[: tr.shape[0], : tr.shape[1], : tr.shape[2]] = tr
        chan = np.zeros((2, 8), np.float32)
        chan[: tr.shape[0], : tr.shape[1]] = 1
        off = np.zeros((2, 8), np.float32)
        off[: tr.shape[0], : tr.shape[1]] = d["offsets_mm"]
        return torch.from_numpy(x), torch.from_numpy(chan), torch.from_numpy(off), int(d["label"])
```
