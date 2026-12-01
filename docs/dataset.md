# Datasets para ML

`wavesim.datasets.generate_dataset` escribe muestras etiquetadas (imagen + máscara + metadatos) de ecografía, TAC y RM.
CLI: `python examples/09_generar_dataset.py --modalidad ultrasound --n 200 --workers 4 --randomize`.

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
| `iq`, `rf`, `rf_dt`, `element_x_mm`, `angles_deg` | con `save_raw` (ecografía): IQ complejo sin TGC y RF de canal (n_ondas, n_elementos, nt) con el mismo ruido que la imagen |

`label_mode="visible"` (por defecto): `label = visible`; las fracturas que la ecografía no ve quedan con `label=0`,
`present=1`. `"present"`: `label = present`. `only_visible=True` no sortea fracturas invisibles.

## Reproducibilidad, paralelismo, reanudación

- Muestra `k`: `SeedSequence(seed, spawn_key=(1, k))`; paciente `k // images_per_patient`: `(0, p)`. El resultado no
  depende de `workers` ni de `n` (test).
- `workers=N`: procesos `spawn` con `NUMBA_NUM_THREADS=OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`. Si se usa desde un
  script, protegerlo con `if __name__ == "__main__":`.
- Reanudar: se salta toda muestra cuyo `.json` tiene el mismo hash de configuración y cuyo `.npz` abre. Se escribe el
  `.npz` y, al final, el `.json` (atómico).
- Particiones train/val/test por paciente (`splits`, `patient_split(seed, paciente)`), guardadas en cada registro.
  Con `images_per_patient > 1` las imágenes comparten anatomía y microestructura.

## Ecógrafo aleatorio (`randomize=True`)

Sortea (`wavesim/datasets/scanner.py`): f0 en 2.5-5 MHz (`f_range`), 1/3/5/7 ondas planas con abanico ±6-16°,
ancho de sonda (60-95 % del útil), profundidad extra 0-8 mm, TGC, ganancia -6..+12 dB, rango dinámico 40-70 dB,
curva gamma 0.7-1.4, ruido electrónico de canal (banda del transductor, **antes** del beamforming y la TGC; ver abajo),
suavizado de speckle, realce de bordes y velocidad del formador de haz ±3 % (la máscara usa esa velocidad). La malla es
λ/8 a la velocidad más lenta. Todo se guarda en `meta_json` y en el registro (`scanner`). Por defecto (sin `randomize`):
3 MHz, ángulos (-8, 0, 8), igual que antes.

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
