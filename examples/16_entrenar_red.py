"""Entrena una red neuronal con un dataset generado y la mide en muestras que no ha visto (hace falta PyTorch).

Dos tareas: ``classification`` (¿hay fractura?) y ``segmentation`` (¿dónde?). Las imágenes son simuladas: una buena
métrica dice que la red aprende lo que dibuja el simulador, no que sirva con imágenes de pacientes.

Uso (``pip install "wavesim[ml]"``):
    python examples/16_entrenar_red.py --generar 400 --modalidad ct         # genera el dataset (~1 min) y entrena
    python examples/16_entrenar_red.py --dataset outputs/dataset_ct --tarea segmentation
    → outputs/16_red_<modalidad>_<tarea>.pt (la red) y, en segmentación, outputs/16_red_<modalidad>.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from wavesim.datasets import MODALITIES, generate_dataset
from wavesim.datasets.train import TASKS, load_dataset, split_indices, train
from wavesim.viz import save

OUT = Path(__file__).resolve().parent.parent / "outputs"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset", default=None, help="carpeta del dataset (por defecto, outputs/dataset_<modalidad>)")
parser.add_argument("--generar", type=int, default=0, metavar="N", help="genera antes N muestras en esa carpeta")
parser.add_argument("--modalidad", choices=MODALITIES, default="ct")
parser.add_argument("--tarea", choices=TASKS, default="classification")
parser.add_argument("--epocas", type=int, default=20)
parser.add_argument("--semilla", type=int, default=0)
args = parser.parse_args()

folder = Path(args.dataset) if args.dataset else OUT / f"dataset_{args.modalidad}"
if args.generar:
    extra = {"sequence": "STIR"} if args.modalidad == "mri" else {}
    generate_dataset(folder, args.generar, args.modalidad, seed=args.semilla, verbose=False, **extra)
data = load_dataset(folder)
print(f"{len(data)} muestras de {data.modality}, imágenes de {data.size[0]}×{data.size[1]}, "
      f"{int(data.labels.sum())} con fractura")

result = train(data, args.tarea, epochs=args.epocas, seed=args.semilla, verbose=True)
print("\nEn las muestras de validación (que la red no ha visto):")
for name, value in result.metrics.items():
    if not isinstance(value, dict):
        print(f"  {name}: {value:.3f}")
counts = result.metrics["samples_by_kind"]
print("  sensibilidad por tipo de fractura (muestras):",
      ", ".join(f"{k} {100 * v:.0f} % ({counts[k]})" for k, v in result.metrics["sensitivity_by_kind"].items()))
model_path = OUT / f"16_red_{args.modalidad}_{args.tarea}.pt"
model_path.parent.mkdir(parents=True, exist_ok=True)
result.save(model_path)
print("Red guardada en", model_path)

if args.tarea == "segmentation":
    val = data.subset(split_indices(data.labels, 0.2, args.semilla)[1])
    shown = np.nonzero(val.labels)[0][:6]
    probability = result.predict(val.images[shown])
    fig, axs = plt.subplots(3, len(shown), figsize=(2.6 * len(shown), 8), squeeze=False)
    for k, i in enumerate(shown):
        axs[0, k].imshow(val.images[i], cmap="gray")
        axs[1, k].imshow(val.masks[i], cmap="gray")
        axs[2, k].imshow(probability[k], cmap="magma", vmin=0, vmax=1)
        axs[0, k].set_title(val.kinds[i] or "", fontsize=8)
    for row, name in enumerate(("imagen", "fractura de verdad", "lo que marca la red")):
        axs[row, 0].set_ylabel(name)
    print("Guardado:", save(fig, OUT / f"16_red_{args.modalidad}.png", dpi=80))
