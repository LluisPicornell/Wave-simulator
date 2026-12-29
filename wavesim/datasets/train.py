"""Entrenar una red neuronal con los datasets de ``generate_dataset`` (PyTorch, opcional: ``pip install wavesim[ml]``).

Dos tareas sobre las imágenes de una modalidad (TAC, resonancia o ecografía):

- ``"classification"``: ¿hay fractura? Una red convolucional pequeña que da una puntuación por imagen.
- ``"segmentation"``: ¿dónde? Una U-Net pequeña que da una probabilidad por píxel.

Es un punto de partida, no un detector clínico: las imágenes son simuladas y su realismo está acotado por lo que simula
el propio wavesim (``docs/validacion/``), así que una buena métrica aquí dice que la red aprende lo que el simulador
dibuja, no que funcione en imágenes de pacientes. Se separan validación y entrenamiento por muestra; como cada muestra
es un cuerpo y una fractura sorteados por separado, no se filtra nada de una a otra.

Todo lo que no necesita PyTorch (leer el dataset, partirlo, las métricas) está en NumPy y se puede usar sin él.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TASKS = ("classification", "segmentation")
#: Las imágenes se llevan a un tamaño múltiplo de este número: la U-Net baja dos veces a la mitad y sube otras dos.
_MULTIPLE = 4


def _torch():
    try:
        import torch
    except ImportError:
        raise ImportError("El entrenamiento requiere PyTorch: instálalo con `pip install wavesim[ml]`.") from None
    return torch


# --------------------------------------------------------------------------
# Datos (sólo NumPy)
# --------------------------------------------------------------------------
@dataclass
class Dataset:
    """Un dataset en memoria, con las imágenes ya normalizadas y llevadas a un mismo tamaño."""

    images: np.ndarray  # (n, alto, ancho) float32
    masks: np.ndarray  # (n, alto, ancho) uint8
    labels: np.ndarray  # (n,) uint8: 1 si hay fractura
    kinds: list[str | None]  # tipo de fractura de cada muestra, ``None`` si no hay
    files: list[str]
    modality: str = ""

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def size(self) -> tuple[int, int]:
        return self.images.shape[1:]

    def subset(self, index: np.ndarray) -> Dataset:
        return Dataset(self.images[index], self.masks[index], self.labels[index], [self.kinds[i] for i in index],
                       [self.files[i] for i in index], self.modality)


def normalize(image: np.ndarray) -> np.ndarray:
    """Centra en la mediana y escala con el rango entre los percentiles 1 y 99: vale igual en HU, en dB o en señal."""
    lo, med, hi = np.percentile(image, [1, 50, 99])
    return ((image - med) / max(hi - lo, 1e-6)).astype(np.float32)


def fit_size(image: np.ndarray, size: tuple[int, int], fill: float) -> np.ndarray:
    """Recorta o rellena (con ``fill``) hasta ``size``: arriba alineado, que es donde está la piel, y centrado a lo
    ancho.

    No se reescala, para que un píxel valga lo mismo en todas las muestras.
    """
    out = np.full(size, fill, image.dtype)
    h, w = min(size[0], image.shape[0]), min(size[1], image.shape[1])
    src_x = (image.shape[1] - w) // 2
    dst_x = (size[1] - w) // 2
    out[:h, dst_x:dst_x + w] = image[:h, src_x:src_x + w]
    return out


def load_dataset(directory: str | Path, size: tuple[int, int] | None = None) -> Dataset:
    """Lee un dataset de ``generate_dataset``. ``size`` por defecto es el de la imagen mayor, redondeado a 4."""
    root = Path(directory)
    try:
        index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"{root} no tiene index.json: ¿es un dataset de generate_dataset?") from None
    samples = index["samples"]
    if not samples:
        raise ValueError(f"{root} no tiene ninguna muestra")
    raw = []
    for s in samples:
        with np.load(root / s["file"]) as d:
            raw.append((normalize(d["image"]), d["mask"].astype(np.uint8), int(d["label"])))
    if size is None:
        size = tuple(-(-max(r[0].shape[k] for r in raw) // _MULTIPLE) * _MULTIPLE for k in (0, 1))
    images = np.stack([fit_size(im, size, float(im.min())) for im, _, _ in raw])
    masks = np.stack([fit_size(m, size, 0) for _, m, _ in raw])
    return Dataset(images, masks, np.array([r[2] for r in raw], np.uint8),
                   [s["fracture_kind"] if r[2] else None for s, r in zip(samples, raw, strict=True)],
                   [s["file"] for s in samples], index.get("modality", ""))


def split_indices(labels: np.ndarray, val_fraction: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Índices de entrenamiento y de validación, con la misma proporción de fracturas en los dos."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction tiene que estar entre 0 y 1")
    rng = np.random.default_rng(seed)
    train, val = [], []
    for value in np.unique(labels):
        ids = rng.permutation(np.nonzero(labels == value)[0])
        n_val = max(int(round(val_fraction * ids.size)), 1)
        val.append(ids[:n_val])
        train.append(ids[n_val:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(val))


# --------------------------------------------------------------------------
# Métricas (sólo NumPy)
# --------------------------------------------------------------------------
def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Área bajo la curva ROC: la probabilidad de que una muestra con fractura puntúe más que una sin ella."""
    scores, labels = np.asarray(scores, float), np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if not n_pos or not n_neg:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(scores.size)
    sorted_scores = scores[order]
    start = 0
    for end in range(1, scores.size + 1):  # los empates reparten el rango entre ellos
        if end == scores.size or sorted_scores[end] != sorted_scores[start]:
            ranks[order[start:end]] = 0.5 * (start + end - 1) + 1
            start = end
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    """Coeficiente de Dice entre dos máscaras; 1 si las dos están vacías."""
    p, t = np.asarray(prediction).astype(bool), np.asarray(truth).astype(bool)
    total = p.sum() + t.sum()
    return 1.0 if total == 0 else float(2.0 * (p & t).sum() / total)


def _detection_metrics(detected: np.ndarray, data: Dataset) -> dict:
    """Sensibilidad (global y por tipo de fractura) y especificidad de «hay fractura» sobre ``data``."""
    positive = data.labels.astype(bool)
    kinds = np.array([k or "" for k in data.kinds])
    names = sorted(set(kinds) - {""})
    by_kind = {k: float(detected[kinds == k].mean()) for k in names}
    # con pocas muestras de un tipo en la validación la sensibilidad es muy gruesa: hay que ver cuántas son
    return {"sensitivity": float(detected[positive].mean()) if positive.any() else float("nan"),
            "specificity": float((~detected[~positive]).mean()) if (~positive).any() else float("nan"),
            "sensitivity_by_kind": by_kind, "samples_by_kind": {k: int((kinds == k).sum()) for k in names}}


# --------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------
def _build(task: str, width: int):
    """La red de la tarea; ``width`` son los canales de la primera capa (se doblan al bajar de escala)."""
    torch = _torch()
    nn = torch.nn
    c = (width, 2 * width, 4 * width)

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(block(1, c[0]), nn.MaxPool2d(2), block(c[0], c[1]), nn.MaxPool2d(2),
                                          block(c[1], c[2]))
            self.head = nn.Linear(2 * c[2], 1)

        def forward(self, x):
            f = self.features(x)
            # una fractura es pequeña y local: el máximo la ve aunque ocupe pocos píxeles, la media da el contexto
            return self.head(torch.cat([f.amax((2, 3)), f.mean((2, 3))], dim=1)).squeeze(1)

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.down1, self.down2, self.bottom = block(1, c[0]), block(c[0], c[1]), block(c[1], c[2])
            self.pool = nn.MaxPool2d(2)
            self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
            self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
            self.join2, self.join1 = block(2 * c[1], c[1]), block(2 * c[0], c[0])
            self.out = nn.Conv2d(c[0], 1, 1)

        def forward(self, x):
            a = self.down1(x)
            b = self.down2(self.pool(a))
            u = self.up2(self.bottom(self.pool(b)))
            u = self.up1(self.join2(torch.cat([u, b], dim=1)))
            return self.out(self.join1(torch.cat([u, a], dim=1))).squeeze(1)

    return Classifier() if task == "classification" else UNet()


def _check(task: str) -> None:
    if task not in TASKS:
        raise ValueError(f"tarea desconocida '{task}': usa una de {TASKS}")


def _device(name: str):
    torch = _torch()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


@dataclass
class TrainResult:
    """Lo que devuelve :func:`train`: la red entrenada, cómo fue y lo que mide en las muestras de validación."""

    model: object
    task: str
    size: tuple[int, int]
    width: int
    history: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    train_files: list[str] = field(default_factory=list)
    val_files: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        """Guarda los pesos y lo necesario para volver a montar la red con :func:`load_model`."""
        torch = _torch()
        state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        torch.save({"task": self.task, "size": self.size, "width": self.width, "state": state}, path)

    def predict(self, images: np.ndarray) -> np.ndarray:
        return predict(self.model, images, self.size)


def load_model(path: str | Path, device: str = "auto") -> TrainResult:
    """Lee una red guardada con ``TrainResult.save`` (sin historial ni métricas)."""
    torch = _torch()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = _build(saved["task"], saved["width"])
    model.load_state_dict(saved["state"])
    return TrainResult(model.to(_device(device)).eval(), saved["task"], tuple(saved["size"]), saved["width"])


def predict(model, images: np.ndarray, size: tuple[int, int], batch_size: int = 32) -> np.ndarray:
    """Probabilidad de fractura de cada imagen (red de clasificación) o de cada píxel (de segmentación).

    ``images``: ``(n, alto, ancho)`` ya normalizadas con :func:`normalize` y del tamaño ``size`` (``Dataset.images``),
    o una sola imagen cruda de cualquier tamaño, que se normaliza y se lleva a ``size``.
    """
    torch = _torch()
    if images.ndim == 2:
        im = normalize(images)
        images = fit_size(im, size, float(im.min()))[None]
    dev = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            x = torch.from_numpy(np.ascontiguousarray(images[i:i + batch_size, None], np.float32)).to(dev)
            out.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------
def _soft_dice_loss(logits, target):
    p = logits.sigmoid()
    return 1.0 - (2.0 * (p * target).sum() + 1.0) / (p.sum() + target.sum() + 1.0)


def train(data: Dataset | str | Path, task: str = "classification", epochs: int = 15, batch_size: int = 16,
          learning_rate: float = 2e-3, width: int = 8, val_fraction: float = 0.2, seed: int = 0,
          device: str = "auto", verbose: bool = False) -> TrainResult:
    """Entrena una red con ``data`` (un ``Dataset`` o la carpeta de ``generate_dataset``) y la mide en la validación.

    ``metrics`` (sobre las muestras de validación, que la red no ha visto):

    - clasificación: ``accuracy``, ``auc``, ``sensitivity``, ``specificity`` y la sensibilidad de cada tipo de fractura
      (``sensitivity_by_kind``, con el número de muestras de cada tipo en ``samples_by_kind``: con pocas, la cifra es
      muy gruesa);
    - segmentación: ``dice`` medio en las muestras con fractura y la sensibilidad y la especificidad de decir «hay
      fractura» cuando se marca algún píxel (probabilidad > 0.5).

    Con el mismo ``seed``, la misma versión de PyTorch y el mismo dispositivo sale lo mismo; con otro, cambia el reparto
    de validación y el arranque de la red. El conjunto de entrenamiento entero se lleva a la memoria del dispositivo
    (800 imágenes de 260 × 192 son 130 MB).
    """
    _check(task)
    if epochs < 1:
        raise ValueError("epochs tiene que ser al menos 1")
    torch = _torch()
    if not isinstance(data, Dataset):
        data = load_dataset(data)
    if data.size[0] % _MULTIPLE or data.size[1] % _MULTIPLE:
        raise ValueError(f"el tamaño {data.size} tiene que ser múltiplo de {_MULTIPLE}")
    train_ids, val_ids = split_indices(data.labels, val_fraction, seed)
    train_set, val_set = data.subset(train_ids), data.subset(val_ids)
    torch.manual_seed(seed)
    dev = _device(device)
    model = _build(task, width).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    x_all = torch.from_numpy(train_set.images[:, None]).to(dev)
    y_all = torch.from_numpy((train_set.labels if task == "classification" else train_set.masks).astype(np.float32))
    y_all = y_all.to(dev)
    bce = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    result = TrainResult(model, task, data.size, width, train_files=train_set.files, val_files=val_set.files)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train_set))
        total, batches = 0.0, 0
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            if len(ids) < 2:
                continue  # la normalización por lotes necesita al menos dos
            x, y = x_all[ids], y_all[ids]
            # la anatomía es simétrica a izquierda y derecha: se voltea la mitad de las imágenes (y de las máscaras)
            flip = torch.from_numpy(rng.random(len(ids)) < 0.5).to(dev)
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            if task == "segmentation":
                y = torch.where(flip[:, None, None], y.flip(-1), y)
            logits = model(x)
            loss = bce(logits, y) if task == "classification" else bce(logits, y) + _soft_dice_loss(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, batches = total + loss.item(), batches + 1
        result.metrics = _evaluate(model, task, val_set, data.size)
        result.history.append({"epoch": epoch + 1, "loss": total / max(batches, 1),
                               **{f"val_{k}": v for k, v in result.metrics.items() if isinstance(v, float)}})
        if verbose:
            print("  " + "  ".join(f"{k} {v:.3f}" for k, v in result.history[-1].items()), flush=True)
    return result


def _evaluate(model, task: str, data: Dataset, size: tuple[int, int]) -> dict:
    scores = predict(model, data.images, size)
    if task == "classification":
        detected = scores > 0.5
        return {"accuracy": float((detected == data.labels.astype(bool)).mean()), "auc": roc_auc(scores, data.labels),
                **_detection_metrics(detected, data)}
    masks = scores > 0.5
    positive = data.labels.astype(bool)
    found = masks.reshape(len(masks), -1).any(axis=1)
    return {"dice": float(np.mean([dice(m, t) for m, t in zip(masks[positive], data.masks[positive], strict=True)]))
            if positive.any() else float("nan"), **_detection_metrics(found, data)}
