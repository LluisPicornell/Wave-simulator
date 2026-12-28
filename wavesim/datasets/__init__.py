"""Datasets etiquetados para entrenar detectores de fracturas.

``wavesim.datasets.train`` entrena con ellos una red (PyTorch opcional: ``pip install wavesim[ml]``).
"""

from .generate import MODALITIES, generate_dataset, generate_sample, make_phantom

__all__ = ["MODALITIES", "generate_dataset", "generate_sample", "make_phantom"]
