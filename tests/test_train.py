"""Entrenamiento de la red con los datasets generados.

Lo que no necesita PyTorch (leer, partir, medir) se prueba siempre; la red, sólo si está instalado
(``pip install wavesim[ml]``). Los datasets son de juguete: ruido con una raya brillante que hace de fractura, para que
la red los aprenda en segundos y se vea que el montaje, no el simulador, funciona.
"""

import json
import sys

import numpy as np
import pytest

from wavesim.datasets import train as tr


def _toy(path, n=96, seed=0, sizes=((40, 48), (44, 48), (40, 44)), kinds=("transversal", "oblicua")):
    """Un dataset con el formato de ``generate_dataset``: la mitad de las imágenes con una raya de 2×9 píxeles."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    samples = []
    for k in range(n):
        h, w = sizes[k % len(sizes)]
        image = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
        mask = np.zeros((h, w), np.uint8)
        label = int(k % 2 == 0)
        if label:
            y, x = rng.integers(2, h - 4), rng.integers(2, w - 12)
            mask[y:y + 2, x:x + 9] = 1
            image[mask > 0] += 4.0
        name = f"toy_{k:03d}.npz"
        np.savez_compressed(path / name, image=image, mask=mask, label=label, x_mm=np.arange(w), z_mm=np.arange(h))
        samples.append({"file": name, "label": label, "fracture_kind": kinds[k // 2 % 2] if label else None})
    (path / "index.json").write_text(json.dumps({"modality": "toy", "samples": samples}), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Sin PyTorch
# --------------------------------------------------------------------------
def test_images_of_different_size_are_fitted_without_rescaling(tmp_path):
    data = tr.load_dataset(_toy(tmp_path / "d", n=12))
    assert data.size == (44, 48) and data.images.shape == (12, 44, 48)  # el mayor, ya múltiplo de 4
    small = tr.load_dataset(tmp_path / "d", size=(36, 40))  # recorta
    assert small.size == (36, 40) and small.masks.shape == (12, 36, 40)
    assert data.modality == "toy" and data.kinds[0] == "transversal" and data.kinds[1] is None
    # arriba alineado y centrado: la primera fila de una imagen de 40×44 en 44×48 es la suya, desplazada 2 a la derecha
    raw = np.load(tmp_path / "d" / "toy_002.npz")["image"]
    assert raw.shape == (40, 44)
    np.testing.assert_allclose(data.images[2][:40, 2:46], tr.normalize(raw))
    assert (data.images[2][40:] == data.images[2].min()).all()  # el relleno es el fondo de la imagen


def test_normalization_is_the_same_in_any_unit():
    image = np.random.default_rng(1).normal(size=(30, 30)).astype(np.float32)
    np.testing.assert_allclose(tr.normalize(image), tr.normalize(1000.0 * image - 40.0), atol=1e-4)
    out = tr.normalize(image)
    assert abs(np.median(out)) < 1e-6 and out.dtype == np.float32


def test_validation_has_the_same_share_of_fractures_and_never_mixes_with_training():
    labels = np.array([1] * 30 + [0] * 70)
    train, val = tr.split_indices(labels, 0.2, seed=3)
    assert not set(train) & set(val) and len(train) + len(val) == 100
    assert labels[val].sum() == 6 and (1 - labels[val]).sum() == 14
    again = tr.split_indices(labels, 0.2, seed=3)
    assert (again[0] == train).all() and (again[1] == val).all()
    assert not (tr.split_indices(labels, 0.2, seed=4)[1] == val).all()
    with pytest.raises(ValueError, match="val_fraction"):
        tr.split_indices(labels, 1.5)


def test_roc_area_and_dice_match_their_definitions():
    assert tr.roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert tr.roc_auc(np.array([0.2, 0.9]), np.array([0, 1])) == 1.0
    assert tr.roc_auc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 1, 0, 1])) == 0.5  # los empates valen la mitad
    assert np.isnan(tr.roc_auc(np.array([0.5, 0.6]), np.array([1, 1])))
    a, b = np.zeros((4, 4)), np.zeros((4, 4))
    a[:2], b[1:3] = 1, 1
    assert tr.dice(a, b) == pytest.approx(0.5) and tr.dice(a, a) == 1.0 and tr.dice(a * 0, b * 0) == 1.0
    assert tr.dice(a, b * 0) == 0.0


def test_a_folder_that_is_not_a_dataset_is_said(tmp_path):
    with pytest.raises(FileNotFoundError, match="index.json"):
        tr.load_dataset(tmp_path)
    (tmp_path / "index.json").write_text(json.dumps({"samples": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="ninguna muestra"):
        tr.load_dataset(tmp_path)


def test_without_pytorch_the_message_says_what_to_install(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # un import de torch falla como si no estuviera
    with pytest.raises(ImportError, match=r"wavesim\[ml\]"):
        tr.train(tr.load_dataset(_toy(tmp_path / "d", n=8)))


def test_unknown_task_and_zero_epochs_are_rejected(tmp_path):
    data = tr.load_dataset(_toy(tmp_path / "d", n=8))
    with pytest.raises(ValueError, match="tarea"):
        tr.train(data, task="regresion")
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="epochs"):
        tr.train(data, epochs=0)


# --------------------------------------------------------------------------
# Con PyTorch
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def toy_data(tmp_path_factory):
    return tr.load_dataset(_toy(tmp_path_factory.mktemp("toy"), n=120, seed=5))


def test_the_classifier_learns_to_find_the_bar(toy_data):
    pytest.importorskip("torch")
    # con pocas épocas la normalización por lotes aún no ha asentado sus estadísticas: ordena bien pero descalibra
    result = tr.train(toy_data, "classification", epochs=20, seed=1)
    m = result.metrics
    assert m["auc"] > 0.97 and m["accuracy"] > 0.9
    assert m["sensitivity"] > 0.85 and m["specificity"] > 0.85
    assert set(m["sensitivity_by_kind"]) == {"transversal", "oblicua"}
    val = [toy_data.files.index(f) for f in result.val_files]
    assert sum(m["samples_by_kind"].values()) == toy_data.labels[val].sum()
    assert result.history[-1]["loss"] < result.history[0]["loss"]
    assert len(result.history) == 20 and result.history[-1]["val_auc"] == pytest.approx(m["auc"])
    assert not set(result.train_files) & set(result.val_files)


def test_the_segmenter_marks_the_bar(toy_data):
    pytest.importorskip("torch")
    result = tr.train(toy_data, "segmentation", epochs=20, seed=1)
    m = result.metrics
    assert m["dice"] > 0.6, m
    assert m["sensitivity"] > 0.85 and m["specificity"] > 0.85
    probability = result.predict(toy_data.images[:3])
    assert probability.shape == (3, *toy_data.size) and probability.min() >= 0 and probability.max() <= 1


def test_the_same_seed_gives_the_same_network(toy_data):
    pytest.importorskip("torch")
    a, b = (tr.train(toy_data, "classification", epochs=2, seed=7, device="cpu") for _ in range(2))
    np.testing.assert_allclose(a.predict(toy_data.images), b.predict(toy_data.images), atol=1e-6)
    assert a.val_files == b.val_files


def test_a_saved_network_gives_the_same_answers_and_takes_a_raw_image(toy_data, tmp_path):
    pytest.importorskip("torch")
    result = tr.train(toy_data, "classification", epochs=2, seed=2)
    result.save(tmp_path / "red.pt")
    loaded = tr.load_model(tmp_path / "red.pt")
    assert loaded.task == "classification" and loaded.size == toy_data.size
    np.testing.assert_allclose(loaded.predict(toy_data.images), result.predict(toy_data.images), atol=1e-6)
    # una imagen cruda, de otro tamaño que la red y en cualquier unidad
    raw = np.load(_toy(tmp_path / "otra", n=2) / "toy_000.npz")["image"]
    assert raw.shape != toy_data.size
    answer = loaded.predict(raw)
    assert answer.shape == (1,)
    np.testing.assert_allclose(loaded.predict(1000.0 * raw - 40.0), answer, atol=1e-4)
