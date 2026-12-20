"""Reproducible training script for DigitVision_CNN (exact Part A pipeline from app.py).

Usage:
    python -m backend.train --epochs 8
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import tempfile
import urllib.request

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

from .config import (
    BATCH_SIZE,
    CLASS_NAMES,
    EPOCHS,
    IMG_SIZE,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    SEED,
    VALIDATION_SPLIT,
)

MNIST_MIRROR = "https://raw.githubusercontent.com/fgnt/mnist/master/"
MNIST_FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}


def _download_idx_file(file_name: str) -> bytes:
    cache_dir = os.path.join(tempfile.gettempdir(), "digitvision_cache")
    os.makedirs(cache_dir, exist_ok=True)
    local_path = os.path.join(cache_dir, file_name)
    if not os.path.exists(local_path):
        with urllib.request.urlopen(MNIST_MIRROR + file_name, timeout=60) as response:
            data = response.read()
        with open(local_path + ".part", "wb") as handle:
            handle.write(data)
        os.replace(local_path + ".part", local_path)
    with gzip.open(local_path, "rb") as handle:
        return handle.read()


def load_mnist():
    try:
        return keras.datasets.mnist.load_data()
    except Exception as error:
        print(f"Keras download failed ({error}). Trying backup mirror...")
        raw = {key: _download_idx_file(name) for key, name in MNIST_FILES.items()}
        x_train = np.frombuffer(raw["x_train"], dtype=np.uint8, offset=16).reshape(-1, IMG_SIZE, IMG_SIZE)
        x_test = np.frombuffer(raw["x_test"], dtype=np.uint8, offset=16).reshape(-1, IMG_SIZE, IMG_SIZE)
        y_train = np.frombuffer(raw["y_train"], dtype=np.uint8, offset=8)
        y_test = np.frombuffer(raw["y_test"], dtype=np.uint8, offset=8)
        return (x_train, y_train), (x_test, y_test)


def build_cnn():
    model = keras.Sequential(
        [
            keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(10, activation="softmax"),
        ],
        name="DigitVision_CNN",
    )
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def train_and_save(epochs: int = EPOCHS) -> None:
    keras.utils.set_random_seed(SEED)
    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = load_mnist()

    x_train = (x_train_raw.astype("float32") / 255.0).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    x_test = (x_test_raw.astype("float32") / 255.0).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    y_train_oh = keras.utils.to_categorical(y_train_raw, num_classes=10)
    y_test_oh = keras.utils.to_categorical(y_test_raw, num_classes=10)

    model = build_cnn()
    summary_lines = []
    model.summary(print_fn=summary_lines.append, line_length=78)

    history = model.fit(
        x_train,
        y_train_oh,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test_oh, verbose=0)
    probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    metrics = {
        "source": "Trained with backend/train.py on MNIST",
        "dataset": {
            "train_samples": int(x_train_raw.shape[0]),
            "test_samples": int(x_test_raw.shape[0]),
            "image_shape": [IMG_SIZE, IMG_SIZE],
            "num_classes": 10,
            "pixel_min": int(x_train_raw.min()),
            "pixel_max": int(x_train_raw.max()),
        },
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "total_params": int(model.count_params()),
        "summary_lines": summary_lines,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "confusion_matrix": confusion_matrix(y_test_raw, y_pred).tolist(),
        "classification_report": classification_report(
            y_test_raw,
            y_pred,
            target_names=CLASS_NAMES,
            output_dict=True,
            digits=4,
        ),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    with METRICS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}% | Test loss: {test_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DigitVision_CNN and save model artifacts.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    args = parser.parse_args()
    train_and_save(epochs=args.epochs)
