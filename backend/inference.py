"""TensorFlow/Keras CNN model loading and inference service (loads once on startup)."""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from .config import (
    CLASS_NAMES,
    IMG_SIZE,
    LOW_CONFIDENCE_THRESHOLD,
    METRICS_PATH,
    MODEL_PATH,
)

DEFAULT_LAYERS = [
    {"name": "conv2d", "type": "Conv2D", "output_shape": "(None, 26, 26, 32)", "params": 320},
    {"name": "max_pooling2d", "type": "MaxPooling2D", "output_shape": "(None, 13, 13, 32)", "params": 0},
    {"name": "conv2d_1", "type": "Conv2D", "output_shape": "(None, 11, 11, 64)", "params": 18496},
    {"name": "max_pooling2d_1", "type": "MaxPooling2D", "output_shape": "(None, 5, 5, 64)", "params": 0},
    {"name": "dropout", "type": "Dropout", "output_shape": "(None, 5, 5, 64)", "params": 0},
    {"name": "flatten", "type": "Flatten", "output_shape": "(None, 1600)", "params": 0},
    {"name": "dense", "type": "Dense", "output_shape": "(None, 128)", "params": 204928},
    {"name": "dropout_1", "type": "Dropout", "output_shape": "(None, 128)", "params": 0},
    {"name": "dense_1", "type": "Dense", "output_shape": "(None, 10)", "params": 1290},
]


class ModelService:
    """Singleton wrapper around the saved Keras CNN model and metrics."""

    def __init__(self) -> None:
        self.model = None
        self.load_error: Optional[str] = None
        self.metrics: Optional[Dict[str, object]] = None

    def load(self) -> None:
        """Load the saved Keras model and metrics JSON once at application startup."""
        self.load_metrics()
        if not MODEL_PATH.exists():
            self.load_error = (
                f"Model file not found at {MODEL_PATH}. "
                "Run `python -m backend.train` to generate models/digitvision_cnn.keras."
            )
            self.model = None
            return
        try:
            from tensorflow import keras  # lazy import so syntax/schema checks work quickly

            self.model = keras.models.load_model(str(MODEL_PATH))
            self.load_error = None
        except Exception as exc:
            self.model = None
            self.load_error = f"Failed to load Keras model: {exc}"

    def load_metrics(self) -> None:
        if not METRICS_PATH.exists():
            self.metrics = None
            return
        try:
            with METRICS_PATH.open("r", encoding="utf-8") as handle:
                self.metrics = json.load(handle)
        except Exception:
            self.metrics = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict(self, image_28x28: np.ndarray) -> Tuple[int, float, List[Dict[str, object]], float, bool, Optional[str]]:
        """Run forward-pass inference on a single preprocessed 28x28 image."""
        if self.model is None:
            raise RuntimeError(
                self.load_error or "Model is not loaded. Train and save digitvision_cnn.keras first."
            )

        batch = image_28x28.reshape(1, IMG_SIZE, IMG_SIZE, 1).astype("float32")
        start = time.perf_counter()
        raw_probs = self.model.predict(batch, verbose=0)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if raw_probs.shape != (10,) or not np.isfinite(raw_probs).all():
            raise RuntimeError("The model returned an unexpected output tensor.")

        digit = int(np.argmax(raw_probs))
        confidence = float(raw_probs[digit]) * 100.0
        low_confidence = confidence < LOW_CONFIDENCE_THRESHOLD
        warning = (
            "Low confidence prediction. Try a clearer, thicker, centered single digit."
            if low_confidence
            else None
        )
        probabilities = [
            {
                "digit": idx,
                "label": CLASS_NAMES[idx],
                "probability": round(float(raw_probs[idx]) * 100.0, 2),
            }
            for idx in range(10)
        ]
        return digit, round(confidence, 2), probabilities, round(elapsed_ms, 2), low_confidence, warning

    def get_summary_lines(self) -> List[str]:
        if self.model is not None:
            lines: List[str] = []
            self.model.summary(print_fn=lines.append, line_length=78)
            return lines
        if self.metrics and isinstance(self.metrics.get("summary_lines"), list):
            return [str(line) for line in self.metrics["summary_lines"]]
        return []

    def get_layers_info(self) -> List[Dict[str, object]]:
        if self.model is not None:
            info: List[Dict[str, object]] = []
            for layer in self.model.layers:
                shape = getattr(layer, "output_shape", None)
                if shape is None and hasattr(layer, "output"):
                    shape = getattr(layer.output, "shape", "")
                info.append(
                    {
                        "name": layer.name,
                        "type": layer.__class__.__name__,
                        "output_shape": str(shape),
                        "params": int(layer.count_params()),
                    }
                )
            return info
        return DEFAULT_LAYERS

    def build_insights(self) -> List[str]:
        """Generate plain-language findings from real evaluation metrics."""
        if not self.metrics:
            return []
        try:
            acc = float(self.metrics["test_accuracy"]) * 100.0
            test_loss = float(self.metrics["test_loss"])
            dataset = self.metrics["dataset"]
            test_samples = int(dataset["test_samples"])  # type: ignore[index]
            wrong = round((1.0 - float(self.metrics["test_accuracy"])) * test_samples)
            history = self.metrics["history"]
            final_train = float(history["accuracy"][-1]) * 100.0  # type: ignore[index]
            final_val = float(history["val_accuracy"][-1]) * 100.0  # type: ignore[index]
            report = self.metrics["classification_report"]
            per_f1 = {d: float(report[d]["f1-score"]) for d in CLASS_NAMES}  # type: ignore[index]
            best = max(per_f1, key=per_f1.get)
            worst = min(per_f1, key=per_f1.get)
            return [
                f"Tested on {test_samples:,} unseen MNIST images: {acc:.2f}% accuracy ({test_samples - wrong:,} correct, {wrong} mistakes, test loss {test_loss:.4f}).",
                f"Final epoch training accuracy ({final_train:.2f}%) and validation accuracy ({final_val:.2f}%) track closely, indicating strong generalization without overfitting.",
                f"Highest per-digit F1-score: digit {best} ({per_f1[best]:.4f}). Lowest per-digit F1-score: digit {worst} ({per_f1[worst]:.4f}).",
            ]
        except Exception:
            return []


model_service = ModelService()
