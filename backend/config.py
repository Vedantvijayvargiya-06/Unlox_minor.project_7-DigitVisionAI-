"""Configuration settings for the DigitVision AI FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE_DIR / "models"))).resolve()

APP_NAME = "DigitVision AI API"
APP_VERSION = "1.0.0"
CLASS_NAMES = [str(digit) for digit in range(10)]
IMG_SIZE = 28
EPOCHS = 8
BATCH_SIZE = 128
VALIDATION_SPLIT = 0.1
SEED = 42

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(MODELS_DIR / "digitvision_cnn.keras"))).resolve()
METRICS_PATH = Path(os.getenv("METRICS_PATH", str(MODELS_DIR / "digitvision_metrics.json"))).resolve()

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "5"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg")
ALLOWED_FORMATS = ("PNG", "JPEG")
MIN_IMAGE_DIMENSION = 8

# Comma-separated list of allowed frontend origins (e.g. Vercel production URL).
# Never uses "*" with allow_credentials=True.
_raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
)
CORS_ORIGINS = [origin.strip().rstrip("/") for origin in _raw_origins.split(",") if origin.strip()]
CORS_ORIGIN_REGEX = os.getenv("CORS_ORIGIN_REGEX", "").strip() or None

LOW_CONFIDENCE_THRESHOLD = 60.0
