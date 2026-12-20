"""Image validation and MNIST-format preprocessing (preserved from original app.py)."""

from __future__ import annotations

import base64
import io
from typing import Literal, Tuple

import numpy as np
from PIL import Image

from .config import ALLOWED_EXTENSIONS, ALLOWED_FORMATS, IMG_SIZE, MAX_UPLOAD_BYTES, MAX_UPLOAD_MB, MIN_IMAGE_DIMENSION

InvertMode = Literal["auto", "yes", "no"]


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails validation or preprocessing."""


def validate_and_load_image(filename: str, data: bytes) -> Image.Image:
    """Validate extension, size, integrity, format, and dimensions before decoding."""
    safe_name = (filename or "").lower()
    if not safe_name.endswith(ALLOWED_EXTENSIONS):
        raise ImageValidationError("Unsupported file type. Please upload a PNG, JPG, or JPEG image.")
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageValidationError(
            f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller image."
        )
    try:
        with Image.open(io.BytesIO(data)) as verify_img:
            verify_img.verify()
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:
        raise ImageValidationError(
            "This file is not a valid image (it may be corrupted or renamed)."
        ) from exc

    if image.format not in ALLOWED_FORMATS:
        raise ImageValidationError("The file content is not a valid PNG or JPEG image.")
    if min(image.size) < MIN_IMAGE_DIMENSION:
        raise ImageValidationError(
            f"The image is too small. Please upload an image of at least {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels."
        )
    return image


def preprocess_uploaded_image(
    image: Image.Image,
    invert_mode: InvertMode = "auto",
) -> Tuple[np.ndarray, bool]:
    """
    Convert an uploaded picture to the exact MNIST format used in DigitVision AI:
    28x28 grayscale, white digit on black background, fitted into 20x20 and centered by mass.
    """
    if image.mode not in ("RGB", "L"):
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image.convert("RGBA"))

    gray = np.asarray(image.convert("L"), dtype=np.float32)

    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    needs_invert = float(border.mean()) > 127.0 if invert_mode == "auto" else invert_mode == "yes"
    if needs_invert:
        gray = 255.0 - gray

    if float(gray.max() - gray.min()) < 30.0:
        raise ImageValidationError(
            "The image looks blank or has very low contrast. Please upload a clear digit."
        )

    gray = (gray - gray.min()) / (gray.max() - gray.min())

    rows, cols = np.where(gray > 0.3)
    if len(rows) == 0:
        raise ImageValidationError("No recognizable digit could be found in the image.")

    digit = gray[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]

    scale = 20.0 / max(digit.shape)
    new_w = max(1, round(digit.shape[1] * scale))
    new_h = max(1, round(digit.shape[0] * scale))
    digit_img = Image.fromarray((digit * 255.0).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    digit = np.asarray(digit_img, dtype=np.float32) / 255.0

    total = float(digit.sum())
    if total <= 1e-6:
        raise ImageValidationError("No recognizable digit could be found in the image.")

    centre_y = float((digit.sum(axis=1) * np.arange(digit.shape[0])).sum() / total)
    centre_x = float((digit.sum(axis=0) * np.arange(digit.shape[1])).sum() / total)
    top = int(np.clip(round(IMG_SIZE / 2.0 - centre_y), 0, IMG_SIZE - digit.shape[0]))
    left = int(np.clip(round(IMG_SIZE / 2.0 - centre_x), 0, IMG_SIZE - digit.shape[1]))

    canvas = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    canvas[top : top + digit.shape[0], left : left + digit.shape[1]] = digit
    return canvas, needs_invert


def array_to_png_base64(image_28x28: np.ndarray, size: int = 196) -> str:
    """Encode a 28x28 normalized float array as a crisp nearest-neighbor PNG data URL."""
    uint8_img = np.clip(image_28x28 * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(uint8_img, mode="L").resize((size, size), Image.NEAREST)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
