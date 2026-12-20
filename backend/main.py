"""FastAPI application for DigitVision AI handwritten digit recognition."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import (
    APP_NAME,
    APP_VERSION,
    CLASS_NAMES,
    CORS_ORIGINS,
    CORS_ORIGIN_REGEX,
    IMG_SIZE,
    MAX_UPLOAD_BYTES,
    MODEL_PATH,
)
from .inference import model_service
from .preprocessing import (
    ImageValidationError,
    array_to_png_base64,
    preprocess_uploaded_image,
    validate_and_load_image,
)
from .schemas import (
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictionResponse,
    RootResponse,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load saved Keras CNN model once at startup; never retrain per request.
    model_service.load()
    yield


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="REST API for handwritten digit recognition (0-9) using the DigitVision CNN trained on MNIST.",
    lifespan=lifespan,
)

cors_kwargs = {
    "allow_origins": CORS_ORIGINS,
    "allow_credentials": False,
    "allow_methods": ["GET", "POST", "OPTIONS"],
    "allow_headers": ["Content-Type", "Accept"],
}
if CORS_ORIGIN_REGEX:
    cors_kwargs["allow_origin_regex"] = CORS_ORIGIN_REGEX

app.add_middleware(CORSMiddleware, **cors_kwargs)


@app.get("/", response_model=RootResponse, tags=["System"])
def read_root() -> RootResponse:
    return RootResponse(
        name=APP_NAME,
        version=APP_VERSION,
        status="ok",
        docs_url="/docs",
        health_url="/health",
        endpoints=["/", "/health", "/predict", "/metrics", "/model-info", "/docs"],
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
def read_health() -> HealthResponse:
    return HealthResponse(
        status="ok" if model_service.is_loaded else "degraded",
        backend="fastapi",
        model_loaded=model_service.is_loaded,
        engine="tensorflow-keras-cnn",
        model_path=MODEL_PATH.name,
        metrics_available=model_service.metrics is not None,
        error=model_service.load_error,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict_digit(
    file: UploadFile = File(..., description="Handwritten digit image (PNG, JPG, or JPEG, max 5 MB)."),
    invert_mode: Literal["auto", "yes", "no"] = Form("auto"),
) -> PredictionResponse:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB. Please upload a smaller image.",
        )

    try:
        image = validate_and_load_image(file.filename or "upload.png", raw)
        processed, invert_applied = preprocess_uploaded_image(image, invert_mode=invert_mode)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=model_service.load_error or "Model artifact is not loaded on this server.",
        )

    try:
        digit, confidence, probabilities, elapsed_ms, low_conf, warning = model_service.predict(processed)
        preview_b64 = array_to_png_base64(processed, size=196)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return PredictionResponse(
        predicted_digit=digit,
        confidence=confidence,
        probabilities=probabilities,  # type: ignore[arg-type]
        low_confidence=low_conf,
        warning=warning,
        invert_applied=invert_applied,
        invert_mode=invert_mode,
        processed_image_base64=preview_b64,
        inference_time_ms=elapsed_ms,
        engine="tensorflow-keras-cnn",
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["Model"])
def read_metrics() -> MetricsResponse:
    if model_service.metrics is None:
        return MetricsResponse(
            available=False,
            message="Evaluation metrics file (models/digitvision_metrics.json) is not available.",
        )
    data = model_service.metrics
    return MetricsResponse(
        available=True,
        source=data.get("source"),  # type: ignore[arg-type]
        dataset=data.get("dataset"),  # type: ignore[arg-type]
        epochs=data.get("epochs"),  # type: ignore[arg-type]
        batch_size=data.get("batch_size"),  # type: ignore[arg-type]
        total_params=data.get("total_params"),  # type: ignore[arg-type]
        test_loss=data.get("test_loss"),  # type: ignore[arg-type]
        test_accuracy=data.get("test_accuracy"),  # type: ignore[arg-type]
        history=data.get("history"),  # type: ignore[arg-type]
        confusion_matrix=data.get("confusion_matrix"),  # type: ignore[arg-type]
        classification_report=data.get("classification_report"),  # type: ignore[arg-type]
        summary_lines=data.get("summary_lines"),  # type: ignore[arg-type]
        insights=model_service.build_insights(),
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
def read_model_info() -> ModelInfoResponse:
    total_params = (
        int(model_service.model.count_params())
        if model_service.model is not None
        else (
            int(model_service.metrics["total_params"])  # type: ignore[arg-type]
            if model_service.metrics and "total_params" in model_service.metrics
            else 225034
        )
    )
    return ModelInfoResponse(
        name="DigitVision_CNN",
        architecture="Sequential CNN (Conv2D 32 -> MaxPool -> Conv2D 64 -> MaxPool -> Dropout 0.25 -> Flatten -> Dense 128 -> Dropout 0.5 -> Dense 10 Softmax)",
        framework="TensorFlow / Keras",
        dataset="MNIST (60,000 train / 10,000 test)",
        input_shape=[IMG_SIZE, IMG_SIZE, 1],
        class_names=CLASS_NAMES,
        total_params=total_params,
        model_loaded=model_service.is_loaded,
        engine="tensorflow-keras-cnn",
        layers=model_service.get_layers_info(),  # type: ignore[arg-type]
        summary_lines=model_service.get_summary_lines(),
    )
