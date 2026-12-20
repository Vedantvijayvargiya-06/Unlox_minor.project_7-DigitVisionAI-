"""Pydantic response and data schemas for DigitVision AI API."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    name: str
    version: str
    status: str
    docs_url: str
    health_url: str
    endpoints: List[str]


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_loaded: bool
    engine: str
    model_path: str
    metrics_available: bool
    error: Optional[str] = None


class ClassProbability(BaseModel):
    digit: int = Field(..., ge=0, le=9)
    label: str
    probability: float = Field(..., ge=0.0, le=100.0)


class PredictionResponse(BaseModel):
    predicted_digit: int = Field(..., ge=0, le=9)
    confidence: float = Field(..., ge=0.0, le=100.0)
    probabilities: List[ClassProbability]
    low_confidence: bool
    warning: Optional[str] = None
    invert_applied: bool
    invert_mode: str
    processed_image_base64: str
    inference_time_ms: float
    engine: str


class LayerInfo(BaseModel):
    name: str
    type: str
    output_shape: str
    params: int


class ModelInfoResponse(BaseModel):
    name: str
    architecture: str
    framework: str
    dataset: str
    input_shape: List[int]
    class_names: List[str]
    total_params: Optional[int]
    model_loaded: bool
    engine: str
    layers: List[LayerInfo]
    summary_lines: List[str]


class ClassMetric(BaseModel):
    precision: float
    recall: float
    f1_score: float = Field(..., alias="f1-score")
    support: int

    model_config = {"populate_by_name": True}


class MetricsResponse(BaseModel):
    available: bool
    source: Optional[str] = None
    dataset: Optional[Dict[str, object]] = None
    epochs: Optional[int] = None
    batch_size: Optional[int] = None
    total_params: Optional[int] = None
    test_loss: Optional[float] = None
    test_accuracy: Optional[float] = None
    history: Optional[Dict[str, List[float]]] = None
    confusion_matrix: Optional[List[List[int]]] = None
    classification_report: Optional[Dict[str, object]] = None
    summary_lines: Optional[List[str]] = None
    insights: List[str] = []
    message: Optional[str] = None
