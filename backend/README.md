# DigitVision AI Backend

FastAPI REST API for the DigitVision_CNN handwritten digit recognition model.

## Setup (Python 3.11)

Install backend packages from `backend/requirements.txt`, train the model with `python -m backend.train --epochs 8` to produce `models/digitvision_cnn.keras` and `models/digitvision_metrics.json`, then run `uvicorn backend.main:app --host 0.0.0.0 --port 8000`.

## Endpoints

- `GET /` — API overview
- `GET /health` — Server and model load status
- `POST /predict` — Accepts PNG, JPG, or JPEG upload (`file`) and optional `invert_mode` (`auto`, `yes`, `no`)
- `GET /metrics` — Returns actual evaluation metrics
- `GET /model-info` — Returns CNN layer metadata and class names
- `GET /docs` — Interactive Swagger UI
