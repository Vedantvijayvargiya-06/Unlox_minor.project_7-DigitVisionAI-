# Deployment Guide — DigitVision AI

This guide covers deploying the React frontend to **Vercel** and the Python 3.11 FastAPI + TensorFlow backend to **Render**.

## 1. Prepare the Saved Keras Model

Train the CNN once locally so `models/digitvision_cnn.keras` (~2.7 MB) exists before deploying the backend:

```bash
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python -m backend.train --epochs 8
```

Commit `models/digitvision_cnn.keras` and `models/digitvision_metrics.json` to your GitHub repository. Because the model is under 5 MB, no Git LFS is required.

> Note: If you deploy without committing the `.keras` file, the Render backend will still start and return `status: "degraded"` on `/health` and HTTP `503` on `/predict` rather than fabricating predictions.

## 2. Deploy Backend to Render

1. Push your repository to GitHub.
2. In Render, click **New → Blueprint** (uses `render.yaml`) or **New → Web Service** connected to your repo.
3. Confirm settings:
   - **Runtime**: Python 3.11 (`PYTHON_VERSION=3.11.9`)
   - **Build Command**: `pip install --upgrade pip && pip install -r backend/requirements.txt && (test -f models/digitvision_cnn.keras || python -m backend.train --epochs 8)`
   - **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path**: `/health`
4. Set environment variables:
   - `CORS_ORIGINS`: your exact Vercel frontend URL (e.g. `https://digitvision-ai.vercel.app`), comma-separated if multiple
   - `MAX_UPLOAD_MB`: `5`
   - `MODEL_PATH`: `models/digitvision_cnn.keras`
   - `METRICS_PATH`: `models/digitvision_metrics.json`
5. After deploy, verify:
   - `https://<your-render-url>/health` returns `"model_loaded": true`
   - `https://<your-render-url>/docs` loads Swagger documentation

> Free-tier note: Render free web services spin down after inactivity; the first request after sleep may take 30–60 seconds while the container boots and TensorFlow loads the model once.

## 3. Deploy Frontend to Vercel

1. In Vercel, click **Add New → Project** and import your GitHub repo.
2. Confirm settings (auto-loaded from `vercel.json`):
   - **Framework Preset**: Vite
   - **Build Command**: `npm run build`
   - **Output Directory**: `dist`
3. Add environment variable:
   - `VITE_API_URL`: `https://<your-render-url>` (no trailing slash)
4. Deploy.
5. Copy your final Vercel URL back into Render's `CORS_ORIGINS` variable and redeploy Render if needed.

## 4. Post-Deployment Verification

- Open the Vercel URL and navigate to **About & Status** — confirm backend shows `engine=tensorflow-keras-cnn` and `model_loaded=true`.
- Test **Recognize** with `sample_digit_7.png` (expected prediction: `7`).
- Test **Draw** with a hand-drawn digit on desktop and mobile.
- Confirm **Performance** loads real metrics from `/metrics`.
