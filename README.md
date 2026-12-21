# DigitVision AI — Handwritten Digit Recognition

Full-stack deep learning web application for handwritten digit recognition (0–9) trained on the MNIST dataset for **Individual Minor Project 7** by **Vedant Vijay**.

## Live Deployment

- **Frontend (Vercel)**: [https://digit-visionai.vercel.app/](https://digit-visionai.vercel.app/)
- **Backend API (Render)**: [https://unlox-minor-project-7-digitvisionai.onrender.com/](https://unlox-minor-project-7-digitvisionai.onrender.com/)
- **Interactive API Docs (Swagger)**: [https://unlox-minor-project-7-digitvisionai.onrender.com/docs](https://unlox-minor-project-7-digitvisionai.onrender.com/docs)
- **Health Check**: [https://unlox-minor-project-7-digitvisionai.onrender.com/health](https://unlox-minor-project-7-digitvisionai.onrender.com/health)
- **Project Report PDF**: [VedantVijay_CNN_Streamlit_Report.pdf](VedantVijay_CNN_Streamlit_Report.pdf)

> Note: Render's free tier spins down after inactivity; the first request after sleep may take 30–60 seconds to wake up.

## Key Features

- **Home**: Overview, clickable real MNIST test digits, live production CNN metrics, pipeline walkthrough, and technology stack.
- **Digit Recognition**: Drag-and-drop PNG/JPG/JPEG upload (max 5 MB), polarity selector (`Auto-detect`, `Dark on light`, `Light on dark`), quick-load `sample_digit_7.png` and real MNIST samples, predicted digit, confidence bar with low-confidence warning (< 60%), 0–9 probability chart + table, and 28×28 preprocessed input preview.
- **Live Drawing Canvas**: Responsive HTML5 canvas (mouse, stylus, and touch) with stroke width control, undo, clear, and direct `/predict` inference.
- **Model Performance**: Live metrics from `/metrics` (`99.25%` test accuracy, `0.0219` test loss, 8-epoch curves, interactive 10×10 confusion matrix, per-digit precision/recall/F1 table, and CNN summary).
- **How It Works**: MNIST dataset summary, 6-step preprocessing pipeline, live `DigitVision_CNN` layer table from `/model-info`, training settings, and confidence notes.
- **About & Status**: Author metadata, GitHub link, PDF report link, deployment architecture, and live `/health` checker.

## Live Production Model Results

Trained directly via `python -m backend.train --epochs 8` on the MNIST dataset (60,000 train / 10,000 test, 10% validation split, Adam, `categorical_crossentropy`, batch size 128, seed 42):

| Metric | Value |
| --- | --- |
| Test Accuracy | **99.25%** (9,925 / 10,000 correct, 75 errors) |
| Test Loss | **0.0219** |
| Final Train / Val Accuracy | 98.74% / 99.20% |
| Final Train / Val Loss | 0.0407 / 0.0319 |
| Trainable Parameters | **225,034** (879.04 KB) |
| Highest Per-Digit F1 | Digit `1` (`0.9969`) |
| Lowest Per-Digit F1 | Digit `9` (`0.9881`) |

## Verified Production Checks (21 / 21 Passed)

- **Vercel Frontend**: `GET /` (`200`), security headers (`X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`), SPA rewrite `/recognize` (`200`), bundle pointing to Render API, static assets (`/sample_digit_7.png`, `/mnist_demo_samples.json`, `/VedantVijay_CNN_Streamlit_Report.pdf`) all `200`.
- **Render Backend & CORS**: `GET /`, `/docs`, `/health` (`model_loaded: true`, `engine: "tensorflow-keras-cnn"`), `/metrics`, `/model-info` all `200`; `OPTIONS /predict` preflight allows `https://digit-visionai.vercel.app` and blocks unknown origins.
- **Live CNN Inference**:
  - `sample_digit_7.png` (`auto`) → predicted **`7`** at **`100%`** confidence (`invert_applied: true`, `294.5 ms`)
  - Real MNIST sweep (`0–9`) → **`10 / 10`** classified correctly
- **Input Validation**: Blank image (`400`), tiny 4×4 image (`400`), `.txt` file (`400`), renamed fake `.png` (`400`), empty file (`400`), and `> 5 MB` file (`413`) all rejected properly.

## Architecture & Project Structure

```text
DigitVision-AI/
├── backend/                     # Python 3.11 FastAPI + TensorFlow/Keras backend (Render)
│   ├── __init__.py
│   ├── config.py
│   ├── inference.py
│   ├── main.py
│   ├── preprocessing.py
│   ├── requirements.txt         # tensorflow-cpu==2.18.0, keras<3.9, numpy 2.0.x
│   ├── schemas.py
│   ├── train.py
│   └── README.md
├── models/
│   ├── digitvision_metrics.json # Live evaluation metrics from backend/train.py
│   ├── preview_mnist_mlp.bin    # Lightweight JS preview engine (used only when Python/TF unavailable)
│   ├── preview_mnist_mlp_meta.json
│   └── README.md
├── public/
│   ├── mnist_demo_samples.json  # 150 real MNIST test images (15 per digit)
│   ├── sample_digit_7.png
│   └── VedantVijay_CNN_Streamlit_Report.pdf
├── src/                         # React + TypeScript + Vite + Tailwind CSS frontend (Vercel)
│   ├── components/
│   ├── lib/
│   ├── pages/
│   ├── App.tsx
│   ├── index.css
│   ├── main.tsx
│   └── types.ts
├── server.ts                    # Local Express preview API + Vite middleware (port 3000)
├── vercel.json
├── render.yaml
├── .env.example
├── DEPLOYMENT.md
├── VedantVijay_CNN_Streamlit_Report.pdf
└── package.json
```

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | API status and available endpoints |
| `GET` | `/health` | Backend and TensorFlow model load status |
| `POST` | `/predict` | Multipart upload (`file`, optional `invert_mode`: `auto` \| `yes` \| `no`) |
| `GET` | `/metrics` | Actual model evaluation metrics |
| `GET` | `/model-info` | Architecture layers, parameter count, and class labels |
| `GET` | `/docs` | Interactive Swagger UI |

## Local Development

### Option 1: React Frontend + Node Preview Server (port 3000)

```bash
npm install
npm run dev
```

### Option 2: React Frontend + FastAPI TensorFlow Backend

```bash
# Terminal 1 — FastAPI backend (Python 3.11)
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python -m backend.train --epochs 8
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — React frontend
VITE_API_URL=http://localhost:8000 npm run dev
```

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for Vercel + Render configuration details. Both services are already deployed and linked via `VITE_API_URL` (Vercel) and `CORS_ORIGINS` (Render).

## Author

- **Student**: Vedant Vijay
- **Project**: Individual Minor Project 7
- **GitHub**: [Unlox_minor.project_7-DigitVisionAI-](https://github.com/Vedantvijayvargiya-06/Unlox_minor.project_7-DigitVisionAI-)
- **Report**: [VedantVijay_CNN_Streamlit_Report.pdf](VedantVijay_CNN_Streamlit_Report.pdf)
