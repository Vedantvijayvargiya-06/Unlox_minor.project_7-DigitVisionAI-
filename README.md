# DigitVision AI — Handwritten Digit Recognition

Full-stack web application for handwritten digit recognition (0–9) built on the MNIST dataset for **Individual Minor Project 7** by **Vedant Vijay**.

- **Frontend**: React, TypeScript, Vite, Tailwind CSS (ready for **Vercel**)
- **Production Backend**: Python 3.11, FastAPI, Uvicorn, Pydantic, TensorFlow/Keras CNN (ready for **Render**)
- **Local Preview Server**: Node.js + Express (`server.ts`) running a real MNIST neural network when Python/TensorFlow is unavailable in the container

## Features

- **Home**: Project overview, real clickable MNIST test samples, recorded Keras CNN metrics, pipeline breakdown, and stack summary.
- **Digit Recognition**: Drag-and-drop PNG/JPG/JPEG upload (max 5 MB), polarity selector (`Auto-detect`, `Dark on light`, `Light on dark`), quick-load `sample_digit_7.png` and real MNIST test digits, predicted digit, confidence bar with low-confidence warning, 0–9 probability chart + table, and 28×28 preprocessed input preview.
- **Live Drawing Canvas**: Responsive HTML5 canvas (mouse, stylus, and touch) with stroke width selector, undo, clear, and direct `/predict` inference.
- **Model Performance**: Real evaluation metrics served from `/metrics` (`99.29%` test accuracy, `0.0217` test loss, 8-epoch curves, interactive 10×10 confusion matrix, per-digit precision/recall/F1 table, and model summary).
- **How It Works**: MNIST dataset summary, 6-step preprocessing pipeline, live `DigitVision_CNN` layer table from `/model-info`, training settings, and confidence calibration notes.
- **About & Status**: Author metadata, GitHub link, project report PDF link, deployment overview, and live `/health` checker.

## Project Structure

```text
DigitVision-AI/
├── backend/                     # Python 3.11 FastAPI + TensorFlow/Keras backend (Render)
│   ├── __init__.py
│   ├── config.py
│   ├── inference.py
│   ├── main.py
│   ├── preprocessing.py
│   ├── requirements.txt
│   ├── schemas.py
│   ├── train.py
│   └── README.md
├── models/
│   ├── digitvision_metrics.json # Real recorded Keras CNN metrics from the project report PDF
│   ├── preview_mnist_mlp.bin    # Real 60k-MNIST neural network weights for Node.js preview server
│   ├── preview_mnist_mlp_meta.json
│   └── README.md
├── public/
│   ├── mnist_demo_samples.json  # 150 real MNIST test images (15 per digit)
│   ├── sample_digit_7.png
│   └── VedantVijay_CNN_Streamlit_Report.pdf
├── src/                         # React + Vite + Tailwind CSS frontend (Vercel)
│   ├── components/
│   ├── lib/
│   ├── pages/
│   ├── App.tsx
│   ├── index.css
│   ├── main.tsx
│   └── types.ts
├── server.ts                    # Express preview API + Vite middleware (port 3000)
├── vercel.json
├── render.yaml
├── .env.example
├── DEPLOYMENT.md
└── package.json
```

## Local Development

### Option 1: React Frontend + Node Preview Server (port 3000)

```bash
npm install
npm run dev
```

Open `http://localhost:3000`. Without `VITE_API_URL`, the frontend communicates with the same-origin Express API at `/api`.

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

FastAPI Swagger docs are available at `http://localhost:8000/docs`.

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | API status and available endpoints |
| `GET` | `/health` | Backend and model load status |
| `POST` | `/predict` | Multipart upload (`file`, optional `invert_mode`) returning prediction, probabilities, and 28×28 preview |
| `GET` | `/metrics` | Evaluation metrics from `models/digitvision_metrics.json` |
| `GET` | `/model-info` | Architecture layers, parameter count, and class labels |
| `GET` | `/docs` | FastAPI interactive OpenAPI/Swagger docs |

## Model Results (Original Keras CNN)

Source: `VedantVijay_CNN_Streamlit_Report.pdf` (MNIST, seed 42, 8 epochs, batch size 128):

- **Test Accuracy**: `99.29%` (9,929 / 10,000 correct)
- **Test Loss**: `0.0217`
- **Trainable Parameters**: `225,034`
- **Highest F1**: Digit `4` (`0.9975`) · **Lowest F1**: Digit `5` (`0.9876`)

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step **Vercel** (frontend) and **Render** (backend) deployment instructions.

## Author

- **Student**: Vedant Vijay
- **Project**: Individual Minor Project 7
- **Repository**: [Unlox_minor.project_7-DigitVisionAI-](https://github.com/Vedantvijayvargiya-06/Unlox_minor.project_7-DigitVisionAI-)
- **Report**: [VedantVijay_CNN_Streamlit_Report.pdf](VedantVijay_CNN_Streamlit_Report.pdf)
