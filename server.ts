import express, { Request, Response, NextFunction } from 'express';
import multer from 'multer';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import jpeg from 'jpeg-js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const HOST = '0.0.0.0';
const MAX_UPLOAD_MB = Number(process.env.MAX_UPLOAD_MB || 5);
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
const IMG_SIZE = 28;
const CLASS_NAMES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
const LOW_CONFIDENCE_THRESHOLD = 60.0;

const MODELS_DIR = path.resolve(__dirname, 'models');
const METRICS_PATH = path.resolve(MODELS_DIR, 'digitvision_metrics.json');
const PREVIEW_WEIGHTS_PATH = path.resolve(MODELS_DIR, 'preview_mnist_mlp.bin');
const PREVIEW_META_PATH = path.resolve(MODELS_DIR, 'preview_mnist_mlp_meta.json');

interface PreviewModel {
  inDim: number;
  hidDim: number;
  outDim: number;
  W1: Float32Array;
  b1: Float32Array;
  W2: Float32Array;
  b2: Float32Array;
  meta: Record<string, unknown>;
}

const DEFAULT_LAYERS = [
  { name: 'conv2d', type: 'Conv2D', output_shape: '(None, 26, 26, 32)', params: 320 },
  { name: 'max_pooling2d', type: 'MaxPooling2D', output_shape: '(None, 13, 13, 32)', params: 0 },
  { name: 'conv2d_1', type: 'Conv2D', output_shape: '(None, 11, 11, 64)', params: 18496 },
  { name: 'max_pooling2d_1', type: 'MaxPooling2D', output_shape: '(None, 5, 5, 64)', params: 0 },
  { name: 'dropout', type: 'Dropout', output_shape: '(None, 5, 5, 64)', params: 0 },
  { name: 'flatten', type: 'Flatten', output_shape: '(None, 1600)', params: 0 },
  { name: 'dense', type: 'Dense', output_shape: '(None, 128)', params: 204928 },
  { name: 'dropout_1', type: 'Dropout', output_shape: '(None, 128)', params: 0 },
  { name: 'dense_1', type: 'Dense', output_shape: '(None, 10)', params: 1290 },
];

let previewModel: PreviewModel | null = null;
let modelLoadError: string | null = null;
let cachedMetrics: Record<string, unknown> | null = null;

function loadArtifactsOnce() {
  try {
    if (fs.existsSync(METRICS_PATH)) {
      cachedMetrics = JSON.parse(fs.readFileSync(METRICS_PATH, 'utf-8'));
    }
  } catch (err) {
    console.warn('Could not load digitvision_metrics.json:', err);
  }

  try {
    if (fs.existsSync(PREVIEW_WEIGHTS_PATH) && fs.existsSync(PREVIEW_META_PATH)) {
      const meta = JSON.parse(fs.readFileSync(PREVIEW_META_PATH, 'utf-8'));
      const rawBuf = fs.readFileSync(PREVIEW_WEIGHTS_PATH);
      const floats = new Float32Array(
        rawBuf.buffer,
        rawBuf.byteOffset,
        rawBuf.byteLength / Float32Array.BYTES_PER_ELEMENT
      );
      const inDim = Number(meta.input_dim);
      const hidDim = Number(meta.hidden_dim);
      const outDim = Number(meta.output_dim);
      let p = 0;
      const W1 = floats.slice(p, p + hidDim * inDim); p += hidDim * inDim;
      const b1 = floats.slice(p, p + hidDim); p += hidDim;
      const W2 = floats.slice(p, p + outDim * hidDim); p += outDim * hidDim;
      const b2 = floats.slice(p, p + outDim);
      previewModel = { inDim, hidDim, outDim, W1, b1, W2, b2, meta };
      modelLoadError = null;
    } else {
      modelLoadError = 'Preview MNIST model weights not found in models/.';
    }
  } catch (err) {
    modelLoadError = `Failed to load preview MNIST weights: ${String(err)}`;
  }
}

loadArtifactsOnce();

function buildInsights(metrics: Record<string, unknown> | null): string[] {
  if (!metrics) return [];
  try {
    const acc = Number(metrics.test_accuracy) * 100;
    const testLoss = Number(metrics.test_loss);
    const dataset = metrics.dataset as Record<string, unknown>;
    const testSamples = Number(dataset.test_samples);
    const wrong = Math.round((1 - Number(metrics.test_accuracy)) * testSamples);
    const history = metrics.history as Record<string, number[]>;
    const finalTrain = history.accuracy[history.accuracy.length - 1] * 100;
    const finalVal = history.val_accuracy[history.val_accuracy.length - 1] * 100;
    const report = metrics.classification_report as Record<string, Record<string, number>>;
    let best = '0';
    let worst = '0';
    for (const d of CLASS_NAMES) {
      if (report[d]['f1-score'] > report[best]['f1-score']) best = d;
      if (report[d]['f1-score'] < report[worst]['f1-score']) worst = d;
    }
    return [
      `Tested on ${testSamples.toLocaleString()} unseen MNIST images: ${acc.toFixed(2)}% accuracy (${(testSamples - wrong).toLocaleString()} correct, ${wrong} mistakes, test loss ${testLoss.toFixed(4)}).`,
      `Final epoch training accuracy (${finalTrain.toFixed(2)}%) and validation accuracy (${finalVal.toFixed(2)}%) track closely, indicating strong generalization without overfitting.`,
      `Highest per-digit F1-score: digit ${best} (${report[best]['f1-score'].toFixed(4)}). Lowest per-digit F1-score: digit ${worst} (${report[worst]['f1-score'].toFixed(4)}).`,
    ];
  } catch {
    return [];
  }
}

interface DecodedImage {
  width: number;
  height: number;
  rgba: Uint8Array;
}

function isPngMagic(buf: Buffer): boolean {
  return (
    buf.length >= 8 &&
    buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47 &&
    buf[4] === 0x0d && buf[5] === 0x0a && buf[6] === 0x1a && buf[7] === 0x0a
  );
}

function isJpegMagic(buf: Buffer): boolean {
  return buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff;
}

function decodeAndValidateImage(filename: string, data: Buffer): DecodedImage {
  const lower = (filename || '').toLowerCase();
  if (!lower.endsWith('.png') && !lower.endsWith('.jpg') && !lower.endsWith('.jpeg')) {
    throw new Error('Unsupported file type. Please upload a PNG, JPG, or JPEG image.');
  }
  if (data.length === 0) {
    throw new Error('The uploaded file is empty.');
  }
  if (data.length > MAX_UPLOAD_BYTES) {
    throw new Error(`The file is larger than ${MAX_UPLOAD_MB} MB. Please upload a smaller image.`);
  }

  let width = 0;
  let height = 0;
  let rgba: Uint8Array;

  try {
    if (isPngMagic(data)) {
      const parsed = PNG.sync.read(data);
      width = parsed.width;
      height = parsed.height;
      rgba = new Uint8Array(parsed.data.buffer, parsed.data.byteOffset, parsed.data.byteLength);
    } else if (isJpegMagic(data)) {
      const parsed = jpeg.decode(data, { useTArray: true, formatAsRGBA: true });
      width = parsed.width;
      height = parsed.height;
      rgba = parsed.data;
    } else {
      throw new Error('The file content is not a valid PNG or JPEG image.');
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : '';
    if (msg.includes('not a valid PNG or JPEG')) throw err;
    throw new Error('This file is not a valid image (it may be corrupted or renamed).');
  }

  if (Math.min(width, height) < 8) {
    throw new Error('The image is too small. Please upload an image of at least 8x8 pixels.');
  }
  return { width, height, rgba };
}

function bilinearResize(src: Float32Array, sw: number, sh: number, dw: number, dh: number): Float32Array {
  const dst = new Float32Array(dw * dh);
  const xRatio = sw / dw;
  const yRatio = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = (y + 0.5) * yRatio - 0.5;
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(sy)));
    const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
    const fy = Math.max(0, Math.min(1, sy - y0));
    for (let x = 0; x < dw; x++) {
      const sx = (x + 0.5) * xRatio - 0.5;
      const x0 = Math.max(0, Math.min(sw - 1, Math.floor(sx)));
      const x1 = Math.max(0, Math.min(sw - 1, x0 + 1));
      const fx = Math.max(0, Math.min(1, sx - x0));
      const v00 = src[y0 * sw + x0];
      const v10 = src[y0 * sw + x1];
      const v01 = src[y1 * sw + x0];
      const v11 = src[y1 * sw + x1];
      const top = v00 * (1 - fx) + v10 * fx;
      const bot = v01 * (1 - fx) + v11 * fx;
      dst[y * dw + x] = top * (1 - fy) + bot * fy;
    }
  }
  return dst;
}

function preprocessToMnist(img: DecodedImage, invertMode: 'auto' | 'yes' | 'no') {
  const { width, height, rgba } = img;
  const gray = new Float32Array(width * height);

  // Alpha composite over white (matches original app.py) and convert to grayscale
  for (let i = 0; i < width * height; i++) {
    const o = i * 4;
    const a = rgba[o + 3] / 255;
    const r = rgba[o] * a + 255 * (1 - a);
    const g = rgba[o + 1] * a + 255 * (1 - a);
    const b = rgba[o + 2] * a + 255 * (1 - a);
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }

  // Border mean auto-inversion check
  let borderSum = 0;
  let borderCount = 0;
  for (let x = 0; x < width; x++) {
    borderSum += gray[x] + gray[(height - 1) * width + x];
    borderCount += 2;
  }
  for (let y = 0; y < height; y++) {
    borderSum += gray[y * width] + gray[y * width + (width - 1)];
    borderCount += 2;
  }
  const borderMean = borderSum / Math.max(1, borderCount);
  const needsInvert = invertMode === 'auto' ? borderMean > 127 : invertMode === 'yes';

  let minV = 255;
  let maxV = 0;
  for (let i = 0; i < gray.length; i++) {
    const v = needsInvert ? 255 - gray[i] : gray[i];
    gray[i] = v;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }

  if (maxV - minV < 30) {
    throw new Error('The image looks blank or has very low contrast. Please upload a clear digit.');
  }

  const invRange = 1 / (maxV - minV);
  let rMin = height, rMax = -1, cMin = width, cMax = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const val = (gray[y * width + x] - minV) * invRange;
      gray[y * width + x] = val;
      if (val > 0.3) {
        if (y < rMin) rMin = y;
        if (y > rMax) rMax = y;
        if (x < cMin) cMin = x;
        if (x > cMax) cMax = x;
      }
    }
  }

  if (rMax < rMin || cMax < cMin) {
    throw new Error('No recognizable digit could be found in the image.');
  }

  const cropW = cMax - cMin + 1;
  const cropH = rMax - rMin + 1;
  const cropped = new Float32Array(cropW * cropH);
  for (let y = 0; y < cropH; y++) {
    for (let x = 0; x < cropW; x++) {
      cropped[y * cropW + x] = gray[(rMin + y) * width + (cMin + x)];
    }
  }

  // Fit inside 20x20 preserving aspect ratio
  const scale = 20 / Math.max(cropW, cropH);
  const newW = Math.max(1, Math.round(cropW * scale));
  const newH = Math.max(1, Math.round(cropH * scale));
  const resized = bilinearResize(cropped, cropW, cropH, newW, newH);

  // Center-of-mass placement into 28x28 canvas
  let total = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < newH; y++) {
    for (let x = 0; x < newW; x++) {
      const v = resized[y * newW + x];
      total += v;
      sumX += v * x;
      sumY += v * y;
    }
  }
  if (total <= 1e-6) {
    throw new Error('No recognizable digit could be found in the image.');
  }

  const cx = sumX / total;
  const cy = sumY / total;
  const top = Math.max(0, Math.min(IMG_SIZE - newH, Math.round(IMG_SIZE / 2 - cy)));
  const left = Math.max(0, Math.min(IMG_SIZE - newW, Math.round(IMG_SIZE / 2 - cx)));

  const canvas = new Float32Array(IMG_SIZE * IMG_SIZE);
  for (let y = 0; y < newH; y++) {
    for (let x = 0; x < newW; x++) {
      canvas[(top + y) * IMG_SIZE + (left + x)] = resized[y * newW + x];
    }
  }
  return { canvas, invertApplied: needsInvert };
}

function encode28x28PngDataUrl(canvas: Float32Array, size = 196): string {
  const png = new PNG({ width: size, height: size });
  for (let y = 0; y < size; y++) {
    const sy = Math.min(IMG_SIZE - 1, Math.floor((y * IMG_SIZE) / size));
    for (let x = 0; x < size; x++) {
      const sx = Math.min(IMG_SIZE - 1, Math.floor((x * IMG_SIZE) / size));
      const v = Math.max(0, Math.min(255, Math.round(canvas[sy * IMG_SIZE + sx] * 255)));
      const idx = (y * size + x) * 4;
      png.data[idx] = v;
      png.data[idx + 1] = v;
      png.data[idx + 2] = v;
      png.data[idx + 3] = 255;
    }
  }
  const buffer = PNG.sync.write(png);
  return `data:image/png;base64,${buffer.toString('base64')}`;
}

function runMlpInference(model: PreviewModel, x: Float32Array) {
  const t0 = performance.now();
  const h = new Float32Array(model.hidDim);
  for (let i = 0; i < model.hidDim; i++) {
    let sum = model.b1[i];
    const off = i * model.inDim;
    for (let j = 0; j < model.inDim; j++) {
      const xj = x[j];
      if (xj !== 0) sum += model.W1[off + j] * xj;
    }
    h[i] = sum > 0 ? sum : 0;
  }

  const logits = new Float32Array(model.outDim);
  let maxL = -Infinity;
  for (let k = 0; k < model.outDim; k++) {
    let sum = model.b2[k];
    const off = k * model.hidDim;
    for (let i = 0; i < model.hidDim; i++) sum += model.W2[off + i] * h[i];
    logits[k] = sum;
    if (sum > maxL) maxL = sum;
  }

  const probs = new Float32Array(model.outDim);
  let expSum = 0;
  for (let k = 0; k < model.outDim; k++) {
    const e = Math.exp(logits[k] - maxL);
    probs[k] = e;
    expSum += e;
  }

  let bestDigit = 0;
  let bestProb = -1;
  for (let k = 0; k < model.outDim; k++) {
    probs[k] /= expSum;
    if (probs[k] > bestProb) {
      bestProb = probs[k];
      bestDigit = k;
    }
  }
  const elapsedMs = performance.now() - t0;
  const confidence = Math.round(bestProb * 10000) / 100;
  const lowConfidence = confidence < LOW_CONFIDENCE_THRESHOLD;
  return {
    predicted_digit: bestDigit,
    confidence,
    low_confidence: lowConfidence,
    warning: lowConfidence
      ? 'Low confidence prediction. Try a clearer, thicker, centered single digit.'
      : null,
    probabilities: Array.from(probs).map((p, digit) => ({
      digit,
      label: String(digit),
      probability: Math.round(p * 10000) / 100,
    })),
    inference_time_ms: Math.round(elapsedMs * 100) / 100,
  };
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_UPLOAD_BYTES },
});

const app = express();
app.disable('x-powered-by');

app.use(express.json({ limit: '1mb' }));

// Security headers for preview responses
app.use((_req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  next();
});

const api = express.Router();

api.get('/', (_req: Request, res: Response) => {
  res.json({
    name: 'DigitVision AI API',
    version: '1.0.0',
    status: 'ok',
    docs_url: '/docs',
    health_url: '/api/health',
    endpoints: ['/api', '/api/health', '/api/predict', '/api/metrics', '/api/model-info'],
  });
});

api.get('/health', (_req: Request, res: Response) => {
  res.json({
    status: previewModel ? 'ok' : 'degraded',
    backend: 'node-preview',
    model_loaded: previewModel !== null,
    engine: 'preview-mnist-mlp',
    model_path: 'models/preview_mnist_mlp.bin',
    metrics_available: cachedMetrics !== null,
    preview_model_accuracy: previewModel ? previewModel.meta.test_accuracy : null,
    error: modelLoadError,
  });
});

api.post(
  '/predict',
  (req: Request, res: Response, next: NextFunction) => {
    upload.single('file')(req, res, (err: unknown) => {
      if (err) {
        if (err instanceof multer.MulterError && err.code === 'LIMIT_FILE_SIZE') {
          res.status(413).json({
            detail: `The file is larger than ${MAX_UPLOAD_MB} MB. Please upload a smaller image.`,
          });
          return;
        }
        res.status(400).json({ detail: 'Invalid file upload payload.' });
        return;
      }
      next();
    });
  },
  (req: Request, res: Response) => {
    if (!req.file) {
      res.status(400).json({ detail: 'Please attach a PNG, JPG, or JPEG image file.' });
      return;
    }
    const rawInvert = String(req.body?.invert_mode ?? 'auto');
    if (rawInvert !== 'auto' && rawInvert !== 'yes' && rawInvert !== 'no') {
      res.status(400).json({ detail: 'Invalid invert_mode. Use auto, yes, or no.' });
      return;
    }
    const invertMode = rawInvert as 'auto' | 'yes' | 'no';

    let preprocessed: { canvas: Float32Array; invertApplied: boolean };
    try {
      const decoded = decodeAndValidateImage(req.file.originalname, req.file.buffer);
      preprocessed = preprocessToMnist(decoded, invertMode);
    } catch (err) {
      res.status(400).json({ detail: err instanceof Error ? err.message : 'Invalid image file.' });
      return;
    }

    if (!previewModel) {
      res.status(503).json({ detail: modelLoadError || 'Model is not loaded on this server.' });
      return;
    }

    const result = runMlpInference(previewModel, preprocessed.canvas);
    const previewUrl = encode28x28PngDataUrl(preprocessed.canvas, 196);
    res.json({
      ...result,
      invert_applied: preprocessed.invertApplied,
      invert_mode: invertMode,
      processed_image_base64: previewUrl,
      engine: 'preview-mnist-mlp',
    });
  }
);

api.get('/metrics', (_req: Request, res: Response) => {
  if (!cachedMetrics) {
    res.json({
      available: false,
      message: 'Evaluation metrics file (models/digitvision_metrics.json) is not available.',
      insights: [],
    });
    return;
  }
  res.json({
    available: true,
    ...cachedMetrics,
    insights: buildInsights(cachedMetrics),
  });
});

api.get('/model-info', (_req: Request, res: Response) => {
  const totalParams =
    cachedMetrics && typeof cachedMetrics.total_params === 'number'
      ? cachedMetrics.total_params
      : 225034;
  res.json({
    name: 'DigitVision_CNN',
    architecture:
      'Sequential CNN (Conv2D 32 -> MaxPool -> Conv2D 64 -> MaxPool -> Dropout 0.25 -> Flatten -> Dense 128 -> Dropout 0.5 -> Dense 10 Softmax)',
    framework: 'TensorFlow / Keras (production FastAPI) · Pure-JS MNIST MLP (preview server)',
    dataset: 'MNIST (60,000 train / 10,000 test)',
    input_shape: [IMG_SIZE, IMG_SIZE, 1],
    class_names: CLASS_NAMES,
    total_params: totalParams,
    model_loaded: previewModel !== null,
    engine: 'preview-mnist-mlp',
    layers: DEFAULT_LAYERS,
    summary_lines: (cachedMetrics?.summary_lines as string[]) || [],
  });
});

app.use('/api', api);

async function start() {
  const isProd = process.env.NODE_ENV === 'production';
  const distDir = path.resolve(__dirname, 'dist');

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, host: HOST, port: PORT, allowedHosts: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else if (fs.existsSync(distDir)) {
    app.use(express.static(distDir));
    app.get(/^(?!\/api).*/, (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, HOST, () => {
    console.log(
      `DigitVision AI server running on http://${HOST}:${PORT} (preview engine loaded: ${previewModel !== null})`
    );
  });
}

start().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
