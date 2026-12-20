import type {
  HealthResponse,
  InvertMode,
  MetricsResponse,
  MnistDemoDataset,
  ModelInfoResponse,
  PredictionResponse,
} from '../types';

// In production on Vercel, set VITE_API_URL to your Render FastAPI URL (no trailing slash).
// In local/AI Studio preview, defaults to same-origin '/api' served by Express.
const rawBase = (import.meta.env.VITE_API_URL as string | undefined)?.trim() || '';
export const API_BASE_URL = rawBase ? rawBase.replace(/\/+$/, '') : '/api';
export const IS_EXTERNAL_API = Boolean(rawBase);

export const MAX_UPLOAD_MB = 5;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
export const ALLOWED_EXTENSIONS = ['.png', '.jpg', '.jpeg'];

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (body && typeof body.detail === 'string') return body.detail;
    if (body && typeof body.message === 'string') return body.message;
  } catch {
    // Fallback to HTTP status message
  }
  return `Request failed with status ${response.status}.`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const res = await fetch(`${API_BASE_URL}/metrics`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const res = await fetch(`${API_BASE_URL}/model-info`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function predictDigitImage(
  file: Blob,
  filename: string,
  invertMode: InvertMode
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append('file', file, filename);
  form.append('invert_mode', invertMode);

  const res = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export function validateClientImageFile(file: File): string | null {
  const lower = file.name.toLowerCase();
  if (!ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    return 'Unsupported file type. Please upload a PNG, JPG, or JPEG image.';
  }
  if (file.size === 0) {
    return 'The selected file is empty.';
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `The file is larger than ${MAX_UPLOAD_MB} MB. Please upload a smaller image.`;
  }
  return null;
}

let cachedDemoDataset: Promise<MnistDemoDataset> | null = null;
let decodedDemoBytes: Uint8Array | null = null;

export function loadMnistDemoSamples(): Promise<MnistDemoDataset> {
  if (!cachedDemoDataset) {
    cachedDemoDataset = fetch('/mnist_demo_samples.json').then((res) => {
      if (!res.ok) throw new Error('Could not load MNIST demo samples.');
      return res.json() as Promise<MnistDemoDataset>;
    });
  }
  return cachedDemoDataset;
}

export function decodeBase64Bytes(base64: string): Uint8Array {
  if (decodedDemoBytes) return decodedDemoBytes;
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  decodedDemoBytes = bytes;
  return bytes;
}

export function mnistSampleToDataUrl(bytes: Uint8Array, index: number, size = 28): string {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  const imgData = ctx.createImageData(size, size);
  const offset = index * size * size;
  for (let i = 0; i < size * size; i++) {
    const v = bytes[offset + i];
    const p = i * 4;
    imgData.data[p] = v;
    imgData.data[p + 1] = v;
    imgData.data[p + 2] = v;
    imgData.data[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL('image/png');
}

export async function mnistSampleToPngBlob(
  bytes: Uint8Array,
  index: number,
  size = 28
): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context unavailable.');
  const imgData = ctx.createImageData(size, size);
  const offset = index * size * size;
  for (let i = 0; i < size * size; i++) {
    const v = bytes[offset + i];
    const p = i * 4;
    imgData.data[p] = v;
    imgData.data[p + 1] = v;
    imgData.data[p + 2] = v;
    imgData.data[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('Could not encode sample image.'));
    }, 'image/png');
  });
}
