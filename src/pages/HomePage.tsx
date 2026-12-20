import { useEffect, useState } from 'react';
import { ArrowRight, PenTool, Upload } from 'lucide-react';
import type { MetricsResponse, PageId, PendingSample } from '../types';
import {
  decodeBase64Bytes,
  loadMnistDemoSamples,
  mnistSampleToDataUrl,
  mnistSampleToPngBlob,
} from '../lib/api';

interface HomePageProps {
  metrics: MetricsResponse | null;
  onNavigate: (page: PageId) => void;
  onLoadSample: (sample: PendingSample) => void;
}

interface ThumbItem {
  index: number;
  label: number;
  url: string;
}

export function HomePage({ metrics, onNavigate, onLoadSample }: HomePageProps) {
  const [thumbs, setThumbs] = useState<ThumbItem[]>([]);

  useEffect(() => {
    let active = true;
    loadMnistDemoSamples()
      .then((data) => {
        if (!active) return;
        const bytes = decodeBase64Bytes(data.pixelsBase64);
        const picks: ThumbItem[] = [];
        for (let digit = 0; digit < 10; digit++) {
          const idx = data.labels.findIndex((l) => l === digit);
          if (idx >= 0) {
            picks.push({
              index: idx,
              label: digit,
              url: mnistSampleToDataUrl(bytes, idx, data.size),
            });
          }
        }
        setThumbs(picks);
      })
      .catch(() => {
        // Leave thumbs empty if sample dataset fails to load
      });
    return () => {
      active = false;
    };
  }, []);

  const handleThumbClick = async (thumb: ThumbItem) => {
    try {
      const data = await loadMnistDemoSamples();
      const bytes = decodeBase64Bytes(data.pixelsBase64);
      const blob = await mnistSampleToPngBlob(bytes, thumb.index, data.size);
      onLoadSample({
        blob,
        filename: `mnist_sample_${thumb.label}.png`,
        actualLabel: thumb.label,
      });
      onNavigate('recognize');
    } catch {
      onNavigate('recognize');
    }
  };

  const accuracyText =
    metrics?.available && typeof metrics.test_accuracy === 'number'
      ? `${(metrics.test_accuracy * 100).toFixed(2)}%`
      : '—';
  const lossText =
    metrics?.available && typeof metrics.test_loss === 'number'
      ? metrics.test_loss.toFixed(4)
      : '—';
  const paramsText =
    metrics?.available && typeof metrics.total_params === 'number'
      ? metrics.total_params.toLocaleString()
      : '225,034';
  const testCountText =
    metrics?.available && metrics.dataset?.test_samples
      ? metrics.dataset.test_samples.toLocaleString()
      : '10,000';

  return (
    <div className="space-y-16">
      <section className="grid lg:grid-cols-12 gap-10 items-center pt-4">
        <div className="lg:col-span-7 space-y-6">
          <p className="text-sm font-medium text-indigo-700">
            Minor Project 7 · Vedant Vijay · MNIST Dataset
          </p>
          <h1 className="text-4xl sm:text-5xl font-bold tracking-tight text-slate-900 leading-[1.12]">
            Handwritten digit recognition powered by a Convolutional Neural Network.
          </h1>
          <p className="text-base sm:text-lg text-slate-600 max-w-2xl leading-relaxed">
            Upload a photo of a handwritten digit or draw one directly on the canvas. DigitVision AI preprocesses it into the 28×28 MNIST format and returns the predicted digit alongside probabilities for every class from 0 to 9.
          </p>
          <div className="flex flex-wrap items-center gap-4 pt-2">
            <button
              type="button"
              onClick={() => onNavigate('recognize')}
              className="inline-flex items-center gap-2 px-5 py-3 text-sm font-semibold text-white bg-indigo-700 rounded-lg hover:bg-indigo-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Upload className="w-4 h-4" />
              Try Digit Recognition
            </button>
            <button
              type="button"
              onClick={() => onNavigate('draw')}
              className="inline-flex items-center gap-2 px-5 py-3 text-sm font-semibold text-slate-800 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <PenTool className="w-4 h-4" />
              Draw a Digit
            </button>
          </div>
        </div>

        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-2xl p-6">
          <div className="flex items-center justify-between gap-2 mb-4">
            <h2 className="text-sm font-semibold text-slate-900">Real MNIST test samples</h2>
            <span className="text-xs text-slate-500">Click any digit to test</span>
          </div>
          {thumbs.length > 0 ? (
            <div className="grid grid-cols-5 gap-2.5">
              {thumbs.map((t) => (
                <button
                  type="button"
                  key={t.index}
                  onClick={() => handleThumbClick(t)}
                  className="group flex flex-col items-center p-1.5 rounded-lg border border-slate-200 hover:border-indigo-600 transition-colors cursor-pointer bg-slate-50"
                  title={`Test real MNIST digit ${t.label}`}
                >
                  <img
                    src={t.url}
                    alt={`MNIST sample digit ${t.label}`}
                    referrerPolicy="no-referrer"
                    className="w-full aspect-square rounded bg-black [image-rendering:pixelated]"
                  />
                  <span className="text-[11px] font-mono text-slate-600 group-hover:text-indigo-700 mt-1">
                    {t.label}
                  </span>
                </button>
              ))}
            </div>
          ) : (
            <div className="grid grid-cols-5 gap-2.5">
              {Array.from({ length: 10 }, (_, i) => (
                <div key={i} className="aspect-square rounded-lg bg-slate-100 animate-pulse" />
              ))}
            </div>
          )}
          <div className="mt-4 pt-4 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
            <span>28×28 grayscale · white on black</span>
            <button
              type="button"
              onClick={() => onNavigate('performance')}
              className="inline-flex items-center gap-1 font-medium text-indigo-700 hover:text-indigo-900 cursor-pointer"
            >
              View metrics
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </section>

      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Test accuracy (Keras CNN)</p>
          <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {accuracyText}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Test loss</p>
          <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {lossText}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Trainable parameters</p>
          <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {paramsText}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Unseen test images</p>
          <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {testCountText}
          </p>
        </div>
      </section>

      <section className="space-y-6">
        <div className="max-w-2xl">
          <h2 className="text-2xl font-bold text-slate-900">How the pipeline works</h2>
          <p className="text-sm text-slate-600 mt-1.5">
            Every image uploaded or drawn passes through the exact preprocessing pipeline defined in the original project before classification.
          </p>
        </div>
        <div className="grid md:grid-cols-3 gap-6">
          <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-2">
            <p className="text-sm font-mono font-semibold text-indigo-700">01</p>
            <h3 className="text-base font-semibold text-slate-900">Input Validation</h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Accepts PNG, JPG, or JPEG uploads up to 5 MB. Verifies image header integrity, minimum 8×8 dimensions, and rejects blank or low-contrast frames.
            </p>
          </div>
          <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-2">
            <p className="text-sm font-mono font-semibold text-indigo-700">02</p>
            <h3 className="text-base font-semibold text-slate-900">MNIST 28×28 Normalization</h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Converts to grayscale, detects background polarity from image borders, crops tightly to the digit, scales to fit 20×20, and centers by mass in 28×28.
            </p>
          </div>
          <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-2">
            <p className="text-sm font-mono font-semibold text-indigo-700">03</p>
            <h3 className="text-base font-semibold text-slate-900">Softmax Classification</h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Passes the normalized tensor through two convolution-pooling blocks and dense layers to output calibrated probabilities across all ten digit classes.
            </p>
          </div>
        </div>
      </section>

      <section className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-6">
          <div>
            <h2 className="text-xl font-bold text-slate-900">Technology Stack</h2>
            <p className="text-sm text-slate-600 mt-1">
              Separated into a Vercel-ready React frontend and a Render-ready FastAPI TensorFlow backend.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('about')}
            className="text-sm font-medium text-indigo-700 hover:text-indigo-900 inline-flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
          >
            About the project
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <tbody className="divide-y divide-slate-200">
              <tr>
                <td className="py-3 font-medium text-slate-900 w-44">Machine Learning</td>
                <td className="py-3 text-slate-600">TensorFlow / Keras · NumPy · Scikit-learn · MNIST Dataset</td>
              </tr>
              <tr>
                <td className="py-3 font-medium text-slate-900">Production API</td>
                <td className="py-3 text-slate-600">Python 3.11 · FastAPI · Uvicorn · Pydantic · Pillow (Render)</td>
              </tr>
              <tr>
                <td className="py-3 font-medium text-slate-900">Web Frontend</td>
                <td className="py-3 text-slate-600">React · TypeScript · Vite · Tailwind CSS (Vercel)</td>
              </tr>
              <tr>
                <td className="py-3 font-medium text-slate-900">Original Project</td>
                <td className="py-3 text-slate-600">Matplotlib · Seaborn · Streamlit · Minor Project 7 Report PDF</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
