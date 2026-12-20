import { useEffect, useState } from 'react';
import { CheckCircle2, ExternalLink, FileText, RefreshCw, AlertTriangle } from 'lucide-react';
import type { HealthResponse } from '../types';
import { API_BASE_URL, IS_EXTERNAL_API, fetchHealth } from '../lib/api';

const GITHUB_REPO = 'https://github.com/Vedantvijayvargiya-06/Unlox_minor.project_7-DigitVisionAI-';

export function AboutPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const checkBackend = async () => {
    setChecking(true);
    setError(null);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setError(err instanceof Error ? err.message : 'Unable to reach backend /health endpoint.');
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    checkBackend();
  }, []);

  return (
    <div className="space-y-8 max-w-4xl">
      <div>
        <h1 className="text-3xl font-bold tracking-tight text-slate-900">About DigitVision AI</h1>
        <p className="text-sm sm:text-base text-slate-600 mt-2 leading-relaxed">
          Individual Minor Project 7 exploring end-to-end Convolutional Neural Network image classification and production web deployment.
        </p>
      </div>

      <section className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8">
        <dl className="grid sm:grid-cols-2 gap-x-8 gap-y-5 text-sm">
          <div className="border-b border-slate-100 pb-3">
            <dt className="text-slate-500 text-xs">Project name</dt>
            <dd className="font-semibold text-slate-900 mt-0.5">DigitVision AI</dd>
          </div>
          <div className="border-b border-slate-100 pb-3">
            <dt className="text-slate-500 text-xs">Student / Author</dt>
            <dd className="font-semibold text-slate-900 mt-0.5">Vedant Vijay</dd>
          </div>
          <div className="border-b border-slate-100 pb-3">
            <dt className="text-slate-500 text-xs">Project type</dt>
            <dd className="font-medium text-slate-900 mt-0.5">Individual Minor Project 7</dd>
          </div>
          <div className="border-b border-slate-100 pb-3">
            <dt className="text-slate-500 text-xs">Dataset</dt>
            <dd className="font-medium text-slate-900 mt-0.5">MNIST handwritten digits (0–9)</dd>
          </div>
          <div>
            <dt className="text-slate-500 text-xs">Production stack</dt>
            <dd className="font-medium text-slate-900 mt-0.5">
              React + Vite + Tailwind CSS (Vercel) · Python 3.11 + FastAPI + TensorFlow/Keras (Render)
            </dd>
          </div>
          <div>
            <dt className="text-slate-500 text-xs">Source links</dt>
            <dd className="flex flex-wrap items-center gap-4 mt-1">
              <a
                href={GITHUB_REPO}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-indigo-700 hover:text-indigo-900 font-medium"
              >
                GitHub repository
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
              <a
                href="/VedantVijay_CNN_Streamlit_Report.pdf"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-indigo-700 hover:text-indigo-900 font-medium"
              >
                Project report PDF
                <FileText className="w-3.5 h-3.5" />
              </a>
            </dd>
          </div>
        </dl>
      </section>

      <section className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Backend Connection</h2>
            <p className="text-xs font-mono text-slate-500 mt-0.5">
              Target API: {API_BASE_URL} {IS_EXTERNAL_API ? '(VITE_API_URL)' : '(same-origin preview server)'}
            </p>
          </div>
          <button
            type="button"
            onClick={checkBackend}
            disabled={checking}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 whitespace-nowrap shrink-0 cursor-pointer self-start sm:self-auto"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${checking ? 'animate-spin' : ''}`} />
            Check health
          </button>
        </div>

        {error ? (
          <div className="p-3.5 rounded-lg bg-red-50 border border-red-200 text-red-800 text-sm flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0 text-red-600" />
            <span>{error}</span>
          </div>
        ) : health ? (
          <div className="p-4 rounded-lg bg-slate-50 border border-slate-200 space-y-2 text-sm">
            <div className="flex items-center gap-2 font-medium text-slate-900">
              {health.model_loaded ? (
                <CheckCircle2 className="w-4 h-4 text-emerald-700 shrink-0" />
              ) : (
                <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0" />
              )}
              <span>
                {health.model_loaded
                  ? 'Backend connected and model loaded'
                  : 'Backend reachable, model artifact not loaded'}
              </span>
            </div>
            <p className="text-xs text-slate-600 font-mono">
              engine={health.engine} · backend={health.backend} · status={health.status}
              {typeof health.preview_model_accuracy === 'number'
                ? ` · preview_test_acc=${(health.preview_model_accuracy * 100).toFixed(2)}%`
                : ''}
            </p>
            {health.engine === 'preview-mnist-mlp' && (
              <p className="text-xs text-slate-600 leading-relaxed pt-1">
                This live preview runs a pure-JS neural network trained on the 60,000 MNIST training images (98.06% measured accuracy on the 10,000 test images) because Python/TensorFlow is unavailable inside the browser-preview container. Deploy the <code className="font-mono text-slate-800">backend/</code> directory to Render and set <code className="font-mono text-slate-800">VITE_API_URL</code> on Vercel to run the Keras <code className="font-mono text-slate-800">DigitVision_CNN</code> model.
              </p>
            )}
          </div>
        ) : null}
      </section>

      <section className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 space-y-3">
        <h2 className="text-base font-semibold text-slate-900">Deployment Architecture</h2>
        <p className="text-sm text-slate-600 leading-relaxed">
          In production, the static React application is served from Vercel and sends multipart image requests over HTTPS to the FastAPI backend hosted on Render, which loads <code className="font-mono text-slate-800">models/digitvision_cnn.keras</code> once on startup. Full step-by-step instructions live in <code className="font-mono text-slate-800">DEPLOYMENT.md</code>.
        </p>
      </section>
    </div>
  );
}
