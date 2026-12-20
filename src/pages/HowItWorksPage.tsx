import { useEffect, useState } from 'react';
import type { ModelInfoResponse } from '../types';
import { fetchModelInfo } from '../lib/api';

const PREPROCESSING_STEPS = [
  {
    step: '01',
    title: 'Validation & Decoding',
    detail:
      'Rejects empty files, non-PNG/JPEG formats, payloads above 5 MB, corrupted binaries, and images smaller than 8×8 pixels.',
  },
  {
    step: '02',
    title: 'Grayscale & Alpha Compositing',
    detail:
      'Transparent images are flattened over a white background before converting to single-channel 8-bit grayscale luminance.',
  },
  {
    step: '03',
    title: 'Polarity Auto-Detection',
    detail:
      'MNIST digits are white ink on black backgrounds. Border pixels are averaged: if brighter than 127, pixel intensities are inverted automatically.',
  },
  {
    step: '04',
    title: 'Contrast Normalization & Cropping',
    detail:
      'Blank or flat-contrast frames are rejected (range < 30). Intensities are scaled to 0–1 and cropped tightly around pixels above 0.3.',
  },
  {
    step: '05',
    title: 'Aspect-Preserving Resize',
    detail:
      'The cropped digit is scaled so its longer side equals 20 pixels while preserving the handwritten aspect ratio.',
  },
  {
    step: '06',
    title: 'Center-of-Mass Placement',
    detail:
      'The 20×20 digit is placed onto a 28×28 zero-filled canvas so its pixel center of mass aligns with coordinate (14, 14).',
  },
];

export function HowItWorksPage() {
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);

  useEffect(() => {
    fetchModelInfo()
      .then(setModelInfo)
      .catch(() => setModelInfo(null));
  }, []);

  const layers = modelInfo?.layers ?? [];

  return (
    <div className="space-y-10 max-w-4xl">
      <div>
        <h1 className="text-3xl font-bold tracking-tight text-slate-900">How It Works</h1>
        <p className="text-sm sm:text-base text-slate-600 mt-2 leading-relaxed">
          DigitVision AI reproduces the complete deep learning workflow from Minor Project 7—from raw pixels in the MNIST dataset to a normalized softmax probability distribution.
        </p>
      </div>

      <section className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 space-y-3">
        <h2 className="text-xl font-bold text-slate-900">The MNIST Dataset</h2>
        <p className="text-sm text-slate-700 leading-relaxed">
          MNIST is a benchmark collection of 70,000 grayscale handwritten digits (0 through 9). Each image measures 28×28 pixels with intensities from 0 (black background) to 255 (white foreground stroke).
        </p>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-3">
          <div>
            <p className="text-xs text-slate-500">Training images</p>
            <p className="text-lg font-mono font-bold tabular-nums text-slate-900">60,000</p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Validation split</p>
            <p className="text-lg font-mono font-bold tabular-nums text-slate-900">6,000 (10%)</p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Test images</p>
            <p className="text-lg font-mono font-bold tabular-nums text-slate-900">10,000</p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Classes</p>
            <p className="text-lg font-mono font-bold tabular-nums text-slate-900">10 (0–9)</p>
          </div>
        </div>
      </section>

      <section className="space-y-4">
        <h2 className="text-xl font-bold text-slate-900">Image Preprocessing Pipeline</h2>
        <div className="grid sm:grid-cols-2 gap-4">
          {PREPROCESSING_STEPS.map((item) => (
            <div key={item.step} className="bg-white border border-slate-200 rounded-xl p-5 space-y-1.5">
              <p className="text-xs font-mono font-semibold text-indigo-700">{item.step}</p>
              <h3 className="text-sm font-semibold text-slate-900">{item.title}</h3>
              <p className="text-sm text-slate-600 leading-relaxed">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 space-y-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">CNN Architecture (DigitVision_CNN)</h2>
          <p className="text-sm text-slate-600 mt-1">
            Two convolutional + max-pooling blocks extract spatial strokes and curves before dense layers combine them into 10 class logits. Dropout layers reduce overfitting during training.
          </p>
        </div>
        {layers.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-xs text-slate-500 border-b border-slate-200">
                  <th className="py-2 text-left font-medium">Layer</th>
                  <th className="py-2 text-left font-medium">Type</th>
                  <th className="py-2 text-left font-medium">Output Shape</th>
                  <th className="py-2 text-right font-medium">Parameters</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {layers.map((layer) => (
                  <tr key={layer.name} className="hover:bg-slate-50">
                    <td className="py-2 font-mono text-slate-900">{layer.name}</td>
                    <td className="py-2 text-slate-700">{layer.type}</td>
                    <td className="py-2 font-mono text-slate-600">{layer.output_shape}</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                      {layer.params.toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
              <tfoot>
                <tr className="border-t border-slate-200 font-semibold text-slate-900">
                  <td className="py-2.5" colSpan={3}>
                    Total trainable parameters
                  </td>
                  <td className="py-2.5 text-right font-mono tabular-nums">
                    {(modelInfo?.total_params ?? 225034).toLocaleString()}
                  </td>
                </tr>
              </tfoot>
            </table>
          </div>
        ) : (
          <p className="text-sm text-slate-500">Layer information is loading from /model-info…</p>
        )}
      </section>

      <section className="grid sm:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-2">
          <h2 className="text-base font-semibold text-slate-900">Training Configuration</h2>
          <dl className="text-sm space-y-2 pt-1">
            <div className="flex justify-between gap-4 border-b border-slate-100 pb-1.5">
              <dt className="text-slate-500">Optimizer</dt>
              <dd className="font-mono text-slate-900">Adam</dd>
            </div>
            <div className="flex justify-between gap-4 border-b border-slate-100 pb-1.5">
              <dt className="text-slate-500">Loss function</dt>
              <dd className="font-mono text-slate-900">categorical_crossentropy</dd>
            </div>
            <div className="flex justify-between gap-4 border-b border-slate-100 pb-1.5">
              <dt className="text-slate-500">Epochs / batch size</dt>
              <dd className="font-mono tabular-nums text-slate-900">8 / 128</dd>
            </div>
            <div className="flex justify-between gap-4">
              <dt className="text-slate-500">Random seed</dt>
              <dd className="font-mono tabular-nums text-slate-900">42</dd>
            </div>
          </dl>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-2">
          <h2 className="text-base font-semibold text-slate-900">Predictions & Confidence</h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            The final Dense(10) layer uses softmax activation so all 10 probabilities sum to 100%. The digit with the highest probability becomes the prediction.
          </p>
          <p className="text-sm text-slate-600 leading-relaxed">
            Any prediction under 60% triggers a warning to write a clearer, thicker digit. Note that softmax confidence reflects relative logit strength—not a mathematical guarantee—so ambiguous shapes can still produce high scores.
          </p>
        </div>
      </section>
    </div>
  );
}
