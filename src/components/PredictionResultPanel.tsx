import { useState } from 'react';
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp } from 'lucide-react';
import type { PredictionResponse } from '../types';
import { ProbabilityBarChart } from './Charts';

interface Props {
  result: PredictionResponse | null;
  loading: boolean;
  actualLabel?: number;
  emptyText: string;
}

export function PredictionResultPanel({ result, loading, actualLabel, emptyText }: Props) {
  const [showTable, setShowTable] = useState(false);

  if (loading) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
        <div className="h-5 w-32 bg-slate-200 rounded animate-pulse" />
        <div className="flex flex-col items-center py-6 space-y-4">
          <div className="w-28 h-28 rounded-full bg-slate-200 animate-pulse" />
          <div className="h-4 w-48 bg-slate-200 rounded animate-pulse" />
          <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden" />
        </div>
        <div className="h-44 bg-slate-100 rounded-lg animate-pulse" />
      </div>
    );
  }

  if (!result) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-8 flex flex-col items-center justify-center text-center min-h-[360px]">
        <div className="w-16 h-16 rounded-full bg-slate-100 border border-slate-200 flex items-center justify-center text-2xl font-mono font-semibold text-slate-400 mb-4">
          ?
        </div>
        <h3 className="text-base font-semibold text-slate-900 mb-1.5">No prediction yet</h3>
        <p className="text-sm text-slate-600 max-w-xs">{emptyText}</p>
      </div>
    );
  }

  const isMatch = typeof actualLabel === 'number' ? result.predicted_digit === actualLabel : null;

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="flex items-center justify-between gap-4 mb-5">
          <h3 className="text-base font-semibold text-slate-900">Prediction Result</h3>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            {result.inference_time_ms.toFixed(2)} ms · {result.invert_applied ? 'Inverted' : 'Original polarity'}
          </span>
        </div>

        <div className="flex flex-col sm:flex-row items-center gap-6">
          <div className="w-28 h-28 rounded-2xl bg-indigo-700 text-white flex items-center justify-center font-mono text-6xl font-bold shrink-0">
            {result.predicted_digit}
          </div>
          <div className="flex-1 w-full text-center sm:text-left">
            <p className="text-sm text-slate-500">Predicted digit</p>
            <div className="flex items-baseline justify-center sm:justify-start gap-3 mt-1">
              <span className="text-3xl font-bold text-slate-900 tabular-nums font-mono">
                {result.confidence.toFixed(2)}%
              </span>
              <span className="text-sm text-slate-600">confidence</span>
            </div>
            <div
              className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden mt-3"
              role="progressbar"
              aria-valuenow={Math.round(result.confidence)}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                className="h-full bg-indigo-700 transition-all duration-300"
                style={{ width: `${Math.max(2, Math.min(100, result.confidence))}%` }}
              />
            </div>

            {isMatch !== null && (
              <p
                className={`mt-3 text-sm font-medium inline-flex items-center gap-1.5 ${
                  isMatch ? 'text-emerald-700' : 'text-red-700'
                }`}
              >
                {isMatch ? (
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                ) : (
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                )}
                {isMatch
                  ? `Matches actual MNIST label (${actualLabel}).`
                  : `Actual MNIST label was ${actualLabel}.`}
              </p>
            )}
          </div>
        </div>

        {result.low_confidence && result.warning && (
          <div className="mt-5 p-3.5 rounded-lg bg-amber-50 border border-amber-200 text-amber-900 text-sm flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0 text-amber-700" />
            <span>{result.warning}</span>
          </div>
        )}
      </div>

      <div className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="flex items-center justify-between gap-4 mb-4">
          <h3 className="text-base font-semibold text-slate-900">Probability Distribution (0–9)</h3>
          <button
            type="button"
            onClick={() => setShowTable((prev) => !prev)}
            className="inline-flex items-center gap-1 text-xs font-medium text-indigo-700 hover:text-indigo-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            {showTable ? 'Hide table' : 'Exact values'}
            {showTable ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>

        <ProbabilityBarChart
          probabilities={result.probabilities}
          predictedDigit={result.predicted_digit}
        />

        {showTable && (
          <div className="mt-4 pt-4 border-t border-slate-200 overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-xs text-slate-500 border-b border-slate-200">
                  <th className="py-2 font-medium">Digit</th>
                  <th className="py-2 text-right font-medium">Probability (%)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {result.probabilities.map((p) => (
                  <tr
                    key={p.digit}
                    className={p.digit === result.predicted_digit ? 'bg-indigo-50/70 font-semibold text-slate-900' : 'text-slate-700'}
                  >
                    <td className="py-1.5 font-mono">{p.digit}</td>
                    <td className="py-1.5 text-right font-mono tabular-nums">
                      {p.probability.toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-col sm:flex-row items-center gap-5">
        <div className="w-28 h-28 rounded-lg overflow-hidden border border-slate-200 bg-black shrink-0">
          <img
            src={result.processed_image_base64}
            alt="Preprocessed 28x28 grayscale input sent to the model"
            referrerPolicy="no-referrer"
            className="w-full h-full object-contain [image-rendering:pixelated]"
          />
        </div>
        <div className="text-center sm:text-left">
          <h3 className="text-sm font-semibold text-slate-900">What the model saw</h3>
          <p className="text-sm text-slate-600 mt-1 leading-relaxed">
            Your input was converted to grayscale, normalized, cropped around the digit, scaled inside 20×20, and centered by mass on a 28×28 black canvas to match MNIST.
          </p>
        </div>
      </div>
    </div>
  );
}
