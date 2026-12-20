import { useEffect, useState } from 'react';
import { AlertCircle, ChevronDown, ChevronUp, RefreshCw } from 'lucide-react';
import type { ClassificationClassRow, MetricsResponse, ModelInfoResponse } from '../types';
import { fetchMetrics, fetchModelInfo } from '../lib/api';
import { ConfusionMatrixGrid, TrainingCurveChart } from '../components/Charts';

const CLASS_NAMES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];

export function PerformancePage() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showSummary, setShowSummary] = useState(false);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [m, info] = await Promise.all([fetchMetrics(), fetchModelInfo()]);
      setMetrics(m);
      setModelInfo(info);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load evaluation metrics.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-9 w-64 bg-slate-200 rounded animate-pulse" />
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="h-24 bg-white border border-slate-200 rounded-xl animate-pulse" />
          ))}
        </div>
        <div className="grid lg:grid-cols-2 gap-6">
          <div className="h-72 bg-white border border-slate-200 rounded-xl animate-pulse" />
          <div className="h-72 bg-white border border-slate-200 rounded-xl animate-pulse" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="bg-white border border-red-200 rounded-xl p-8 text-center space-y-4">
        <AlertCircle className="w-8 h-8 text-red-600 mx-auto" />
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Unable to load metrics</h2>
          <p className="text-sm text-slate-600 mt-1">{error}</p>
        </div>
        <button
          type="button"
          onClick={loadData}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-indigo-700 rounded-lg hover:bg-indigo-800 cursor-pointer"
        >
          <RefreshCw className="w-4 h-4" />
          Retry
        </button>
      </div>
    );
  }

  if (!metrics || !metrics.available) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-8 text-center space-y-3">
        <h2 className="text-lg font-semibold text-slate-900">Metrics unavailable</h2>
        <p className="text-sm text-slate-600 max-w-md mx-auto">
          {metrics?.message ||
            'No saved evaluation metrics were returned by the backend. Train the model with backend/train.py to generate models/digitvision_metrics.json.'}
        </p>
      </div>
    );
  }

  const report = metrics.classification_report as Record<string, ClassificationClassRow> | undefined;
  const summaryLines = metrics.summary_lines || modelInfo?.summary_lines || [];

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">Model Performance</h1>
          <p className="text-sm text-slate-600 mt-1.5">
            {metrics.source || 'Measured evaluation metrics returned from /metrics.'}
          </p>
        </div>
        <button
          type="button"
          onClick={loadData}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 whitespace-nowrap shrink-0 cursor-pointer self-start sm:self-auto"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh
        </button>
      </div>

      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Test accuracy</p>
          <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {typeof metrics.test_accuracy === 'number'
              ? `${(metrics.test_accuracy * 100).toFixed(2)}%`
              : '—'}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Test loss</p>
          <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {typeof metrics.test_loss === 'number' ? metrics.test_loss.toFixed(4) : '—'}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Trainable parameters</p>
          <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {typeof metrics.total_params === 'number' ? metrics.total_params.toLocaleString() : '—'}
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Epochs / Batch size</p>
          <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {metrics.epochs ?? '—'} / {metrics.batch_size ?? '—'}
          </p>
        </div>
      </section>

      {metrics.history && (
        <section className="grid lg:grid-cols-2 gap-6">
          <div className="bg-white border border-slate-200 rounded-xl p-6">
            <h2 className="text-base font-semibold text-slate-900 mb-3">
              Accuracy during training
            </h2>
            <TrainingCurveChart
              trainValues={metrics.history.accuracy}
              valValues={metrics.history.val_accuracy}
              label="accuracy"
              isPercent
            />
          </div>
          <div className="bg-white border border-slate-200 rounded-xl p-6">
            <h2 className="text-base font-semibold text-slate-900 mb-3">Loss during training</h2>
            <TrainingCurveChart
              trainValues={metrics.history.loss}
              valValues={metrics.history.val_loss}
              label="loss"
            />
          </div>
        </section>
      )}

      <section className="grid lg:grid-cols-2 gap-6 items-start">
        {metrics.confusion_matrix && (
          <div className="bg-white border border-slate-200 rounded-xl p-6">
            <h2 className="text-base font-semibold text-slate-900 mb-3">
              Confusion Matrix (10,000 test images)
            </h2>
            <ConfusionMatrixGrid matrix={metrics.confusion_matrix} />
          </div>
        )}

        {report && (
          <div className="bg-white border border-slate-200 rounded-xl p-6">
            <h2 className="text-base font-semibold text-slate-900 mb-3">
              Precision, Recall and F1-Score per Digit
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-xs text-slate-500 border-b border-slate-200">
                    <th className="py-2 text-left font-medium">Digit</th>
                    <th className="py-2 text-right font-medium">Precision</th>
                    <th className="py-2 text-right font-medium">Recall</th>
                    <th className="py-2 text-right font-medium">F1-score</th>
                    <th className="py-2 text-right font-medium">Images</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {CLASS_NAMES.map((d) => {
                    const row = report[d];
                    if (!row || typeof row !== 'object') return null;
                    return (
                      <tr key={d} className="hover:bg-slate-50">
                        <td className="py-2 font-mono font-semibold text-slate-900">{d}</td>
                        <td className="py-2 text-right font-mono tabular-nums text-slate-700">
                          {row.precision.toFixed(4)}
                        </td>
                        <td className="py-2 text-right font-mono tabular-nums text-slate-700">
                          {row.recall.toFixed(4)}
                        </td>
                        <td className="py-2 text-right font-mono tabular-nums text-slate-900 font-medium">
                          {row['f1-score'].toFixed(4)}
                        </td>
                        <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                          {row.support.toLocaleString()}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900 mb-3">What do these results mean?</h2>
          <ul className="space-y-2 text-sm text-slate-700 list-disc list-inside leading-relaxed">
            {metrics.insights.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </div>

        {summaryLines.length > 0 && (
          <div className="pt-4 border-t border-slate-200">
            <button
              type="button"
              onClick={() => setShowSummary((prev) => !prev)}
              className="inline-flex items-center gap-1.5 text-sm font-medium text-indigo-700 hover:text-indigo-900 cursor-pointer"
            >
              {showSummary ? 'Hide' : 'Show'} CNN architecture summary
              {showSummary ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
            {showSummary && (
              <pre className="mt-3 p-4 rounded-lg bg-slate-900 text-slate-100 text-xs font-mono overflow-x-auto leading-relaxed">
                {summaryLines.join('\n')}
              </pre>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
