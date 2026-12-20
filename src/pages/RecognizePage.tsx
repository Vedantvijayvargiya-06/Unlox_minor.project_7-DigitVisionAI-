import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, Image as ImageIcon, RotateCcw, Sparkles, Upload } from 'lucide-react';
import type { InvertMode, PendingSample, PredictionResponse } from '../types';
import {
  decodeBase64Bytes,
  loadMnistDemoSamples,
  mnistSampleToPngBlob,
  predictDigitImage,
  validateClientImageFile,
} from '../lib/api';
import { PredictionResultPanel } from '../components/PredictionResultPanel';

interface RecognizePageProps {
  pendingSample: PendingSample | null;
  onClearPendingSample: () => void;
}

const STYLE_OPTIONS: { value: InvertMode; label: string }[] = [
  { value: 'auto', label: 'Auto-detect' },
  { value: 'yes', label: 'Dark on light' },
  { value: 'no', label: 'Light on dark' },
];

export function RecognizePage({ pendingSample, onClearPendingSample }: RecognizePageProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [selectedBlob, setSelectedBlob] = useState<Blob | null>(null);
  const [filename, setFilename] = useState<string>('');
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [actualLabel, setActualLabel] = useState<number | undefined>(undefined);
  const [invertMode, setInvertMode] = useState<InvertMode>('auto');
  const [isDragging, setIsDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [selectedDemoDigit, setSelectedDemoDigit] = useState<string>('7');

  const applyBlob = (blob: Blob, name: string, label?: number) => {
    setSelectedBlob(blob);
    setFilename(name);
    setActualLabel(label);
    setError(null);
    setResult(null);
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return URL.createObjectURL(blob);
    });
  };

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    if (pendingSample) {
      applyBlob(pendingSample.blob, pendingSample.filename, pendingSample.actualLabel);
      onClearPendingSample();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingSample]);

  const handleFileChosen = (file: File) => {
    const validationErr = validateClientImageFile(file);
    if (validationErr) {
      setError(validationErr);
      return;
    }
    applyBlob(file, file.name, undefined);
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFileChosen(file);
    e.target.value = '';
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFileChosen(file);
  };

  const handlePredict = async () => {
    if (!selectedBlob) {
      setError('Please upload or load a digit image first.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const response = await predictDigitImage(selectedBlob, filename || 'digit.png', invertMode);
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed.');
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const handleLoadRepoSample7 = async () => {
    try {
      setError(null);
      const res = await fetch('/sample_digit_7.png');
      if (!res.ok) throw new Error('Could not load sample_digit_7.png.');
      const blob = await res.blob();
      applyBlob(blob, 'sample_digit_7.png', 7);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load sample image.');
    }
  };

  const handleLoadMnistDigit = async () => {
    try {
      setError(null);
      const data = await loadMnistDemoSamples();
      const target = Number(selectedDemoDigit);
      const indices: number[] = [];
      data.labels.forEach((l, i) => {
        if (l === target) indices.push(i);
      });
      if (indices.length === 0) throw new Error('No MNIST sample found for that digit.');
      const pick = indices[Math.floor(Math.random() * indices.length)];
      const bytes = decodeBase64Bytes(data.pixelsBase64);
      const blob = await mnistSampleToPngBlob(bytes, pick, data.size);
      applyBlob(blob, `mnist_test_${target}_${pick}.png`, target);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load MNIST sample.');
    }
  };

  const handleReset = () => {
    setSelectedBlob(null);
    setFilename('');
    setActualLabel(undefined);
    setResult(null);
    setError(null);
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
  };

  return (
    <div className="space-y-6">
      <div className="max-w-2xl">
        <h1 className="text-3xl font-bold tracking-tight text-slate-900">Digit Recognition</h1>
        <p className="text-sm text-slate-600 mt-1.5">
          Upload a PNG, JPG, or JPEG image containing one handwritten digit (0–9), or load a real sample below to test the API.
        </p>
      </div>

      <div className="grid lg:grid-cols-2 gap-6 items-start">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
            aria-label="Upload handwritten digit image"
            className={`border-2 border-dashed rounded-xl p-6 text-center transition-colors cursor-pointer ${
              isDragging
                ? 'border-indigo-600 bg-indigo-50/70'
                : 'border-slate-300 bg-slate-50 hover:border-indigo-400 hover:bg-slate-100/70'
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".png,.jpg,.jpeg,image/png,image/jpeg"
              onChange={handleInputChange}
              className="hidden"
            />
            {previewUrl ? (
              <div className="flex flex-col items-center space-y-3">
                <div className="w-40 h-40 rounded-lg border border-slate-200 bg-white flex items-center justify-center overflow-hidden p-2">
                  <img
                    src={previewUrl}
                    alt={`Uploaded preview: ${filename}`}
                    referrerPolicy="no-referrer"
                    className="max-w-full max-h-full object-contain [image-rendering:auto]"
                  />
                </div>
                <p className="text-xs font-mono text-slate-600 truncate max-w-full">{filename}</p>
                <p className="text-xs text-slate-500">Click or drop another image to replace</p>
              </div>
            ) : (
              <div className="py-6 flex flex-col items-center space-y-2.5">
                <div className="w-12 h-12 rounded-xl bg-white border border-slate-200 flex items-center justify-center text-indigo-700">
                  <Upload className="w-5 h-5" />
                </div>
                <p className="text-sm font-semibold text-slate-900">
                  Drag and drop your image here, or browse
                </p>
                <p className="text-xs text-slate-500">PNG, JPG, or JPEG · Maximum 5 MB · At least 8×8 px</p>
              </div>
            )}
          </div>

          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-700 block">Image style</label>
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-lg">
              {STYLE_OPTIONS.map((opt) => (
                <button
                  type="button"
                  key={opt.value}
                  onClick={() => setInvertMode(opt.value)}
                  className={`py-2 px-2.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap truncate cursor-pointer ${
                    invertMode === opt.value
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {error && (
            <div className="p-3.5 rounded-lg bg-red-50 border border-red-200 text-red-800 text-sm flex items-start gap-2.5">
              <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-red-600" />
              <span>{error}</span>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handlePredict}
              disabled={!selectedBlob || loading}
              className="flex-1 inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-indigo-700 rounded-lg hover:bg-indigo-800 disabled:opacity-50 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <Sparkles className="w-4 h-4" />
              {loading ? 'Predicting…' : 'Predict Digit'}
            </button>
            <button
              type="button"
              onClick={handleReset}
              disabled={!selectedBlob && !result && !error}
              className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <RotateCcw className="w-4 h-4" />
              Reset
            </button>
          </div>

          <div className="pt-5 border-t border-slate-200 space-y-3">
            <p className="text-xs font-medium text-slate-600">Or load a real sample image</p>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleLoadRepoSample7}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
              >
                <ImageIcon className="w-3.5 h-3.5" />
                Load sample_digit_7.png
              </button>
              <div className="inline-flex items-center gap-1.5">
                <select
                  aria-label="Choose MNIST test digit"
                  value={selectedDemoDigit}
                  onChange={(e) => setSelectedDemoDigit(e.target.value)}
                  className="px-2.5 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900"
                >
                  {Array.from({ length: 10 }, (_, d) => (
                    <option key={d} value={String(d)}>
                      Digit {d}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={handleLoadMnistDigit}
                  className="px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
                >
                  Load MNIST test
                </button>
              </div>
            </div>
          </div>
        </div>

        <PredictionResultPanel
          result={result}
          loading={loading}
          actualLabel={actualLabel}
          emptyText="Upload a digit image or load a sample on the left, then click Predict Digit to inspect the classification."
        />
      </div>
    </div>
  );
}
