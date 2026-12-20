import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, Eraser, Sparkles, Undo2 } from 'lucide-react';
import type { PredictionResponse } from '../types';
import { predictDigitImage } from '../lib/api';
import { PredictionResultPanel } from '../components/PredictionResultPanel';

const CANVAS_SIZE = 320;
const BRUSH_SIZES = [
  { label: 'Thin', value: 14 },
  { label: 'Medium', value: 22 },
  { label: 'Thick', value: 30 },
];

export function DrawPage() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const historyRef = useRef<ImageData[]>([]);

  const [brushSize, setBrushSize] = useState(22);
  const [hasStroke, setHasStroke] = useState(false);
  const [canUndo, setCanUndo] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const resetCanvasSurface = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    historyRef.current = [];
    setHasStroke(false);
    setCanUndo(false);
    setResult(null);
    setError(null);
  };

  useEffect(() => {
    resetCanvasSurface();
  }, []);

  const getPointerPos = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * CANVAS_SIZE,
      y: ((e.clientY - rect.top) / rect.height) * CANVAS_SIZE,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    canvas.setPointerCapture(e.pointerId);
    historyRef.current.push(ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE));
    if (historyRef.current.length > 20) historyRef.current.shift();
    setCanUndo(true);

    const pos = getPointerPos(e);
    drawingRef.current = true;
    lastPointRef.current = pos;

    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
    setHasStroke(true);
    setError(null);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;

    const pos = getPointerPos(e);
    const prev = lastPointRef.current || pos;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
    lastPointRef.current = pos;
  };

  const handlePointerUp = () => {
    drawingRef.current = false;
    lastPointRef.current = null;
  };

  const handleUndo = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx || historyRef.current.length === 0) return;
    const previous = historyRef.current.pop();
    if (previous) ctx.putImageData(previous, 0, 0);
    setCanUndo(historyRef.current.length > 0);
    setHasStroke(historyRef.current.length > 0);
    setResult(null);
  };

  const handlePredict = async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (!hasStroke) {
      setError('Draw a digit on the canvas first.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const blob = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob((b) => {
          if (b) resolve(b);
          else reject(new Error('Could not export canvas image.'));
        }, 'image/png');
      });
      const response = await predictDigitImage(blob, 'drawn_digit.png', 'no');
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed.');
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="max-w-2xl">
        <h1 className="text-3xl font-bold tracking-tight text-slate-900">Live Drawing Canvas</h1>
        <p className="text-sm text-slate-600 mt-1.5">
          Draw a single digit (0–9) with your mouse, stylus, or finger. White strokes on black match the MNIST polarity directly before preprocessing and prediction.
        </p>
      </div>

      <div className="grid lg:grid-cols-2 gap-6 items-start">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div className="flex flex-col items-center">
            <canvas
              ref={canvasRef}
              width={CANVAS_SIZE}
              height={CANVAS_SIZE}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerUp}
              className="w-full max-w-[320px] aspect-square rounded-xl border border-slate-300 bg-black touch-none cursor-crosshair"
              aria-label="Drawing canvas for handwritten digits"
            />
            <p className="text-xs text-slate-500 mt-2.5">
              Center your digit and draw with a steady stroke for best accuracy.
            </p>
          </div>

          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-700 block">Stroke width</label>
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-lg">
              {BRUSH_SIZES.map((b) => (
                <button
                  type="button"
                  key={b.value}
                  onClick={() => setBrushSize(b.value)}
                  className={`py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                    brushSize === b.value
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {b.label}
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
              disabled={!hasStroke || loading}
              className="flex-1 inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-indigo-700 rounded-lg hover:bg-indigo-800 disabled:opacity-50 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <Sparkles className="w-4 h-4" />
              {loading ? 'Predicting…' : 'Predict Drawn Digit'}
            </button>
            <button
              type="button"
              onClick={handleUndo}
              disabled={!canUndo}
              className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <Undo2 className="w-4 h-4" />
              Undo
            </button>
            <button
              type="button"
              onClick={resetCanvasSurface}
              className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap cursor-pointer"
            >
              <Eraser className="w-4 h-4" />
              Clear
            </button>
          </div>
        </div>

        <PredictionResultPanel
          result={result}
          loading={loading}
          emptyText="Sketch any digit from 0 to 9 on the black canvas, then click Predict Drawn Digit."
        />
      </div>
    </div>
  );
}
