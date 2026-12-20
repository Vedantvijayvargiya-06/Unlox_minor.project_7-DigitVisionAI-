import React, { useState } from 'react';
import type { ClassProbability } from '../types';

export function ProbabilityBarChart({
  probabilities,
  predictedDigit,
}: {
  probabilities: ClassProbability[];
  predictedDigit: number;
}) {
  const width = 520;
  const height = 220;
  const padLeft = 38;
  const padRight = 14;
  const padTop = 24;
  const padBottom = 30;
  const chartW = width - padLeft - padRight;
  const chartH = height - padTop - padBottom;
  const barGap = 8;
  const barW = (chartW - barGap * 9) / 10;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-auto"
      role="img"
      aria-label="Probability distribution across digits 0 through 9"
    >
      {[0, 25, 50, 75, 100].map((tick) => {
        const y = padTop + chartH - (tick / 100) * chartH;
        return (
          <g key={tick}>
            <line
              x1={padLeft}
              y1={y}
              x2={width - padRight}
              y2={y}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <text
              x={padLeft - 8}
              y={y + 4}
              textAnchor="end"
              fill="#64748b"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
            >
              {tick}
            </text>
          </g>
        );
      })}
      {probabilities.map((item, idx) => {
        const val = Math.max(0, Math.min(100, item.probability));
        const h = (val / 100) * chartH;
        const x = padLeft + idx * (barW + barGap);
        const y = padTop + chartH - h;
        const isWinner = item.digit === predictedDigit;
        return (
          <g key={item.digit}>
            <rect
              x={x}
              y={y}
              width={barW}
              height={Math.max(1.5, h)}
              rx="3"
              fill={isWinner ? '#4338ca' : '#cbd5e1'}
            />
            <text
              x={x + barW / 2}
              y={Math.max(12, y - 6)}
              textAnchor="middle"
              fill={isWinner ? '#312e81' : '#64748b'}
              fontSize="9.5"
              fontWeight={isWinner ? '600' : '400'}
              fontFamily="JetBrains Mono, monospace"
            >
              {val >= 0.1 || isWinner ? val.toFixed(1) : '0'}
            </text>
            <text
              x={x + barW / 2}
              y={height - 10}
              textAnchor="middle"
              fill={isWinner ? '#0f172a' : '#475569'}
              fontSize="12"
              fontWeight={isWinner ? '700' : '500'}
              fontFamily="JetBrains Mono, monospace"
            >
              {item.digit}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function TrainingCurveChart({
  trainValues,
  valValues,
  label,
  isPercent,
}: {
  trainValues: number[];
  valValues: number[];
  label: string;
  isPercent?: boolean;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 520;
  const height = 240;
  const padLeft = 48;
  const padRight = 18;
  const padTop = 24;
  const padBottom = 34;
  const chartW = width - padLeft - padRight;
  const chartH = height - padTop - padBottom;

  const all = [...trainValues, ...valValues];
  const minRaw = Math.min(...all);
  const maxRaw = Math.max(...all);
  const margin = Math.max(0.01, (maxRaw - minRaw) * 0.15);
  const yMin = isPercent ? Math.max(0, minRaw - margin) : Math.max(0, minRaw - margin * 0.5);
  const yMax = isPercent ? Math.min(1, maxRaw + margin * 0.35) : maxRaw + margin;
  const n = trainValues.length;

  const xOf = (i: number) => (n <= 1 ? padLeft + chartW / 2 : padLeft + (i / (n - 1)) * chartW);
  const yOf = (v: number) => padTop + chartH - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * chartH;

  const pathFor = (vals: number[]) =>
    vals.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xOf(i).toFixed(1)} ${yOf(v).toFixed(1)}`).join(' ');

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => yMin + t * (yMax - yMin));
  const formatVal = (v: number) => (isPercent ? `${(v * 100).toFixed(1)}%` : v.toFixed(3));

  return (
    <div>
      <div className="flex items-center justify-between gap-4 mb-2 text-xs text-slate-600">
        <div className="flex items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-indigo-700 inline-block" aria-hidden="true" />
            Training
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-sky-600 inline-block" aria-hidden="true" />
            Validation
          </span>
        </div>
        {hoverIdx !== null && (
          <span className="font-mono tabular-nums text-slate-800">
            Epoch {hoverIdx + 1}: {formatVal(trainValues[hoverIdx])} / {formatVal(valValues[hoverIdx])}
          </span>
        )}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto"
        role="img"
        aria-label={`Training vs validation ${label} curve`}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {ticks.map((tick, idx) => {
          const y = yOf(tick);
          return (
            <g key={idx}>
              <line x1={padLeft} y1={y} x2={width - padRight} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text
                x={padLeft - 8}
                y={y + 4}
                textAnchor="end"
                fill="#64748b"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {formatVal(tick)}
              </text>
            </g>
          );
        })}
        <path d={pathFor(trainValues)} fill="none" stroke="#4338ca" strokeWidth="2.2" />
        <path d={pathFor(valValues)} fill="none" stroke="#0284c7" strokeWidth="2.2" strokeDasharray="5 3" />
        {trainValues.map((v, i) => (
          <g key={i} onMouseEnter={() => setHoverIdx(i)} className="cursor-pointer">
            <rect
              x={xOf(i) - chartW / (2 * Math.max(1, n))}
              y={padTop}
              width={chartW / Math.max(1, n)}
              height={chartH}
              fill="transparent"
            />
            {hoverIdx === i && (
              <line
                x1={xOf(i)}
                y1={padTop}
                x2={xOf(i)}
                y2={padTop + chartH}
                stroke="#cbd5e1"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
            )}
            <circle cx={xOf(i)} cy={yOf(v)} r={hoverIdx === i ? 4.5 : 3.2} fill="#4338ca" />
            <circle cx={xOf(i)} cy={yOf(valValues[i])} r={hoverIdx === i ? 4.5 : 3.2} fill="#0284c7" />
            <text
              x={xOf(i)}
              y={height - 10}
              textAnchor="middle"
              fill="#64748b"
              fontSize="10.5"
              fontFamily="JetBrains Mono, monospace"
            >
              {i + 1}
            </text>
          </g>
        ))}
        <text
          x={padLeft + chartW / 2}
          y={height - 0}
          textAnchor="middle"
          fill="#64748b"
          fontSize="10"
        />
      </svg>
      <p className="text-center text-xs text-slate-500 mt-1">Epoch</p>
    </div>
  );
}

export function ConfusionMatrixGrid({ matrix }: { matrix: number[][] }) {
  const [hoverCell, setHoverCell] = useState<{ r: number; c: number; count: number } | null>(null);
  const maxDiag = Math.max(...matrix.flatMap((row, r) => [row[r] || 0]), 1);

  const cellStyle = (count: number, isDiag: boolean): React.CSSProperties => {
    if (count === 0) return { backgroundColor: '#f8fafc', color: '#cbd5e1' };
    if (isDiag) {
      const ratio = Math.min(1, count / maxDiag);
      const alpha = 0.25 + ratio * 0.72;
      return {
        backgroundColor: `rgba(67, 56, 202, ${alpha.toFixed(2)})`,
        color: ratio > 0.45 ? '#ffffff' : '#1e1b4b',
      };
    }
    const offAlpha = Math.min(0.65, 0.14 + count * 0.08);
    return {
      backgroundColor: `rgba(220, 38, 38, ${offAlpha.toFixed(2)})`,
      color: count >= 5 ? '#ffffff' : '#7f1d1d',
    };
  };

  return (
    <div>
      <div className="min-h-[20px] mb-2 text-xs text-slate-600 font-mono tabular-nums">
        {hoverCell
          ? `Actual ${hoverCell.r} · Predicted ${hoverCell.c}: ${hoverCell.count} image${hoverCell.count === 1 ? '' : 's'}`
          : 'Hover any cell to inspect actual vs predicted counts.'}
      </div>
      <div className="overflow-x-auto">
        <div className="inline-grid grid-cols-[28px_repeat(10,minmax(32px,1fr))] gap-1 min-w-[380px] w-full">
          <div />
          {Array.from({ length: 10 }, (_, c) => (
            <div key={`h-${c}`} className="text-center text-xs font-mono font-semibold text-slate-500 pb-1">
              {c}
            </div>
          ))}
          {matrix.map((row, r) => (
            <React.Fragment key={`r-${r}`}>
              <div className="flex items-center justify-center text-xs font-mono font-semibold text-slate-500 pr-1">
                {r}
              </div>
              {row.map((count, c) => (
                <button
                  type="button"
                  key={`${r}-${c}`}
                  onMouseEnter={() => setHoverCell({ r, c, count })}
                  onFocus={() => setHoverCell({ r, c, count })}
                  style={cellStyle(count, r === c)}
                  className="aspect-square flex items-center justify-center text-[10px] sm:text-[11px] font-mono tabular-nums rounded-sm transition-transform hover:scale-105 focus-visible:outline focus-visible:outline-2 focus-visible:outline-indigo-700"
                  aria-label={`Actual ${r}, Predicted ${c}, count ${count}`}
                >
                  {count}
                </button>
              ))}
            </React.Fragment>
          ))}
        </div>
      </div>
      <div className="flex items-center justify-between text-xs text-slate-500 mt-3">
        <span>Rows: actual digit · Columns: predicted digit</span>
        <span>Diagonal: correct · Red: misclassified</span>
      </div>
    </div>
  );
}
