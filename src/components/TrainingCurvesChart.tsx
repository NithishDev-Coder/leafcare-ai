import type { EvaluationSummary } from '../types';

interface TrainingCurvesChartProps {
  history: EvaluationSummary['trainingHistory'];
  title: string;
}

export function TrainingCurvesChart({ history, title }: TrainingCurvesChartProps) {
  if (!history || history.length < 2) {
    return (
      <div className="rounded-xl bg-stone-50 p-4 text-xs text-stone-500">
        Epoch-by-epoch curves will appear here after training completes.
      </div>
    );
  }

  const w = 360;
  const h = 150;
  const padL = 34;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const maxEpoch = history[history.length - 1].epoch;
  const minEpoch = history[0].epoch;
  const epochSpan = Math.max(1, maxEpoch - minEpoch);

  const maxLoss = Math.max(
    0.5,
    ...history.map((d) => Math.max(d.loss, d.valLoss ?? d.loss))
  );

  const toX = (epoch: number) => padL + ((epoch - minEpoch) / epochSpan) * plotW;
  const toAccY = (val: number) => padT + (1 - Math.max(0, Math.min(1, val))) * plotH;
  const toLossY = (val: number) => padT + (1 - Math.max(0, Math.min(1, val / maxLoss))) * plotH;

  const buildPath = (pts: Array<[number, number]>) =>
    pts.map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');

  const trainAccPath = buildPath(history.map((d) => [toX(d.epoch), toAccY(d.accuracy)]));
  const valAccPath = buildPath(
    history.filter((d) => d.valAccuracy !== undefined).map((d) => [toX(d.epoch), toAccY(d.valAccuracy ?? 0)])
  );

  const trainLossPath = buildPath(history.map((d) => [toX(d.epoch), toLossY(d.loss)]));
  const valLossPath = buildPath(
    history.filter((d) => d.valLoss !== undefined).map((d) => [toX(d.epoch), toLossY(d.valLoss ?? 0)])
  );

  const last = history[history.length - 1];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-xs font-semibold text-stone-800">{title}</h4>
        <div className="flex items-center gap-4 text-[11px] text-stone-600 font-mono-num">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-0.5 bg-emerald-700 inline-block" />
            Train
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-0.5 bg-amber-600 inline-block" />
            Validation
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Accuracy Chart */}
        <div className="rounded-xl bg-stone-50 p-3.5 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-stone-700">Accuracy Curve</span>
            <span className="font-mono-num text-stone-900 font-semibold">
              Train {(last.accuracy * 100).toFixed(1)}%
              {last.valAccuracy !== undefined
                ? ` · Val ${(last.valAccuracy * 100).toFixed(1)}%`
                : ''}
            </span>
          </div>
          <svg
            viewBox={`0 0 ${w} ${h}`}
            className="w-full h-36 overflow-visible"
            role="img"
            aria-label="Training and validation accuracy curve"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
              const y = toAccY(tick);
              return (
                <g key={tick}>
                  <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#e7e5e4" strokeWidth="1" />
                  <text
                    x={padL - 5}
                    y={y + 3}
                    textAnchor="end"
                    fontSize="9"
                    fill="#78716c"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {Math.round(tick * 100)}%
                  </text>
                </g>
              );
            })}
            <path d={trainAccPath} fill="none" stroke="#047857" strokeWidth="2" />
            {valAccPath && (
              <path d={valAccPath} fill="none" stroke="#d97706" strokeWidth="2" strokeDasharray="4 2" />
            )}
            <text
              x={padL}
              y={h - 4}
              fontSize="9"
              fill="#78716c"
              fontFamily="JetBrains Mono, monospace"
            >
              Ep {minEpoch}
            </text>
            <text
              x={w - padR}
              y={h - 4}
              textAnchor="end"
              fontSize="9"
              fill="#78716c"
              fontFamily="JetBrains Mono, monospace"
            >
              Ep {maxEpoch}
            </text>
          </svg>
        </div>

        {/* Loss Chart */}
        <div className="rounded-xl bg-stone-50 p-3.5 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-stone-700">Cross-Entropy Loss</span>
            <span className="font-mono-num text-stone-900 font-semibold">
              Train {last.loss.toFixed(3)}
              {last.valLoss !== undefined ? ` · Val ${last.valLoss.toFixed(3)}` : ''}
            </span>
          </div>
          <svg
            viewBox={`0 0 ${w} ${h}`}
            className="w-full h-36 overflow-visible"
            role="img"
            aria-label="Training and validation loss curve"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const val = frac * maxLoss;
              const y = toLossY(val);
              return (
                <g key={frac}>
                  <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#e7e5e4" strokeWidth="1" />
                  <text
                    x={padL - 5}
                    y={y + 3}
                    textAnchor="end"
                    fontSize="9"
                    fill="#78716c"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {val.toFixed(1)}
                  </text>
                </g>
              );
            })}
            <path d={trainLossPath} fill="none" stroke="#047857" strokeWidth="2" />
            {valLossPath && (
              <path d={valLossPath} fill="none" stroke="#d97706" strokeWidth="2" strokeDasharray="4 2" />
            )}
            <text
              x={padL}
              y={h - 4}
              fontSize="9"
              fill="#78716c"
              fontFamily="JetBrains Mono, monospace"
            >
              Ep {minEpoch}
            </text>
            <text
              x={w - padR}
              y={h - 4}
              textAnchor="end"
              fontSize="9"
              fill="#78716c"
              fontFamily="JetBrains Mono, monospace"
            >
              Ep {maxEpoch}
            </text>
          </svg>
        </div>
      </div>
    </div>
  );
}
