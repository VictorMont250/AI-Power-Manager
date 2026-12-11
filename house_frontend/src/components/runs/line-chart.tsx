export type ChartSeries = {
  label: string;
  color: string;
  points: { x: number; y: number }[];
};

type Props = {
  series: ChartSeries[];
  xMax: number; // the x axis always runs from 0 to xMax
  marker?: number; // draws a vertical line, for the current playback position
  label: string; // read by screen readers
  height?: number;
  wide?: boolean; // a chart shown at full page width, so the text stays the same size
};

const LEFT = 48;
const RIGHT = 24;
const TOP = 8;
const BOTTOM = 24;

function compact(n: number): string {
  if (Math.abs(n) >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (Math.abs(n) >= 1_000) return `${Math.round(n / 1_000)}k`;
  return String(Math.round(n * 10) / 10);
}

/** A small line chart in plain SVG, so it needs no chart library. */
export default function LineChart({ series, xMax, marker, label, height = 200, wide = false }: Props) {
  const H = height;
  const W = wide ? 1200 : 600;
  const all = series.flatMap((s) => s.points);
  if (all.length === 0) {
    return <p className="text-sm text-muted">No data yet.</p>;
  }

  let yMin = Math.min(...all.map((p) => p.y));
  let yMax = Math.max(...all.map((p) => p.y));
  if (yMin === yMax) {
    yMin -= 1;
    yMax += 1;
  }
  const allPositive = yMin >= 0;
  const padY = (yMax - yMin) * 0.06;
  yMin = allPositive ? 0 : yMin - padY; // a bar of energy never goes below zero
  yMax += padY;

  const x = (v: number) => LEFT + (v / xMax) * (W - LEFT - RIGHT);
  const y = (v: number) => TOP + (1 - (v - yMin) / (yMax - yMin)) * (H - TOP - BOTTOM);
  const yTicks = [0, 1, 2, 3].map((i) => yMin + ((yMax - yMin) * i) / 3);
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * xMax);

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} className="w-full">
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={LEFT} x2={W - RIGHT} y1={y(t)} y2={y(t)} className="stroke-line" />
            <text x={LEFT - 6} y={y(t) + 4} textAnchor="end" fontSize="11" className="fill-muted">
              {compact(t)}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} x={x(t)} y={H - 6} textAnchor="middle" fontSize="11" className="fill-muted">
            {compact(Math.round(t))}
          </text>
        ))}
        {series.map((s) => (
          <polyline
            key={s.label}
            fill="none"
            stroke={s.color}
            strokeWidth="2"
            strokeLinejoin="round"
            points={s.points.map((p) => `${x(p.x)},${y(p.y)}`).join(" ")}
          />
        ))}
        {marker !== undefined && (
          <line x1={x(marker)} x2={x(marker)} y1={TOP} y2={H - BOTTOM} className="stroke-ink" strokeDasharray="3 3" opacity="0.6" />
        )}
      </svg>
      {series.length > 1 && (
        <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
          {series.map((s) => (
            <li key={s.label} className="flex items-center gap-1.5">
              <span className="inline-block h-0.5 w-4 rounded" style={{ background: s.color }} />
              {s.label}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
