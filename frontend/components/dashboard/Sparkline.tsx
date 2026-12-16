import { useId } from "react";

/** Inline-SVG line + soft area; null gaps are skipped. */
export function Sparkline({
  values,
  color,
  label,
  className = "h-20 w-full",
}: {
  values: (number | null)[];
  color: string;
  label: string;
  className?: string;
}) {
  const id = useId();
  const h = 80;
  const w = 600;
  const nums = values.filter((v): v is number => v !== null);
  const max = Math.max(1e-9, ...nums);
  const step = values.length > 1 ? w / (values.length - 1) : w;
  const pts = values
    .map((v, i) => (v === null ? null : ([i * step, h - (v / max) * (h - 6) - 3] as const)))
    .filter((p): p is readonly [number, number] => p !== null);
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const area = pts.length ? `${line} L${pts.at(-1)![0]},${h} L${pts[0][0]},${h} Z` : "";
  return (
    <svg
      role="img"
      aria-label={label}
      viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio="none"
      className={className}
    >
      <defs>
        <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" stopColor={color} stopOpacity="0.25" />
          <stop offset="1" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={area} fill={`url(#${id})`} />
      <path
        d={line}
        fill="none"
        stroke={color}
        strokeWidth="1.75"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}
