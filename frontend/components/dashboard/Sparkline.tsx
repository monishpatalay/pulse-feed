/** Minimal inline-SVG line chart; null gaps are skipped. */
export function Sparkline({
  values,
  color,
  height = 56,
  label,
}: {
  values: (number | null)[];
  color: string;
  height?: number;
  label: string;
}) {
  const nums = values.filter((v): v is number => v !== null);
  const max = Math.max(1e-9, ...nums);
  const w = 300;
  const step = values.length > 1 ? w / (values.length - 1) : w;
  const d = values
    .map((v, i) =>
      v === null ? null : `${i * step},${(height - (v / max) * (height - 4) - 2).toFixed(1)}`,
    )
    .filter(Boolean)
    .map((p, i) => `${i === 0 ? "M" : "L"}${p}`)
    .join(" ");
  return (
    <svg
      role="img"
      aria-label={label}
      viewBox={`0 0 ${w} ${height}`}
      preserveAspectRatio="none"
      className="h-14 w-full"
    >
      <path d={d} fill="none" stroke={color} strokeWidth="2" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
