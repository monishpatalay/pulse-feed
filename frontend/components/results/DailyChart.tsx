"use client";

import { motion } from "motion/react";

export type Series = {
  name: string;
  label: string;
  color: string;
  dashed?: boolean;
  values: Record<string, number>;
};

const W = 900;
const H = 340;
const PAD = { l: 48, r: 16, t: 16, b: 34 };

/** Per-day AUC for each arm, drawn from reports/freshness.json. */
export function DailyChart({ series }: { series: Series[] }) {
  const days = Object.keys(series[0].values);
  const all = series.flatMap((s) => Object.values(s.values));
  const lo = Math.floor(Math.min(...all) * 200) / 200;
  const hi = Math.ceil(Math.max(...all) * 200) / 200;
  const x = (i: number) => PAD.l + (i / (days.length - 1)) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - (v - lo) / (hi - lo)) * (H - PAD.t - PAD.b);
  const ticks = Array.from({ length: Math.round((hi - lo) / 0.005) + 1 }, (_, i) => lo + i * 0.005);

  return (
    <figure>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full"
        role="img"
        aria-label="Per-day click AUC on the random-exposure test rows, one line per arm"
      >
        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={PAD.l}
              x2={W - PAD.r}
              y1={y(t)}
              y2={y(t)}
              stroke="var(--rule)"
              strokeWidth="1"
            />
            <text
              x={PAD.l - 8}
              y={y(t) + 4}
              textAnchor="end"
              className="fill-[var(--muted)] font-mono text-[11px]"
            >
              {t.toFixed(3)}
            </text>
          </g>
        ))}
        {days.map((d, i) =>
          i % 2 === 0 ? (
            <text
              key={d}
              x={x(i)}
              y={H - 10}
              textAnchor="middle"
              className="fill-[var(--muted)] font-mono text-[11px]"
            >
              {`${d.slice(4, 6)}-${d.slice(6)}`}
            </text>
          ) : null,
        )}
        {series.map((s, k) => (
          <motion.path
            key={s.name}
            d={days.map((d, i) => `${i ? "L" : "M"}${x(i)},${y(s.values[d])}`).join(" ")}
            fill="none"
            stroke={s.color}
            strokeWidth={s.name.startsWith("C_online_sparse") ? 2.5 : 1.6}
            strokeDasharray={s.dashed ? "5 5" : undefined}
            strokeLinejoin="round"
            initial={{ pathLength: 0 }}
            whileInView={{ pathLength: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 1.6, delay: k * 0.15, ease: [0.65, 0, 0.35, 1] }}
          />
        ))}
      </svg>
      <figcaption className="mt-4 flex flex-wrap gap-x-6 gap-y-2 text-[13px]">
        {series.map((s) => (
          <span key={s.name} className="flex items-center gap-2">
            <svg width="22" height="6" aria-hidden>
              <line
                x1="0"
                x2="22"
                y1="3"
                y2="3"
                stroke={s.color}
                strokeWidth="2.5"
                strokeDasharray={s.dashed ? "4 3" : undefined}
              />
            </svg>
            {s.label}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}
