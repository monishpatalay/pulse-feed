"use client";

import { useEffect, useState } from "react";
import { API_URL, type Metrics } from "@/lib/api";
import { Sparkline } from "./Sparkline";

const HISTORY = 120; // one point per second

function Stat({
  label,
  value,
  unit,
  accent,
}: {
  label: string;
  value: string;
  unit?: string;
  accent?: boolean;
}) {
  return (
    <div>
      <dt className="font-mono text-[11px] uppercase tracking-widest text-muted">{label}</dt>
      <dd className={`mt-1 text-3xl font-semibold tracking-tight ${accent ? "text-pulse" : ""}`}>
        {value}
        {unit && <span className="ml-1 font-mono text-sm text-muted">{unit}</span>}
      </dd>
    </div>
  );
}

const n = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined ? "—" : v.toFixed(digits);

export function Dashboard() {
  const [history, setHistory] = useState<Metrics[]>([]);
  const [status, setStatus] = useState<"connecting" | "live" | "down">("connecting");

  useEffect(() => {
    const es = new EventSource(`${API_URL}/metrics/stream`);
    es.onopen = () => setStatus("live");
    es.onerror = () => setStatus("down");
    es.onmessage = (e) => {
      setStatus("live");
      const m = JSON.parse(e.data) as Metrics;
      setHistory((h) => [...h.slice(-(HISTORY - 1)), m]);
    };
    return () => es.close();
  }, []);

  const m = history.at(-1);
  const trainer = (m?.trainer ?? {}) as Record<string, number | string | null>;

  return (
    <div className="mx-auto w-full max-w-6xl px-5 py-10">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-widest text-muted">live system</p>
          <h1 className="mt-1 text-[clamp(2rem,5vw,3.5rem)] leading-none font-bold tracking-tighter">
            Events in, model out.
          </h1>
        </div>
        <p
          data-testid="stream-status"
          className="flex items-center gap-2 font-mono text-xs uppercase tracking-widest"
        >
          <span
            aria-hidden
            className={`inline-block size-2 rounded-full ${status === "live" ? "beat bg-live" : status === "down" ? "bg-pulse" : "bg-muted"}`}
          />
          {status === "down" ? `stream down (${API_URL})` : status}
        </p>
      </div>

      <section className="mt-10 grid gap-px overflow-hidden rounded-2xl border border-ink-3 bg-ink-3 md:grid-cols-3">
        <div className="bg-ink p-6 md:col-span-2">
          <dl className="grid grid-cols-2 gap-6 sm:grid-cols-4">
            <Stat label="events / s" value={n(m?.events_per_sec)} accent />
            <Stat label="applied / s" value={n(m?.events_applied_per_sec)} />
            <Stat label="events total" value={m ? m.events_total.toLocaleString() : "—"} />
            <Stat label="dropped" value={m ? String(m.events_dropped) : "—"} />
          </dl>
          <div className="mt-6">
            <Sparkline
              label="events per second, last two minutes"
              color="var(--pulse)"
              values={history.map((h) => h.events_per_sec)}
            />
          </div>
        </div>
        <div className="bg-ink-2 p-6">
          <dl className="space-y-5">
            <Stat label="serving model" value={m ? `v${m.model_version}` : "—"} />
            <Stat label="model age" value={n(m?.model_age_s, 0)} unit="s" />
            <Stat label="hot swaps" value={m ? String(m.model_swaps) : "—"} />
          </dl>
        </div>
        <div className="bg-ink-2 p-6">
          <p className="font-mono text-[11px] uppercase tracking-widest text-muted">
            /recommend latency
          </p>
          <dl className="mt-3 grid grid-cols-3 gap-4">
            <Stat label="p50" value={n(m?.recommend_latency_ms.p50)} unit="ms" />
            <Stat label="p95" value={n(m?.recommend_latency_ms.p95)} unit="ms" />
            <Stat label="p99" value={n(m?.recommend_latency_ms.p99)} unit="ms" />
          </dl>
          <div className="mt-4">
            <Sparkline
              label="p95 latency, last two minutes"
              color="var(--live)"
              values={history.map((h) => h.recommend_latency_ms.p95)}
            />
          </div>
        </div>
        <div className="bg-ink p-6 md:col-span-2">
          <p className="font-mono text-[11px] uppercase tracking-widest text-muted">
            online trainer
          </p>
          {Object.keys(trainer).length === 0 ? (
            <p className="mt-3 text-sm text-muted">
              Not running in this process. Start the API with PULSE_RUN_TRAINER=true, or run the
              trainer service.
            </p>
          ) : (
            <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-2 font-mono text-xs sm:grid-cols-3">
              {Object.entries(trainer)
                .filter(([k]) => k !== "at")
                .map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-2 border-b border-ink-3 py-1">
                    <dt className="text-muted">{k}</dt>
                    <dd>{typeof v === "number" ? +v.toFixed(4) : String(v)}</dd>
                  </div>
                ))}
            </dl>
          )}
          <p className="mt-4 font-mono text-xs text-muted">
            ranker: {m?.ranker_mode ?? "—"} · cache hit rate: {m?.cache_hit_rate ?? "—"} · uptime{" "}
            {n(m?.uptime_s, 0)}s
          </p>
        </div>
      </section>
    </div>
  );
}
