"use client";

import { motion } from "motion/react";
import { useEffect, useState } from "react";
import { AnimatedNumber } from "@/components/ui/AnimatedNumber";
import { API_URL, WAKE_RETRY_MS, type Metrics } from "@/lib/api";
import { Flow } from "./Flow";
import { Sparkline } from "./Sparkline";

const HISTORY = 120; // one point per second
const EASE = [0.16, 1, 0.3, 1] as const;

function Big({
  label,
  value,
  digits = 0,
  unit,
}: {
  label: string;
  value?: number | null;
  digits?: number;
  unit?: string;
}) {
  return (
    <div className="border-l border-rule px-5 first:border-l-0 first:pl-0">
      <dt className="eyebrow">{label}</dt>
      <dd className="serif mt-2 text-[clamp(2.75rem,6vw,5rem)] leading-none">
        {value === null || value === undefined ? (
          "—"
        ) : (
          <AnimatedNumber value={value} digits={digits} />
        )}
        {unit && value !== null && value !== undefined && (
          <span className="ml-1 font-sans text-sm text-muted">{unit}</span>
        )}
      </dd>
    </div>
  );
}

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-white/10 py-2 font-mono text-[12px]">
      <dt className="text-white/50">{k}</dt>
      <dd>{v}</dd>
    </div>
  );
}

export function Dashboard() {
  const [history, setHistory] = useState<Metrics[]>([]);
  const [status, setStatus] = useState<"connecting" | "live" | "down">("connecting");

  useEffect(() => {
    let es: EventSource;
    let reopen: ReturnType<typeof setTimeout>;
    const open = () => {
      es = new EventSource(`${API_URL}/metrics/stream`);
      es.onopen = () => setStatus("live");
      es.onerror = () => {
        setStatus("down");
        // The browser reconnects a lost stream itself, but gives up on an HTTP error, which is
        // what Cloud Run answers while the API boots.
        if (es.readyState === EventSource.CLOSED) reopen = setTimeout(open, WAKE_RETRY_MS);
      };
      es.onmessage = (e) => {
        let m: Metrics;
        try {
          m = JSON.parse(e.data) as Metrics;
        } catch {
          return; // one bad tick must not take the whole page down; the next one replaces it
        }
        setStatus("live");
        setHistory((h) => [...h.slice(-(HISTORY - 1)), m]);
      };
    };
    open();
    return () => {
      clearTimeout(reopen);
      es.close();
    };
  }, []);

  const m = history.at(-1);
  const trainer = Object.entries(
    (m?.trainer ?? {}) as Record<string, number | string | null>,
  ).filter(([k]) => k !== "at");
  const lat = m?.recommend_latency_ms;

  return (
    <div className="mx-auto w-full max-w-[1440px] px-5 pt-12 pb-20 lg:px-10">
      <div className="flex flex-wrap items-end justify-between gap-6">
        <div>
          <p className="eyebrow">02 — the system, live</p>
          <h1 className="serif mt-3 text-[clamp(3rem,8vw,7rem)] leading-[0.88] tracking-tight">
            Events in, <span className="text-accent italic">model</span> out.
          </h1>
        </div>
        <p
          data-testid="stream-status"
          className="flex items-center gap-2 rounded-full border border-rule px-3 py-1.5 font-mono text-[11px] tracking-widest uppercase"
        >
          <span
            aria-hidden
            className={`inline-block size-2 rounded-full ${status === "live" ? "live-dot bg-accent" : status === "down" ? "bg-ink" : "bg-muted"}`}
          />
          {status === "down" ? `stream down · ${API_URL}` : status}
        </p>
      </div>

      <Flow live={(m?.events_per_sec ?? 0) > 0} />

      <motion.dl
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.9, ease: EASE }}
        className="mt-14 grid grid-cols-2 gap-y-8 border-t border-ink pt-6 md:grid-cols-4"
      >
        <Big label="events / second" value={m?.events_per_sec} digits={1} />
        <Big label="applied / second" value={m?.events_applied_per_sec} digits={1} />
        <Big label="events total" value={m?.events_total} />
        <Big label="dropped" value={m?.events_dropped} />
      </motion.dl>
      <Sparkline
        className="mt-6 h-24 w-full"
        label="events per second, last two minutes"
        color="var(--accent)"
        values={history.map((h) => h.events_per_sec)}
      />

      <div className="mt-12 grid gap-6 lg:grid-cols-[1.1fr_1fr]">
        <section className="rounded-[28px] bg-ink p-7 text-paper">
          <p className="eyebrow !text-white/50">serving model</p>
          <div className="mt-3 flex items-end gap-10">
            <p className="serif text-[clamp(4rem,9vw,7.5rem)] leading-none">
              <span className="text-white/40 italic">v</span>
              {m ? <AnimatedNumber value={m.model_version} /> : "—"}
            </p>
            <dl className="mb-3 space-y-1 font-mono text-[12px]">
              <div>
                <dt className="inline text-white/50">age </dt>
                <dd className="inline">{m ? `${m.model_age_s.toFixed(0)} s` : "—"}</dd>
              </div>
              <div>
                <dt className="inline text-white/50">hot swaps </dt>
                <dd className="inline">{m?.model_swaps ?? "—"}</dd>
              </div>
              <div>
                <dt className="inline text-white/50">ranker </dt>
                <dd className="inline">{m?.ranker_mode ?? "—"}</dd>
              </div>
            </dl>
          </div>
          <p className="eyebrow mt-8 !text-white/50">online trainer · last update</p>
          {trainer.length === 0 ? (
            <p className="mt-3 text-sm text-white/60">
              Not running in this process. Start the API with PULSE_RUN_TRAINER=true.
            </p>
          ) : (
            <dl className="mt-2 grid gap-x-6 sm:grid-cols-2">
              {trainer.map(([k, v]) => (
                <Row
                  key={k}
                  k={k.replaceAll("_", " ")}
                  v={typeof v === "number" ? +v.toFixed(3) : String(v)}
                />
              ))}
            </dl>
          )}
        </section>

        <section className="rounded-[28px] border border-rule p-7">
          <p className="eyebrow">/recommend latency · last 60 s</p>
          <dl className="mt-4 grid grid-cols-3">
            <Big label="p50" value={lat?.p50} digits={1} unit="ms" />
            <Big label="p95" value={lat?.p95} digits={1} unit="ms" />
            <Big label="p99" value={lat?.p99} digits={1} unit="ms" />
          </dl>
          <Sparkline
            className="mt-6 h-20 w-full"
            label="p95 latency, last two minutes"
            color="var(--ink)"
            values={history.map((h) => h.recommend_latency_ms.p95)}
          />
          <p className="mt-4 font-mono text-[11px] text-muted">
            {m?.recommend_requests ?? 0} requests · cache hit rate {m?.cache_hit_rate ?? "—"} · up{" "}
            {m ? `${m.uptime_s.toFixed(0)} s` : "—"}
          </p>
        </section>
      </div>
    </div>
  );
}
