"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Card, type FeedEvent, type Persona, tagHue } from "@/lib/api";
import { signalFor, type Signal } from "./signals";
import { VideoCard } from "./VideoCard";

const REFILL_BELOW = 4;
const WHEEL_COOLDOWN_MS = 600;
const SWIPE_MIN_PX = 50;

type LogEntry = { id: number; video: number; tag: number; signal: Signal; ms: number };

export function Feed() {
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [persona, setPersona] = useState<number | null>(null);
  const [sid, setSid] = useState<string | null>(null);
  const [queue, setQueue] = useState<Card[]>([]);
  const [freshIds, setFreshIds] = useState<Set<number>>(new Set());
  const [liked, setLiked] = useState<Set<number>>(new Set());
  const [showWhy, setShowWhy] = useState(false);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [modelVersion, setModelVersion] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const shownAt = useRef(0);
  const lastWheel = useRef(0);
  const touchY = useRef<number | null>(null);
  const busy = useRef(false);

  const current = queue[0];

  useEffect(() => {
    api.personas().then(setPersonas, (e: Error) => setError(e.message));
  }, []);

  // A new session per persona choice: the server seeds its history from that real user.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const { session_id } = await api.session(persona);
        const recs = await api.recommend(session_id, 10);
        if (cancelled) return;
        setSid(session_id);
        setQueue(recs);
        setLog([]);
        setLiked(new Set());
        setFreshIds(new Set());
        shownAt.current = performance.now();
        setError(null);
      } catch (e) {
        if (!cancelled) setError((e as Error).message);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [persona]);

  useEffect(() => {
    const tick = () =>
      api.metrics().then(
        (m) => setModelVersion(m.model_version),
        () => {},
      );
    tick();
    const id = setInterval(tick, 5000);
    return () => clearInterval(id);
  }, []);

  const send = useCallback(async (events: FeedEvent[]) => {
    try {
      await api.events(events);
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  const next = useCallback(async () => {
    if (!sid || !current || busy.current) return;
    busy.current = true;
    const watch = Math.round(performance.now() - shownAt.current);
    const signal = signalFor(watch, current.card.duration_s);
    setLog((l) =>
      [
        {
          id: Date.now(),
          video: current.video_id,
          tag: current.card.primary_tag,
          signal,
          ms: watch,
        },
        ...l,
      ].slice(0, 8),
    );
    const rest = queue.slice(1);
    setQueue(rest);
    shownAt.current = performance.now();
    await send([
      {
        session_id: sid,
        video_id: current.video_id,
        type: "view",
        watch_ms: watch,
        ts: Date.now(),
      },
    ]);
    try {
      // Re-rank everything after the card now on screen, so the swipe shows up two cards later.
      const recs = await api.recommend(sid, 10);
      setQueue((q) => {
        const keep = q.slice(0, 1);
        const seen = new Set(keep.map((c) => c.video_id));
        return [...keep, ...recs.filter((c) => !seen.has(c.video_id))];
      });
      setFreshIds(new Set(recs.map((c) => c.video_id)));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      busy.current = false;
    }
  }, [sid, current, queue, send]);

  const like = useCallback(() => {
    if (!sid || !current || liked.has(current.video_id)) return;
    setLiked((s) => new Set(s).add(current.video_id));
    setLog((l) =>
      [
        {
          id: Date.now(),
          video: current.video_id,
          tag: current.card.primary_tag,
          signal: "like" as Signal,
          ms: 0,
        },
        ...l,
      ].slice(0, 8),
    );
    void send([{ session_id: sid, video_id: current.video_id, type: "like", ts: Date.now() }]);
  }, [sid, current, liked, send]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLSelectElement) return;
      if (["ArrowDown", "j", " "].includes(e.key)) {
        e.preventDefault();
        void next();
      } else if (e.key === "l") like();
      else if (e.key === "w") setShowWhy((v) => !v);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [next, like]);

  useEffect(() => {
    if (sid && queue.length > 0 && queue.length < REFILL_BELOW && !busy.current) {
      api.recommend(sid, 10).then(
        (recs) =>
          setQueue((q) => [...q, ...recs.filter((c) => !q.some((x) => x.video_id === c.video_id))]),
        (e: Error) => setError(e.message),
      );
    }
  }, [sid, queue.length]);

  const tagCounts = log
    .filter((e) => e.signal !== "skip")
    .reduce<Record<number, number>>((acc, e) => ({ ...acc, [e.tag]: (acc[e.tag] ?? 0) + 1 }), {});

  return (
    <div className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-[minmax(0,1fr)] gap-8 px-5 py-6 lg:grid-cols-[1fr_420px_1fr]">
      <aside className="order-2 space-y-5 lg:order-1">
        <div>
          <label
            htmlFor="persona"
            className="font-mono text-[11px] uppercase tracking-widest text-muted"
          >
            watch as
          </label>
          <select
            id="persona"
            data-testid="persona"
            value={persona ?? ""}
            onChange={(e) => setPersona(e.target.value === "" ? null : Number(e.target.value))}
            className="mt-1 w-full rounded-lg border border-ink-3 bg-ink-2 px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-pulse"
          >
            <option value="">New viewer (cold start)</option>
            {personas.map((p) => (
              <option key={p.user_id} value={p.user_id}>
                {p.label}
              </option>
            ))}
          </select>
          <p className="mt-2 text-xs leading-relaxed text-muted">
            Personas are real KuaiRand users; their training-period history seeds the session.
          </p>
        </div>
        <div className="rounded-xl border border-ink-3 p-4 font-mono text-xs leading-6 text-muted">
          <p className="mb-1 text-paper">controls</p>
          <p>↓ / j / space / swipe up · next</p>
          <p>l / double-tap · like</p>
          <p>w · why this?</p>
        </div>
        <button
          type="button"
          onClick={() => setShowWhy((v) => !v)}
          aria-pressed={showWhy}
          className="w-full rounded-lg border border-live/50 px-3 py-2 font-mono text-xs uppercase tracking-widest text-live transition-colors hover:bg-live hover:text-ink active:scale-[0.98]"
        >
          {showWhy ? "hide reasons" : "why this?"}
        </button>
      </aside>

      <section
        aria-label="Feed"
        aria-live="polite"
        className="order-1 mx-auto aspect-[9/16] w-full max-w-[420px] touch-none select-none lg:order-2"
        onWheel={(e) => {
          if (e.deltaY > 40 && Date.now() - lastWheel.current > WHEEL_COOLDOWN_MS) {
            lastWheel.current = Date.now();
            void next();
          }
        }}
        onTouchStart={(e) => (touchY.current = e.touches[0].clientY)}
        onTouchEnd={(e) => {
          if (
            touchY.current !== null &&
            touchY.current - e.changedTouches[0].clientY > SWIPE_MIN_PX
          )
            void next();
          touchY.current = null;
        }}
        onDoubleClick={like}
      >
        {current ? (
          <VideoCard
            key={current.video_id}
            item={current}
            showWhy={showWhy}
            liked={liked.has(current.video_id)}
            fresh={freshIds.has(current.video_id)}
          />
        ) : (
          <div className="flex h-full items-center justify-center rounded-[28px] border border-dashed border-ink-3 p-8 text-center text-sm text-muted">
            {error
              ? `Can't reach the API (${error}). Is the backend running?`
              : "Loading your feed…"}
          </div>
        )}
        <div className="mt-3 flex justify-between gap-3">
          <button
            type="button"
            onClick={like}
            disabled={!current}
            className="flex-1 rounded-full bg-ink-2 py-3 text-sm transition-transform hover:bg-ink-3 active:scale-95 disabled:opacity-40"
          >
            ♥ Like
          </button>
          <button
            type="button"
            data-testid="next"
            onClick={() => void next()}
            disabled={!current}
            className="flex-[2] rounded-full bg-pulse py-3 text-sm font-semibold text-ink transition-transform hover:brightness-110 active:scale-95 disabled:opacity-40"
          >
            Next ↓
          </button>
        </div>
      </section>

      <aside className="order-3 space-y-5" aria-label="Session signals">
        <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-widest text-muted">
          <span className="beat inline-block size-1.5 rounded-full bg-live" aria-hidden />
          online model {modelVersion === null ? "—" : `v${modelVersion}`}
        </div>
        <div>
          <h2 className="font-mono text-[11px] uppercase tracking-widest text-muted">
            what you just told it
          </h2>
          <ol data-testid="event-log" className="mt-2 space-y-1.5">
            {log.length === 0 && (
              <li className="text-sm text-muted">Swipe to start. Linger on what you like.</li>
            )}
            {log.map((e) => (
              <li
                key={e.id}
                className="flex items-center justify-between rounded-lg bg-ink-2 px-3 py-1.5 font-mono text-xs"
              >
                <span style={{ color: `hsl(${tagHue(e.tag)} 80% 65%)` }}>#{e.tag}</span>
                <span className={e.signal === "skip" ? "text-muted" : "text-paper"}>
                  {e.signal}
                </span>
                <span className="text-muted">
                  {e.signal === "like" ? "" : `${(e.ms / 1000).toFixed(1)}s`}
                </span>
              </li>
            ))}
          </ol>
        </div>
        {Object.keys(tagCounts).length > 0 && (
          <div>
            <h2 className="font-mono text-[11px] uppercase tracking-widest text-muted">
              engaged tags
            </h2>
            <div className="mt-2 flex flex-wrap gap-2">
              {Object.entries(tagCounts)
                .sort((a, b) => b[1] - a[1])
                .map(([tag, n]) => (
                  <span
                    key={tag}
                    className="rounded-full px-2.5 py-0.5 font-mono text-xs text-ink"
                    style={{ background: `hsl(${tagHue(Number(tag))} 80% 65%)` }}
                  >
                    #{tag} ×{n}
                  </span>
                ))}
            </div>
          </div>
        )}
      </aside>
    </div>
  );
}
