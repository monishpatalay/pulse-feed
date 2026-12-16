"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Card, type FeedEvent, type Persona } from "@/lib/api";
import { longViewAt, signalFor, type Signal } from "./signals";

const REFILL_BELOW = 4;
const LOG_LEN = 8;
const METRICS_POLL_MS = 5000;

export type LogEntry = { id: number; video: number; tag: number; signal: Signal; ms: number };
export type Control = "next" | "like" | "why";

/** All feed state and server I/O; the components only render it. */
export function useFeed() {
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
  const [pressed, setPressed] = useState<{ control: Control; at: number } | null>(null);
  const [likeBurst, setLikeBurst] = useState(0);
  const shownAt = useRef(0);
  // Cards already swiped past. Their view event marks them seen on the server, but a ranking
  // requested before that event is applied could still contain them.
  const shown = useRef<Set<number>>(new Set());
  const busy = useRef(false);
  const reported = useRef<number | null>(null); // video whose long view was already sent
  const latestReq = useRef(0);
  const current = queue[0];

  const flash = (control: Control) => setPressed({ control, at: performance.now() });
  const remember = (e: Omit<LogEntry, "id">) =>
    setLog((l) => [{ ...e, id: performance.now() }, ...l].slice(0, LOG_LEN));

  useEffect(() => {
    api.personas().then(setPersonas, (e: Error) => setError(e.message));
  }, []);

  // A new session per persona: the server seeds its history from that real KuaiRand user.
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
        shown.current = new Set();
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
    const id = setInterval(tick, METRICS_POLL_MS);
    return () => clearInterval(id);
  }, []);

  const send = useCallback(async (events: FeedEvent[]) => {
    try {
      await api.events(events);
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  // Re-rank everything after the card on screen. Called on a like and at the long-view mark, so
  // the card you swipe to already reflects what you just did (not one card later).
  const refreshTail = useCallback(async (session: string) => {
    const req = ++latestReq.current;
    try {
      const recs = await api.recommend(session, 10);
      if (req !== latestReq.current) return; // an older ranking must not overwrite a newer one
      setQueue((q) => {
        const keep = q.slice(0, 1);
        const skip = new Set([...shown.current, ...keep.map((c) => c.video_id)]);
        return [...keep, ...recs.filter((c) => !skip.has(c.video_id))];
      });
      setFreshIds(new Set(recs.map((c) => c.video_id)));
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  // Watching past the long-view mark is a positive: report it then, not at the swipe.
  useEffect(() => {
    if (!sid || !current) return;
    const at = longViewAt(current.card.duration_s);
    const id = setTimeout(() => {
      reported.current = current.video_id;
      const ev: FeedEvent = {
        session_id: sid,
        video_id: current.video_id,
        type: "view",
        watch_ms: Math.round(at),
        ts: Date.now(),
      };
      void send([ev]).then(() => refreshTail(sid));
    }, at);
    return () => clearTimeout(id);
  }, [sid, current, send, refreshTail]);

  const next = useCallback(async () => {
    if (!sid || !current || busy.current) return;
    busy.current = true;
    flash("next");
    setShowWhy(false);
    const watch = Math.round(performance.now() - shownAt.current);
    remember({
      video: current.video_id,
      tag: current.card.primary_tag,
      signal: signalFor(watch, current.card.duration_s),
      ms: watch,
    });
    shown.current.add(current.video_id);
    setQueue((q) => q.slice(1));
    shownAt.current = performance.now();
    // ponytail: a long view already sent at the mark is not re-sent; the extra seconds past it
    // carry no signal the server uses.
    if (reported.current !== current.video_id) {
      await send([
        {
          session_id: sid,
          video_id: current.video_id,
          type: "view",
          watch_ms: watch,
          ts: Date.now(),
        },
      ]);
    }
    try {
      await refreshTail(sid);
    } finally {
      busy.current = false;
    }
  }, [sid, current, send, refreshTail]);

  const like = useCallback(() => {
    if (!sid || !current) return;
    flash("like");
    setLikeBurst((n) => n + 1);
    if (liked.has(current.video_id)) return;
    setLiked((s) => new Set(s).add(current.video_id));
    remember({ video: current.video_id, tag: current.card.primary_tag, signal: "like", ms: 0 });
    void send([{ session_id: sid, video_id: current.video_id, type: "like", ts: Date.now() }]).then(
      () => refreshTail(sid),
    );
  }, [sid, current, liked, send, refreshTail]);

  const toggleWhy = useCallback(() => {
    flash("why");
    setShowWhy((v) => !v);
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLSelectElement || e.metaKey || e.ctrlKey) return;
      if (["ArrowDown", "j", " "].includes(e.key)) {
        e.preventDefault();
        void next();
      } else if (e.key === "l") like();
      else if (e.key === "w") toggleWhy();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [next, like, toggleWhy]);

  useEffect(() => {
    if (!sid || queue.length === 0 || queue.length >= REFILL_BELOW || busy.current) return;
    api.recommend(sid, 10).then(
      (recs) =>
        setQueue((q) => [
          ...q,
          ...recs.filter(
            (c) => !shown.current.has(c.video_id) && !q.some((x) => x.video_id === c.video_id),
          ),
        ]),
      (e: Error) => setError(e.message),
    );
  }, [sid, queue.length]);

  return {
    personas,
    persona,
    setPersona,
    current,
    upNext: queue[1],
    freshIds,
    liked,
    showWhy,
    log,
    modelVersion,
    error,
    pressed,
    likeBurst,
    next,
    like,
    toggleWhy,
  };
}

export type FeedState = ReturnType<typeof useFeed>;
