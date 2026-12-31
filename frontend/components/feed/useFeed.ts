"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, untilAwake, type Card, type FeedEvent, type Persona } from "@/lib/api";
import { NOTICE_AFTER_MS, Outbox } from "./outbox";
import { longViewAt, signalFor, type Signal } from "./signals";

const REFILL_BELOW = 4;
const LOG_LEN = 8;
const METRICS_POLL_MS = 5000;
const WHY_REOPEN_GUARD_MS = 400;
const BACK_LEN = 50; // cards you can swipe back through
const EMPTY_RETRY_MS = 2000; // nothing to show yet: ask again this often
const WAKING_AFTER_MS = 4000; // no session by then: the hosted API is booting, so say so

/** The server forgot the session (idle past its TTL, or restarted). */
const isGone = (e: unknown) => e instanceof ApiError && e.status === 404;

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
  // Separate, so a successful re-rank can't hide that your swipes aren't being recorded.
  const [eventError, setEventError] = useState<string | null>(null);
  const [rankError, setRankError] = useState<string | null>(null);
  const error = eventError ?? rankError;
  const [retry, setRetry] = useState(0);
  const [slowStart, setSlowStart] = useState(false);
  const [pressed, setPressed] = useState<{ control: Control; at: number } | null>(null);
  const [likeBurst, setLikeBurst] = useState(0);
  const [direction, setDirection] = useState<1 | -1>(1); // 1 = moved to the next card
  const [backCount, setBackCount] = useState(0);
  const shownAt = useRef(0);
  // Cards already swiped past. Their view event marks them seen on the server, but a ranking
  // requested before that event is applied could still contain them.
  const shown = useRef<Set<number>>(new Set());
  const busy = useRef(false);
  const reported = useRef<number | null>(null); // video whose long view was already sent
  const latestReq = useRef(0);
  // The session the feed on screen belongs to: rankings for any other one arrive late and are dropped.
  const sidRef = useRef<string | null>(null);
  const personaRef = useRef<number | null>(null);
  const renewing = useRef<Promise<string> | null>(null);
  // Sessions of the viewer on screen (more than one after a renewal).
  const ownSessions = useRef<Set<string>>(new Set());
  const rankFailingSince = useRef<number | null>(null);
  // Swipe back: cards behind you, and how many cards at the head of the queue a re-rank must keep
  // (the one on screen plus any you went back past).
  const behind = useRef<Card[]>([]);
  const pinned = useRef(1);
  const revisited = useRef<Set<number>>(new Set());
  const current = queue[0];

  const flash = (control: Control) => setPressed({ control, at: performance.now() });
  const remember = (e: Omit<LogEntry, "id">) =>
    setLog((l) => [{ ...e, id: performance.now() }, ...l].slice(0, LOG_LEN));

  useEffect(() => {
    let cancelled = false;
    untilAwake(api.personas, () => cancelled).then(
      (list) => !cancelled && setPersonas(list),
      (e: Error) => !cancelled && setRankError(e.message),
    );
    const id = setTimeout(() => setSlowStart(true), WAKING_AFTER_MS);
    return () => {
      cancelled = true;
      clearTimeout(id);
    };
  }, []);

  // A new session per persona: the server seeds its history from that real KuaiRand user.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const { session_id } = await untilAwake(
          () => api.session(persona),
          () => cancelled,
        );
        const recs = await untilAwake(
          () => api.recommend(session_id, 10),
          () => cancelled,
        );
        if (cancelled) return;
        sidRef.current = session_id;
        ownSessions.current = new Set([session_id]);
        rankFailingSince.current = null;
        personaRef.current = persona;
        setSid(session_id);
        setQueue(recs);
        setLog([]);
        setLiked(new Set());
        setFreshIds(new Set());
        shown.current = new Set();
        behind.current = [];
        setBackCount(0);
        pinned.current = 1;
        revisited.current = new Set();
        shownAt.current = performance.now();
        setEventError(null);
        setRankError(null);
      } catch (e) {
        if (!cancelled) setRankError((e as Error).message);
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

  // An expired session is replaced by a new one for the same viewer, once, however many
  // requests notice at the same time. The new session starts without the old one's history.
  const renew = useCallback(async (expired: string) => {
    if (sidRef.current !== expired) return sidRef.current!; // already replaced
    renewing.current ??= api
      .session(personaRef.current)
      .then(({ session_id }) => {
        if (sidRef.current === expired) {
          sidRef.current = session_id;
          ownSessions.current.add(session_id);
          setSid(session_id);
        }
        return sidRef.current!;
      })
      .finally(() => {
        renewing.current = null;
      });
    return renewing.current;
  }, []);

  const post = useCallback(
    async (events: FeedEvent[]) => {
      try {
        await api.events(events);
      } catch (e) {
        if (!isGone(e)) throw e;
        const expired = events[0].session_id;
        // A previous viewer's session is gone for good; its swipes say nothing about this one.
        if (!ownSessions.current.has(expired)) return;
        const s = await renew(expired);
        await api.events(events.map((ev) => ({ ...ev, session_id: s })));
      }
    },
    [renew],
  );
  const outbox = useRef<Outbox | null>(null);
  useEffect(() => () => outbox.current?.stop(), []);
  const send = useCallback(
    (events: FeedEvent[]) => (outbox.current ??= new Outbox(post, setEventError)).add(events),
    [post],
  );

  /** Shows a ranking failure only once rankings have failed for a while; null = it worked. */
  const noteRank = useCallback((startedAt: number, e: Error | null) => {
    if (!e) {
      rankFailingSince.current = null;
      setRankError(null);
      return;
    }
    rankFailingSince.current ??= startedAt;
    if (performance.now() - rankFailingSince.current >= NOTICE_AFTER_MS) setRankError(e.message);
  }, []);

  /** A ranking for the current session, and the session that served it. */
  const rank = useCallback(async (): Promise<[Card[], string]> => {
    const session = sidRef.current!;
    try {
      return [await api.recommend(session, 10), session];
    } catch (e) {
      if (!isGone(e)) throw e;
      const s = await renew(session);
      return [await api.recommend(s, 10), s];
    }
  }, [renew]);

  // Re-rank everything after the card on screen. Called on a like and at the long-view mark, so
  // the card you swipe to already reflects what you just did (not one card later).
  const refreshTail = useCallback(async () => {
    const req = ++latestReq.current;
    const startedAt = performance.now();
    try {
      const [recs, from] = await rank();
      // An older ranking, or one for a previous persona's session, must not overwrite a newer one.
      if (req !== latestReq.current || from !== sidRef.current) return;
      setQueue((q) => {
        const keep = q.slice(0, pinned.current);
        const skip = new Set([...shown.current, ...keep.map((c) => c.video_id)]);
        return [...keep, ...recs.filter((c) => !skip.has(c.video_id))];
      });
      setFreshIds(new Set(recs.map((c) => c.video_id)));
      noteRank(startedAt, null);
    } catch (e) {
      noteRank(startedAt, e as Error);
    }
  }, [rank, noteRank]);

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
      void send([ev]).then(refreshTail);
    }, at);
    return () => clearTimeout(id);
  }, [sid, current, send, refreshTail]);

  const next = useCallback(async () => {
    if (!sid || !current || busy.current) return;
    busy.current = true;
    flash("next");
    setShowWhy(false);
    const watch = Math.round(performance.now() - shownAt.current);
    const signal = signalFor(watch, current.card.duration_s);
    // Flicking past a card you came back to is navigation, not a skip of it.
    const flickedBack = revisited.current.has(current.video_id) && signal === "skip";
    if (!flickedBack) {
      remember({ video: current.video_id, tag: current.card.primary_tag, signal, ms: watch });
    }
    shown.current.add(current.video_id);
    behind.current = [...behind.current, current].slice(-BACK_LEN);
    setBackCount(behind.current.length);
    pinned.current = Math.max(1, pinned.current - 1);
    setDirection(1);
    setQueue((q) => q.slice(1));
    shownAt.current = performance.now();
    // ponytail: a long view already sent at the mark is not re-sent; the extra seconds past it
    // carry no signal the server uses.
    if (reported.current !== current.video_id && !flickedBack) {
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
      await refreshTail();
    } finally {
      busy.current = false;
    }
  }, [sid, current, send, refreshTail]);

  // Swipe down: the card you just left comes back. The one on screen stays next in line, so
  // nothing is reported for it until you actually move past it.
  const prev = useCallback(() => {
    if (!current || busy.current || behind.current.length === 0) return;
    const back = behind.current[behind.current.length - 1];
    behind.current = behind.current.slice(0, -1);
    setBackCount(behind.current.length);
    flash("next");
    setShowWhy(false);
    revisited.current.add(back.video_id);
    pinned.current += 1;
    setDirection(-1);
    setQueue((q) => [back, ...q]);
    shownAt.current = performance.now();
  }, [current]);

  // Double-tap: like only (as on Reels, double-tapping a liked video keeps it liked).
  const like = useCallback(() => {
    if (!sid || !current) return;
    flash("like");
    setLikeBurst((n) => n + 1);
    if (liked.has(current.video_id)) return;
    setLiked((s) => new Set(s).add(current.video_id));
    remember({ video: current.video_id, tag: current.card.primary_tag, signal: "like", ms: 0 });
    void send([{ session_id: sid, video_id: current.video_id, type: "like", ts: Date.now() }]).then(
      refreshTail,
    );
  }, [sid, current, liked, send, refreshTail]);

  // Heart button and L: like, or take the like back.
  const toggleLike = useCallback(() => {
    if (!sid || !current) return;
    if (!liked.has(current.video_id)) return like();
    flash("like");
    const id = current.video_id;
    setLiked((s) => {
      const n = new Set(s);
      n.delete(id);
      return n;
    });
    setLog((l) => l.filter((e) => !(e.video === id && e.signal === "like")));
    void send([{ session_id: sid, video_id: id, type: "unlike", ts: Date.now() }]).then(
      refreshTail,
    );
  }, [sid, current, liked, like, send, refreshTail]);

  // A tap on the sheet closes it on touch-down; the click that follows can land on the Why?
  // button under it and must not reopen the sheet.
  const closedAt = useRef(-Infinity); // 0 would block Why? for the first 400 ms of the page
  const closeWhy = useCallback(() => {
    closedAt.current = performance.now();
    setShowWhy(false);
  }, []);

  const toggleWhy = useCallback(() => {
    if (performance.now() - closedAt.current < WHY_REOPEN_GUARD_MS) return;
    flash("why");
    setShowWhy((v) => !v);
  }, []);

  useEffect(() => {
    // L and W ignore auto-repeat: a held key fires ~30 times a second, a strobe for a toggle.
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLSelectElement || e.metaKey || e.ctrlKey) return;
      if (["ArrowDown", "j", " "].includes(e.key)) {
        e.preventDefault();
        void next();
      } else if (["ArrowUp", "k"].includes(e.key)) {
        e.preventDefault();
        prev();
      } else if (e.key === "l" && !e.repeat) toggleLike();
      else if (e.key === "w" && !e.repeat) toggleWhy();
      else if (e.key === "Escape") closeWhy();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [next, prev, toggleLike, toggleWhy, closeWhy]);

  // Top up a short queue. An empty one keeps asking (every EMPTY_RETRY_MS) until a ranking has
  // something new: a first ranking can come back empty, or hold only cards already shown.
  // ponytail: fixed interval, no backoff; one small request every 2 s while nothing is showing.
  useEffect(() => {
    if (!sid || queue.length >= REFILL_BELOW || busy.current) return;
    const empty = queue.length === 0;
    const id = setTimeout(
      () => {
        const startedAt = performance.now();
        rank().then(
          ([recs, from]) => {
            noteRank(startedAt, null);
            if (from !== sidRef.current) return;
            const fresh = recs.filter((c) => !shown.current.has(c.video_id));
            setQueue((q) => [
              ...q,
              ...fresh.filter((c) => !q.some((x) => x.video_id === c.video_id)),
            ]);
            if (empty && fresh.length === 0) setRetry((n) => n + 1);
          },
          (e: Error) => {
            noteRank(startedAt, e);
            if (empty) setRetry((n) => n + 1);
          },
        );
      },
      empty && retry > 0 ? EMPTY_RETRY_MS : 0,
    );
    return () => clearTimeout(id);
  }, [sid, queue.length, retry, rank, noteRank]);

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
    waking: slowStart && !sid,
    pressed,
    likeBurst,
    direction,
    canGoBack: backCount > 0,
    next,
    prev,
    like,
    toggleLike,
    toggleWhy,
    closeWhy,
  };
}

export type FeedState = ReturnType<typeof useFeed>;
