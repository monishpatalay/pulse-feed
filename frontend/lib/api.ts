import photos from "./photos.json";

/** Stand-in topic per anonymous KuaiRand tag id (see scripts/fetch_photos.py). */
export const tagName = (tag: number) => photos.tags[tag]?.topic ?? String(tag);
/** Rewrites "#12" in backend text (reasons, persona labels) to "#dog". */
export const nameTags = (text: string) => text.replace(/#(\d+)/g, (_, t) => `#${tagName(+t)}`);
/** Same tag -> same topic; the video id picks which photo of that topic, so it stays stable. */
export const photoFor = (videoId: number, tag: number) => {
  const list = photos.tags[tag]?.photos;
  return list?.length ? list[videoId % list.length] : null;
};

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Card = {
  video_id: number;
  score: number;
  p_click: number | null;
  reason: string;
  card: { tags: number[]; primary_tag: number; duration_s: number; views: number; ctr: number };
};

export type Persona = { user_id: number; label: string; top_tags: number[]; n_pos: number };

export type FeedEvent = {
  id?: string; // set by the Outbox: the server counts a resent event once
  session_id: string;
  video_id: number;
  type: "impression" | "view" | "skip" | "like" | "unlike";
  watch_ms?: number;
  ts: number;
};

export type Percentiles = { p50: number | null; p95: number | null; p99: number | null };

export type Metrics = {
  ts: number;
  events_per_sec: number;
  events_applied_per_sec: number;
  events_total: number;
  events_dropped: number;
  recommend_latency_ms: Percentiles;
  recommend_requests: number;
  model_version: number;
  model_age_s: number;
  model_swaps: number;
  cache_hit_rate: number | null;
  ranker_mode: string;
  trainer: Record<string, unknown>;
  uptime_s: number;
};

/** A failed API call; `status` is null when no response came back (network or timeout). */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
  }
}

// In-session calls give up after this, so a hung request can't block swiping forever. Session
// creation has none: a sleeping hosted API can take longer than this to wake up.
const REQUEST_TIMEOUT_MS = 10_000;

async function call<T>(path: string, init?: RequestInit, timeoutMs?: number): Promise<T> {
  const what = `${init?.method ?? "GET"} ${path.split("?")[0]}`;
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
      signal: timeoutMs ? AbortSignal.timeout(timeoutMs) : undefined,
    });
  } catch (e) {
    const timedOut = e instanceof DOMException && e.name === "TimeoutError";
    throw new ApiError(`${what} -> ${timedOut ? "timeout" : "network error"}`, null);
  }
  if (!res.ok) throw new ApiError(`${what} -> ${res.status}`, res.status);
  return res.json() as Promise<T>;
}

// A sleeping hosted API takes 25-42 s to boot (Cloud Run logs), and Cloud Run drops some of the
// requests that wait for it after ~10 s, with a 500 that has no CORS headers: a network error here.
const WAKE_BUDGET_MS = 60_000;
export const WAKE_RETRY_MS = 3000;

/** Repeats a page-load request while the API is unreachable; an actual answer is final. */
export async function untilAwake<T>(request: () => Promise<T>, cancelled: () => boolean) {
  const giveUpAt = performance.now() + WAKE_BUDGET_MS;
  for (;;) {
    try {
      return await request();
    } catch (e) {
      const unreachable = e instanceof ApiError && e.status === null;
      if (!unreachable || cancelled() || performance.now() >= giveUpAt) throw e;
      await new Promise((done) => setTimeout(done, WAKE_RETRY_MS));
      if (cancelled()) throw e;
    }
  }
}

export const api = {
  personas: () => call<Persona[]>("/personas"),
  session: (persona_user_id: number | null) =>
    call<{ session_id: string }>("/session", {
      method: "POST",
      body: JSON.stringify({ persona_user_id }),
    }),
  // mark_seen=false: the server learns what was shown from our events, so re-ranking several
  // times per card does not use up small topics.
  recommend: (sid: string, k = 10) =>
    call<Card[]>(
      `/recommend?session_id=${encodeURIComponent(sid)}&k=${k}&mark_seen=false`,
      undefined,
      REQUEST_TIMEOUT_MS,
    ),
  events: (events: FeedEvent[]) =>
    call<{ accepted: number }>(
      "/events",
      { method: "POST", body: JSON.stringify({ events }) },
      REQUEST_TIMEOUT_MS,
    ),
  metrics: () => call<Metrics>("/metrics"),
};

/** Stable hue per tag: golden-angle spacing keeps neighbouring tag ids far apart on the wheel. */
export const tagHue = (tag: number) => Math.round((tag * 137.508) % 360);
