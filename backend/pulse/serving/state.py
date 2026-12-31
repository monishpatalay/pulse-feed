"""Per-session user state in Redis: the millisecond layer of the real-time loop.

Keys (all expire after `ttl_s` of inactivity):
  s:{sid}:meta  hash  user_id (-1 = anonymous), created_ms
  s:{sid}:hist  list  "item:weight" of positives, newest first, capped at history_len
  s:{sid}:seen  list  item ids already shown, newest first (dedupe)
  s:{sid}:cnt   hash  events, clicks, pos, t<tag> (positives per primary tag),
                      k<tag> (quick skips per primary tag), bpos + b<tag> (persona seed counts)
  s:{sid}:rt    list  "+tag" per positive, "-tag" per quick skip, newest first (live tag share)
  s:{sid}:v     int   bumps on every applied event (cache key)
  s:{sid}:posv  set   item ids already counted as positive (a like + full watch count once)
  s:{sid}:wv    set   item ids that are positive from watching (an unlike leaves them counted)
  s:{sid}:lv    set   item ids watched past the long-view mark (the "watched fully" reason)
  ev:{sid}:{id} str   an event id already accepted (EVENT_ID_TTL_S), so a resend counts once

PULSE_REDIS_URL=memory:// uses fakeredis in-process (hosted demo); redis://... uses real Redis.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from pulse.data.history import LONG_VIEW_WEIGHT
from pulse.serving.tables import Persona, ServingTables
from pulse.stream.events import Event, derive_signals

SEEN_LEN = 200
EVENT_ID_TTL_S = 900  # a resent event is recognised for this long
RT_LEN = 50  # recent tag signals kept; 0.8**50 ~ 1e-5, so older ones would not count anyway
# ponytail: per-signal decay, not per-second. Each newer like or skip makes older ones count 0.8x,
# so a new interest surfaces within a few cards (REC-08, reports/personalization.json).
RECENCY_DECAY = 0.8
# A persona's seeded taste counts as much as a full run of live signals can (sum of 0.8**age),
# keeping its proportions: 200 seeded positives would otherwise drown every live like.
PERSONA_MASS = 1 / (1 - RECENCY_DECAY)


def connect(url: str):
    if url.startswith("memory://"):
        from fakeredis import FakeAsyncRedis

        return FakeAsyncRedis(decode_responses=True)
    from redis.asyncio import Redis

    return Redis.from_url(url, decode_responses=True)


@dataclass(frozen=True)
class UserState:
    session_id: str
    user_id: int | None
    version: int
    hist_items: np.ndarray  # [L] oldest first, -1 = pad
    hist_weights: np.ndarray  # [L]
    seen: frozenset[int]
    n_events: int
    n_clicks: int
    n_pos: int
    tag_pos: dict[int, int]
    tag_skip: dict[int, int]  # quick skips (< 1.5 s) per primary tag
    session_pos: frozenset[int] = frozenset()  # positives from this session's own events
    long_viewed: frozenset[int] = frozenset()  # of those, watched past the long-view mark
    recent: tuple[tuple[int, int], ...] = ()  # (tag, +1 positive / -1 quick skip), newest first
    tag_base: dict[int, int] = field(default_factory=dict)  # persona seed positives per tag
    n_base: int = 0  # persona seed positives

    def fully_watched(self) -> np.ndarray:
        """[L] bool: history items the user watched fully. A like has the same history weight
        as a long view, so this session's items count only if really long-viewed; persona
        history (seeded from the dataset) goes by its weight."""
        own = np.isin(self.hist_items, list(self.session_pos))
        return np.where(
            own,
            np.isin(self.hist_items, list(self.long_viewed)),
            self.hist_weights >= LONG_VIEW_WEIGHT,
        )

    def tag_share(self) -> dict[int, float]:
        """Live tag share in [-1, 1]: this session's positives minus quick skips, each weighted
        RECENCY_DECAY**age (newest = 1), plus a persona's seed shares scaled to PERSONA_MASS, over
        the sum of the tags still net positive. A recent skip cancels a recent like; a tag you only
        skip goes below neutral; a tag liked just now beats one liked before a run of another.
        (Offline logs have no skips or session order: offline it is the plain positive share.)"""
        scale = PERSONA_MASS / self.n_base if self.n_base else 0.0
        num = {t: n * scale for t, n in self.tag_base.items()}
        for age, (tag, sign) in enumerate(self.recent):
            num[tag] = num.get(tag, 0.0) + sign * RECENCY_DECAY**age
        # Over net interest, not all positives: as skips wear a tag down, the tags still liked
        # take its share. (A tag you only skip has nothing net to divide: -1.)
        den = sum(v for v in num.values() if v > 0) or 1.0
        return {t: float(np.clip(v / den, -1.0, 1.0)) for t, v in num.items()}

    def counters(self, tags: np.ndarray) -> np.ndarray:
        """Same 4 columns as HistoryIndex.counters, for N candidate items with primary `tags`."""
        share = self.tag_share()
        tag_share = np.array([share.get(int(t), 0.0) for t in tags], dtype=np.float32)
        n = len(tags)
        return np.column_stack(
            [
                np.full(n, self.n_events),
                np.full(n, self.n_clicks / max(self.n_events, 1)),
                np.full(n, self.n_pos),
                tag_share,
            ]
        ).astype(np.float32)


class StateStore:
    def __init__(self, redis, history_len: int, ttl_s: int = 86_400):
        self.r = redis
        self.history_len = history_len
        self.ttl_s = ttl_s

    @staticmethod
    def _k(sid: str, part: str) -> str:
        return f"s:{sid}:{part}"

    async def create_session(self, sid: str, persona: Persona | None) -> None:
        p = self.r.pipeline(transaction=True)
        uid = persona.user_id if persona else -1
        p.hset(
            self._k(sid, "meta"), mapping={"user_id": uid, "created_ms": int(time.time() * 1000)}
        )
        if persona:
            # Seed with the persona's real history so the feed starts personalized.
            hist = [f"{i}:{w}" for i, w in reversed(persona.history)]
            if hist:
                p.rpush(self._k(sid, "hist"), *hist)
            counts = {"events": persona.n_events, "clicks": persona.n_clicks, "pos": persona.n_pos}
            counts |= {f"t{t}": n for t, n in persona.tag_pos.items()}
            counts |= {"bpos": persona.n_pos} | {f"b{t}": n for t, n in persona.tag_pos.items()}
            p.hset(self._k(sid, "cnt"), mapping=counts)
        self._touch(p, sid)
        await p.execute()

    async def exists(self, sid: str) -> bool:
        return bool(await self.r.exists(self._k(sid, "meta")))

    async def sweep(self) -> None:
        """Free expired keys. Real Redis does this by itself; fakeredis only drops an expired key
        when it is read again, or all of them when the keys are counted (DBSIZE)."""
        await self.r.dbsize()

    @staticmethod
    def _id_key(e: Event) -> str:
        return f"ev:{e.session_id}:{e.id}"

    async def claim(self, events: list[Event]) -> list[Event]:
        """The events not accepted before, by id. Events without an id always count as new."""
        ids = [e for e in events if e.id is not None]
        if not ids:
            return events
        p = self.r.pipeline(transaction=False)
        for e in ids:
            p.set(self._id_key(e), 1, nx=True, ex=EVENT_ID_TTL_S)
        fresh = iter(await p.execute())
        return [e for e in events if e.id is None or next(fresh)]

    async def release(self, events: list[Event]) -> None:
        """Undo a claim whose events could not be published, so a resend is accepted."""
        keys = [self._id_key(e) for e in events if e.id is not None]
        if keys:
            await self.r.delete(*keys)

    def _touch(self, p, sid: str) -> None:
        for part in ("meta", "hist", "seen", "cnt", "v", "posv", "wv", "lv", "rt"):
            p.expire(self._k(sid, part), self.ttl_s)

    async def mark_seen(self, sid: str, items: list[int]) -> None:
        if not items:
            return
        p = self.r.pipeline(transaction=False)
        p.lpush(self._k(sid, "seen"), *items)
        p.ltrim(self._k(sid, "seen"), 0, SEEN_LEN - 1)
        p.incr(self._k(sid, "v"))  # a cached ranking still holds the cards just marked seen
        self._touch(p, sid)
        await p.execute()

    async def apply(self, events: list[Event], tables: ServingTables) -> int:
        """Fold a batch of events into session state, in order. Returns how many were applied."""
        events = [e for e in events if e.video_id < tables.n_items]
        applied, start = 0, 0
        for i, e in enumerate(events):  # an unlike must see every event before it applied
            if e.type == "unlike":
                applied += await self._apply(events[start:i], tables) + await self._unlike(
                    e, tables
                )
                start = i + 1
        return applied + await self._apply(events[start:], tables)

    async def _unlike(self, e: Event, tables: ServingTables) -> int:
        """Take back a like. A video also watched past the long-view mark stays a positive."""
        sid, vid = e.session_id, e.video_id
        watched = await self.r.sismember(self._k(sid, "wv"), vid)
        if not watched and await self.r.srem(self._k(sid, "posv"), vid):
            tag = int(tables.items.primary_tag[vid])
            p = self.r.pipeline(transaction=False)
            p.lrem(self._k(sid, "hist"), 0, f"{vid}:{LONG_VIEW_WEIGHT}")
            p.hincrby(self._k(sid, "cnt"), "pos", -1)
            p.hincrby(self._k(sid, "cnt"), f"t{tag}", -1)
            p.lrem(self._k(sid, "rt"), 1, f"+{tag}")
            await p.execute()
        p = self.r.pipeline(transaction=False)
        p.incr(self._k(sid, "v"))
        self._touch(p, sid)
        await p.execute()
        return 1

    async def _apply(self, events: list[Event], tables: ServingTables) -> int:
        if not events:
            return 0
        dur_ms = tables.items.duration_s * 1000
        sigs = [derive_signals(e, float(dur_ms[e.video_id])) for e in events]
        # A like and a full watch of the same video are one positive, not two: SADD says which
        # positives are a session's first for that video (one extra round trip per batch).
        first: dict[int, int] = {}
        pos_idx = [i for i, s in enumerate(sigs) if s.positive]
        if pos_idx:
            q = self.r.pipeline(transaction=False)
            for i in pos_idx:
                q.sadd(self._k(events[i].session_id, "posv"), events[i].video_id)
            first = dict(zip(pos_idx, await q.execute(), strict=True))
        p = self.r.pipeline(transaction=False)
        applied = 0
        for i, (e, s) in enumerate(zip(events, sigs, strict=True)):
            sid = e.session_id
            if e.source == "replay":
                p.hsetnx(
                    self._k(sid, "meta"), "user_id", e.user_id if e.user_id is not None else -1
                )
            p.lpush(self._k(sid, "seen"), e.video_id)
            p.ltrim(self._k(sid, "seen"), 0, SEEN_LEN - 1)
            if s.exposure:
                p.hincrby(self._k(sid, "cnt"), "events", 1)
                if not s.click:  # quick skip
                    tag = int(tables.items.primary_tag[e.video_id])
                    p.hincrby(self._k(sid, "cnt"), f"k{tag}", 1)
                    self._recent(p, sid, f"-{tag}")
            if s.click and not s.like:
                p.hincrby(self._k(sid, "cnt"), "clicks", 1)
            if s.positive and not s.like:  # watched: an unlike can't take this positive back
                p.sadd(self._k(sid, "wv"), e.video_id)
            if s.long_view:
                p.sadd(self._k(sid, "lv"), e.video_id)
            if s.positive and first[i]:
                tag = int(tables.items.primary_tag[e.video_id])
                p.lpush(self._k(sid, "hist"), f"{e.video_id}:{s.weight}")
                p.ltrim(self._k(sid, "hist"), 0, self.history_len - 1)
                p.hincrby(self._k(sid, "cnt"), "pos", 1)
                p.hincrby(self._k(sid, "cnt"), f"t{tag}", 1)
                self._recent(p, sid, f"+{tag}")
            p.incr(self._k(sid, "v"))
            self._touch(p, sid)
            applied += 1
        if applied:
            await p.execute()
        return applied

    def _recent(self, p, sid: str, signal: str) -> None:
        p.lpush(self._k(sid, "rt"), signal)
        p.ltrim(self._k(sid, "rt"), 0, RT_LEN - 1)

    async def get(self, sid: str) -> UserState | None:
        p = self.r.pipeline(transaction=False)
        p.hgetall(self._k(sid, "meta"))
        p.lrange(self._k(sid, "hist"), 0, self.history_len - 1)
        p.lrange(self._k(sid, "seen"), 0, SEEN_LEN - 1)
        p.hgetall(self._k(sid, "cnt"))
        p.get(self._k(sid, "v"))
        p.smembers(self._k(sid, "posv"))
        p.smembers(self._k(sid, "lv"))
        p.lrange(self._k(sid, "rt"), 0, RT_LEN - 1)
        meta, hist, seen, cnt, version, posv, lv, rt = await p.execute()
        if not meta:
            return None
        items = np.full(self.history_len, -1, dtype=np.int64)
        weights = np.zeros(self.history_len, dtype=np.float32)
        parsed = [h.split(":") for h in reversed(hist)]  # oldest first
        if parsed:
            items[-len(parsed) :] = [int(i) for i, _ in parsed]
            weights[-len(parsed) :] = [float(w) for _, w in parsed]
        uid = int(meta.get("user_id", -1))
        return UserState(
            session_id=sid,
            user_id=None if uid < 0 else uid,
            version=int(version or 0),
            hist_items=items,
            hist_weights=weights,
            seen=frozenset(int(x) for x in seen),
            n_events=int(cnt.get("events", 0)),
            n_clicks=int(cnt.get("clicks", 0)),
            n_pos=int(cnt.get("pos", 0)),
            tag_pos={int(k[1:]): int(v) for k, v in cnt.items() if k.startswith("t")},
            tag_base={int(k[1:]): int(v) for k, v in cnt.items() if k[0] == "b" and k != "bpos"},
            n_base=int(cnt.get("bpos", 0)),
            recent=tuple((int(x[1:]), 1 if x[0] == "+" else -1) for x in rt),
            tag_skip={int(k[1:]): int(v) for k, v in cnt.items() if k.startswith("k")},
            session_pos=frozenset(int(x) for x in posv),
            long_viewed=frozenset(int(x) for x in lv),
        )
