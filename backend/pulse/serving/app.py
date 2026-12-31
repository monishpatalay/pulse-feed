"""FastAPI app: /session, /personas, /recommend, /events, /metrics, /metrics/stream, /healthz.

uv run uvicorn pulse.serving.app:app --port 8000
"""

import asyncio
import contextlib
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from pulse.config import Settings, get_settings
from pulse.metrics.stats import LatencyTracker, RateCounter
from pulse.models.ranker import Ranker
from pulse.serving.model import ModelHolder
from pulse.serving.ratelimit import FixedWindow, client_ip
from pulse.serving.recommend import Recommender
from pulse.serving.state import StateStore, connect
from pulse.serving.tables import ServingTables
from pulse.stream.bus import EventBus, make_bus
from pulse.stream.events import Event

log = logging.getLogger("pulse.api")
CACHE_MAX = 10_000  # sessions with a cached ranking; bounds memory under many sessions


@dataclass
class Ctx:
    cfg: Settings
    tables: ServingTables
    holder: ModelHolder
    recommender: Recommender
    store: StateStore
    bus: EventBus
    latency: LatencyTracker = field(default_factory=LatencyTracker)
    events_in: RateCounter = field(default_factory=RateCounter)
    events_applied: RateCounter = field(default_factory=RateCounter)
    cache: dict[str, tuple[tuple[int, int], list[dict]]] = field(default_factory=dict)
    cache_hits: int = 0
    cache_lookups: int = 0
    trainer_status: dict = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)
    calls_limit: FixedWindow = field(default_factory=lambda: FixedWindow(0))
    session_limit: FixedWindow = field(default_factory=lambda: FixedWindow(0))
    session_global_limit: FixedWindow = field(default_factory=lambda: FixedWindow(0))


async def consume_state(ctx: Ctx) -> None:
    async for batch in ctx.bus.subscribe("state"):
        try:
            ctx.events_applied.add(await ctx.store.apply(batch, ctx.tables))
        except Exception:  # keep consuming; a bad batch must not stop the feed from updating
            log.exception("failed to apply %d events", len(batch))


async def poll_models(ctx: Ctx) -> None:
    while True:
        await asyncio.sleep(ctx.cfg.model_poll_s)
        if await asyncio.to_thread(ctx.holder.refresh):
            ctx.cache.clear()
            log.info("hot-swapped to model v%s", ctx.holder.current.version)


async def sweep_sessions(ctx: Ctx) -> None:
    while True:
        await asyncio.sleep(ctx.cfg.sweep_interval_s)
        try:
            await ctx.store.sweep()
        except Exception:  # e.g. Redis briefly away; the next sweep catches up
            log.exception("failed to sweep expired sessions")


def build_ctx(cfg: Settings) -> Ctx:
    tables = ServingTables.load(cfg.artifacts_dir)
    ranker_file = cfg.artifacts_dir / "ranker_click.txt"
    ranker = Ranker.load(cfg.artifacts_dir, cfg.blend_click) if ranker_file.exists() else None
    if ranker is not None and cfg.serve_affinity_weight is not None:
        ranker.affinity_weight = cfg.serve_affinity_weight
    return Ctx(
        cfg=cfg,
        tables=tables,
        holder=ModelHolder(cfg.artifacts_dir),
        recommender=Recommender(tables, ranker, cfg.n_candidates),
        store=StateStore(connect(cfg.redis_url), cfg.history_len, cfg.session_ttl_s),
        bus=make_bus(cfg.bus_url),
        calls_limit=FixedWindow(cfg.rate_limit_per_min),
        session_limit=FixedWindow(cfg.session_limit_per_min),
        session_global_limit=FixedWindow(cfg.session_limit_global_per_min),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    ctx = build_ctx(get_settings())
    app.state.ctx = ctx
    await ctx.bus.start()
    tasks = [asyncio.create_task(poll_models(ctx)), asyncio.create_task(sweep_sessions(ctx))]
    if ctx.cfg.run_consumer:
        tasks.append(asyncio.create_task(consume_state(ctx)))
    if ctx.cfg.replay_speed > 0:
        from pulse.stream.replay import replay_loop

        tasks.append(asyncio.create_task(replay_loop(ctx, ctx.cfg.replay_speed)))
    if ctx.cfg.run_trainer:
        from pulse.online.trainer import run_in_process

        tasks.append(asyncio.create_task(run_in_process(ctx)))
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await t
        await ctx.bus.stop()


app = FastAPI(title="Pulse Feed", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=get_settings().cors_origins, allow_methods=["*"],
    allow_headers=["*"],
)  # fmt: skip


def _ctx(request: Request) -> Ctx:
    return request.app.state.ctx


def _limit(request: Request, window: FixedWindow, key: str | None = None) -> None:
    """429 once this client (or `key`, for a global budget) is over the window's limit."""
    if key is None:
        peer = request.client.host if request.client else "?"
        key = client_ip(peer, request.headers.get("x-forwarded-for"), _ctx(request).cfg.proxy_hops)
    if wait := window.hit(key):
        raise HTTPException(429, "too many requests; slow down", {"Retry-After": str(wait)})


class SessionIn(BaseModel):
    persona_user_id: int | None = None


class EventBatch(BaseModel):
    events: list[Event] = Field(min_length=1)


@app.post("/session")
async def create_session(body: SessionIn, request: Request) -> dict:
    ctx = _ctx(request)
    _limit(request, ctx.session_limit)
    _limit(request, ctx.session_global_limit, key="*")
    persona = None
    if body.persona_user_id is not None:
        persona = ctx.tables.personas.get(body.persona_user_id)
        if persona is None:
            raise HTTPException(404, "unknown persona; see GET /personas")
    sid = secrets.token_hex(8)
    await ctx.store.create_session(sid, persona)
    return {"session_id": sid, "persona_user_id": body.persona_user_id}


@app.get("/personas")
async def personas(request: Request) -> list[dict]:
    return [
        {"user_id": p.user_id, "label": p.label, "top_tags": p.top_tags, "n_pos": p.n_pos}
        for p in _ctx(request).tables.personas.values()
    ]


@app.get("/recommend")
async def recommend(
    request: Request,
    session_id: str = Query(min_length=1, max_length=64),
    k: int = Query(10, ge=1, le=50),
    # False: the client reports what it actually shows through events (the web app does, and
    # re-ranks several times per card); True: everything returned counts as seen (paging).
    mark_seen: bool = True,
) -> list[dict]:
    ctx = _ctx(request)
    _limit(request, ctx.calls_limit)
    t0 = time.perf_counter()
    state = await ctx.store.get(session_id)
    if state is None:
        raise HTTPException(404, "unknown session")
    model = ctx.holder.current  # one consistent snapshot for the whole request
    key = (state.version, model.version)
    ctx.cache_lookups += 1
    cached = ctx.cache.get(session_id)
    if cached and cached[0] == key and len(cached[1]) >= k:
        ctx.cache_hits += 1
        recs = cached[1][:k]
    else:
        recs = ctx.recommender.recommend(model, state, k, time.localtime().tm_hour)
        if len(ctx.cache) >= CACHE_MAX:  # ponytail: drop all, not LRU; it refills in one call
            ctx.cache.clear()
        ctx.cache[session_id] = (key, recs)
    if mark_seen:
        await ctx.store.mark_seen(session_id, [r["video_id"] for r in recs])
    ctx.latency.observe((time.perf_counter() - t0) * 1000)
    return recs


@app.post("/events", status_code=202)
async def post_events(batch: EventBatch, request: Request) -> dict:
    ctx = _ctx(request)
    _limit(request, ctx.calls_limit)
    if len(batch.events) > ctx.cfg.max_events_per_request:
        raise HTTPException(413, f"at most {ctx.cfg.max_events_per_request} events per request")
    n_items = ctx.tables.n_items
    if any(e.video_id >= n_items for e in batch.events):
        raise HTTPException(422, f"video_id must be < {n_items}")
    users = {}
    for sid in {e.session_id for e in batch.events}:
        state = await ctx.store.get(sid)
        if state is None:
            raise HTTPException(404, f"unknown session {sid}")
        users[sid] = state.user_id
    events = [
        e.model_copy(update={"source": "ui", "user_id": users[e.session_id]}) for e in batch.events
    ]
    events = await ctx.store.claim(events)  # drops resends of events already accepted
    if events:
        try:
            await ctx.bus.publish(events)
        except Exception:
            await ctx.store.release(events)
            raise
        ctx.events_in.add(len(events))
    return {"accepted": len(events)}


def metrics_snapshot(ctx: Ctx) -> dict:
    model = ctx.holder.current
    return {
        "ts": time.time(),
        "events_per_sec": ctx.events_in.rate(),
        "events_applied_per_sec": ctx.events_applied.rate(),
        "events_total": ctx.events_in.total,
        "events_dropped": getattr(ctx.bus, "dropped", 0),
        "recommend_latency_ms": ctx.latency.percentiles(),
        "recommend_requests": ctx.latency.count,
        "model_version": model.version,
        "model_age_s": round(ctx.holder.age_s(), 1),
        "model_swaps": ctx.holder.swaps,
        "cache_hit_rate": round(ctx.cache_hits / ctx.cache_lookups, 3)
        if ctx.cache_lookups
        else None,
        "ranker_mode": ctx.recommender.ranker.mode if ctx.recommender.ranker else "tower",
        "affinity_weight": ctx.recommender.ranker.affinity_weight
        if ctx.recommender.ranker
        else None,
        "trainer": ctx.trainer_status or model.meta,
        "uptime_s": round(time.time() - ctx.started_at, 1),
    }


@app.get("/metrics")
async def metrics(request: Request) -> dict:
    return metrics_snapshot(_ctx(request))


@app.get("/metrics/stream")
async def metrics_stream(request: Request) -> StreamingResponse:
    ctx = _ctx(request)

    async def gen() -> AsyncIterator[str]:
        while not await request.is_disconnected():
            # allow_nan=False: browsers' JSON.parse rejects NaN; fail here, not in the dashboard
            yield f"data: {json.dumps(metrics_snapshot(ctx), allow_nan=False)}\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})  # fmt: skip


@app.get("/healthz")
async def healthz(request: Request) -> dict:
    return {"status": "ok", "model_version": _ctx(request).holder.current.version}
