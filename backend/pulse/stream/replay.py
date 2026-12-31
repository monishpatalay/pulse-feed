"""Replay the held-out standard log (04-22..05-08) as live traffic, time-compressed.

    uv run python -m pulse.stream.replay --bus kafka://localhost:19092 --speed 600

Each dataset user becomes session "u{user_id}"; play_time_ms becomes watch_ms, so the consumer
derives the same click/long-view labels as for UI events. A liked row also emits a "like".
In the hosted demo (no Kafka) the API runs `replay_loop` in-process when PULSE_REPLAY_SPEED > 0.
"""

import argparse
import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from pulse.config import get_settings
from pulse.stream.bus import EventBus, make_bus
from pulse.stream.events import Event

log = logging.getLogger(__name__)
REPLAY_FILE = "replay_events.npz"
MAX_BATCH = 500
TICK_S = 0.1
MAX_LAG_S = 2.0  # most wall time the replay catches up on after the process was stopped


@dataclass(frozen=True)
class ReplayLog:
    user_id: np.ndarray
    video_id: np.ndarray
    time_ms: np.ndarray
    play_ms: np.ndarray
    like: np.ndarray

    def __len__(self) -> int:
        return len(self.time_ms)


def export_replay(replay: pl.DataFrame, artifacts_dir: Path) -> Path:
    """Compact copy of the replay log, so the deployed image needs no raw dataset."""
    path = artifacts_dir / REPLAY_FILE
    np.savez_compressed(
        path,
        user_id=replay["user_id"].to_numpy().astype(np.int32),
        video_id=replay["video_id"].to_numpy().astype(np.int32),
        time_ms=replay["time_ms"].to_numpy().astype(np.int64),
        play_ms=replay["play_time_ms"].fill_null(0).clip(0, 3_600_000).to_numpy().astype(np.int32),
        like=replay["is_like"].to_numpy().astype(np.int8),
    )
    return path


def load_replay(artifacts_dir: Path) -> ReplayLog:
    with np.load(artifacts_dir / REPLAY_FILE) as z:
        return ReplayLog(**{k: z[k] for k in ReplayLog.__dataclass_fields__})


def to_events(r: ReplayLog, lo: int, hi: int, now_ms: int) -> list[Event]:
    out = []
    for i in range(lo, hi):
        uid, vid = int(r.user_id[i]), int(r.video_id[i])
        base = dict(session_id=f"u{uid}", video_id=vid, ts=now_ms, user_id=uid, source="replay")
        out.append(Event(type="view", watch_ms=int(r.play_ms[i]), **base))
        if r.like[i]:
            out.append(Event(type="like", **base))
    return out


async def replay_batches(r: ReplayLog, speed: float, loop: bool = True) -> AsyncIterator[list]:
    """Yield events on a clock running `speed` x faster than the dataset's own timestamps.

    The clock pauses while the process can't run: Cloud Run stops the CPU between requests, and
    replaying everything that came due meanwhile would stall the request that woke it. No row is
    skipped; the rest of the log just plays later."""
    while True:
        t0_data, t0_wall, i = int(r.time_ms[0]), time.monotonic(), 0
        while i < len(r):
            lag_s = time.monotonic() - t0_wall - (int(r.time_ms[i]) - t0_data) / 1000 / speed
            t0_wall += max(0.0, lag_s - MAX_LAG_S)
            due = t0_data + (time.monotonic() - t0_wall) * 1000 * speed
            j = min(int(np.searchsorted(r.time_ms, due, side="right")), i + MAX_BATCH)
            if j > i:
                yield to_events(r, i, j, int(time.time() * 1000))
                i = j
            else:
                await asyncio.sleep(TICK_S)
        if not loop:
            return


async def replay_loop(ctx, speed: float) -> None:
    """In-process replay for the hosted demo: publish straight to the API's bus."""
    r = load_replay(ctx.cfg.artifacts_dir)
    log.info("replaying %d events at %.0fx", len(r), speed)
    async for events in replay_batches(r, speed):
        await ctx.bus.publish(events)
        ctx.events_in.add(len(events))


async def run(bus: EventBus, r: ReplayLog, speed: float, limit: int | None) -> int:
    await bus.start()
    sent = 0
    try:
        async for events in replay_batches(r, speed, loop=False):
            await bus.publish(events)
            sent += len(events)
            if limit is not None and sent >= limit:
                break
    finally:
        await bus.stop()
    return sent


def main() -> None:
    cfg = get_settings()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bus", default=cfg.bus_url)
    ap.add_argument("--speed", type=float, default=600.0, help="dataset seconds per wall second")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many events")
    args = ap.parse_args()
    if args.bus.startswith("memory://"):
        raise SystemExit(
            "a standalone replay needs a shared bus, e.g. --bus kafka://localhost:19092"
        )
    r = load_replay(cfg.artifacts_dir)
    t0 = time.perf_counter()
    sent = asyncio.run(run(make_bus(args.bus), r, args.speed, args.limit))
    print(f"published {sent} events in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
