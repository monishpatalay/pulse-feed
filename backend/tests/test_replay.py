import asyncio
from types import SimpleNamespace

import numpy as np

from pulse.stream import replay as replay_mod
from pulse.stream.replay import ReplayLog, replay_batches, to_events


def _log(n: int = 6) -> ReplayLog:
    return ReplayLog(
        user_id=np.arange(n, dtype=np.int32) % 2,
        video_id=np.arange(n, dtype=np.int32),
        time_ms=np.arange(n, dtype=np.int64) * 1000,
        play_ms=np.full(n, 4000, np.int32),
        like=np.array([1] + [0] * (n - 1), np.int8),
    )


def test_to_events_maps_rows_and_likes():
    ev = to_events(_log(), 0, 2, now_ms=7)
    assert [(e.type, e.session_id, e.user_id, e.watch_ms) for e in ev] == [
        ("view", "u0", 0, 4000), ("like", "u0", 0, 0), ("view", "u1", 1, 4000),
    ]  # fmt: skip
    assert all(e.source == "replay" and e.ts == 7 for e in ev)


def test_replay_batches_emits_every_row_in_order():
    async def collect() -> list[int]:
        return [e.video_id for b in [b async for b in replay_batches(_log(), 1e6, loop=False)]
                for e in b if e.type == "view"]  # fmt: skip

    assert asyncio.run(collect()) == list(range(6))


def test_a_frozen_process_resumes_the_replay_instead_of_bursting(monkeypatch):
    """Cloud Run stops the CPU between requests while the clock runs on: the rows that came due
    meanwhile must wait their turn, not all land on the request that woke the process."""
    now = [0.0]
    clock = SimpleNamespace(monotonic=lambda: now[0], time=lambda: 0.0)
    monkeypatch.setattr(replay_mod, "time", clock)

    async def fake_sleep(s: float) -> None:
        now[0] += s

    monkeypatch.setattr(replay_mod, "asyncio", SimpleNamespace(sleep=fake_sleep))

    async def run() -> tuple[int, int]:
        batches = replay_batches(_log(1000), speed=1, loop=False)  # one row per second
        await anext(batches)
        now[0] += 600  # frozen for ten minutes
        woke = now[0]
        burst, total = 0, 1
        async for b in batches:
            views = sum(e.type == "view" for e in b)
            total += views
            if now[0] - woke < 1:
                burst += views
        return burst, total

    burst, total = asyncio.run(run())
    assert burst <= replay_mod.MAX_LAG_S + 1
    assert total == 1000  # delayed, not lost
