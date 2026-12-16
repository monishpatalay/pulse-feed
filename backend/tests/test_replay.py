import asyncio

import numpy as np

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
