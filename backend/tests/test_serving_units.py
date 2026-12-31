import asyncio
import time

import numpy as np
from fakeredis import FakeAsyncRedis, FakeServer

from pulse.data.features import ItemFeatures, Popularity
from pulse.serving.rerank import diversify
from pulse.serving.state import StateStore
from pulse.serving.tables import Persona, ServingTables
from pulse.stream.bus import MemoryBus
from pulse.stream.events import Event, derive_signals


def _event(**kw) -> Event:
    base = {"session_id": "s1", "video_id": 0, "type": "view", "watch_ms": 0, "ts": 1}
    return Event(**{**base, **kw})


def test_signals_follow_prd_thresholds():
    dur = 60_000.0
    assert not derive_signals(_event(type="skip", watch_ms=1_000), dur).click
    s = derive_signals(_event(type="view", watch_ms=2_000), dur)
    assert s.click and not s.long_view and s.exposure
    assert derive_signals(_event(type="view", watch_ms=5_000), dur).long_view
    assert derive_signals(_event(type="view", watch_ms=3_000), 4_000.0).long_view  # >=70% of 4 s
    assert derive_signals(_event(type="like"), dur).weight == 2.0
    imp = derive_signals(_event(type="impression"), dur)
    assert not imp.exposure and not imp.positive


def test_diversify_caps_tag_per_window():
    tags = np.array([1] * 10 + [2] * 10 + [3] * 10)
    out = diversify(list(range(30)), tags, k=15)
    assert len(out) == 15 and len(set(out)) == 15
    for i in range(len(out) - 4):
        window = tags[out[i : i + 5]]
        assert max(np.bincount(window)) <= 2


def test_diversify_relaxes_when_only_one_tag():
    assert diversify([5, 6, 7], np.zeros(10, int), k=3) == [5, 6, 7]


def _tables(n_items: int = 20) -> ServingTables:
    tags = np.arange(n_items)[:, None] % 4 + 1
    items = ItemFeatures(
        tags=tags, primary_tag=tags[:, 0], duration_bucket=np.zeros(n_items, int),
        duration_s=np.full(n_items, 30.0, np.float32), video_type=np.ones(n_items, int), n_tags=5,
    )  # fmt: skip
    z = np.zeros(n_items, np.float32)
    return ServingTables(items, Popularity(z, z, z), np.ones((3, 2), int), {})


def test_state_store_apply_and_persona_seed():
    async def run():
        store = StateStore(FakeAsyncRedis(decode_responses=True), history_len=4)
        tables = _tables()
        persona = Persona(7, "p", [1], 10, 4, 3, {"1": 3}, [(1, 1.0), (5, 2.0)])
        await store.create_session("a", persona)
        st = await store.get("a")
        assert st.user_id == 7 and st.n_pos == 3 and st.tag_pos == {1: 3}
        assert st.hist_items.tolist() == [-1, -1, 1, 5]  # oldest first, newest last

        await store.create_session("b", None)
        evs = [
            _event(session_id="b", video_id=2, watch_ms=20_000),  # long view
            _event(session_id="b", video_id=3, type="skip", watch_ms=200),
            _event(session_id="b", video_id=10**6),  # out of catalog: ignored
        ]
        assert await store.apply(evs, tables) == 2
        st = await store.get("b")
        assert st.user_id is None and st.n_events == 2 and st.n_clicks == 1 and st.n_pos == 1
        assert st.hist_items[-1] == 2 and st.hist_weights[-1] == 2.0
        assert {2, 3} <= st.seen and st.version == 2
        assert st.counters(np.array([3, 1])).shape == (2, 4)
        assert await store.r.ttl("s:b:hist") > 0
        assert await store.get("missing") is None

    asyncio.run(run())


def test_quick_skips_cancel_likes_for_a_tag():
    async def run():
        store = StateStore(FakeAsyncRedis(decode_responses=True), history_len=4)
        tables = _tables()  # primary tag = item % 4 + 1
        await store.create_session("d", None)
        likes = [_event(session_id="d", video_id=v, type="like") for v in (2, 6)]  # tag 3
        await store.apply(likes, tables)
        st = await store.get("d")
        assert st.counters(np.array([3]))[0, 3] == 1.0  # all positives on tag 3
        skips = [_event(session_id="d", video_id=v, watch_ms=300) for v in (10, 14, 0)]
        await store.apply(skips, tables)  # two skips on tag 3, one on tag 1
        st = await store.get("d")
        assert st.tag_skip == {3: 2, 1: 1}
        share = st.counters(np.array([3, 1, 2]))[:, 3]
        # Recency-weighted: two recent skips outweigh two older likes (tag 3 goes below neutral),
        # a tag only skipped is at the floor, an untouched tag stays neutral.
        assert share[0] < 0 and share[1] == -1.0 and share[2] == 0.0

    asyncio.run(run())


def test_like_and_full_watch_of_one_video_count_once():
    async def run():
        store = StateStore(FakeAsyncRedis(decode_responses=True), history_len=4)
        tables = _tables()
        await store.create_session("c", None)
        await store.apply([_event(session_id="c", video_id=2, type="like")], tables)
        await store.apply([_event(session_id="c", video_id=2, watch_ms=20_000)], tables)
        st = await store.get("c")
        assert st.n_pos == 1 and st.tag_pos == {3: 1}
        assert (st.hist_items == 2).sum() == 1

    asyncio.run(run())


def test_unlike_undoes_a_like_but_not_a_full_watch():
    async def run():
        store = StateStore(FakeAsyncRedis(decode_responses=True), history_len=4)
        tables = _tables()
        await store.create_session("u", None)
        like = _event(session_id="u", video_id=2, type="like")
        unlike = _event(session_id="u", video_id=2, type="unlike")
        await store.apply([like], tables)
        await store.apply([unlike], tables)
        st = await store.get("u")
        assert st.n_pos == 0 and st.tag_pos.get(3, 0) == 0 and (st.hist_items == 2).sum() == 0
        assert 2 in st.seen  # still shown, so not recommended again
        # like -> unlike -> like in one batch ends liked, counted once
        await store.apply([like, unlike, like], tables)
        st = await store.get("u")
        assert st.n_pos == 1 and st.tag_pos == {3: 1} and (st.hist_items == 2).sum() == 1
        # unliking twice is harmless
        await store.apply([unlike, unlike], tables)
        assert (await store.get("u")).n_pos == 0
        # a video watched past the long-view mark stays a positive after the unlike
        await store.apply([like, _event(session_id="u", video_id=2, watch_ms=20_000)], tables)
        await store.apply([unlike], tables)
        st = await store.get("u")
        assert st.n_pos == 1 and st.tag_pos == {3: 1}

    asyncio.run(run())


def test_unlike_is_not_a_training_signal():
    from pulse.stream.events import derive_signals

    assert not derive_signals(_event(type="unlike", watch_ms=60_000), 10_000).positive


def test_memory_bus_fans_out_to_every_group():
    async def run():
        bus = MemoryBus()
        subs = {g: bus.subscribe(g) for g in ("state", "trainer")}
        # Register both groups before publishing (subscribe registers on first iteration).
        firsts = {g: asyncio.ensure_future(anext(s)) for g, s in subs.items()}
        await asyncio.sleep(0)
        await bus.publish([_event()])
        got = {g: await asyncio.wait_for(f, 1) for g, f in firsts.items()}
        assert all(len(v) == 1 for v in got.values())

    asyncio.run(run())


def test_rate_counter_window():
    from pulse.metrics.stats import LatencyTracker, RateCounter

    rc = RateCounter(window_s=10)
    rc.add(50)
    assert rc.rate() == 5.0 and rc.total == 50
    lt = LatencyTracker()
    for ms in range(1, 101):
        lt.observe(float(ms))
    assert lt.percentiles()["p95"] >= 95 and time.time() > 0


def test_recent_positives_outweigh_older_ones_in_tag_share():
    """REC-08: same counts, different order. A tag liked just now must count for more than the
    same tag liked before a long run of another, or a new interest can never surface."""

    async def run():
        store = StateStore(FakeAsyncRedis(decode_responses=True), history_len=4)
        tables = _tables()  # primary tag = item % 4 + 1: 2, 6, 10, 14 -> tag 3; 0 -> tag 1
        run_on_3 = [2, 6, 10, 14]
        for sid, order in (("new", [*run_on_3, 0]), ("old", [0, *run_on_3])):
            await store.create_session(sid, None)
            evs = [_event(session_id=sid, video_id=v, type="like") for v in order]
            await store.apply(evs, tables)
        new, old = (await store.get("new")), (await store.get("old"))
        assert new.tag_pos == old.tag_pos == {3: 4, 1: 1}
        share_new, share_old = new.counters(np.array([1]))[0, 3], old.counters(np.array([1]))[0, 3]
        assert share_new > share_old

    asyncio.run(run())


def test_persona_seed_keeps_its_shares_but_cannot_drown_a_live_like():
    async def run():
        store = StateStore(FakeAsyncRedis(decode_responses=True), history_len=4)
        persona = Persona(7, "p", [1], 400, 300, 200, {"1": 150, "2": 50}, [(1, 1.0)])
        await store.create_session("p", persona)
        st = await store.get("p")
        assert st.counters(np.array([1, 2]))[:, 3].tolist() == [0.75, 0.25]  # seed proportions
        await store.apply([_event(session_id="p", video_id=2, type="like")], _tables())  # tag 3
        share3 = (await store.get("p")).counters(np.array([3]))[0, 3]
        assert share3 > 0.1  # counted as 1 of 201 positives this was 0.005

    asyncio.run(run())


def test_sweep_frees_expired_sessions_nobody_reads_again():
    """fakeredis only drops an expired key when it is touched; replayed users never come back."""
    server = FakeServer()
    store = StateStore(FakeAsyncRedis(server=server, decode_responses=True), 5, ttl_s=1)

    async def run() -> tuple[int, int]:
        await store.apply([_event(session_id=f"u{i}", watch_ms=9000) for i in range(20)], _tables())
        await asyncio.sleep(1.2)  # idle past the TTL
        held = len(server.dbs[0]._dict)
        await store.sweep()
        return held, len(server.dbs[0]._dict)

    held, left = asyncio.run(run())
    assert held > 0 and left == 0


def test_claim_accepts_an_event_id_once_per_session():
    store = StateStore(FakeAsyncRedis(decode_responses=True), 5)

    async def run() -> list[list[str | None]]:
        a, b, no_id = _event(id="a"), _event(id="b"), _event()
        other = _event(id="a", session_id="s2")
        first = await store.claim([a, a, no_id])
        again = await store.claim([a, b, no_id, other])
        await store.release([b])
        return [[e.id for e in x] for x in (first, again, await store.claim([b]))]

    assert asyncio.run(run()) == [["a", None], ["b", None, "a"], ["b"]]
