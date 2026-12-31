"""Regressions for the verified bugs in claude_codex_test.md §7, plus the Suite 11/12 API
contract gaps. Models trained on the fixture; memory bus + fakeredis."""

import json
import time

import pytest
from conftest import wait_for
from fakeredis import FakeAsyncRedis, FakeServer
from fastapi.testclient import TestClient


def _session(c: TestClient) -> str:
    return c.post("/session", json={}).json()["session_id"]


def _ids(c: TestClient, sid: str, **params) -> list[int]:
    r = c.get("/recommend", params={"session_id": sid, "k": 5, **params})
    assert r.status_code == 200, r.text
    return [x["video_id"] for x in r.json()]


def _ev(sid: str, vid: int, type_: str = "view", **kw) -> dict:
    return {"session_id": sid, "video_id": vid, "type": type_, "ts": 1, **kw}


def _applied(c: TestClient, n: int) -> bool:
    return wait_for(lambda: c.app.state.ctx.events_applied.total >= n)


# --- verified bugs -------------------------------------------------------------------------


def test_bug01_default_paging_returns_the_next_page_not_the_cached_one(client):
    """API-12: with mark_seen=true (the default), the second call must not repeat the first."""
    sid = _session(client)
    first, second = _ids(client, sid), _ids(client, sid)
    assert not set(first) & set(second)


def test_bug10_paging_alone_gives_session_keys_an_expiry(client):
    sid = _session(client)
    _ids(client, sid)  # no events: only mark_seen wrote to the session
    r = client.app.state.ctx.store.r
    for part in ("seen", "v"):
        ttl = client.portal.call(r.ttl, f"s:{sid}:{part}")
        assert 0 < ttl <= client.app.state.ctx.cfg.session_ttl_s, (part, ttl)


def test_bug07_a_like_is_never_explained_as_a_full_watch(client):
    """WHY-15: liking without watching must not produce "you watched fully" reasons."""
    ctx = client.app.state.ctx
    # Every card counts as "similar" to every other (the fixture model is too small to rely on).
    ctx.recommender._sim_cache = (ctx.holder.current.version, -1.0)
    sid = _session(client)
    liked = _ids(client, sid, mark_seen=False)[0]
    assert client.post("/events", json={"events": [_ev(sid, liked, "like")]}).status_code == 202
    assert _applied(client, 1)
    recs = client.get("/recommend", params={"session_id": sid, "k": 20}).json()
    reasons = [r["reason"] for r in recs]
    assert any("you engaged with" in x for x in reasons), reasons  # the like is still a reason
    assert not [x for x in reasons if "watched fully" in x], reasons
    # Positive control: a real long view of the same video does earn the "watched" reason.
    long = _ev(sid, liked, watch_ms=60_000)
    assert client.post("/events", json={"events": [long]}).status_code == 202
    assert _applied(client, 2)
    recs = client.get("/recommend", params={"session_id": sid, "k": 20}).json()
    assert any("watched fully" in r["reason"] for r in recs), [r["reason"] for r in recs]


# --- Suite 12: state, cache and expiry -----------------------------------------------------


def test_sta07_a_new_event_invalidates_the_cached_ranking(client):
    sid = _session(client)
    first = _ids(client, sid, mark_seen=False)
    assert _ids(client, sid, mark_seen=False) == first  # API-11: stable while nothing changes
    client.post("/events", json={"events": [_ev(sid, first[0], watch_ms=300)]})
    assert wait_for(lambda: first[0] not in _ids(client, sid, mark_seen=False))


def test_sta02_an_expired_session_answers_404(artifacts, monkeypatch):
    monkeypatch.setenv("PULSE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("PULSE_SESSION_TTL_S", "1")
    from pulse.serving.app import app

    with TestClient(app) as c:
        sid = _session(c)
        vid = _ids(c, sid)[0]
        assert c.post("/events", json={"events": [_ev(sid, vid)]}).status_code == 202
        assert c.get("/recommend", params={"session_id": sid}).status_code == 200  # renews TTL
        time.sleep(1.5)  # idle past the 1 s TTL: the expiry itself is what is under test
        assert c.get("/recommend", params={"session_id": sid}).status_code == 404
        assert c.post("/events", json={"events": [_ev(sid, vid)]}).status_code == 404


# --- Suite 11: request validation ------------------------------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        {"k": 0},
        {"k": 51},
        {"k": "ten"},
        {"session_id": ""},
        {"session_id": "x" * 65},
        {"mark_seen": "maybe"},
    ],  # fmt: skip
)
def test_api07_08_10_bad_recommend_params_are_422(client, params):
    sid = _session(client)
    assert client.get("/recommend", params={"session_id": sid, **params}).status_code == 422


def test_api06_k_bounds_are_accepted(client):
    sid = _session(client)
    assert len(_ids(client, sid, k=1)) == 1
    assert client.get("/recommend", params={"session_id": sid, "k": 50}).status_code == 200


@pytest.mark.parametrize(
    "bad",
    [
        {"video_id": -1},
        {"watch_ms": -1},
        {"watch_ms": 3_600_001},
        {"ts": -1},
        {"session_id": "bad id!"},
    ],  # fmt: skip
)
def test_api17_19_21_22_23_bad_event_fields_are_422(client, bad):
    sid = _session(client)
    assert client.post("/events", json={"events": [{**_ev(sid, 1), **bad}]}).status_code == 422


def test_api14_15_20_batch_sizes_and_max_watch(client):
    sid = _session(client)
    assert client.post("/events", json={"events": []}).status_code == 422
    batch = [_ev(sid, 1, watch_ms=3_600_000)] * 100
    assert client.post("/events", json={"events": batch}).json() == {"accepted": 100}


def test_api24_25_a_bad_batch_is_rejected_whole(client):
    sid = _session(client)
    before = client.get("/metrics").json()["events_total"]
    unknown = [_ev(sid, 1), _ev("ghost", 1)]
    assert client.post("/events", json={"events": unknown}).status_code == 404
    mixed = [_ev(sid, 1), _ev(sid, 10**6)]
    assert client.post("/events", json={"events": mixed}).status_code == 422
    assert client.get("/metrics").json()["events_total"] == before


def test_api26_server_sets_user_and_source(client):
    sid = _session(client)
    published = []
    bus = client.app.state.ctx.bus
    orig = bus.publish

    async def spy(events):
        published.extend(events)
        await orig(events)

    bus.publish = spy
    sneaky = _ev(sid, 1, user_id=7, source="replay")
    assert client.post("/events", json={"events": [sneaky]}).status_code == 202
    assert published[0].user_id is None and published[0].source == "ui"


def test_api30_malformed_json_is_a_validation_error(client):
    r = client.post("/events", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert client.get("/healthz").status_code == 200


def test_api31_32_33_health_metrics_and_stream(client):
    h = client.get("/healthz").json()
    assert h["status"] == "ok" and isinstance(h["model_version"], int)
    m = client.get("/metrics").json()
    assert {"events_total", "recommend_latency_ms", "model_version", "trainer"} <= m.keys()
    with client.stream("GET", "/metrics/stream") as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        line = next(x for x in r.iter_lines() if x.startswith("data: "))
    assert json.loads(line[len("data: ") :])["model_version"] == h["model_version"]


def test_a_resent_event_is_accepted_but_counted_once(client):
    sid = _session(client)
    like = _ev(sid, _ids(client, sid)[0], "like", id="abc-1")
    before = client.get("/metrics").json()["events_total"]
    assert client.post("/events", json={"events": [like]}).json() == {"accepted": 1}
    r = client.post("/events", json={"events": [like]})
    assert r.status_code == 202 and r.json() == {"accepted": 0}
    assert client.get("/metrics").json()["events_total"] == before + 1


def test_expired_sessions_are_swept_in_the_background(artifacts, monkeypatch):
    monkeypatch.setenv("PULSE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("PULSE_SESSION_TTL_S", "1")
    monkeypatch.setenv("PULSE_SWEEP_INTERVAL_S", "0.1")
    from pulse.serving import app as app_mod

    server = FakeServer()
    monkeypatch.setattr(
        app_mod, "connect", lambda url: FakeAsyncRedis(server=server, decode_responses=True)
    )
    with TestClient(app_mod.app) as c:
        _session(c)
        db = server.dbs[0]
        assert db._dict
        assert wait_for(lambda: not db._dict)
