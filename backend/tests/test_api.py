"""API integration test on models trained from the fixture (memory bus + fakeredis)."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pulse.models.tower_np import NumpyTower
from pulse.online.versions import publish_version

FIXTURE = Path(__file__).parent / "fixtures" / "kuairand"


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("artifacts")
    env = {**os.environ, "PULSE_RAW_DIR": str(FIXTURE), "PULSE_ARTIFACTS_DIR": str(out),
           "PULSE_EPOCHS": "2", "PULSE_BATCH_SIZE": "256"}  # fmt: skip
    subprocess.run([sys.executable, "-m", "pulse.train"], env=env, check=True, capture_output=True)
    return out


@pytest.fixture
def client(artifacts, monkeypatch):
    monkeypatch.setenv("PULSE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("PULSE_MODEL_POLL_S", "0.05")
    from pulse.serving.app import app

    with TestClient(app) as c:
        yield c


def _wait(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_feed_flow_events_update_state(client):
    personas = client.get("/personas").json()
    assert personas, "training must export at least one persona"
    sid = client.post("/session", json={}).json()["session_id"]
    recs = client.get("/recommend", params={"session_id": sid, "k": 8}).json()
    assert len(recs) == 8 and len({r["video_id"] for r in recs}) == 8
    assert all({"video_id", "score", "reason", "card"} <= r.keys() for r in recs)

    events = [{"session_id": sid, "video_id": r["video_id"], "type": "view", "watch_ms": 30_000,
               "ts": 1} for r in recs[:3]]  # fmt: skip
    assert client.post("/events", json={"events": events}).json() == {"accepted": 3}
    # Next page must not repeat what was already served.
    assert _wait(lambda: client.get("/metrics").json()["events_total"] == 3)
    nxt = client.get("/recommend", params={"session_id": sid, "k": 8}).json()
    assert not {r["video_id"] for r in recs} & {r["video_id"] for r in nxt}

    persona = personas[0]["user_id"]
    r = client.post("/session", json={"persona_user_id": persona})
    assert r.status_code == 200 and r.json()["persona_user_id"] == persona


def test_validation_errors(client):
    sid = client.post("/session", json={}).json()["session_id"]
    assert client.get("/recommend", params={"session_id": "nope"}).status_code == 404
    assert client.post("/session", json={"persona_user_id": 10**9}).status_code == 404
    bad_video = {"session_id": sid, "video_id": 10**6, "type": "view", "ts": 1}
    assert client.post("/events", json={"events": [bad_video]}).status_code == 422
    bad_type = {"session_id": sid, "video_id": 1, "type": "hack", "ts": 1}
    assert client.post("/events", json={"events": [bad_type]}).status_code == 422
    unknown = {"session_id": "ghost", "video_id": 1, "type": "view", "ts": 1}
    assert client.post("/events", json={"events": [unknown]}).status_code == 404
    too_many = [{"session_id": sid, "video_id": 1, "type": "view", "ts": 1}] * 101
    assert client.post("/events", json={"events": too_many}).status_code == 413


def test_hot_swap_picks_up_new_version(client, artifacts):
    assert client.get("/healthz").json()["model_version"] == 0
    tower = NumpyTower.load(artifacts / "tower.npz")
    publish_version(artifacts, tower, {"reason": "test"})
    assert _wait(lambda: client.get("/healthz").json()["model_version"] == 1)
    m = client.get("/metrics").json()
    assert m["model_swaps"] == 1 and m["recommend_latency_ms"].keys() == {"p50", "p95", "p99"}


def test_in_process_online_trainer_publishes_versions(artifacts, monkeypatch):
    monkeypatch.setenv("PULSE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("PULSE_MODEL_POLL_S", "0.05")
    monkeypatch.setenv("PULSE_RUN_TRAINER", "true")
    monkeypatch.setenv("PULSE_ONLINE_INTERVAL_S", "0.2")
    from pulse.serving.app import app

    with TestClient(app) as c:
        start = c.get("/healthz").json()["model_version"]
        sid = c.post("/session", json={}).json()["session_id"]
        recs = c.get("/recommend", params={"session_id": sid, "k": 5}).json()
        events = [{"session_id": sid, "video_id": r["video_id"], "type": "view",
                   "watch_ms": 30_000, "ts": 1} for r in recs]  # fmt: skip
        c.post("/events", json={"events": events})
        assert _wait(lambda: c.get("/healthz").json()["model_version"] > start, timeout=10)
        trainer = c.get("/metrics").json()["trainer"]
        assert trainer["n_examples"] >= 1 and trainer["touched_items"] >= 1


def test_liked_tag_is_served_even_when_retrieval_misses_it(artifacts, monkeypatch):
    """Small tags never make the FAISS top-N; the tag the session likes must still be served."""
    import numpy as np

    monkeypatch.setenv("PULSE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("PULSE_N_CANDIDATES", "3")
    from pulse.serving.app import app

    with TestClient(app) as c:
        ctx = app.state.ctx
        pt = ctx.recommender.tables.items.primary_tag
        sid = c.post("/session", json={}).json()["session_id"]
        model = ctx.holder.current
        pool = model.index.search(model.tower.encode_users(
            np.array([model.tower.anon]), np.zeros((1, ctx.recommender.tables.user_cats.shape[1]),
            int), np.full((1, 50), -1), np.zeros((1, 50), np.float32)), 20)[1][0]  # fmt: skip
        tags, counts = np.unique(pt, return_counts=True)
        far = [t for t, n in zip(tags, counts, strict=True) if n >= 3 and t not in set(pt[pool])]
        assert far, "fixture needs a tag outside the top-20 pool"
        vid = int(np.flatnonzero(pt == far[0])[0])
        like = [
            {"session_id": sid, "video_id": vid, "type": "like", "ts": 1},
            {"session_id": sid, "video_id": vid, "type": "view", "watch_ms": 30_000, "ts": 1},
        ]
        assert c.post("/events", json={"events": like}).status_code == 202
        assert _wait(lambda: c.get("/metrics").json()["events_total"] >= 2)
        nxt = c.get("/recommend", params={"session_id": sid, "k": 3}).json()
        assert far[0] in {r["card"]["primary_tag"] for r in nxt}


def test_recommend_without_mark_seen_keeps_unshown_cards(client):
    """The app re-ranks several times per card it shows; only cards actually shown (reported
    through events) may be hidden, or small tags run dry after a few cards."""

    def page(sid, **kw):
        return [
            r["video_id"]
            for r in client.get("/recommend", params={"session_id": sid, "k": 5, **kw}).json()
        ]

    def show(sid, vid):  # report the card as shown; once applied, it leaves the feed
        ev = {"session_id": sid, "video_id": vid, "type": "view", "watch_ms": 300, "ts": 1}
        assert client.post("/events", json={"events": [ev]}).status_code == 202

    for mark, expect_overlap in ((False, True), (True, False)):
        sid = client.post("/session", json={}).json()["session_id"]
        first = page(sid, mark_seen=mark)
        show(sid, first[0])  # card 0 was shown; cards 1-4 were only fetched
        assert _wait(lambda f=first, s=sid, m=mark: f[0] not in page(s, mark_seen=m))
        nxt = page(sid, mark_seen=mark)
        assert bool(set(first[1:]) & set(nxt)) == expect_overlap


def test_rate_limits_answer_429_with_retry_after(artifacts, monkeypatch):
    monkeypatch.setenv("PULSE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("PULSE_RATE_LIMIT_PER_MIN", "3")
    monkeypatch.setenv("PULSE_SESSION_LIMIT_PER_MIN", "2")
    from pulse.serving.app import app

    with TestClient(app) as c:
        codes = [c.post("/session", json={}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        r = c.post("/session", json={})
        assert r.status_code == 429 and 0 < int(r.headers["retry-after"]) <= 60
        codes = [c.get("/recommend", params={"session_id": "x"}).status_code for _ in range(4)]
        assert codes[-1] == 429 and 429 not in codes[:3]
        ev = {"session_id": "x", "video_id": 1, "type": "like", "ts": 1}
        assert c.post("/events", json={"events": [ev]}).status_code == 429  # shares the budget
        assert c.get("/healthz").status_code == 200
        assert c.get("/personas").status_code == 200
