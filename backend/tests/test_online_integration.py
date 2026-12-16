"""Suite 13: the in-process online trainer and model hot swap, end to end through the API."""

import json

import pytest
from conftest import wait_for
from fastapi.testclient import TestClient


@pytest.fixture
def live(artifacts, monkeypatch):
    """API with the trainer running every 0.2 s and fast model polling."""
    monkeypatch.setenv("PULSE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("PULSE_MODEL_POLL_S", "0.05")
    monkeypatch.setenv("PULSE_RUN_TRAINER", "true")
    monkeypatch.setenv("PULSE_ONLINE_INTERVAL_S", "0.2")
    from pulse.serving.app import app

    with TestClient(app) as c:
        yield c


def _version(c: TestClient) -> int:
    return c.get("/healthz").json()["model_version"]


def test_ml05_06_one_positive_publishes_with_null_loss_and_valid_stream(live):
    start = _version(live)
    sid = live.post("/session", json={}).json()["session_id"]
    vid = live.get("/recommend", params={"session_id": sid, "k": 1}).json()[0]["video_id"]
    one = {"session_id": sid, "video_id": vid, "type": "view", "watch_ms": 60_000, "ts": 1}
    assert live.post("/events", json={"events": [one]}).status_code == 202
    assert wait_for(lambda: _version(live) > start, timeout=10)
    trainer = live.get("/metrics").json()["trainer"]
    assert trainer["n_examples"] == 1 and trainer["loss"] is None
    with live.stream("GET", "/metrics/stream") as r:
        line = next(x for x in r.iter_lines() if x.startswith("data: "))
    assert json.loads(line[len("data: ") :])["trainer"]["loss"] is None  # null, never NaN


def test_ml04_rankings_stay_valid_while_models_swap(live):
    start = _version(live)
    sid = live.post("/session", json={}).json()["session_id"]
    versions, codes = set(), []
    for i in range(60):
        recs = live.get("/recommend", params={"session_id": sid, "k": 5, "mark_seen": False})
        codes.append(recs.status_code)
        ids = [r["video_id"] for r in recs.json()]
        assert len(ids) == 5 and len(set(ids)) == 5
        if i % 5 == 0:  # keep the trainer fed so it publishes during the loop
            ev = {"session_id": sid, "video_id": ids[0], "type": "like", "ts": i + 1}
            live.post("/events", json={"events": [ev]})
        versions.add(_version(live))
        if len(versions) >= 3:
            break
        now = _version(live)
        wait_for(lambda v=now: _version(live) != v, timeout=0.3)
    assert set(codes) == {200}
    assert max(versions) > start and len(versions) >= 2, versions
