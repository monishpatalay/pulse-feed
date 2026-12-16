"""Personalization baselines (test plan §7.2: REC-04..08 + session isolation). Measurement only.

    cd backend && uv run python ../scripts/personalization_baseline.py

Runs the API in-process on the full artifacts with the online trainer OFF. The artifacts are
copied without versions/, so the model is always the base model and every effect measured comes
from live session state. It follows the app's call pattern (frontend useFeed.ts): each displayed
card is the head of a fresh `/recommend?mark_seen=false` ranking minus cards already shown; the
session learns only from events, and the script waits until the API has applied them before
re-ranking.

Engage = like + a view watched to the long-view mark, as the app reports it.
Skip = a 0.5 s view (a quick skip).
A topic is a video's primary tag, named as in the app (frontend/lib/photos.json). A seeded run
starts by engaging with the topic's most-exposed video, as if the viewer had just found it. The
matched control is a fresh session that skips everything, with no seed.
Writes reports/personalization.json. No thresholds are applied (§7.2: measure first).
"""

import atexit
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# A copy without versions/: always the base model, whatever an online trainer has published since.
TMP = Path(tempfile.mkdtemp(prefix="pulse-personalization-"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)
shutil.copytree(
    ROOT / "data/artifacts", TMP / "artifacts", ignore=shutil.ignore_patterns("versions")
)
os.environ.update(
    PULSE_ARTIFACTS_DIR=str(TMP / "artifacts"),
    PULSE_RUN_TRAINER="false", PULSE_REPLAY_SPEED="0", PULSE_RATE_LIMIT_PER_MIN="0",
    PULSE_SESSION_LIMIT_PER_MIN="0", PULSE_SESSION_LIMIT_GLOBAL_PER_MIN="0",
)  # fmt: skip

from fastapi.testclient import TestClient  # noqa: E402

from pulse.serving.app import app  # noqa: E402
from pulse.stream.events import LONG_VIEW_FRACTION, LONG_VIEW_MS, SKIP_BELOW_MS  # noqa: E402

NAMES = [t["topic"] for t in json.loads((ROOT / "frontend/lib/photos.json").read_text())["tags"]]
TOPICS = ["sunset", "kitten", "rabbit", "dog", "birds", "coffee", "flowers", "mountains",
          "rainforest"]  # fmt: skip
SMALL_MAX, COMMON_MIN = 100, 300  # videos per topic counted as small (REC-06) / common (REC-05)
SWITCH_PAIRS = [("coffee", "kitten"), ("dog", "sunset"), ("birds", "rabbit")]
Policy = Callable[[str], str]  # displayed card's topic -> "engage" | "skip"


class Feed:
    """One viewer session, driven the way the app drives it."""

    ts = 0

    def __init__(self, c: TestClient):
        self.c, self.ctx = c, c.app.state.ctx
        self.sid = c.post("/session", json={}).json()["session_id"]
        self.shown: list[int] = []

    def send(self, **event) -> None:
        start = self.ctx.events_applied.total
        Feed.ts += 1
        ev = {"session_id": self.sid, "ts": Feed.ts, **event}
        assert self.c.post("/events", json={"events": [ev]}).status_code == 202
        end = time.time() + 5
        while self.ctx.events_applied.total <= start:
            assert time.time() < end, "event not applied within 5 s"
            time.sleep(0.002)

    def act(self, vid: int, how: str) -> None:
        if how == "engage":
            self.send(video_id=vid, type="like")
            # Watch to the long-view mark, as the app reports it (signals.ts longViewAt).
            dur_ms = float(self.ctx.tables.items.duration_s[vid]) * 1000
            mark = max(SKIP_BELOW_MS, min(LONG_VIEW_MS, LONG_VIEW_FRACTION * dur_ms))
            self.send(video_id=vid, type="view", watch_ms=int(mark))
        else:
            self.send(video_id=vid, type="view", watch_ms=500)

    def ranking(self) -> list[int]:
        p = {"session_id": self.sid, "k": 10, "mark_seen": False}
        return [r["video_id"] for r in self.c.get("/recommend", params=p).json()]

    def advance(self, n: int, policy: Policy) -> list[str]:
        """Show n cards, acting on each by policy; returns their topics in display order."""
        topics = []
        for _ in range(n):
            vid = next(v for v in self.ranking() if v not in self.shown)
            self.shown.append(vid)
            topics.append(NAMES[int(self.ctx.tables.items.primary_tag[vid])])
            self.act(vid, policy(topics[-1]))
        return topics


def follow(topic: str) -> Policy:
    return lambda t: "engage" if t == topic else "skip"


def main() -> None:
    with TestClient(app) as c:
        tables = c.app.state.ctx.tables
        pt, expo = tables.items.primary_tag, tables.pop.impressions
        size = {t: int((pt == NAMES.index(t)).sum()) for t in TOPICS}

        def seed(topic: str) -> int:
            ids = np.flatnonzero(pt == NAMES.index(topic))
            return int(ids[np.argmax(expo[ids])])

        def seeded(topic: str) -> Feed:
            f = Feed(c)
            f.act(seed(topic), "engage")
            return f

        cold = Feed(c).advance(12, lambda _t: "skip")  # matched control, shared by every topic
        ex: dict = {}
        ex["REC-04_five_swipe_adaptation"] = {}
        for t in TOPICS:
            s = seeded(t).advance(5, follow(t))
            ex["REC-04_five_swipe_adaptation"][t] = {
                "hits_in_5": s.count(t), "first_hit_at": s.index(t) + 1 if t in s else None,
                "control_hits_in_5": cold[:5].count(t),
            }  # fmt: skip
        ex["REC-05_common_topic_retention"] = {
            t: {"hits_in_10": seeded(t).advance(10, follow(t)).count(t),
                "control_hits_in_10": cold[:10].count(t)}
            for t in TOPICS if size[t] >= COMMON_MIN
        }  # fmt: skip
        ex["REC-06_small_topic_retention"] = {
            t: {"hits_in_12": seeded(t).advance(12, follow(t)).count(t),
                "control_hits_in_12": cold.count(t)}
            for t in TOPICS if size[t] < SMALL_MAX
        }  # fmt: skip

        # REC-07: the seed plus two more on-topic likes (3 likes), then quick-skip that topic.
        ex["REC-07_boredom_recovery"] = {}
        for t in TOPICS:
            f, likes, shown = seeded(t), 1, []
            while likes < 3 and len(shown) < 20:
                shown += f.advance(1, follow(t))
                likes += shown[-1] == t
            if likes < 3:
                ex["REC-07_boredom_recovery"][t] = {"reached_3_likes": False}
                continue
            after = f.advance(8, lambda _t: "skip")
            ex["REC-07_boredom_recovery"][t] = {
                "reached_3_likes": True, "cards_to_3_likes": len(shown),
                "first_other_topic_at": next((i + 1 for i, x in enumerate(after) if x != t), None),
                "topic_in_next_8": after.count(t),
            }  # fmt: skip

        ex["REC-08_preference_switch"] = {}
        for a, b in SWITCH_PAIRS:
            f = seeded(a)
            w1 = f.advance(10, follow(a))
            f.act(seed(b), "engage")
            w2 = f.advance(10, follow(b))
            # Control for the opposite failure: one stray B like must not take over a viewer who
            # keeps following A.
            g = seeded(a)
            g.advance(10, follow(a))
            g.act(seed(b), "engage")
            stay = g.advance(10, follow(a))
            ex["REC-08_preference_switch"][f"{a}->{b}"] = {
                "a_in_window1": w1.count(a), "b_in_window1": w1.count(b),
                "a_in_window2": w2.count(a), "b_in_window2": w2.count(b),
                "a_in_window2_if_still_following_a": stay.count(a),
            }  # fmt: skip

        # Session isolation under a frozen model: B's ranking is unchanged after A engages.
        b = Feed(c)
        before = b.ranking()
        seeded("kitten").advance(5, follow("kitten"))
        ex["session_isolation"] = {"other_session_unchanged": b.ranking() == before}

        m = c.get("/metrics").json()
        res = {
            "model": {k: m.get(k) for k in ("model_version", "ranker_mode", "affinity_weight")},
            "topic_sizes": size,
            "cold_control_topics": cold,
            "experiments": ex,
            "method": __doc__.split("\n\n", 2)[2].strip(),
        }
        out = ROOT / "reports" / "personalization.json"
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps(ex, indent=1))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
