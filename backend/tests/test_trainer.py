"""The live trainer's memory stays bounded, however long it runs or falls behind."""

import pytest

from pulse.config import Settings
from pulse.online import trainer as trainer_mod
from pulse.online.trainer import LiveTrainer
from pulse.serving.tables import ServingTables
from pulse.stream.events import Event


def _like(sid: str, vid: int) -> Event:
    return Event(session_id=sid, video_id=vid, type="like", ts=1)


@pytest.fixture
def trainer(artifacts) -> LiveTrainer:
    return LiveTrainer(Settings(artifacts_dir=artifacts), ServingTables.load(artifacts))


def test_history_keeps_only_the_most_recently_active_sessions(trainer, monkeypatch):
    monkeypatch.setattr(trainer_mod, "MAX_SESSIONS", 3)
    trainer.observe([_like(s, 0) for s in ("a", "b", "c")])
    trainer.observe([_like("a", 1), _like("d", 0)])  # "a" is active again, so "b" is the oldest
    assert list(trainer.hist) == ["c", "a", "d"]
    assert [i for i, _ in trainer.hist["a"]] == [0, 1]


def test_backlog_keeps_only_the_newest_examples(artifacts, monkeypatch):
    monkeypatch.setattr(trainer_mod, "MAX_BACKLOG", 2)
    t = LiveTrainer(Settings(artifacts_dir=artifacts), ServingTables.load(artifacts))
    t.observe([_like("a", v) for v in (0, 1, 2)])
    assert [row[4] for row in t.drain()] == [1, 2]
    assert t.drain() == []
