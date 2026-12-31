"""Event schema and the UI-event -> training-signal mapping (one definition for all consumers)."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from pulse.data.history import LONG_VIEW_WEIGHT

EventType = Literal["impression", "view", "skip", "like", "unlike"]
SKIP_BELOW_MS = 1_500  # PRD §6.6: a skip is < 1.5 s on screen
LONG_VIEW_MS = 5_000  # PRD §6.6: long view is >= 5 s ...
LONG_VIEW_FRACTION = 0.7  # ... or >= 70% of the duration


class Event(BaseModel):
    """A feed interaction. `user_id` is set server-side (persona or replayed dataset user)."""

    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    video_id: int = Field(ge=0)
    type: EventType
    watch_ms: int = Field(default=0, ge=0, le=3_600_000)
    ts: int = Field(ge=0, description="client or replay timestamp, epoch ms")
    # Client-chosen, one per interaction: a resent event is recognised and counted once.
    id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    user_id: int | None = None
    source: Literal["ui", "replay"] = "ui"


@dataclass(frozen=True)
class Signals:
    exposure: bool  # counts as one KuaiRand-style exposure (view or skip)
    click: bool
    long_view: bool
    like: bool

    @property
    def positive(self) -> bool:
        return self.click or self.long_view or self.like

    @property
    def weight(self) -> float:
        return LONG_VIEW_WEIGHT if (self.long_view or self.like) else 1.0


def derive_signals(event: Event, duration_ms: float) -> Signals:
    """Labels come from watch time, not from the client's own view/skip label."""
    if event.type in ("impression", "unlike"):  # unlike only edits session state (StateStore)
        return Signals(False, False, False, False)
    if event.type == "like":
        return Signals(False, True, False, True)
    watched = event.watch_ms
    long_view = watched >= min(LONG_VIEW_MS, LONG_VIEW_FRACTION * duration_ms)
    return Signals(True, watched >= SKIP_BELOW_MS, long_view and watched >= SKIP_BELOW_MS, False)
