"""Per-client fixed-window rate limits for the public demo (no new dependency).

ponytail: in-process counters, so the limits apply per API process. Fine for the one-process
hosted demo; move the counters to Redis (INCR + EXPIRE) if the API is ever scaled out.
"""

import math
import time


class FixedWindow:
    def __init__(self, limit: int, window_s: float = 60.0) -> None:
        self.limit = limit  # 0 disables
        self.window_s = window_s
        self._start = 0.0
        self._counts: dict[str, int] = {}

    def hit(self, key: str, now: float | None = None) -> int:
        """Count one request; return 0 if allowed, else whole seconds until the window resets."""
        if self.limit <= 0:
            return 0
        now = time.monotonic() if now is None else now
        start = now - now % self.window_s
        if start != self._start:  # new window: every key starts over, and memory stays bounded
            self._start, self._counts = start, {}
        n = self._counts.get(key, 0) + 1
        self._counts[key] = n
        if n <= self.limit:
            return 0
        return max(1, math.ceil(start + self.window_s - now))


def client_ip(peer: str, forwarded_for: str | None, hops: int) -> str:
    """The address `hops` trusted proxies saw. Entries to the left of those are client-supplied
    and can be forged, so they are never used."""
    if hops <= 0 or not forwarded_for:
        return peer
    parts = [p.strip() for p in forwarded_for.split(",") if p.strip()]
    return parts[-min(hops, len(parts))] if parts else peer
