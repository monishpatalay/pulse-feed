"""In-process live metrics: sliding-window latency percentiles and event rates."""

import time
from collections import deque

import numpy as np


class LatencyTracker:
    def __init__(self, window_s: float = 60.0, max_samples: int = 20_000):
        self.window_s = window_s
        self.samples: deque[tuple[float, float]] = deque(maxlen=max_samples)
        self.count = 0

    def observe(self, ms: float) -> None:
        self.samples.append((time.monotonic(), ms))
        self.count += 1

    def percentiles(self) -> dict[str, float | None]:
        cutoff = time.monotonic() - self.window_s
        vals = [ms for t, ms in self.samples if t >= cutoff]
        if not vals:
            return {"p50": None, "p95": None, "p99": None}
        p50, p95, p99 = np.percentile(vals, [50, 95, 99])
        return {"p50": round(p50, 2), "p95": round(p95, 2), "p99": round(p99, 2)}


class RateCounter:
    def __init__(self, window_s: float = 10.0):
        self.window_s = window_s
        self.marks: deque[tuple[float, int]] = deque()
        self.total = 0

    def add(self, n: int = 1) -> None:
        now = time.monotonic()
        self.marks.append((now, n))
        self.total += n
        self._trim(now)

    def _trim(self, now: float) -> None:
        while self.marks and self.marks[0][0] < now - self.window_s:
            self.marks.popleft()

    def rate(self) -> float:
        self._trim(time.monotonic())
        return round(sum(n for _, n in self.marks) / self.window_s, 2)
