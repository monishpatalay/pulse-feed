"""Point-in-time user history, vectorized.

Every lookup is "as of time t, strictly before t", so features built from it never see the
label event or anything after it. Keys pack (group, time_ms) into one int64 so a single
np.searchsorted answers "how many events of this group happened before t".
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

TIME_BITS = 41  # time_ms < 2**41 (year 2039)
LONG_VIEW_WEIGHT = 2.0  # history pooling weight; click-only positives weigh 1.0


def pack(group: np.ndarray, time_ms: np.ndarray) -> np.ndarray:
    return (group.astype(np.int64) << TIME_BITS) | time_ms.astype(np.int64)


def count_before(keys: np.ndarray, group: np.ndarray, time_ms: np.ndarray) -> np.ndarray:
    hi = np.searchsorted(keys, pack(group, time_ms), side="left")
    lo = np.searchsorted(keys, pack(group, np.zeros_like(time_ms)), side="left")
    return hi - lo


@dataclass(frozen=True)
class HistoryIndex:
    pos_keys: np.ndarray  # sorted (user, time) of positive events
    pos_items: np.ndarray
    pos_weights: np.ndarray
    all_keys: np.ndarray  # sorted (user, time) of every event
    all_clicks_cum: np.ndarray  # cumulative clicks aligned with all_keys (prefix sums, len+1)
    tag_keys: np.ndarray  # sorted (user * n_tags + tag, time) of positive events
    n_tags: int

    @classmethod
    def from_log(cls, log: pl.DataFrame, primary_tag: np.ndarray, n_tags: int) -> "HistoryIndex":
        users = log["user_id"].to_numpy().astype(np.int64)
        times = log["time_ms"].to_numpy()
        items = log["video_id"].to_numpy()
        clicks = log["is_click"].to_numpy().astype(np.int64)
        pos = log["pos"].to_numpy().astype(bool)
        lv = log["long_view"].to_numpy().astype(bool)

        all_keys = pack(users, times)
        order = np.argsort(all_keys, kind="stable")
        p_keys = all_keys[pos]
        p_order = np.argsort(p_keys, kind="stable")
        weights = np.where(lv[pos], LONG_VIEW_WEIGHT, 1.0).astype(np.float32)
        tag_keys = pack(users[pos] * n_tags + primary_tag[items[pos]], times[pos])
        return cls(
            pos_keys=p_keys[p_order],
            pos_items=items[pos][p_order].astype(np.int64),
            pos_weights=weights[p_order],
            all_keys=all_keys[order],
            all_clicks_cum=np.concatenate([[0], np.cumsum(clicks[order])]),
            tag_keys=np.sort(tag_keys),
            n_tags=n_tags,
        )

    def recent(
        self, users: np.ndarray, times: np.ndarray, length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Last `length` positive items before each (user, t). Pad = -1, newest last."""
        end = np.searchsorted(self.pos_keys, pack(users, times), side="left")
        start = np.searchsorted(self.pos_keys, pack(users, np.zeros_like(times)), side="left")
        idx = end[:, None] - length + np.arange(length)[None, :]
        valid = idx >= start[:, None]
        idx = np.clip(idx, 0, max(len(self.pos_items) - 1, 0))
        if len(self.pos_items) == 0:
            return np.full(idx.shape, -1, np.int64), np.zeros(idx.shape, np.float32)
        items = np.where(valid, self.pos_items[idx], -1)
        weights = np.where(valid, self.pos_weights[idx], 0.0).astype(np.float32)
        return items, weights

    def counters(self, users: np.ndarray, times: np.ndarray, tags: np.ndarray) -> np.ndarray:
        """[N, 4]: prior events, prior click rate, prior positives, positives on this tag."""
        hi = np.searchsorted(self.all_keys, pack(users, times), side="left")
        lo = np.searchsorted(self.all_keys, pack(users, np.zeros_like(times)), side="left")
        n_events = hi - lo
        n_clicks = self.all_clicks_cum[hi] - self.all_clicks_cum[lo]
        n_pos = count_before(self.pos_keys, users, times)
        n_tag = count_before(self.tag_keys, users * self.n_tags + tags, times)
        return np.stack(
            [n_events, n_clicks / np.maximum(n_events, 1), n_pos, n_tag / np.maximum(n_pos, 1)],
            axis=1,
        ).astype(np.float32)
