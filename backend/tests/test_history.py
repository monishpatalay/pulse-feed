import numpy as np
import polars as pl

from pulse.data.history import LONG_VIEW_WEIGHT, HistoryIndex


def _log(rows):
    df = pl.DataFrame(rows, schema=["user_id", "video_id", "time_ms", "is_click", "long_view"],
                      orient="row")  # fmt: skip
    return df.with_columns(
        pos=((pl.col("is_click") == 1) | (pl.col("long_view") == 1)).cast(pl.Int8)
    )


LOG = _log(
    [
        (0, 1, 100, 1, 0),
        (0, 2, 200, 0, 0),  # skip: not in history
        (0, 3, 300, 1, 1),
        (1, 4, 150, 1, 0),
        (0, 5, 400, 1, 0),
    ]
)
TAGS = np.array([0, 1, 1, 1, 3, 1])  # primary tag per item id


def test_recent_is_strictly_before_and_newest_last():
    h = HistoryIndex.from_log(LOG, TAGS, n_tags=4)
    items, w = h.recent(np.array([0, 0, 1]), np.array([300, 1000, 100]), length=3)
    assert items[0].tolist() == [-1, -1, 1]  # event at t=300 itself excluded
    assert items[1].tolist() == [1, 3, 5]
    assert w[1].tolist() == [1.0, LONG_VIEW_WEIGHT, 1.0]
    assert items[2].tolist() == [-1, -1, -1]  # user 1 has nothing before t=100


def test_counters_point_in_time():
    h = HistoryIndex.from_log(LOG, TAGS, n_tags=4)
    c = h.counters(np.array([0]), np.array([400]), tags=np.array([1]))[0]
    n_events, ctr, n_pos, tag_share = c
    assert n_events == 3 and n_pos == 2
    assert np.isclose(ctr, 2 / 3)
    assert np.isclose(tag_share, 1.0)  # items 1 and 3 are both tag 1
