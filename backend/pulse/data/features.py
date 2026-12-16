"""Static user/item feature tables. Popularity comes from a given log window only (no leakage).

KuaiRand's video_features_statistic file aggregates over the whole collection period, including
the test window, so it is deliberately NOT used.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

USER_CAT_COLS = [
    "user_active_degree", "is_lowactive_period", "is_live_streamer", "is_video_author",
    "follow_user_num_range", "fans_user_num_range", "friend_user_num_range",
    "register_days_range", *[f"onehot_feat{i}" for i in range(18)],
]  # fmt: skip
DURATION_EDGES_S = np.array([7, 15, 30, 60, 120, 300])  # -> 7 buckets
N_DURATION_BUCKETS = len(DURATION_EDGES_S) + 1
POP_PRIOR = 20.0  # pseudo-impressions for smoothed rates


@dataclass(frozen=True)
class UserFeatures:
    cats: np.ndarray  # [n_users, n_cols] int64, 0 = unknown
    cardinalities: list[int]  # per column, including the unknown slot


@dataclass(frozen=True)
class ItemFeatures:
    tags: np.ndarray  # [n_items, max_tags] int64, 0 = pad
    primary_tag: np.ndarray  # [n_items] int64
    duration_bucket: np.ndarray  # [n_items] int64
    duration_s: np.ndarray  # [n_items] float32
    video_type: np.ndarray  # [n_items] int64
    n_tags: int


@dataclass(frozen=True)
class Popularity:
    impressions: np.ndarray  # [n_items] float32
    click_rate: np.ndarray  # smoothed toward the global rate
    long_view_rate: np.ndarray

    def numeric(self) -> np.ndarray:
        """[n_items, 3] standardized-ish numeric features for the item tower / ranker."""
        return np.stack(
            [np.log1p(self.impressions) / 10.0, self.click_rate, self.long_view_rate], axis=1
        ).astype(np.float32)


def encode_column(values: pl.Series) -> tuple[np.ndarray, int]:
    vocab = {v: i + 1 for i, v in enumerate(sorted(values.drop_nulls().unique().to_list()))}
    codes = np.array([vocab.get(v, 0) for v in values.to_list()], dtype=np.int64)
    return codes, len(vocab) + 1


def build_user_features(users: pl.DataFrame) -> UserFeatures:
    cols, cards = [], []
    for c in USER_CAT_COLS:
        codes, card = encode_column(users[c].cast(pl.Utf8))
        cols.append(codes)
        cards.append(card)
    return UserFeatures(cats=np.stack(cols, axis=1), cardinalities=cards)


def build_item_features(videos: pl.DataFrame, max_tags: int) -> ItemFeatures:
    n = videos.height
    tags = np.zeros((n, max_tags), dtype=np.int64)
    for i, t in enumerate(videos["tag"].to_list()):
        if t:
            parsed = [int(x) for x in str(t).split(",") if x.strip().isdigit()][:max_tags]
            tags[i, : len(parsed)] = parsed
    dur = videos["video_duration"].cast(pl.Float64).fill_null(0.0).to_numpy() / 1000.0
    vtype, _ = encode_column(videos["video_type"].fill_null("UNKNOWN"))
    return ItemFeatures(
        tags=tags,
        primary_tag=tags[:, 0].copy(),
        duration_bucket=np.searchsorted(DURATION_EDGES_S, dur, side="right").astype(np.int64),
        duration_s=dur.astype(np.float32),
        video_type=vtype,
        n_tags=int(tags.max()) + 1,
    )


def build_popularity(log: pl.DataFrame, n_items: int) -> Popularity:
    agg = log.group_by("video_id").agg(
        n=pl.len(), clicks=pl.col("is_click").sum(), lv=pl.col("long_view").sum()
    )
    imp, clk, lv = (np.zeros(n_items, dtype=np.float64) for _ in range(3))
    ids = agg["video_id"].to_numpy()
    imp[ids], clk[ids], lv[ids] = agg["n"].to_numpy(), agg["clicks"], agg["lv"]
    g_ctr = clk.sum() / max(imp.sum(), 1)
    g_lv = lv.sum() / max(imp.sum(), 1)
    return Popularity(
        impressions=imp.astype(np.float32),
        click_rate=((clk + POP_PRIOR * g_ctr) / (imp + POP_PRIOR)).astype(np.float32),
        long_view_rate=((lv + POP_PRIOR * g_lv) / (imp + POP_PRIOR)).astype(np.float32),
    )
