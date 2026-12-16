"""Shared artifact building: features, history, tower training data. Used by train/eval/serving."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from pulse.config import Settings
from pulse.data.features import (
    ItemFeatures,
    Popularity,
    UserFeatures,
    build_item_features,
    build_popularity,
    build_user_features,
)
from pulse.data.history import HistoryIndex
from pulse.data.load import RawData, load_raw
from pulse.models.two_tower import TowerBatch


@dataclass
class Prepared:
    raw: RawData
    users: UserFeatures
    items: ItemFeatures
    pop: Popularity  # from the tower window only
    tower_log: pl.DataFrame
    rank_log: pl.DataFrame
    select_log: pl.DataFrame  # random-exposure rows of held-out users: model selection only
    test_log: pl.DataFrame  # random-exposure rows of all other users: reported metrics


SELECT_USER_MOD = 10  # users with user_id % 10 == 0 form the selection set (~10%)


def prepare(cfg: Settings) -> Prepared:
    raw = load_raw(cfg.raw_dir)
    tower_log = raw.train.filter(pl.col("date") <= cfg.tower_end_date)
    rank_log = raw.train.filter(pl.col("date") > cfg.tower_end_date)
    return Prepared(
        raw=raw,
        users=build_user_features(raw.users),
        items=build_item_features(raw.videos, cfg.max_tags),
        pop=build_popularity(tower_log, raw.n_items),
        tower_log=tower_log,
        rank_log=rank_log,
        select_log=raw.test.filter(pl.col("user_id") % SELECT_USER_MOD == 0),
        test_log=raw.test.filter(pl.col("user_id") % SELECT_USER_MOD != 0),
    )


def history_for(log: pl.DataFrame, items: ItemFeatures) -> HistoryIndex:
    return HistoryIndex.from_log(log, items.primary_tag, max(items.n_tags, 70))


def tower_examples(
    log: pl.DataFrame, history: HistoryIndex, users: UserFeatures, history_len: int
) -> TowerBatch:
    """Positive events of `log`, each with the user's history strictly before it."""
    pos = log.filter(pl.col("pos") == 1)
    u = pos["user_id"].to_numpy().astype(np.int64)
    t = pos["time_ms"].to_numpy()
    hist, hist_w = history.recent(u, t, history_len)
    return TowerBatch(u, users.cats[u], hist, hist_w, pos["video_id"].to_numpy().astype(np.int64))
