import numpy as np
import polars as pl

from pulse.config import Settings
from pulse.data.features import build_item_features, build_popularity, build_user_features
from pulse.pipeline import prepare


def test_splits_are_disjoint_in_time_and_policy(raw):
    assert raw.train["date"].max() < raw.replay["date"].min()
    assert set(raw.train["is_rand"].unique()) == {0}
    assert set(raw.replay["is_rand"].unique()) == {0}
    assert set(raw.test["is_rand"].unique()) == {1}


def test_logs_sorted_and_positive_label(raw):
    assert raw.train["time_ms"].is_sorted()
    expected = ((raw.train["is_click"] == 1) | (raw.train["long_view"] == 1)).cast(pl.Int8)
    assert (raw.train["pos"] == expected).all()


def test_selection_and_test_users_disjoint(cfg: Settings):
    prep = prepare(cfg)
    sel = set(prep.select_log["user_id"].unique())
    test = set(prep.test_log["user_id"].unique())
    assert sel and test and not sel & test
    assert prep.select_log.height + prep.test_log.height == prep.raw.test.height
    assert prep.tower_log["date"].max() <= cfg.tower_end_date < prep.rank_log["date"].min()


def test_popularity_only_counts_given_window(raw):
    window = raw.train.filter(pl.col("video_id") < 10)
    pop = build_popularity(window, raw.n_items)
    assert pop.impressions[10:].sum() == 0
    assert pop.impressions[:10].sum() == window.height
    assert np.all((pop.click_rate > 0) & (pop.click_rate < 1))


def test_user_features_reserve_zero_for_unknown(raw):
    uf = build_user_features(raw.users)
    assert uf.cats.shape == (raw.n_users, len(uf.cardinalities))
    assert uf.cats.min() >= 1
    assert all(uf.cats[:, j].max() < c for j, c in enumerate(uf.cardinalities))


def test_item_features_parse_multi_tags(raw):
    items = build_item_features(raw.videos, max_tags=3)
    multi = [i for i, t in enumerate(raw.videos["tag"].to_list()) if "," in str(t)]
    assert multi, "fixture should include multi-tag videos"
    assert (items.tags[multi, 1] > 0).all()
    assert (items.primary_tag == items.tags[:, 0]).all()
