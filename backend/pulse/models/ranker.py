"""LightGBM ranker: P(click) and P(long_view), blended into one score.

Features are built point-in-time: user history counters and the two-tower score use only
events strictly before each row's timestamp.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from pulse.data.features import USER_CAT_COLS, ItemFeatures, Popularity, UserFeatures
from pulse.data.history import HistoryIndex
from pulse.models.tower_np import NumpyTower

FEATURES = [
    *USER_CAT_COLS,
    "item_tag", "item_duration_bucket", "item_duration_s", "item_video_type",
    "item_log_imp", "item_ctr", "item_lv_rate",
    "user_n_events", "user_ctr", "user_n_pos", "user_tag_share",
    "tower_score", "hour",
]  # fmt: skip
CATEGORICAL = [*USER_CAT_COLS, "item_tag", "item_video_type"]
LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "num_threads": 0,
}
CHUNK = 200_000


@dataclass
class RankContext:
    users: UserFeatures
    items: ItemFeatures
    pop: Popularity
    tower: NumpyTower
    history: HistoryIndex
    history_len: int


def assemble_features(
    items: ItemFeatures,
    pop_num: np.ndarray,
    user_cats: np.ndarray,  # [N, n_user_cols]
    item_ids: np.ndarray,  # [N]
    counters: np.ndarray,  # [N, 4] as HistoryIndex.counters
    tower_score: np.ndarray,  # [N]
    hours: np.ndarray,  # [N]
) -> np.ndarray:
    """The one place feature columns are laid out. Offline (HistoryIndex) and online (Redis
    state) callers both go through here, so training and serving features cannot drift."""
    return np.column_stack(
        [
            user_cats,
            items.primary_tag[item_ids],
            items.duration_bucket[item_ids],
            items.duration_s[item_ids],
            items.video_type[item_ids],
            pop_num[item_ids],
            counters,
            tower_score,
            hours,
        ]
    ).astype(np.float32)


def build_features(
    ctx: RankContext, users: np.ndarray, items: np.ndarray, times: np.ndarray, hours: np.ndarray
) -> np.ndarray:
    """[N, len(FEATURES)] float32 for logged rows, point-in-time, in chunks to bound memory."""
    pop_num = ctx.pop.numeric()
    out = []
    for s in range(0, len(users), CHUNK):
        u, i, t = users[s : s + CHUNK], items[s : s + CHUNK], times[s : s + CHUNK]
        hist, hist_w = ctx.history.recent(u, t, ctx.history_len)
        uvec = ctx.tower.encode_users(u, ctx.users.cats[u], hist, hist_w)
        out.append(
            assemble_features(
                ctx.items,
                pop_num,
                ctx.users.cats[u],
                i,
                ctx.history.counters(u, t, ctx.items.primary_tag[i]),
                (uvec * ctx.tower.item_vecs[i]).sum(1),
                hours[s : s + CHUNK],
            )
        )
    return np.concatenate(out) if out else np.zeros((0, len(FEATURES)), np.float32)


def features_for_log(ctx: RankContext, df) -> np.ndarray:
    return build_features(
        ctx,
        df["user_id"].to_numpy().astype(np.int64),
        df["video_id"].to_numpy().astype(np.int64),
        df["time_ms"].to_numpy(),
        (df["hourmin"].to_numpy() // 100).astype(np.float32),
    )


def fit_binary(
    x: np.ndarray, y: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, rounds: int = 400
) -> lgb.Booster:
    train = lgb.Dataset(x, y, feature_name=FEATURES, categorical_feature=CATEGORICAL)
    val = lgb.Dataset(x_val, y_val, reference=train)
    return lgb.train(
        LGB_PARAMS,
        train,
        num_boost_round=rounds,
        valid_sets=[val],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )


def fit_lambdarank(
    x: np.ndarray,
    rel: np.ndarray,
    users: np.ndarray,
    x_val: np.ndarray,
    rel_val: np.ndarray,
    users_val: np.ndarray,
    rounds: int = 400,
) -> lgb.Booster:
    """Per-user listwise ranker (one query = one user's rows); label = click + long_view."""

    def grouped(xx: np.ndarray, rr: np.ndarray, uu: np.ndarray) -> lgb.Dataset:
        order = np.argsort(uu, kind="stable")
        sizes = np.unique(uu[order], return_counts=True)[1]
        return lgb.Dataset(
            xx[order], rr[order], group=sizes,
            feature_name=FEATURES, categorical_feature=CATEGORICAL,
        )  # fmt: skip

    train = grouped(x, rel, users)
    val = grouped(x_val, rel_val, users_val)
    val.reference = train
    params = {**LGB_PARAMS, "objective": "lambdarank", "eval_at": [10], "min_data_in_leaf": 50}
    return lgb.train(
        params, train, num_boost_round=rounds, valid_sets=[val],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )  # fmt: skip


RANK_MODES = ("blend", "lambdarank", "tower", "tower_affinity")
TOWER_COL = FEATURES.index("tower_score")
TAG_SHARE_COL = FEATURES.index("user_tag_share")
AFFINITY_GRID = (0.02, 0.05, 0.1, 0.2, 0.4)


@dataclass
class Ranker:
    click: lgb.Booster
    long_view: lgb.Booster
    lambdarank: lgb.Booster
    blend_click: float
    mode: str = "blend"  # which score orders the feed; chosen on held-out data in train.py
    affinity_weight: float = 0.1  # lambda in tower_affinity = tower + lambda * user_tag_share

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Calibrated-ish probabilities plus both candidate ranking scores and the active one."""
        pc, plv = self.click.predict(x), self.long_view.predict(x)
        out = {
            "p_click": pc,
            "p_long_view": plv,
            "blend": self.blend_click * pc + (1 - self.blend_click) * plv,
            "lambdarank": self.lambdarank.predict(x),
            "tower": x[:, TOWER_COL],
            # Real-time session signal: share of the user's positives on this item's tag.
            "tower_affinity": x[:, TOWER_COL] + self.affinity_weight * x[:, TAG_SHARE_COL],
        }
        out["score"] = out[self.mode]
        return out

    def save(self, directory: Path) -> None:
        self.click.save_model(str(directory / "ranker_click.txt"))
        self.long_view.save_model(str(directory / "ranker_long_view.txt"))
        self.lambdarank.save_model(str(directory / "ranker_lambdarank.txt"))
        mode = {"mode": self.mode, "affinity_weight": self.affinity_weight}
        (directory / "ranker_mode.json").write_text(json.dumps(mode))

    @classmethod
    def load(cls, directory: Path, blend_click: float) -> "Ranker":
        mode = json.loads((directory / "ranker_mode.json").read_text())
        return cls(
            lgb.Booster(model_file=str(directory / "ranker_click.txt")),
            lgb.Booster(model_file=str(directory / "ranker_long_view.txt")),
            lgb.Booster(model_file=str(directory / "ranker_lambdarank.txt")),
            blend_click,
            mode["mode"],
            mode["affinity_weight"],
        )
