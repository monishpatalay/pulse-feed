"""Offline evaluation on the random-exposure log (never trained on).

    uv run python -m pulse.eval.offline   -> reports/retrieval.json, reports/ranking.json

User state is point-in-time: each test row sees the standard-policy events (train + replay)
before its timestamp, as the live system would. Model weights are frozen at the train cutoff.
"""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from pulse.config import Settings, get_settings
from pulse.data.features import build_popularity
from pulse.eval.metrics import (
    auc_metric,
    ndcg_per_group,
    per_group_auc,
    recall_at_k,
    user_bootstrap,
    weighted_logloss,
    weighted_mean,
)
from pulse.eval.report import write_results_md
from pulse.index.faiss_index import ItemIndex
from pulse.models.ranker import RankContext, Ranker, features_for_log
from pulse.models.tower_np import NumpyTower
from pulse.pipeline import Prepared, history_for, prepare

RECALL_KS = (50, 300)


def eval_retrieval(cfg: Settings, prep: Prepared, model: NumpyTower) -> dict:
    test, raw = prep.test_log, prep.raw
    pos = test.filter(pl.col("pos") == 1).group_by("user_id").agg(pl.col("video_id").unique())
    users = pos["user_id"].to_numpy().astype(np.int64)
    positives = [np.asarray(v) for v in pos["video_id"].to_list()]
    t0 = np.full(len(users), test["time_ms"].min())
    hist, hist_w = history_for(raw.train, prep.items).recent(users, t0, cfg.history_len)
    uvec = model.encode_users(users, prep.users.cats[users], hist, hist_w)
    index = ItemIndex(model.item_vecs)
    _, top = index.search(uvec, max(RECALL_KS))
    pop_rank = np.argsort(-build_popularity(raw.train, raw.n_items).impressions)

    rows = {}
    for k in RECALL_KS:
        tower = recall_at_k(top[:, :k], positives)
        popular = recall_at_k(np.tile(pop_rank[:k], (len(users), 1)), positives)
        rows[f"recall@{k}"] = {
            "two_tower": user_bootstrap(users, weighted_mean(tower), cfg.bootstrap_samples),
            "popularity": user_bootstrap(users, weighted_mean(popular), cfg.bootstrap_samples),
            "random_expected": k / raw.n_items,
        }
    return {
        "split": "random-exposure log, positives = click or long_view",
        "user_state_as_of": "start of test window (train log only)",
        "n_users": int(len(users)),
        "n_items": raw.n_items,
        "metrics": rows,
    }


def _score_block(
    cfg: Settings, users: np.ndarray, y_click: np.ndarray, y_lv: np.ndarray, scores: dict
) -> dict:
    """scores: {'click': s, 'long_view': s, 'rank': s, 'probabilities': bool}."""
    b = cfg.bootstrap_samples
    out = {
        "auc_click": user_bootstrap(users, auc_metric(y_click, scores["click"]), b),
        "auc_long_view": user_bootstrap(users, auc_metric(y_lv, scores["long_view"]), b),
    }
    if scores["probabilities"]:
        for name, y, p in (
            ("click", y_click, scores["click"]),
            ("long_view", y_lv, scores["long_view"]),
        ):
            out[f"logloss_{name}"] = user_bootstrap(
                users, lambda w, y=y, p=p: weighted_logloss(y, p, w), b
            )
            out[f"mean_pred_{name}"] = float(np.mean(p))
    ids, aucs, sizes = per_group_auc(users, y_click, scores["rank"])
    out["gauc_click"] = user_bootstrap(
        ids, lambda w: float((aucs * sizes * w).sum() / (sizes * w).sum()), b
    )
    groups, ndcg = ndcg_per_group(users, y_click + y_lv, scores["rank"], 10)
    out["ndcg@10"] = user_bootstrap(groups, weighted_mean(ndcg), b)
    return out


def eval_ranking(cfg: Settings, prep: Prepared, model: NumpyTower, ranker: Ranker) -> dict:
    raw, test = prep.raw, prep.test_log
    standard = pl.concat([raw.train, raw.replay])
    ctx = RankContext(
        prep.users, prep.items, prep.pop, model, history_for(standard, prep.items), cfg.history_len
    )
    users = test["user_id"].to_numpy().astype(np.int64)
    items = test["video_id"].to_numpy().astype(np.int64)
    x = features_for_log(ctx, test)
    p = ranker.predict(x)
    tower = p["tower"]
    pop = build_popularity(raw.train, raw.n_items)
    y_click, y_lv = test["is_click"].to_numpy(), test["long_view"].to_numpy()
    models = {
        "popularity": {
            "click": pop.click_rate[items], "long_view": pop.long_view_rate[items],
            "rank": pop.click_rate[items], "probabilities": True,
        },
        "two_tower": {"click": tower, "long_view": tower, "rank": tower, "probabilities": False},
        f"tower_affinity (λ={ranker.affinity_weight})": {
            "click": p["tower_affinity"], "long_view": p["tower_affinity"],
            "rank": p["tower_affinity"], "probabilities": False,
        },
        "lgbm_binary_blend": {
            "click": p["p_click"], "long_view": p["p_long_view"], "rank": p["blend"],
            "probabilities": True,
        },
        "lgbm_lambdarank": {
            "click": p["lambdarank"], "long_view": p["lambdarank"], "rank": p["lambdarank"],
            "probabilities": False,
        },
    }  # fmt: skip
    return {
        "split": "random-exposure log (unbiased), users with user_id % 10 != 0",
        "n_rows": int(len(test)),
        "serving_ranker": ranker.mode
        + (f" (λ={ranker.affinity_weight})" if ranker.mode == "tower_affinity" else ""),
        "selection": "chosen by NDCG@10 on the held-out 10% of random-log users, disjoint from "
        "these rows",
        "base_rate": {"click": float(y_click.mean()), "long_view": float(y_lv.mean())},
        "ndcg_relevance": "is_click + long_view (graded 0-2), per user, users with >=1 positive",
        "models": {name: _score_block(cfg, users, y_click, y_lv, s) for name, s in models.items()},
    }


def main() -> None:
    cfg = get_settings()
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    prep = prepare(cfg)
    model = NumpyTower.load(cfg.artifacts_dir / "tower.npz")
    ranker = Ranker.load(cfg.artifacts_dir, cfg.blend_click)
    for name, fn in (("retrieval", lambda: eval_retrieval(cfg, prep, model)),
                     ("ranking", lambda: eval_ranking(cfg, prep, model, ranker))):  # fmt: skip
        t0 = time.perf_counter()
        result = fn()
        result["eval_seconds"] = round(time.perf_counter() - t0, 1)
        result["bootstrap_samples"] = cfg.bootstrap_samples
        _write(cfg.reports_dir / f"{name}.json", result)
        print(f"wrote {name}.json in {result['eval_seconds']}s", flush=True)
    write_results_md(cfg.reports_dir)


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
