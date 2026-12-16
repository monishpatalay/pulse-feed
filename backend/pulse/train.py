"""Offline training: two-tower on the early train window, LightGBM ranker on the late window.

uv run python -m pulse.train
"""

import json
import time

import numpy as np
import polars as pl

from pulse.config import get_settings
from pulse.eval.metrics import ndcg_per_group
from pulse.models.ranker import (
    AFFINITY_GRID,
    RANK_MODES,
    RankContext,
    Ranker,
    features_for_log,
    fit_binary,
    fit_lambdarank,
)
from pulse.models.two_tower import export_numpy
from pulse.pipeline import fit_tower, history_for, prepare
from pulse.serving.tables import build_tables
from pulse.stream.replay import export_replay


def main() -> None:
    cfg = get_settings()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    prep = prepare(cfg)
    timings["prepare_s"] = time.perf_counter() - t0

    # --- two-tower ---
    t0 = time.perf_counter()
    model, losses, n_examples = fit_tower(prep.tower_log, prep, cfg, prep.pop)
    print(f"tower epoch losses: {[round(x, 4) for x in losses]}", flush=True)
    model.save(cfg.artifacts_dir / "two_tower.pt")
    tower = export_numpy(model)
    tower.save(cfg.artifacts_dir / "tower.npz")
    build_tables(prep.raw.train, prep.items, prep.pop, prep.users, cfg.history_len).save(
        cfg.artifacts_dir
    )
    export_replay(prep.raw.replay, cfg.artifacts_dir)
    timings["tower_train_s"] = time.perf_counter() - t0

    # --- ranker (rows from the late window; history from the whole train log, point-in-time) ---
    t0 = time.perf_counter()
    ctx = RankContext(
        prep.users, prep.items, prep.pop, tower, history_for(prep.raw.train, prep.items),
        cfg.history_len,
    )  # fmt: skip
    last_day = prep.rank_log["date"].max()
    parts = {}
    for name, df in {
        "fit": prep.rank_log.filter(pl.col("date") < last_day),
        "val": prep.rank_log.filter(pl.col("date") == last_day),
    }.items():
        x = features_for_log(ctx, df)
        parts[name] = (
            x, df["is_click"].to_numpy(), df["long_view"].to_numpy(),
            df["user_id"].to_numpy(),
        )  # fmt: skip
    (xf, cf, lf, uf), (xv, cv, lv, uv) = parts["fit"], parts["val"]
    ranker = Ranker(
        fit_binary(xf, cf, xv, cv),
        fit_binary(xf, lf, xv, lv),
        fit_lambdarank(xf, cf + lf, uf, xv, cv + lv, uv),
        cfg.blend_click,
    )
    # Pick the feed-ordering score by per-user NDCG@10 on the selection users of the random log
    # (unbiased, disjoint from the reported test users). The standard-log validation day is
    # recorded too: on it all modes score ~0.91 and it cannot tell them apart.
    sel = prep.select_log
    sel_ctx = RankContext(
        prep.users, prep.items, prep.pop, tower,
        history_for(pl.concat([prep.raw.train, prep.raw.replay]), prep.items), cfg.history_len,
    )  # fmt: skip
    x_sel = features_for_log(sel_ctx, sel)
    sel_rel, sel_users = (sel["is_click"] + sel["long_view"]).to_numpy(), sel["user_id"].to_numpy()

    def ndcg_by_mode(x: np.ndarray, users: np.ndarray, rel: np.ndarray) -> dict[str, float]:
        out = {}
        for w in AFFINITY_GRID:  # each affinity weight is its own candidate
            ranker.affinity_weight = w
            p = ranker.predict(x)
            for m in RANK_MODES:
                key = f"tower_affinity@{w}" if m == "tower_affinity" else m
                out[key] = float(ndcg_per_group(users, rel, p[m], 10)[1].mean())
        return out

    val_ndcg = {
        "standard_val_day": ndcg_by_mode(xv, uv, cv + lv),
        "random_selection_users": ndcg_by_mode(x_sel, sel_users, sel_rel),
    }
    best = max(val_ndcg["random_selection_users"], key=val_ndcg["random_selection_users"].get)
    ranker.mode, _, w = best.partition("@")
    ranker.affinity_weight = float(w) if w else AFFINITY_GRID[0]
    ranker.save(cfg.artifacts_dir)
    timings["ranker_train_s"] = time.perf_counter() - t0

    meta = {
        "tower_examples": n_examples,
        "tower_epoch_loss": losses,
        "ranker_rows_fit": int(len(xf)),
        "ranker_rows_val": int(len(xv)),
        "ranker_best_iter": {
            "click": ranker.click.best_iteration,
            "long_view": ranker.long_view.best_iteration,
            "lambdarank": ranker.lambdarank.best_iteration,
        },
        "ranker_val_ndcg@10": val_ndcg,
        "ranker_mode": ranker.mode,
        "ranker_affinity_weight": ranker.affinity_weight,
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
        "config": json.loads(cfg.model_dump_json()),
    }
    (cfg.artifacts_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
