"""Offline training: two-tower on the early train window, LightGBM ranker on the late window.

uv run python -m pulse.train
"""

import json
import time

import numpy as np
import polars as pl
import torch

from pulse.config import get_settings
from pulse.eval.metrics import ndcg_per_group
from pulse.models.ranker import (
    RANK_MODES,
    RankContext,
    Ranker,
    features_for_log,
    fit_binary,
    fit_lambdarank,
)
from pulse.models.two_tower import build_model, export_numpy, item_log_q, train_steps
from pulse.pipeline import history_for, prepare, tower_examples


def main() -> None:
    cfg = get_settings()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    prep = prepare(cfg)
    timings["prepare_s"] = time.perf_counter() - t0

    # --- two-tower ---
    t0 = time.perf_counter()
    tower_hist = history_for(prep.tower_log, prep.items)
    ex = tower_examples(prep.tower_log, tower_hist, prep.users, cfg.history_len)
    model = build_model(prep.users, prep.items, prep.pop, cfg.emb_dim)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    log_q = item_log_q(ex.items, prep.raw.n_items)
    losses = []
    for epoch in range(cfg.epochs):
        ep = train_steps(
            model, opt, ex, log_q,
            batch_size=cfg.batch_size, temperature=cfg.temperature,
            id_dropout=cfg.user_id_dropout, rng=rng,
        )  # fmt: skip
        losses.append(float(np.mean(ep)))
        print(f"tower epoch {epoch + 1}/{cfg.epochs} loss={losses[-1]:.4f}", flush=True)
    model.save(cfg.artifacts_dir / "two_tower.pt")
    tower = export_numpy(model)
    tower.save(cfg.artifacts_dir / "tower.npz")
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
    sel_preds = ranker.predict(features_for_log(sel_ctx, sel))
    sel_rel, sel_users = (sel["is_click"] + sel["long_view"]).to_numpy(), sel["user_id"].to_numpy()
    val_preds = ranker.predict(xv)
    val_ndcg = {
        "standard_val_day": {
            m: float(ndcg_per_group(uv, cv + lv, val_preds[m], 10)[1].mean()) for m in RANK_MODES
        },
        "random_selection_users": {
            m: float(ndcg_per_group(sel_users, sel_rel, sel_preds[m], 10)[1].mean())
            for m in RANK_MODES
        },
    }
    ranker.mode = max(RANK_MODES, key=lambda m: val_ndcg["random_selection_users"][m])
    ranker.save(cfg.artifacts_dir)
    timings["ranker_train_s"] = time.perf_counter() - t0

    meta = {
        "tower_examples": len(ex),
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
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
        "config": json.loads(cfg.model_dump_json()),
    }
    (cfg.artifacts_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
