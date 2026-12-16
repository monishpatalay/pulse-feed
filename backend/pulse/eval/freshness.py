"""Freshness experiment (PRD §7): does updating the model online beat daily retraining?

    uv run python -m pulse.eval.freshness   -> reports/freshness.json, reports/freshness.png

All arms start from a two-tower trained on the full train log (04-09..04-21) and are scored on
the same rows, with user state (history) point-in-time from standard-policy events before each row:
  A0 static weights, user history frozen at the end of training (no real-time layer at all)
  A  static weights, live per-event user history (real-time layer 1 only)
  B  daily retrain from scratch at each day boundary of the replay window (all data so far)
  C  online: replay events in time order; every interval, score the interval's rows with the
     current model (prequential), then run OnlineUpdater on that interval's positives.
Evaluation sets: the random-exposure test users (unbiased) and the replay events themselves.
"""

import json
import time
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from pulse.config import Settings, get_settings
from pulse.data.features import build_popularity
from pulse.data.history import HistoryIndex
from pulse.eval.metrics import auc_metric, ndcg_per_group, per_group_auc, user_bootstrap
from pulse.eval.report import write_results_md
from pulse.models.tower_np import NumpyTower
from pulse.models.two_tower import TwoTower, export_numpy, item_log_q
from pulse.online.updater import OnlineUpdater
from pulse.pipeline import Prepared, fit_tower, history_for, prepare, tower_examples

MIN_MS = 60_000
SCORE_CHUNK = 20_000


@dataclass(frozen=True)
class Rows:
    users: np.ndarray
    items: np.ndarray
    times: np.ndarray
    dates: np.ndarray
    click: np.ndarray
    rel: np.ndarray  # click + long_view

    @classmethod
    def of(cls, df: pl.DataFrame) -> "Rows":
        return cls(
            df["user_id"].to_numpy().astype(np.int64),
            df["video_id"].to_numpy().astype(np.int64),
            df["time_ms"].to_numpy(),
            df["date"].to_numpy(),
            df["is_click"].to_numpy(),
            (df["is_click"] + df["long_view"]).to_numpy(),
        )


@dataclass
class Ctx:
    cfg: Settings
    prep: Prepared
    hist: HistoryIndex  # train + replay standard events, point-in-time
    test: Rows
    replay: Rows


def score(ctx: Ctx, tower: NumpyTower, rows: Rows, idx: np.ndarray, as_of: int | None = None):
    out = np.empty(len(idx), np.float32)
    for s in range(0, len(idx), SCORE_CHUNK):
        sl = idx[s : s + SCORE_CHUNK]
        u = rows.users[sl]
        t = rows.times[sl] if as_of is None else np.full(len(sl), as_of)
        h, w = ctx.hist.recent(u, t, ctx.cfg.history_len)
        uv = tower.encode_users(u, ctx.prep.users.cats[u], h, w)
        out[s : s + len(sl)] = (uv * tower.item_vecs[rows.items[sl]]).sum(1)
    return out


def run_static(ctx: Ctx, tower: NumpyTower, frozen: bool) -> dict:
    as_of = int(ctx.prep.raw.train["time_ms"].max()) + 1 if frozen else None
    return {
        name: score(ctx, tower, rows, np.arange(len(rows.users)), as_of)
        for name, rows in (("test", ctx.test), ("replay", ctx.replay))
    }


def run_daily(ctx: Ctx, base: TwoTower) -> tuple[dict, dict]:
    raw = ctx.prep.raw
    out = {"test": np.empty(len(ctx.test.users), np.float32),
           "replay": np.empty(len(ctx.replay.users), np.float32)}  # fmt: skip
    timings = []
    days = np.unique(np.r_[ctx.test.dates, ctx.replay.dates])
    for d in days:
        if d == days[0]:
            model = base
        else:
            t0 = time.perf_counter()
            log = pl.concat([raw.train, raw.replay.filter(pl.col("date") < d)])
            model, _, _ = fit_tower(log, ctx.prep, ctx.cfg, build_popularity(log, raw.n_items))
            timings.append(time.perf_counter() - t0)
            print(f"  daily retrain for {d}: {timings[-1]:.1f}s", flush=True)
        tower = export_numpy(model)
        for name, rows in (("test", ctx.test), ("replay", ctx.replay)):
            idx = np.flatnonzero(rows.dates == d)
            out[name][idx] = score(ctx, tower, rows, idx)
    return out, {"retrains": len(timings), "mean_retrain_s": round(float(np.mean(timings)), 1)}


def run_online(
    ctx: Ctx, base_path, interval_min: int, sparse_only: bool, expiry_days: float | None, lr: float
) -> tuple[dict, dict]:
    raw, cfg = ctx.prep.raw, ctx.cfg
    model = TwoTower.load(base_path)
    train_pos = raw.train.filter(pl.col("pos") == 1)["video_id"].to_numpy()
    up = OnlineUpdater(
        model, item_log_q(train_pos, raw.n_items), lr=lr, steps=cfg.online_steps,
        batch_size=cfg.batch_size, temperature=cfg.temperature, sparse_only=sparse_only,
        expiry_days=expiry_days, seed=cfg.seed,
    )  # fmt: skip
    up.mark_seen(raw.train["user_id"].to_numpy(), raw.train["video_id"].to_numpy(),
                 raw.train["time_ms"].to_numpy())  # fmt: skip
    step = interval_min * MIN_MS
    t_start = min(ctx.replay.times.min(), ctx.test.times.min())
    t_end = max(ctx.replay.times.max(), ctx.test.times.max()) + 1
    bounds = np.arange(t_start, t_end + step, step)
    out = {"test": np.empty(len(ctx.test.users), np.float32),
           "replay": np.empty(len(ctx.replay.users), np.float32)}  # fmt: skip
    rep_df = raw.replay  # sorted by time_ms, aligned with ctx.replay
    tower = up.export()
    n_ex, train_s, touched = [], 0.0, []
    for s, e in zip(bounds[:-1], bounds[1:], strict=True):
        for name, rows in (("test", ctx.test), ("replay", ctx.replay)):
            lo, hi = np.searchsorted(rows.times, [s, e])
            if hi > lo:
                idx = np.arange(lo, hi)
                out[name][idx] = score(ctx, tower, rows, idx)
        lo, hi = np.searchsorted(ctx.replay.times, [s, e])
        if hi == lo:
            continue
        sl = rep_df.slice(lo, hi - lo)
        up.mark_seen(ctx.replay.users[lo:hi], ctx.replay.items[lo:hi], ctx.replay.times[lo:hi])
        ex = tower_examples(sl, ctx.hist, ctx.prep.users, cfg.history_len)
        t0 = time.perf_counter()
        stats = up.update(ex, now_ms=int(e))
        train_s += time.perf_counter() - t0
        n_ex.append(stats.n_examples)
        touched.append(stats.touched_items)
        tower = up.export()
    return out, {
        "updates": len(n_ex), "mean_examples_per_update": round(float(np.mean(n_ex)), 1),
        "mean_touched_items": round(float(np.mean(touched)), 1),
        "total_update_s": round(train_s, 1),
    }  # fmt: skip


def metrics(cfg: Settings, rows: Rows, s: np.ndarray, with_ndcg: bool) -> dict:
    b = cfg.bootstrap_samples
    out = {"auc_click": user_bootstrap(rows.users, auc_metric(rows.click, s), b)}
    ids, aucs, sizes = per_group_auc(rows.users, rows.click, s)
    out["gauc_click"] = user_bootstrap(
        ids, lambda w: float((aucs * sizes * w).sum() / (sizes * w).sum()), b
    )
    if with_ndcg:
        g, nd = ndcg_per_group(rows.users, rows.rel, s, 10)
        out["ndcg@10"] = user_bootstrap(g, lambda w: float((nd * w).sum() / w.sum()), b)
    return out


def paired_delta(cfg: Settings, rows: Rows, s_a: np.ndarray, s_b: np.ndarray) -> dict:
    """a - b with the same user resamples for both arms (paired bootstrap)."""
    b = cfg.bootstrap_samples
    ma, mb = auc_metric(rows.click, s_a), auc_metric(rows.click, s_b)
    out = {"auc_click": user_bootstrap(rows.users, lambda w: ma(w) - mb(w), b)}
    ids, aa, sizes = per_group_auc(rows.users, rows.click, s_a)
    ids_b, ab, _ = per_group_auc(rows.users, rows.click, s_b)
    assert np.array_equal(ids, ids_b)
    d = aa - ab
    out["gauc_click"] = user_bootstrap(
        ids, lambda w: float((d * sizes * w).sum() / (sizes * w).sum()), b
    )
    g, na = ndcg_per_group(rows.users, rows.rel, s_a, 10)
    _, nb = ndcg_per_group(rows.users, rows.rel, s_b, 10)
    dn = na - nb
    out["ndcg@10"] = user_bootstrap(g, lambda w: float((dn * w).sum() / w.sum()), b)
    return out


def daily_auc(rows: Rows, s: np.ndarray) -> dict[str, float]:
    return {
        str(d): auc_metric(rows.click[rows.dates == d], s[rows.dates == d])(
            np.ones(int((rows.dates == d).sum()))
        )
        for d in np.unique(rows.dates)
    }


def plot(result: dict, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    for name in result["plot_arms"]:
        series = result["arms"][name]["daily_test_auc"]
        days = [f"{k[4:6]}-{k[6:]}" for k in series]
        ax.plot(days, list(series.values()), marker="o", ms=3, lw=1.5, label=name)
    ax.set_ylabel("click AUC on random-exposure rows")
    ax.set_xlabel("day (2022)")
    ax.set_title("Freshness: per-day AUC on the unbiased test users")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    cfg = get_settings()
    t_all = time.perf_counter()
    prep = prepare(cfg)
    raw = prep.raw
    standard = pl.concat([raw.train, raw.replay])
    ctx = Ctx(cfg, prep, history_for(standard, prep.items), Rows.of(prep.test_log),
              Rows.of(raw.replay))  # fmt: skip

    print("training base model on the full train log", flush=True)
    pop = build_popularity(raw.train, raw.n_items)
    base, _, _ = fit_tower(raw.train, prep, cfg, pop)
    base_path = cfg.artifacts_dir / "freshness_base.pt"
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    base.save(base_path)
    base_np = export_numpy(base)

    scores, info = {}, {}
    scores["A0_static_frozen_state"] = run_static(ctx, base_np, frozen=True)
    scores["A_static"] = run_static(ctx, base_np, frozen=False)
    print("arm B: daily retrain", flush=True)
    scores["B_daily_retrain"], info["B_daily_retrain"] = run_daily(ctx, base)
    online = [
        ("C_online_sparse_60min", 60, True, cfg.expiry_days, cfg.online_lr),
        ("C_online_sparse_15min", 15, True, cfg.expiry_days, cfg.online_lr),
        ("C_online_sparse_360min", 360, True, cfg.expiry_days, cfg.online_lr),
        ("C_online_sparse_60min_no_expiry", 60, True, None, cfg.online_lr),
        ("C_online_full_60min", 60, False, cfg.expiry_days, cfg.online_lr / 10),
    ]
    for name, interval, sparse, expiry, lr in online:
        print(f"arm {name}", flush=True)
        t0 = time.perf_counter()
        scores[name], info[name] = run_online(ctx, base_path, interval, sparse, expiry, lr)
        info[name] |= {"interval_min": interval, "sparse_only": sparse, "expiry_days": expiry,
                       "lr": lr, "wall_s": round(time.perf_counter() - t0, 1)}  # fmt: skip

    arms = {}
    for name, s in scores.items():
        arms[name] = {
            "test": metrics(cfg, ctx.test, s["test"], with_ndcg=True),
            "replay_prequential": metrics(cfg, ctx.replay, s["replay"], with_ndcg=False),
            "daily_test_auc": daily_auc(ctx.test, s["test"]),
            "info": info.get(name, {}),
        }
    deltas = {
        f"{a} - {b}": paired_delta(cfg, ctx.test, scores[a]["test"], scores[b]["test"])
        for a, b in (
            ("C_online_sparse_60min", "B_daily_retrain"),
            ("C_online_sparse_60min", "A_static"),
            ("B_daily_retrain", "A_static"),
            ("A_static", "A0_static_frozen_state"),
        )
    }
    result = {
        "description": __doc__.strip().splitlines()[0],
        "test_rows": int(len(ctx.test.users)),
        "replay_rows": int(len(ctx.replay.users)),
        "replay_events_per_sim_hour": round(len(ctx.replay.users) / (17 * 24), 1),
        "bootstrap_samples": cfg.bootstrap_samples,
        "system_default_arm": "C_online_sparse_60min",
        "arms": arms,
        "paired_deltas_test": deltas,
        "plot_arms": [
            "A0_static_frozen_state",
            "A_static",
            "B_daily_retrain",
            "C_online_sparse_60min",
            "C_online_full_60min",
        ],  # fmt: skip
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "freshness.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, cfg.reports_dir / "freshness.png")
    write_results_md(cfg.reports_dir)
    print(f"wrote freshness.json in {result['wall_s']}s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    main()
