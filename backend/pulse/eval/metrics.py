"""Offline metrics. All accept per-row weights so one code path serves the user-level bootstrap."""

from collections.abc import Callable

import numpy as np

EPS = 1e-7


def weighted_auc(y: np.ndarray, score: np.ndarray, w: np.ndarray | None = None) -> float:
    """ROC AUC with ties counted as 1/2. O(n) after one np.unique, so cheap to bootstrap."""
    w = np.ones(len(y)) if w is None else w
    _, inv = np.unique(score, return_inverse=True)
    wp = np.bincount(inv, weights=w * (y == 1))
    wn = np.bincount(inv, weights=w * (y == 0))
    below = np.cumsum(wn) - wn
    denom = wp.sum() * wn.sum()
    return float((wp * (below + 0.5 * wn)).sum() / denom) if denom > 0 else float("nan")


def auc_metric(y: np.ndarray, score: np.ndarray) -> Callable[[np.ndarray], float]:
    """Bootstrap-friendly AUC: the sort happens once, each call is two bincounts."""
    _, inv = np.unique(score, return_inverse=True)
    is_pos = (y == 1).astype(np.float64)

    def metric(w: np.ndarray) -> float:
        wp = np.bincount(inv, weights=w * is_pos)
        wn = np.bincount(inv, weights=w * (1 - is_pos))
        denom = wp.sum() * wn.sum()
        return float((wp * (np.cumsum(wn) - 0.5 * wn)).sum() / denom) if denom > 0 else np.nan

    return metric


def weighted_logloss(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones(len(y)) if w is None else w
    p = np.clip(p, EPS, 1 - EPS)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def ndcg_per_group(
    groups: np.ndarray, rel: np.ndarray, score: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """NDCG@k per group (e.g. per user). Returns (group ids, ndcg); groups with no relevant rows
    are dropped because their NDCG is undefined."""
    order = np.lexsort((-score, groups))
    g, r = groups[order], rel[order].astype(np.float64)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    ids, vals = [], []
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    for s, e in zip(starts, ends, strict=True):
        gains = r[s:e]
        if gains.sum() == 0:
            continue
        dcg = ((2 ** gains[:k] - 1) * disc[: min(k, e - s)]).sum()
        ideal = np.sort(gains)[::-1][:k]
        idcg = ((2**ideal - 1) * disc[: len(ideal)]).sum()
        ids.append(g[s])
        vals.append(dcg / idcg)
    return np.array(ids), np.array(vals)


def per_group_auc(
    groups: np.ndarray, y: np.ndarray, score: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """AUC within each group (GAUC building block). Groups lacking either class are dropped.
    Returns (group ids, auc, group sizes)."""
    order = np.argsort(groups, kind="stable")
    g, yy, ss = groups[order], y[order], score[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    ids, aucs, sizes = [], [], []
    for s, e in zip(starts, ends, strict=True):
        n_pos = yy[s:e].sum()
        if 0 < n_pos < e - s:
            ids.append(g[s])
            aucs.append(weighted_auc(yy[s:e], ss[s:e]))
            sizes.append(e - s)
    return np.array(ids), np.array(aucs), np.array(sizes, dtype=np.float64)


def recall_at_k(topk: np.ndarray, positives: list[np.ndarray]) -> np.ndarray:
    """Per-user recall: |top-k ∩ positives| / |positives|."""
    return np.array(
        [np.isin(pos, row).sum() / len(pos) for row, pos in zip(topk, positives, strict=True)]
    )


def user_bootstrap(
    row_user: np.ndarray,
    metric: Callable[[np.ndarray], float],
    n_samples: int,
    seed: int = 0,
) -> dict[str, float]:
    """95% CI by resampling users with replacement (rows of one user move together).

    `metric(weights)` must compute the metric with per-row weights."""
    users, inv = np.unique(row_user, return_inverse=True)
    rng = np.random.default_rng(seed)
    point = metric(np.ones(len(row_user)))
    stats = []
    for _ in range(n_samples):
        counts = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users))
        stats.append(metric(counts[inv].astype(np.float64)))
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return {"value": point, "ci_low": float(lo), "ci_high": float(hi), "n_users": int(len(users))}


def weighted_mean(
    values: np.ndarray, base_weights: np.ndarray | None = None
) -> Callable[[np.ndarray], float]:
    """Mean of per-group values; bootstrap multiplicities `w` scale optional base weights."""
    base = np.ones(len(values)) if base_weights is None else base_weights
    return lambda w: float((values * base * w).sum() / (base * w).sum())
