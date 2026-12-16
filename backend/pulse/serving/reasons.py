"""The "why this?" chip: one short, true reason per recommended card."""

import numpy as np

from pulse.data.history import LONG_VIEW_WEIGHT

SIM_QUANTILE = 0.98  # "similar" = cosine above the 98th percentile of random item pairs
POPULAR_QUANTILE = 0.95


def similarity_threshold(item_vecs: np.ndarray, seed: int = 0, n_pairs: int = 20_000) -> float:
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(item_vecs), (2, n_pairs))
    return float(np.quantile((item_vecs[a] * item_vecs[b]).sum(1), SIM_QUANTILE))


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def explain(
    cand: np.ndarray,
    item_vecs: np.ndarray,
    hist_items: np.ndarray,
    hist_weights: np.ndarray,
    primary_tag: np.ndarray,
    tag_pos: dict[int, int],
    impressions: np.ndarray,
    sim_threshold: float,
) -> list[str]:
    valid = hist_items >= 0
    h_items, h_full = hist_items[valid], hist_weights[valid] >= LONG_VIEW_WEIGHT
    sims = item_vecs[cand] @ item_vecs[h_items].T if len(h_items) else np.zeros((len(cand), 0))
    close = sims > sim_threshold
    popular_cut = np.quantile(impressions, POPULAR_QUANTILE)
    reasons = []
    for row, item in zip(close, cand, strict=True):
        n_full, n_any = int((row & h_full).sum()), int(row.sum())
        tag = int(primary_tag[item])
        if n_full:
            reasons.append(f"similar to {_plural(n_full, 'video')} you watched fully")
        elif n_any:
            reasons.append(f"similar to {_plural(n_any, 'video')} you engaged with")
        elif tag_pos.get(tag, 0) >= 2:
            reasons.append(f"you engaged with {tag_pos[tag]} #{tag} videos")
        elif impressions[item] >= popular_cut:
            reasons.append("popular with other viewers")
        else:
            reasons.append("exploring something new for you")
    return reasons
