"""Re-ranking rules applied after scoring (PRD §6.2)."""

from collections.abc import Sequence

import numpy as np

WINDOW = 5
MAX_PER_TAG = 2


def diversify(
    ranked: Sequence[int],
    tags: np.ndarray,
    k: int,
    window: int = WINDOW,
    max_per_tag: int = MAX_PER_TAG,
) -> list[int]:
    """Greedy: take the best remaining item whose tag appears < max_per_tag times among the
    previous window-1 picks, so any `window` consecutive cards hold <= max_per_tag per tag.
    If no remaining item fits (tiny or single-tag pools), relax and take the best one."""
    remaining = list(ranked)
    out: list[int] = []
    while len(out) < k and remaining:
        recent = [tags[x] for x in out[-(window - 1) :]] if window > 1 else []
        pick = next((i for i, c in enumerate(remaining) if recent.count(tags[c]) < max_per_tag), 0)
        out.append(remaining.pop(pick))
    return out
