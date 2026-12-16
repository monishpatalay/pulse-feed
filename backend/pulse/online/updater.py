"""Incremental two-tower updates (Monolith-style). Shared by the live trainer and the offline
freshness experiment, so the experiment measures exactly the code that runs in production.

- `sparse_only=True`: only the user/item ID embedding rows move; the dense MLPs stay frozen.
  Gradients reach only rows that appear in the batch, so only touched items change.
- Expiry: ID rows not seen for `expiry_ms` are reset to zero, so the item/user vector falls back
  to its feature-only part instead of keeping stale collaborative signal forever.
"""

from dataclasses import dataclass

import numpy as np
import torch

from pulse.models.tower_np import NumpyTower
from pulse.models.two_tower import TowerBatch, TwoTower, export_numpy, train_steps

DAY_MS = 86_400_000


@dataclass(frozen=True)
class UpdateStats:
    n_examples: int
    loss: float | None  # None: batch too small to train on
    touched_items: int
    expired_items: int
    expired_users: int


class OnlineUpdater:
    def __init__(
        self,
        model: TwoTower,
        log_q: torch.Tensor,
        *,
        lr: float,
        steps: int,
        batch_size: int,
        temperature: float,
        sparse_only: bool = True,
        expiry_days: float | None = 7.0,
        seed: int = 0,
    ):
        self.model = model
        self.log_q = log_q
        self.steps = steps
        self.batch_size = batch_size
        self.temperature = temperature
        self.expiry_ms = None if expiry_days is None else int(expiry_days * DAY_MS)
        self.rng = np.random.default_rng(seed)
        sparse = [model.item_id.weight, model.user_id.weight]
        for p in model.parameters():
            p.requires_grad_(not sparse_only or any(p is s for s in sparse))
        self.opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        self.item_seen = np.full(model.spec.n_items, -1, dtype=np.int64)  # -1 = never
        self.user_seen = np.full(model.spec.n_users + 1, -1, dtype=np.int64)

    def mark_seen(self, users: np.ndarray, items: np.ndarray, times: np.ndarray) -> None:
        np.maximum.at(self.item_seen, items, times)
        np.maximum.at(self.user_seen, users, times)

    def update(self, batch: TowerBatch, now_ms: int) -> UpdateStats:
        losses: list[float] = []
        if len(batch) >= 2:
            losses = train_steps(
                self.model, self.opt, batch, self.log_q, batch_size=self.batch_size,
                temperature=self.temperature, id_dropout=0.0, rng=self.rng, epochs=self.steps,
            )  # fmt: skip
        exp_i, exp_u = self._expire(now_ms)
        return UpdateStats(
            n_examples=len(batch),
            loss=float(np.mean(losses)) if losses else None,
            # Positives plus history items (their embeddings are pooled into the user vector).
            touched_items=int(len(np.union1d(batch.items, batch.hist[batch.hist >= 0]))),
            expired_items=exp_i,
            expired_users=exp_u,
        )

    @torch.no_grad()
    def _expire(self, now_ms: int) -> tuple[int, int]:
        if self.expiry_ms is None:
            return 0, 0
        out = []
        for seen, emb in (
            (self.item_seen, self.model.item_id),
            (self.user_seen, self.model.user_id),
        ):
            stale = np.flatnonzero((seen >= 0) & (seen < now_ms - self.expiry_ms))
            if len(stale):
                emb.weight[torch.from_numpy(stale)] = 0.0
                seen[stale] = -2  # expired: not counted again until seen anew
            out.append(len(stale))
        return out[0], out[1]

    def export(self, version: int = 0) -> NumpyTower:
        return export_numpy(self.model, version)
