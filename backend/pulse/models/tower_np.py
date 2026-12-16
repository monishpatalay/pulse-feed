"""Torch-free user tower for serving and evaluation.

Why: on macOS, torch, faiss and lightgbm wheels each bundle their own libomp, and loading torch
together with faiss in one process aborts (OMP Error #15). Serving only needs a forward pass of
a two-layer MLP, so we export the weights once and run it in numpy. Bonus: microsecond inference
and no torch in the API image.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class NumpyTower:
    item_vecs: np.ndarray  # [n_items, d], L2-normalized
    user_id_emb: np.ndarray  # [n_users + 1, d]; last row = anonymous
    user_cat_emb: np.ndarray  # [sum(cards), c]
    cat_offsets: np.ndarray  # [n_cols]
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    version: int = 0

    @property
    def anon(self) -> int:
        return self.user_id_emb.shape[0] - 1

    @property
    def dim(self) -> int:
        return self.item_vecs.shape[1]

    def encode_users(
        self, users: np.ndarray, cats: np.ndarray, hist: np.ndarray, hist_w: np.ndarray
    ) -> np.ndarray:
        pooled = (self.item_vecs[np.maximum(hist, 0)] * hist_w[..., None]).sum(1)
        pooled /= np.maximum(hist_w.sum(1, keepdims=True), 1e-6)
        cat = self.user_cat_emb[cats + self.cat_offsets].mean(1)
        x = np.concatenate([self.user_id_emb[users], cat, pooled], axis=1)
        h = np.maximum(x @ self.w1.T + self.b1, 0.0)
        return _l2norm(h @ self.w2.T + self.b2).astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @classmethod
    def load(cls, path: Path) -> "NumpyTower":
        with np.load(path) as z:
            fields = {k: z[k] for k in z.files}
        fields["version"] = int(fields.get("version", 0))
        return cls(**fields)
