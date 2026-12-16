"""Exact inner-product index over item vectors (7.5K items: brute force is ~1 ms)."""

import faiss
import numpy as np


class ItemIndex:
    def __init__(self, vectors: np.ndarray):
        self.dim = vectors.shape[1]
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))
        self.index.add_with_ids(np.ascontiguousarray(vectors, np.float32), np.arange(len(vectors)))

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, self.index.ntotal)
        return self.index.search(np.ascontiguousarray(queries, np.float32), k)

    def update(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        """Replace vectors for `ids` (used by the online trainer for touched items)."""
        ids = np.asarray(ids, dtype=np.int64)
        self.index.remove_ids(ids)
        self.index.add_with_ids(np.ascontiguousarray(vectors, np.float32), ids)

    @property
    def size(self) -> int:
        return self.index.ntotal
