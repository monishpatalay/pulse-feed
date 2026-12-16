"""Hot-swappable serving model. Requests read `holder.current` once and use that snapshot."""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from pulse.index.faiss_index import ItemIndex
from pulse.models.tower_np import NumpyTower
from pulse.online.versions import load_version, read_latest

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServingModel:
    version: int
    created_at: float
    tower: NumpyTower
    index: ItemIndex
    meta: dict = field(default_factory=dict)


def _build(tower: NumpyTower, pointer: dict | None, created_at: float) -> ServingModel:
    return ServingModel(
        version=pointer["version"] if pointer else 0,
        created_at=pointer["created_at"] if pointer else created_at,
        tower=tower,
        index=ItemIndex(tower.item_vecs),
        meta=pointer or {},
    )


class ModelHolder:
    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = artifacts_dir
        pointer = read_latest(artifacts_dir)
        base_mtime = (artifacts_dir / "tower.npz").stat().st_mtime
        self.current = _build(load_version(artifacts_dir, pointer), pointer, base_mtime)
        self.swaps = 0

    def refresh(self) -> bool:
        """Load a newer version if one was published. The swap is one reference assignment,
        so in-flight requests finish on the old snapshot and new ones get the new one."""
        pointer = read_latest(self.artifacts_dir)
        if pointer is None or pointer["version"] <= self.current.version:
            return False
        try:
            model = _build(load_version(self.artifacts_dir, pointer), pointer, time.time())
        except (OSError, ValueError, KeyError) as exc:
            log.error("failed to load model v%s, keeping v%s: %s", pointer["version"],
                      self.current.version, exc)  # fmt: skip
            return False
        self.current = model
        self.swaps += 1
        return True

    def age_s(self) -> float:
        return time.time() - self.current.created_at
