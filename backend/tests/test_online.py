import numpy as np
import torch

from pulse.models.two_tower import build_model, item_log_q
from pulse.online.updater import DAY_MS, OnlineUpdater
from pulse.pipeline import history_for, prepare, tower_examples


def _setup(cfg, sparse_only=True, expiry_days=None):
    prep = prepare(cfg)
    torch.manual_seed(0)
    model = build_model(prep.users, prep.items, prep.pop, dim=16)
    ex = tower_examples(prep.tower_log, history_for(prep.tower_log, prep.items), prep.users, 50)
    up = OnlineUpdater(
        model, item_log_q(ex.items, prep.raw.n_items), lr=0.05, steps=2, batch_size=64,
        temperature=0.1, sparse_only=sparse_only, expiry_days=expiry_days,
    )  # fmt: skip
    return up, ex


def test_sparse_update_moves_only_touched_items_and_freezes_dense(cfg):
    up, ex = _setup(cfg)
    batch = ex.take(np.flatnonzero(np.isin(ex.items, [1, 2, 3]))[:40])
    before = up.export().item_vecs
    mlp_before = [p.detach().clone() for p in up.model.item_mlp.parameters()]
    stats = up.update(batch, now_ms=0)
    after = up.export().item_vecs
    changed = np.flatnonzero(np.abs(after - before).max(1) > 1e-7)
    touched = set(np.union1d(batch.items, batch.hist[batch.hist >= 0]).tolist())
    assert len(changed) > 0 and set(changed.tolist()) <= touched
    assert len(touched) < len(after)  # most of the catalog is untouched
    assert stats.touched_items == len(touched) and np.isfinite(stats.loss)
    dense_after = list(up.model.item_mlp.parameters())
    assert all(torch.equal(a, b) for a, b in zip(mlp_before, dense_after, strict=True))


def test_full_update_moves_dense_weights(cfg):
    up, ex = _setup(cfg, sparse_only=False)
    w0 = up.model.item_mlp[0].weight.detach().clone()
    up.update(ex.take(np.arange(64)), now_ms=0)
    assert not torch.equal(w0, up.model.item_mlp[0].weight)


def test_expiry_resets_stale_ids_only(cfg):
    up, ex = _setup(cfg, expiry_days=1)
    up.mark_seen(np.array([0, 1]), np.array([5, 6]), np.array([0, 3 * DAY_MS]))
    stats = up.update(ex.take(np.arange(0)), now_ms=3 * DAY_MS + 1)
    assert stats.expired_items == 1 and stats.expired_users == 1
    assert torch.all(up.model.item_id.weight[5] == 0)
    assert torch.any(up.model.item_id.weight[6] != 0)
    # Already-expired rows are not counted again.
    assert up.update(ex.take(np.arange(0)), now_ms=10 * DAY_MS).expired_items == 1  # item 6 now


def test_one_example_batch_reports_no_loss_not_nan(cfg):
    """Too small to train on (< 2 examples). The stats feed the dashboard's JSON stream, where
    NaN is not valid JSON and crashed the page."""
    import json

    up, ex = _setup(cfg)
    stats = up.update(ex.take(np.arange(1)), now_ms=0)
    assert stats.loss is None
    json.dumps({"loss": stats.loss}, allow_nan=False)


def test_publishing_keeps_only_the_newest_versions(tmp_path):
    """Each version is ~9 MB and the hosted trainer publishes about every 10 s: without pruning
    the disk fills in hours (12 GB had piled up locally)."""
    from pulse.models.tower_np import NumpyTower
    from pulse.online.versions import KEEP_VERSIONS, load_version, publish_version, read_latest

    z = np.zeros((2, 2), np.float32)
    tower = NumpyTower(
        user_id_emb=z, user_cat_emb=z, cat_offsets=np.zeros(1, np.int64), item_vecs=z,
        w1=z, b1=z[0], w2=z, b2=z[0],
    )  # fmt: skip
    for _ in range(KEEP_VERSIONS + 3):
        last = publish_version(tmp_path, tower, {})
    files = sorted(p.name for p in (tmp_path / "versions").glob("tower_v*.npz"))
    assert len(files) == KEEP_VERSIONS
    assert f"tower_v{last}.npz" in files and "tower_v1.npz" not in files
    assert load_version(tmp_path, read_latest(tmp_path)).version == last
