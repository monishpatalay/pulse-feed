import numpy as np
import torch

from pulse.models.two_tower import (
    build_model,
    export_numpy,
    in_batch_softmax_loss,
    item_log_q,
    train_steps,
)
from pulse.pipeline import history_for, prepare, tower_examples


def test_tower_learns_and_numpy_export_matches(cfg):
    prep = prepare(cfg)
    torch.manual_seed(0)
    hist = history_for(prep.tower_log, prep.items)
    ex = tower_examples(prep.tower_log, hist, prep.users, cfg.history_len)
    model = build_model(prep.users, prep.items, prep.pop, dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    rng = np.random.default_rng(0)
    common = dict(batch_size=128, temperature=0.1, id_dropout=0.2, rng=rng)
    first = np.mean(train_steps(model, opt, ex, item_log_q(ex.items, prep.raw.n_items), **common))
    for _ in range(4):
        last = np.mean(
            train_steps(model, opt, ex, item_log_q(ex.items, prep.raw.n_items), **common)
        )
    assert last < first

    ivecs = model.item_vectors().detach()
    assert np.allclose(ivecs.norm(dim=1).numpy(), 1.0, atol=1e-5)

    sub = ex.take(np.arange(50))
    with torch.no_grad():
        ref = model.user_vectors(
            torch.from_numpy(sub.users), torch.from_numpy(sub.cats),
            torch.from_numpy(sub.hist), torch.from_numpy(sub.hist_w), ivecs,
        ).numpy()  # fmt: skip
    np_tower = export_numpy(model)
    got = np_tower.encode_users(sub.users, sub.cats, sub.hist, sub.hist_w)
    assert np.allclose(got, ref, atol=1e-5)
    anon = np_tower.encode_users(
        np.array([np_tower.anon]), np.zeros_like(sub.cats[:1]), sub.hist[:1], sub.hist_w[:1]
    )
    assert anon.shape == (1, 16)


def test_in_batch_loss_masks_duplicate_items():
    u = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    i = u.clone()
    ids = torch.tensor([3, 3, 5, 6])
    log_q = torch.zeros(10)
    # Rows 0 and 1 share item 3; without masking, each would see the other's positive as a
    # negative identical to its own, capping the achievable loss at log(2).
    loss = in_batch_softmax_loss(u, i, ids, log_q, temperature=0.01)
    assert loss.item() < 0.1


def test_save_load_roundtrip(cfg, tmp_path):
    prep = prepare(cfg)
    model = build_model(prep.users, prep.items, prep.pop, dim=8)
    model.save(tmp_path / "m.pt")
    loaded = type(model).load(tmp_path / "m.pt")
    assert torch.allclose(model.item_vectors(), loaded.item_vectors())
