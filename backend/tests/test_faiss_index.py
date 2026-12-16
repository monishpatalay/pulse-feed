import numpy as np

from pulse.index.faiss_index import ItemIndex


def test_search_matches_brute_force_and_update_replaces_rows():
    rng = np.random.default_rng(1)
    items = rng.standard_normal((200, 16)).astype(np.float32)
    q = rng.standard_normal((5, 16)).astype(np.float32)
    index = ItemIndex(items)
    _, ids = index.search(q, 10)
    assert (ids == np.argsort(-(q @ items.T), axis=1)[:, :10]).all()

    index.update(np.array([7]), q[:1] * 100)  # item 7 now aligns with query 0
    _, ids = index.search(q[:1], 1)
    assert ids[0, 0] == 7 and index.size == 200
