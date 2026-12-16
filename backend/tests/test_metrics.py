import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from pulse.eval.metrics import (
    auc_metric,
    ndcg_per_group,
    per_group_auc,
    recall_at_k,
    user_bootstrap,
    weighted_auc,
    weighted_logloss,
    weighted_mean,
)

rng = np.random.default_rng(0)
Y = rng.integers(0, 2, 2000)
S = np.round(Y * 0.3 + rng.random(2000), 2)  # rounding creates ties


def test_auc_matches_sklearn_with_ties_and_weights():
    w = rng.integers(0, 3, 2000).astype(float)
    assert np.isclose(weighted_auc(Y, S), roc_auc_score(Y, S))
    assert np.isclose(weighted_auc(Y, S, w), roc_auc_score(Y, S, sample_weight=w))
    assert np.isclose(auc_metric(Y, S)(w), roc_auc_score(Y, S, sample_weight=w))


def test_logloss_matches_sklearn():
    p = np.clip(S / S.max(), 0.01, 0.99)
    assert np.isclose(weighted_logloss(Y, p), log_loss(Y, p))


def test_ndcg_known_values():
    groups = np.array([0, 0, 0, 1, 1, 2, 2])
    rel = np.array([0, 1, 2, 1, 0, 0, 0])
    perfect = np.array([0.1, 0.5, 0.9, 0.9, 0.1, 0.5, 0.4])
    ids, vals = ndcg_per_group(groups, rel, perfect, k=10)
    assert ids.tolist() == [0, 1]  # group 2 has no relevant item -> dropped
    assert np.allclose(vals, 1.0)
    _, worst = ndcg_per_group(groups[:3], rel[:3], -perfect[:3], k=10)
    assert 0 < worst[0] < 1


def test_per_group_auc_drops_single_class_groups():
    groups = np.array([0, 0, 0, 1, 1])
    y = np.array([1, 0, 0, 1, 1])
    ids, aucs, sizes = per_group_auc(groups, y, np.array([0.9, 0.1, 0.2, 0.5, 0.6]))
    assert ids.tolist() == [0] and aucs.tolist() == [1.0] and sizes.tolist() == [3]


def test_recall_at_k():
    top = np.array([[1, 2, 3], [4, 5, 6]])
    r = recall_at_k(top, [np.array([1, 9]), np.array([7])])
    assert r.tolist() == [0.5, 0.0]


def test_bootstrap_ci_brackets_point_estimate():
    values = rng.random(300)
    ci = user_bootstrap(np.arange(300), weighted_mean(values), n_samples=200)
    assert ci["ci_low"] <= ci["value"] <= ci["ci_high"]
    assert np.isclose(ci["value"], values.mean())
    assert ci["n_users"] == 300
