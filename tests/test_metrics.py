import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from kurec.metrics import auc, calibration_ratio, ece, evaluate, gauc, gauc_bootstrap, gauc_diff_bootstrap, logloss, per_group_auc

# user 1: AUC 1 (n=2, pos=1); user 2: AUC 5/6 (n=5, pos=2); user 3: all negative -> skipped
Y = np.array([0, 1, 0, 1, 1, 0, 0, 0, 0])
S = np.array([0.2, 0.9, 0.5, 0.4, 0.9, 0.1, 0.3, 0.3, 0.7])
G = np.array([1, 1, 2, 2, 2, 2, 2, 3, 3])


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.integers(0, 10, 500) / 10
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert np.isnan(auc(np.zeros(5), s[:5]))


def test_per_group_auc_skips_single_class_users():
    ids, aucs, ns, npos = per_group_auc(Y, S, G)
    assert ids.tolist() == [1, 2]
    assert aucs.tolist() == pytest.approx([1.0, 5 / 6])
    assert ns.tolist() == [2, 5] and npos.tolist() == [1, 2]


def test_gauc_weightings():
    assert gauc(Y, S, G, "sample") == pytest.approx((1 * 2 + 5 / 6 * 5) / 7)
    assert gauc(Y, S, G, "none") == pytest.approx((1 + 5 / 6) / 2)
    assert gauc(Y, S, G, "positive") == pytest.approx((1 * 1 + 5 / 6 * 2) / 3)
    assert np.isnan(gauc(np.zeros(3), S[:3], G[:3]))


def test_gauc_bootstrap_brackets_point_estimate():
    point, lo, hi = gauc_bootstrap(Y, S, G, n_boot=200, seed=1)
    assert point == pytest.approx(gauc(Y, S, G))
    assert lo <= point <= hi
    y = np.array([0, 1, 0, 1])
    s = np.array([0.1, 0.9, 0.2, 0.8])
    g = np.array([1, 1, 2, 2])
    assert gauc_bootstrap(y, s, g, n_boot=50) == (1.0, 1.0, 1.0)


def test_logloss_calibration_ece():
    assert logloss(np.array([1, 0]), np.array([0.5, 0.5])) == pytest.approx(np.log(2))
    assert calibration_ratio(np.array([1, 0, 0, 0]), np.full(4, 0.5)) == pytest.approx(2.0)
    assert ece(np.array([0, 1] * 5), np.full(10, 0.5)) == pytest.approx(0.0)
    assert ece(np.array([0, 0, 1, 1]), np.array([0.05, 0.05, 0.95, 0.95])) == pytest.approx(0.05)


def test_evaluate_bundle_keys_and_coverage():
    m = evaluate(Y, S, G, bootstrap=20)
    for k in ["auc", "gauc", "gauc_positive", "gauc_lo", "gauc_hi", "logloss", "calib_ratio", "ece", "n", "n_users", "coverage"]:
        assert k in m
    assert m["n"] == 9 and m["n_users"] == 2 and m["coverage"] == pytest.approx(7 / 9)
    assert evaluate(Y, S, G)["gauc_lo"] is None


def test_gauc_diff_bootstrap_is_paired_over_users():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(200), 20)
    y = (rng.random(g.size) < 0.4).astype(int)
    good = y + rng.normal(0, 0.8, g.size)
    worse = y + rng.normal(0, 1.6, g.size)
    d, lo, hi = gauc_diff_bootstrap(y, good, worse, g, n_boot=300)
    assert d == pytest.approx(gauc(y, good, g) - gauc(y, worse, g))
    assert 0 < lo < d < hi
    assert gauc_diff_bootstrap(y, good, good, g, n_boot=50) == (0.0, 0.0, 0.0)
