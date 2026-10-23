import numpy as np

from kurec.metrics import auc
from kurec.models.lgbm import fit, importance, make_dataset, predict


def test_fit_predict_separable_data_with_nan_and_categorical():
    rng = np.random.default_rng(0)
    n = 4000
    x0 = rng.normal(size=n)
    cat = rng.integers(0, 4, n)
    y = ((x0 + (cat == 2) * 1.5 + rng.normal(scale=0.5, size=n)) > 0).astype(np.int8)
    X = np.column_stack([x0, cat, rng.normal(size=n)]).astype(np.float32)
    X[rng.random(n) < 0.1, 0] = np.nan
    names = ["x0", "cat", "noise"]
    params = {"min_data_in_leaf": 5, "num_leaves": 15}
    ds_tr = make_dataset(X[:3000], y[:3000], names, ["cat"], params)
    ds_va = make_dataset(X[3000:], y[3000:], names, ["cat"], params, reference=ds_tr)
    booster, info = fit(ds_tr, ds_va, params=params, num_rounds=200, early_stopping=20, log_fn=None)
    p = predict(booster, X[3000:])
    assert p.shape == (1000,) and 0 <= p.min() and p.max() <= 1
    assert auc(y[3000:], p) > 0.85
    assert 0 < info["best_iteration"] <= 200
    imp = importance(booster)
    assert imp[0][0] in ("x0", "cat") and imp[-1][0] == "noise"
