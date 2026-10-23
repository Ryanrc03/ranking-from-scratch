"""LightGBM binary classifier on a float32 matrix (NaN = missing).

make_dataset() bins the matrix immediately so the caller can free the raw float32 array before loading the next split
(train 5M x 84 float32 = 1.7 GB; binned = 0.4 GB).
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np

DEFAULT_PARAMS = {
    "objective": "binary", "metric": "auc", "learning_rate": 0.05, "num_leaves": 127, "min_data_in_leaf": 200,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "num_threads": 16, "verbose": -1, "seed": 0, "max_bin": 255,
}


def make_dataset(X, y, feature_names, categorical, params=None, reference=None) -> lgb.Dataset:
    p = {**DEFAULT_PARAMS, **(params or {})}
    ds = lgb.Dataset(X, label=y, feature_name=list(feature_names), categorical_feature=list(categorical),
                     reference=reference, free_raw_data=True, params=p)  # same params as training (min_data_in_leaf pre-filter)
    ds.construct()
    return ds


def fit(ds_tr: lgb.Dataset, ds_va: lgb.Dataset, params=None, num_rounds=2000, early_stopping=50, log_fn=print):
    p = {**DEFAULT_PARAMS, **(params or {})}
    t0 = time.time()
    callbacks = [lgb.early_stopping(early_stopping, verbose=False)]
    if log_fn is not None:
        callbacks.append(lgb.log_evaluation(50))
    booster = lgb.train(p, ds_tr, num_boost_round=num_rounds, valid_sets=[ds_va], valid_names=["valid"], callbacks=callbacks)
    info = {
        "best_iteration": int(booster.best_iteration),
        "best_valid": {k: float(v) for k, v in booster.best_score["valid"].items()},
        "train_seconds": time.time() - t0,
        "params": p,
    }
    if log_fn is not None:
        log_fn(f"lgbm best_iteration={info['best_iteration']} valid={info['best_valid']} in {info['train_seconds']:.0f}s")
    return booster, info


def predict(booster, X) -> np.ndarray:
    return booster.predict(X, num_iteration=booster.best_iteration or None)


def importance(booster) -> list[tuple[str, float]]:
    gains = booster.feature_importance(importance_type="gain")
    pairs = sorted(zip(booster.feature_name(), gains.tolist()), key=lambda t: -t[1])
    return [(n, float(g)) for n, g in pairs]
