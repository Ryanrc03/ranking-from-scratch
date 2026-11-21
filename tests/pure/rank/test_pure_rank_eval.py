import numpy as np
import pytest
import torch

from kurec.metrics import auc, gauc
from kurec.pure.rank.evaluate import rerank, row_metrics, select_score, user_auc


def test_row_metrics_match_the_reference_gauc():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 8)
    y = rng.integers(0, 2, size=(g.size, 2))
    p = rng.random((g.size, 2))
    m = row_metrics(y, p, g, ["is_click", "long_view"], prefix="std")
    assert m["std/gauc_click"] == pytest.approx(gauc(y[:, 0], p[:, 0], g))
    assert m["std/gauc_lv"] == pytest.approx(gauc(y[:, 1], p[:, 1], g))
    assert m["std/auc_click"] == pytest.approx(auc(y[:, 0], p[:, 0]))
    assert 0 < m["std/ll_click"] and m["std/calib_click"] == pytest.approx(p[:, 0].mean() / y[:, 0].mean())
    a, n = user_auc(y[:, 0], p[:, 0], g)
    keep = ~np.isnan(a)
    assert np.average(a[keep], weights=n[keep]) == pytest.approx(m["std/gauc_click"])


def test_select_score_averages_click_and_long_view_over_both_rulers():
    m = {"std/gauc_click": 0.7, "std/gauc_lv": 0.6, "rand/gauc_click": 0.5, "rand/gauc_lv": 0.4, "std/gauc_like": 0.9}
    assert select_score(m, ["is_click", "long_view", "is_like"]) == pytest.approx(0.55)
    assert select_score({"std/gauc_like": 0.9, "rand/gauc_like": 0.7}, ["is_like"]) == pytest.approx(0.8)


def test_rerank_orders_each_users_candidates_by_score():
    cands = np.array([[5, 6, 7], [1, 2, 3]], dtype=np.int16)

    def score(u, i):  # higher item id first for user 0, lower first for user 1
        return torch.where(u == 0, i.float(), -i.float())

    top = rerank(cands, score, k=2, chunk_users=1, device="cpu")
    assert top.tolist() == [[7, 6], [1, 2]] and top.dtype == np.int16


def test_snapshot_rows_score_the_standard_rows_with_features_frozen_at_the_snapshot():
    from kurec.pure.rank.data import DAY_MS
    from kurec.pure.rank.evaluate import RowEval
    from kurec.pure.rank.model import DEFAULTS, Ranker
    from kurec.pure.rank.train import task_probs
    from test_pure_rank_data import T0, _data
    torch.manual_seed(0)
    d = _data()
    model = Ranker({**DEFAULTS, "dim": 4, "bottom": [8], "tower": [4]}, d).eval()
    snap = T0 + 2 * DAY_MS
    rev = RowEval(d, "valid", snap_t=snap)
    preds = rev.predict(model)
    rows = d.rows["valid_std"]
    with torch.no_grad():
        want = task_probs(model, model(d.pairs(rows["u"], rows["i"], snap, rows["tab"]), d), False).numpy()
    assert np.allclose(preds["snap"], want) and preds["snap"].shape == preds["std"].shape
    m = rev.metrics(preds, model.cfg["tasks"])
    use = [m[f"{r}/gauc_{k}"] for r in ("snap", "rand") for k in ("click", "lv")]
    assert np.isnan(m["sel_snap"]) if np.isnan(use).any() else m["sel_snap"] == pytest.approx(np.mean(use))
    assert "snap/gauc_click" in m and "snap/click" in rev.per_user(preds, model.cfg["tasks"])
    assert "snap" not in RowEval(d, "valid").predict(model)
