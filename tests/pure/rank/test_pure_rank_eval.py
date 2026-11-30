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


class _FakeEv:
    """The parts of the snapshot Evaluator that the funnels use, with constant metrics."""

    def __init__(self, t, n_users):
        self.t, self.n_users = t, n_users
        self.rl_u, self.rl_i = np.array([0, 0, 1]), np.array([1, 2, 0])  # randomly exposed (user, item) pairs
        self._rl_start = np.array([0, 2, 3])
        self.seen_rl = None

    def evaluate(self, top, rl=None):
        self.seen_rl = rl
        names = ("hr@10", "ndcg@10", "recall@10", "recall@50", "recall@100")
        out = {f"{gt}/{n}": 0.5 for gt in ("std", "rand", "std_lv", "rand_lv") for n in names}
        return {**out, "rand/gauc": 0.6, "rand/gauc_lv": 0.7} if rl is not None else out

    def per_user(self, top, gt, ks=(10,)):
        hit = (np.asarray(top)[:, 0] == 2).astype(np.float64)  # "user clicked item 2": a hit when it is ranked first
        return {"hr@10": hit, "ndcg@10": hit}


def test_funnel_reports_per_user_metrics_and_the_ranked_lists():
    from kurec.pure.rank.data import DAY_MS
    from kurec.pure.rank.evaluate import funnel
    from kurec.pure.rank.model import DEFAULTS, Ranker
    from test_pure_rank_data import T0, _data
    torch.manual_seed(0)
    d = _data()
    model = Ranker({**DEFAULTS, "dim": 4, "bottom": [8], "tower": [4]}, d).eval()
    ev = _FakeEv(T0 + 2 * DAY_MS, 2)
    cands = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int16)
    pu = {}
    out = funnel(model, d, ev, cands, width=3, keep=2, fuse=(0.25,), per_user=pu)
    assert out["f/std/hr@10"] == 0.5 and out["f/rand/gauc"] == 0.6 and out["f/fuse0.25/std/ndcg@10"] == 0.5 and out["f/width"] == 3
    assert pu["top"].shape == (2, 3) and sorted(pu["top"][0].tolist()) == [0, 1, 2]  # the whole re-ordered list
    assert set(pu) == {"top", "hr@10", "ndcg@10", "recall/hr@10", "recall/ndcg@10", "fuse0.25/hr@10", "fuse0.25/ndcg@10"}
    assert pu["recall/hr@10"].tolist() == [0.0, 1.0]  # the retrieval order puts item 2 first for user 1 only
    assert "top" not in funnel(model, d, ev, cands, width=3, keep=2) and ev.seen_rl.shape == (3,)


def test_list_funnel_scores_candidate_lists_and_the_random_exposure_lists():
    from kurec.pure.rank.data import DAY_MS
    from kurec.pure.rank.listwise import LW_DEFAULTS, ListRanker, list_funnel, list_scores, rand_list_scores
    from kurec.pure.rank.model import DEFAULTS
    from test_pure_rank_data import T0, _data
    torch.manual_seed(0)
    d = _data()
    cfg = {**DEFAULTS, **LW_DEFAULTS, "dim": 4, "feats": ["user", "item", "iid", "ustat", "istat", "utag", "hist"],
           "seq_src": "expo", "seq_side": ["fb"], "hist_len": 3, "lw_dim": 8, "lw_heads": 2, "lw_bottom": [8], "lw_layers": 1}
    model = ListRanker(cfg, d).eval()
    ev = _FakeEv(T0 + 2 * DAY_MS, 2)
    cands = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int16)
    pu = {}
    out = list_funnel(model, ev, cands, width=3, keep=2, fuse=(0.25,), per_user=pu)
    assert out["f/std/hr@10"] == 0.5 and out["f/rand/gauc"] == 0.6 and out["f/fuse0.25/std/hr@10"] == 0.5
    assert set(pu) == {"top", "hr@10", "ndcg@10", "recall/hr@10", "recall/ndcg@10", "fuse0.25/hr@10", "fuse0.25/ndcg@10"}
    s = list_scores(model, ev.t, torch.as_tensor(cands.astype(np.int64)))
    assert pu["top"].tolist() == [[cands[u, j] for j in s[u].argsort(descending=True).tolist()] for u in range(2)]
    # every user's randomly exposed items are scored as one list: user 0 has items {1, 2}, user 1 has {0}
    rl = rand_list_scores(model, ev)
    want0 = model(torch.tensor([0]), torch.tensor([ev.t]), torch.tensor([[1, 2]]), torch.ones(1, 2, dtype=torch.bool))[0]
    assert rl.shape == (3,) and np.allclose(rl[:2], want0.detach().numpy(), atol=1e-5)
