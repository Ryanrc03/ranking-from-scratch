import math

import numpy as np
import pytest
import torch

from kurec.pure.rank.data import DAY_MS
from kurec.pure.rank.listwise import LW_DEFAULTS, ListRanker, SnapshotLists, list_loss, set_allow, train_lists
from kurec.pure.rank.model import DEFAULTS
from test_pure_rank_data import T0, _data, _events, t

CUT = T0 + 1
SMALL = {**DEFAULTS, **LW_DEFAULTS, "dim": 4, "feats": ["user", "item", "iid", "ustat", "istat", "utag", "hist"],
         "seq_src": "expo", "seq_side": ["tag", "gap", "fb"], "hist_len": 3, "lw_dim": 8, "lw_heads": 2, "lw_bottom": [8],
         "lw_layers": 1}


def _lists(d, span_days=7):
    # one cut at T0 + 1: user 0's candidates are items 2 and 1, user 1's are items 0 and 1
    return SnapshotLists(d, _events(), np.array([CUT]), torch.tensor([[[2, 1], [0, 1]]]), span_ms=span_days * DAY_MS, end_ms=T0 + DAY_MS)


def _model(**kw):
    torch.manual_seed(0)
    d = _data()
    m = ListRanker({**SMALL, **kw}, d).eval()
    for e in list(m.base.side.values()) + [m.base.iid]:
        torch.nn.init.normal_(e.weight, std=1.0)
    return m, d


def test_snapshot_lists_label_clicks_after_the_cut_and_drop_seen_items():
    d = _data()
    sl = _lists(d)
    # user 0 clicked item 2 at T0 + 10 (standard exposure, after the cut); item 1 was exposed at T0, before the cut
    assert sl.y[0, 0].tolist() == [True, False] and sl.valid[0, 0].tolist() == [True, False]
    # user 1: item 2 at T0 + 1 is not in the list; nothing in the list is clicked inside the train window
    assert sl.y[0, 1].tolist() == [False, False] and sl.valid[0, 1].tolist() == [True, True]
    assert sl.index.tolist() == [[0, 0]]  # (cut, user) pairs with a positive among their valid candidates
    k, u, tm, items, valid, y = sl.batch(torch.tensor([0]))
    assert u.tolist() == [0] and tm.tolist() == [CUT] and items.tolist() == [[2, 1]] and y.tolist() == [[1.0, 0.0]]
    # the label window ends at end_ms even when the span is longer; a span that ends before the click drops it
    assert SnapshotLists(d, _events(), np.array([CUT]), torch.tensor([[[2, 1], [0, 1]]]), span_ms=5, end_ms=T0 + DAY_MS).index.numel() == 0
    assert SnapshotLists(d, _events(), np.array([CUT]), torch.tensor([[[2, 1], [0, 1]]]), span_ms=DAY_MS, end_ms=T0 + 9).index.numel() == 0


def test_set_allow_regions():
    ev = torch.tensor([[True, False]])  # two event slots (most recent first), the older one is padding
    cand = torch.tensor([[True, True, False]])
    a = set_allow(ev, cand, cross=True, hist=True)[0]
    assert a[0].tolist() == [True, False, False, False, False]  # an event sees itself and older valid events only
    assert a[2].tolist() == [True, False, True, True, False]  # a candidate: valid events and valid candidates
    b = set_allow(ev, cand, cross=False, hist=True)[0]
    assert b[2].tolist() == [True, False, True, False, False] and b[3].tolist() == [True, False, False, True, False]
    c = set_allow(ev, cand, cross=True, hist=False)[0]
    assert c[2].tolist() == [False, False, True, True, False]


def test_scores_are_equivariant_to_the_order_of_the_candidates_and_ignore_padding():
    m, d = _model()
    u, tm = t(0, 1), t(T0 + 3 * DAY_MS, T0 + 3 * DAY_MS)
    items = t(0, 1, 2).repeat(2, 1)
    valid = torch.ones(2, 3, dtype=torch.bool)
    s = m(u, tm, items, valid)
    assert s.shape == (2, 3) and torch.isfinite(s).all()
    perm = torch.tensor([2, 0, 1])
    assert torch.allclose(m(u, tm, items[:, perm], valid)[:, torch.argsort(perm)], s, atol=1e-5)
    # a padded candidate changes nothing for the others
    part = m(u, tm, items, torch.tensor([[True, True, False]] * 2))
    two = m(u, tm, items[:, :2], valid[:, :2])
    assert torch.allclose(part[:, :2], two, atol=1e-5)
    assert torch.isfinite(m(t(0), t(T0), t(0, 1)[None], valid[:1, :2])).all()  # no history before T0


def test_cross_attention_among_candidates_can_be_switched_off():
    on, d = _model(lw_cross=True)
    off, _ = _model(lw_cross=False)
    u, tm = t(0), t(T0 + 3 * DAY_MS)
    valid = torch.ones(1, 2, dtype=torch.bool)
    a, b = t(0, 1)[None], t(0, 2)[None]  # the same first candidate next to two different second ones
    assert not torch.allclose(on(u, tm, a, valid)[0, 0], on(u, tm, b, valid)[0, 0], atol=1e-6)
    assert torch.allclose(off(u, tm, a, valid)[0, 0], off(u, tm, b, valid)[0, 0], atol=1e-6)
    flat, _ = _model(lw_layers=0)  # no attention at all: a pointwise scorer
    assert torch.allclose(flat(u, tm, a, valid)[0, 0], flat(u, tm, b, valid)[0, 0], atol=1e-6)


def test_candidates_read_the_event_sequence():
    m, d = _model(lw_hist=True)
    no, _ = _model(lw_hist=False)
    u, tm, items, valid = t(0), t(T0 + 3 * DAY_MS), t(0, 1)[None], torch.ones(1, 2, dtype=torch.bool)
    for model, moves in ((m, True), (no, False)):
        s = model(u, tm, items, valid)
        with torch.no_grad():
            model.base.side["fb"].weight.copy_(torch.randn_like(model.base.side["fb"].weight))
        assert torch.allclose(model(u, tm, items, valid), s, atol=1e-6) != moves


def test_list_loss_is_the_mean_log_softmax_of_the_positives():
    s = torch.tensor([[1.0, 2.0, 3.0, 9.0], [0.0, 0.0, 0.0, 0.0]])
    valid = torch.tensor([[True, True, True, False], [True, True, False, False]])
    y = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    z = math.log(math.exp(1) + math.exp(2) + math.exp(3))
    want = (-((1 - z) + (3 - z)) / 2 + math.log(2)) / 2
    assert list_loss(s, valid, y, "softmax").item() == pytest.approx(want, rel=1e-5)
    bce = list_loss(s, valid, y, "bce").item()
    assert np.isfinite(bce) and bce > 0


def test_train_lists_runs_and_keeps_the_best_state():
    d = _data()
    sl = _lists(d)
    seen = []

    def evaluate(model):
        seen.append(1)
        return {"sel": float(len(seen))}

    cfg = {**SMALL, "epochs": 2, "lw_users": 1, "evals_per_epoch": 1, "patience": 5, "select_on": "sel"}
    model, best, hist = train_lists(cfg, d, sl, evaluate, log=lambda *_: None)
    assert len(hist) == 2 and best["sel"] == 2.0 and np.isfinite(best["train_loss"])
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_dot_product_path_matches_the_candidate_against_interest_vectors():
    m, d = _model(lw_dot=2)
    only, _ = _model(lw_dot=2, lw_dot_only=True)
    u, tm = t(0, 1), t(T0 + 3 * DAY_MS, T0 + 3 * DAY_MS)
    items, valid = t(0, 1, 2).repeat(2, 1), torch.ones(2, 3, dtype=torch.bool)
    for model in (m, only):
        s = model(u, tm, items, valid)
        assert s.shape == (2, 3) and torch.isfinite(s).all()
        perm = torch.tensor([2, 0, 1])
        assert torch.allclose(model(u, tm, items[:, perm], valid)[:, torch.argsort(perm)], s, atol=1e-5)
    # the dot-only score is temperature * max over interests of cos(interest, item vector): bounded by the temperature
    s = only(u, tm, items, valid)
    assert float(s.abs().max()) <= float(only.dot_temp.exp()) + 1e-5
    # it reads nothing but the event sequence and the candidate's own token: a counter field cannot move it
    with torch.no_grad():
        only.base.emb["istat"].embedding.weight.add_(1.0)
    assert torch.allclose(only(u, tm, items, valid), s, atol=1e-6)
    # no history: the interests are zero vectors and every candidate scores 0
    assert only(t(0), t(T0), t(0, 1)[None], valid[:1, :2]).abs().max().item() == 0.0
    with pytest.raises(ValueError):
        _model(lw_dot=0, lw_dot_only=True)


def test_daily_snapshots_reuse_the_latest_fold_list():
    from kurec.pure.rank.listwise import snapshot_grid
    cuts = np.array([10 * DAY_MS, 13 * DAY_MS])
    lists = torch.arange(2 * 3 * 2).view(2, 3, 2)
    times, grid = snapshot_grid(cuts, lists, step_ms=DAY_MS, end_ms=15 * DAY_MS)
    # one snapshot per day from the first cut to the day before the end; each takes the list of the latest cut
    assert times.tolist() == [d * DAY_MS for d in (10, 11, 12, 13, 14)]
    assert torch.equal(grid[:3], lists[0].expand(3, 3, 2)) and torch.equal(grid[3:], lists[1].expand(2, 3, 2))
    same_t, same = snapshot_grid(cuts, lists, step_ms=0, end_ms=15 * DAY_MS)
    assert same_t.tolist() == cuts.tolist() and torch.equal(same, lists)


def test_rank_codes_beyond_the_training_lists_are_capped():
    from kurec.pure.rank.data import RankData
    codes = np.array([[[1, 5, 0], [0, 1, 2]]], dtype=np.uint8)  # one snapshot at T0: [user, item] rank codes
    def build(cap):
        torch.manual_seed(0)
        d = RankData(_events(), user_cat=np.zeros((2, 1), dtype=np.int64), item_cat=np.array([[0], [1], [1]]),
                     item_tag=np.array([0, 1, 1]), n_users=2, n_items=3, device="cpu", tt=(np.array([T0]), codes))
        m = ListRanker({**SMALL, "feats": SMALL["feats"] + ["tt"], "lw_tt_cap": cap}, d).eval()
        torch.nn.init.normal_(m.base.emb["tt"].embedding.weight, std=1.0)
        return m, d
    u, tm, items, valid = t(0), t(T0 + 3 * DAY_MS), t(0, 1)[None], torch.ones(1, 2, dtype=torch.bool)
    free, d = build(0)
    capped, d2 = build(1)
    s_free, s_cap = free(u, tm, items, valid), capped(u, tm, items, valid)
    d.tt_codes[0, 0, 1] = 3  # user 0, item 1: code 5 -> 3, both beyond the cap of 1
    d2.tt_codes[0, 0, 1] = 3
    assert not torch.allclose(free(u, tm, items, valid), s_free, atol=1e-6)
    assert torch.allclose(capped(u, tm, items, valid), s_cap, atol=1e-6)
    d2.tt_codes[0, 0, 1] = 0  # below the cap: the code is used as it is
    assert not torch.allclose(capped(u, tm, items, valid), s_cap, atol=1e-6)
    # "no snapshot before the sample" keeps its own code
    assert torch.equal(capped.cap_tt(torch.tensor([0, 1, 7, 32])), torch.tensor([0, 1, 1, 32]))


def test_list_ranker_rejects_a_candidate_dependent_event_sequence():
    with pytest.raises(ValueError):
        _model(seq_src="tag")
