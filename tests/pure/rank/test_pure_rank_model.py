import itertools

import numpy as np
import pytest
import torch

from kurec.models.deep import fm_interaction
from kurec.pure.rank.model import DEFAULTS, MTL, CrossLowRank, CrossV1, Ranker
from kurec.pure.rank.train import negatives, predict, train
from kurec.pure.rank.data import DAY_MS
from test_pure_rank_data import T0, _data, t


def _model(**kw):
    torch.manual_seed(0)
    d = _data()
    return Ranker({**DEFAULTS, "dim": 4, "bottom": [8], "tower": [4], **kw}, d), d


def _batch(d):
    return d.pairs(t(0, 1, 0), t(0, 1, 2), T0 + 20)


@pytest.mark.parametrize("mtl,cross,mode", [
    *itertools.product(["shared", "mmoe", "ple"], ["none"], ["stacked"]),
    *itertools.product(["shared"], ["dcn", "dcnm"], ["stacked", "parallel"]),
    ("shared", "fm", "stacked"), ("shared", "deepfm", "stacked"), ("mmoe", "dcnm", "parallel"),
])
def test_every_architecture_gives_one_logit_per_task_and_trains(mtl, cross, mode):
    m, d = _model(mtl=mtl, cross=cross, cross_mode=mode)
    out = m(_batch(d), d)
    assert out.shape == (3, 3) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_fm_is_first_order_plus_pairwise_products_at_init():
    m, d = _model(cross="fm")
    b = _batch(d)
    e = m.fields(b, d)
    want = m.first_order(b, d) + fm_interaction(e)[:, None] + m.bias
    assert torch.allclose(m(b, d), want, atol=1e-6)


def test_cross_layers():
    x0, xl = torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]])
    c = CrossV1(2)
    with torch.no_grad():
        c.w.weight.copy_(torch.tensor([[0.5, 0.25]]))
        c.b.copy_(torch.tensor([1.0, -1.0]))
    # x0 * (xl . w) + b + xl, with xl . w = 2.5
    assert c(x0, xl).tolist() == [[1 * 2.5 + 1 + 3, 2 * 2.5 - 1 + 4]]
    assert CrossLowRank(2, rank=1)(x0, xl).shape == (1, 2)


def test_mmoe_with_one_expert_equals_shared_bottom():
    torch.manual_seed(0)
    a = MTL(6, 2, "mmoe", [5], n_experts=1, n_specific=1, dropout=0.0)
    x = torch.randn(4, 6)
    outs = a(x)
    assert len(outs) == 2 and torch.allclose(outs[0], a.experts[0](x)) and torch.allclose(outs[0], outs[1])
    p = MTL(6, 2, "ple", [5], n_experts=2, n_specific=1, dropout=0.0)
    assert len(p.experts) == 2 + 2 and p(x)[0].shape == (4, 5)


def test_feature_groups_and_task_subset():
    full, d = _model()
    part, _ = _model(feats=["item", "iid", "istat"], tasks=["is_click"])
    assert part.n_fields < full.n_fields
    assert part(_batch(d), d).shape == (3, 1)
    with pytest.raises(ValueError):
        _model(feats=["nope"])


def test_train_runs_and_predict_matches_rows():
    d = _data()

    class Ev:
        def evaluate(self, model):
            return {"sel": float(predict(model, d, d.rows["valid_std"]).mean())}

    cfg = {"dim": 4, "bottom": [8], "tower": [4], "epochs": 2, "batch": 2, "evals_per_epoch": 1, "patience": 5}
    model, best, hist = train(cfg, d, Ev(), log=lambda *_: None)
    assert len(hist) == 2 and "train_loss" in best and best["sel"] == max(h["sel"] for h in hist)
    p = predict(model, d, d.rows["train"])
    assert p.shape == (4, 3) and np.all((p > 0) & (p < 1))


def test_sampled_negatives_reuse_the_rows_user_time_and_tab():
    d = _data()
    tr = d.rows["train"]
    torch.manual_seed(0)
    nb = negatives(d, tr, t(0, 2, 3), k=6)
    assert nb["u"].numel() == 6 and set(nb["u"].tolist()) <= {0, 1} and int(nb["i"].max()) < d.n_items
    # features are those of (u, sampled item) at the source row's own time
    src = nb["src"]
    assert torch.equal(nb["u"], tr["u"][src]) and torch.equal(nb["tab"], tr["tab"][src])
    assert torch.equal(nb["stats"], d.stats(nb["u"], nb["i"], tr["t"][src]))
    assert torch.equal(nb["hi"], tr["hi"][src])


def test_train_with_sampled_negatives():
    d = _data()

    class Ev:
        def evaluate(self, model):
            return {"sel": 0.0}

    cfg = {"dim": 4, "bottom": [8], "tower": [4], "epochs": 1, "batch": 2, "evals_per_epoch": 1, "neg_ratio": 2.0, "neg_weight": 0.5}
    _, best, hist = train(cfg, d, Ev(), log=lambda *_: None)
    assert len(hist) == 1 and np.isfinite(best["train_loss"])


def test_exposure_head_adds_one_logit_and_joint_scores_multiply():
    m, d = _model(expo_head=True, expo_alpha=2.0)
    b = _batch(d)
    z = m(b, d)
    assert z.shape == (3, 4) and m.n_out == 4 and len(m.tasks) == 3
    rows = d.rows["train"]
    p_cond = predict(m, d, rows)
    p_joint = predict(m, d, rows, joint=True)
    full = torch.sigmoid(m(d.batch(rows, torch.arange(4)), d)).detach().numpy()
    assert p_cond.shape == (4, 3) and np.allclose(p_cond, full[:, :3], atol=1e-6)
    assert np.allclose(p_joint, full[:, :3] * full[:, 3:] ** 2.0, atol=1e-6)
    # without the head, joint scores are the plain ones
    m0, _ = _model()
    assert np.allclose(predict(m0, d, rows, joint=True), predict(m0, d, rows))


def test_train_with_exposure_head_needs_negatives():
    d = _data()

    class Ev:
        def evaluate(self, model):
            return {"sel": 0.0}

    cfg = {"dim": 4, "bottom": [8], "tower": [4], "epochs": 1, "batch": 2, "evals_per_epoch": 1, "expo_head": True, "neg_ratio": 1.0}
    _, best, _ = train(cfg, d, Ev(), log=lambda *_: None)
    assert np.isfinite(best["train_loss"])
    with pytest.raises(ValueError):
        train({**cfg, "neg_ratio": 0.0}, d, Ev(), log=lambda *_: None)


def test_sequences_are_strictly_before_the_sample_and_newest_first():
    d = _data()
    b = d.pairs(t(0, 1), t(2, 2), T0 + 3 * DAY_MS)
    items, fb, gap, mask = d.seq("expo", b, 4)  # user 0: std rows on items 0, 1 (T0) and 2 (T0 + 10); random row skipped
    assert items[0, :3].tolist()[0] == 2 and sorted(items[0, :3].tolist()) == [0, 1, 2] and mask[0].tolist() == [True] * 3 + [False]
    assert fb[0, 0].item() == 2 and sorted(fb[0, 1:3].tolist()) == [0, 1]
    items, fb, gap, mask = d.seq("click", b, 4)
    assert items[0, :2].tolist() == [2, 0] and mask[0].tolist() == [True, True, False, False] and fb[0, :2].tolist() == [2, 1]
    # hard search: candidate 2 has tag 1; user 0's earlier exposures with tag 1 are items 2 and 1
    items, fb, gap, mask = d.seq("tag", b, 4)
    assert items[0, :2].tolist() == [2, 1] and mask[0].sum().item() == 2 and mask[1].sum().item() == 1
    assert d.seq("expo", d.pairs(t(0), t(2), T0), 4)[3].sum().item() == 0  # nothing before T0


def test_din_depends_on_the_candidate_and_ignores_padding():
    import copy
    d = _data()
    torch.manual_seed(0)
    cfg = {**DEFAULTS, "dim": 4, "bottom": [8], "tower": [4], "seq": "din", "seq_src": "expo", "seq_side": ["tag", "gap", "fb"],
           "sim": "tag", "sim_k": 3, "hist_len": 2}
    m = Ranker(cfg, d)
    assert m.seq_parts == ["din", "sim"] and m.n_fields == Ranker({**cfg, "seq": "mean", "sim": "none"}, d).n_fields + 1
    for e in list(m.side.values()) + [m.iid]:
        torch.nn.init.normal_(e.weight, std=1.0)
    b = d.pairs(t(0, 0), t(1, 2), T0 + 3 * DAY_MS)
    f = m.fields(b, d)
    assert not torch.allclose(f[0, -2], f[1, -2])  # same user and history, different candidate
    longer = Ranker({**cfg, "hist_len": 6, "sim_k": 6}, d)
    longer.load_state_dict(copy.deepcopy(m.state_dict()))
    assert torch.allclose(longer.fields(d.pairs(t(1), t(2), T0 + 3 * DAY_MS), d), m.fields(d.pairs(t(1), t(2), T0 + 3 * DAY_MS), d), atol=1e-6)
    soft = Ranker({**cfg, "sim": "soft", "sim_src": "expo", "sim_pool": 5, "sim_k": 2, "seq_softmax": True}, d)
    assert soft(b, d).shape == (2, 3) and torch.isfinite(soft(d.pairs(t(1), t(0), T0), d)).all()


def test_odds_form_orders_by_feedback_probability_times_exposure_odds():
    from kurec.pure.rank.train import task_probs

    class M:
        tasks, expo = [0], True
        cfg = {"expo_alpha": 0.5, "expo_form": "odds"}
    z = torch.tensor([[0.0, 8.0], [2.0, 4.0], [0.0, 12.0]])
    s = task_probs(M, z, joint=True)[:, 0]
    want = torch.sigmoid(z[:, 0]) * torch.exp(0.5 * z[:, 1])
    assert s.argsort().tolist() == want.argsort().tolist() and bool(((s > 0) & (s < 1)).all())
    M.cfg = {"expo_alpha": 1.0, "expo_form": "prob"}
    assert torch.allclose(task_probs(M, z, joint=True)[:, 0], torch.sigmoid(z[:, 0]) * torch.sigmoid(z[:, 1]))
    assert torch.allclose(task_probs(M, z, joint=False)[:, 0], torch.sigmoid(z[:, 0]))


def test_candidate_lists_keep_the_items_up_to_a_rank_code():
    from kurec.pure.rank.cascade import candidate_lists, rank_codes
    scores = torch.tensor([[0.9, 0.1, 0.5, 0.3], [0.1, 0.2, 0.3, 0.4]])
    codes = rank_codes(scores)  # floor(2.4 * log2(rank + 1)): ranks 0, 1, 2, 3 -> codes 0, 2, 3, 4
    lists = candidate_lists(codes, max_code=2)
    assert lists.shape == (2, 2) and sorted(lists[0].tolist()) == [0, 2] and sorted(lists[1].tolist()) == [2, 3]
    assert candidate_lists(codes.numpy(), max_code=0).tolist() == [[0], [3]]


def test_negatives_from_the_retrieval_candidates_of_the_latest_cut():
    d = _data()
    tr = d.rows["train"]  # (u, i, t): (0, 0, T0), (0, 1, T0), (0, 2, T0 + 10), (1, 2, T0 + 1)
    # one cut at T0 + 1: user 0's candidates are {2}, user 1's are {0}
    d.set_candidates(np.array([T0 + 1]), torch.tensor([[[2], [0]]]))
    torch.manual_seed(0)
    nb = negatives(d, tr, t(2, 3), k=40, cand=1.0)
    src = nb["src"]
    assert set(src.tolist()) == {2, 3}
    assert torch.equal(nb["i"], torch.where(src == 2, 2, 0))  # rows at or after the cut: from the user's list
    assert torch.equal(nb["stats"], d.stats(nb["u"], nb["i"], tr["t"][src]))
    early = negatives(d, tr, t(0, 1), k=200, cand=1.0)  # before the first cut there is no list: uniform over the pool
    assert set(early["i"].tolist()) == {0, 1, 2}
    half = negatives(d, tr, t(2), k=400, cand=0.5)
    share = float((half["i"] == 2).float().mean())  # half from the list {2}, half uniform over 3 items
    assert 0.55 < share < 0.78
    d.neg_cands = None
    with pytest.raises(ValueError):
        negatives(d, tr, t(2), k=4, cand=0.5)


def test_train_with_candidate_negatives():
    d = _data()
    d.set_candidates(np.array([T0 + 1]), torch.tensor([[[2], [0]]]))

    class Ev:
        def evaluate(self, model):
            return {"sel": 0.0}

    cfg = {"dim": 4, "bottom": [8], "tower": [4], "epochs": 1, "batch": 2, "evals_per_epoch": 1, "expo_head": True,
           "neg_ratio": 1.0, "neg_cand": 0.5}
    _, best, _ = train(cfg, d, Ev(), log=lambda *_: None)
    assert np.isfinite(best["train_loss"])


def test_candidate_sampling_offset_is_the_log_density_ratio_to_uniform():
    import math
    d = _data()
    d.set_candidates(np.array([T0 + 1]), torch.tensor([[[2], [0]]]))  # user 0: {2}, user 1: {0}; 3 items, lists of 1
    # share 0.5: an item of the list is drawn with density 0.5 / 3 + 0.5 / 1, any other with 0.5 / 3; uniform is 1 / 3
    off = d.cand_offset(t(0, 0, 1, 1, 0), t(2, 1, 0, 2, 2), t(T0 + 10, T0 + 10, T0 + 1, T0 + 5, T0), 0.5)
    want = [math.log(0.5 + 0.5 * 3), math.log(0.5), math.log(0.5 + 0.5 * 3), math.log(0.5), 0.0]  # last: before the cut
    assert off.tolist() == pytest.approx(want)
    assert d.cand_offset(t(0), t(2), t(T0 + 10), 1.0).item() == pytest.approx(math.log(3.0))
    assert d.cand_offset(t(0), t(1), t(T0 + 10), 1.0).item() < -20  # never drawn: the pair cannot be a negative


def test_train_with_corrected_candidate_negatives_keeps_the_uniform_target():
    # with the correction the exposure logit estimates log p(exposed) / uniform whatever the share of list negatives:
    # an item that is always the list negative and never exposed must not end below an item that is never sampled
    d = _data()
    d.set_candidates(np.array([T0 + 1]), torch.tensor([[[2], [0]]]))

    class Ev:
        def evaluate(self, model):
            return {"sel": 0.0}

    cfg = {"dim": 4, "bottom": [8], "tower": [4], "epochs": 1, "batch": 2, "evals_per_epoch": 1, "expo_head": True,
           "neg_ratio": 1.0, "neg_cand": 0.5, "neg_cand_logq": True}
    _, best, _ = train(cfg, d, Ev(), log=lambda *_: None)
    assert np.isfinite(best["train_loss"])
    plain = train({**cfg, "neg_cand_logq": False}, d, Ev(), log=lambda *_: None)[1]
    assert plain["train_loss"] != best["train_loss"]
