"""Generative next-item model over semantic IDs (kurec/pure/genrec/model.py): composed item vectors, the level-by-level
head, exact scoring of every item and constrained beam search."""
import numpy as np
import pytest
import torch

from kurec.pure.genrec.evaluate import evaluate_beam
from kurec.pure.genrec.model import GEN_DEFAULTS, SidNextItem, beam_ranks
from kurec.pure.genrec.recall import click_sequences, gauc_by_item_group, snapshot_scores, with_request_row
from kurec.pure.genrec.sid import random_codes
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import evaluate, ranks_from_scores, summarize
from kurec.pure.nextitem.train import train

H = 3_600_000
T0 = 1_649_433_600_000
N, K, L = 30, 4, 3
SMALL = {"dim": 8, "layers": 2, "heads": 2, "max_len": 6, "dropout": 0.0}


def _window(seed=0, b=3, w=6, n=(6, 4, 5)):
    g = torch.Generator().manual_seed(seed)
    n = torch.tensor(n)
    valid = torch.arange(w)[None, :] < n[:, None]
    item = torch.randint(1, N + 1, (b, w), generator=g) * valid
    time = (T0 + torch.cumsum(torch.randint(1, 30 * H, (b, w), generator=g), 1)) * valid
    return {"n": n, "item": item, "time": time}


def _model(**kw):
    torch.manual_seed(0)
    codes = random_codes(N, L, K, seed=0)
    m = SidNextItem({**GEN_DEFAULTS, **SMALL, **kw}, N, T0, T0 + 30 * 24 * H, codes=codes, k=K).eval()
    with torch.no_grad():  # the default init is too small for the scores of different items to differ visibly
        for p in m.parameters():
            if p.dim() > 1:
                p.mul_(20.0)
    return m, codes


def test_item_vector_is_the_sum_of_its_code_vectors():
    m, codes = _model(item_in=["sid"])
    table = m.item_table()
    assert table.shape == (N + 1, 8) and float(table[0].abs().sum()) == 0.0
    want = sum(m.code_emb[lv].weight[codes[4, lv]] for lv in range(L))
    assert torch.allclose(table[5], want, atol=1e-6)


def test_item_vector_can_add_an_id_embedding():
    m, codes = _model(item_in=["id", "sid"])
    want = m.item_emb.weight[5] + sum(m.code_emb[lv].weight[codes[4, lv]] for lv in range(L))
    assert torch.allclose(m.item_table()[5], want, atol=1e-6)


def test_scores_are_log_probabilities_over_the_items():
    m, _ = _model()
    s = m.score(_window())
    assert s.shape == (3, N + 1)
    assert torch.isinf(s[:, 0]).all() and (s[:, 0] < 0).all()
    assert torch.allclose(s[:, 1:].exp().sum(1), torch.ones(3), atol=1e-5)
    assert float(s[:, 1:].std()) > 0.01  # not a constant


def test_loss_is_the_mean_negative_log_probability_of_the_targets():
    m, _ = _model()
    w = _window()
    h = m.states(w)
    want, count = 0.0, 0
    for b in range(3):
        for i in range(int(w["n"][b]) - 1):
            want -= float(m.item_logp(h[b, i][None])[0, w["item"][b, i + 1]])
            count += 1
    assert float(m.loss(w)) == pytest.approx(want / count, rel=1e-5)


def test_hist_mask_skips_targets_already_in_the_history():
    m, _ = _model(hist_mask=True)
    w = _window()
    w["item"][0, 3] = w["item"][0, 1]  # a repeated item: its position is not a training target
    h = m.states(w)
    want, count = 0.0, 0
    for b in range(3):
        for i in range(int(w["n"][b]) - 1):
            y = int(w["item"][b, i + 1])
            if y in w["item"][b, :i + 1].tolist():
                continue
            want -= float(m.item_logp(h[b, i][None])[0, y])
            count += 1
    assert float(m.loss(w)) == pytest.approx(want / count, rel=1e-5)


def test_full_width_beam_search_equals_exact_scoring():
    m, _ = _model()
    w = _window()
    exact = m.score(w)[:, 1:]
    items, scores = m.beam(w, width=K ** L)
    order = exact.argsort(1, descending=True)
    assert items.shape == (3, N)
    assert torch.equal(items, order + 1)
    assert torch.allclose(scores, exact.gather(1, order), atol=1e-5)


def test_narrow_beam_returns_distinct_real_items_best_first():
    m, _ = _model()
    w = _window()
    items, scores = m.beam(w, width=5)
    assert items.shape == (3, 5)
    assert int(items.min()) >= 1 and int(items.max()) <= N
    for row in items.tolist():
        assert len(set(row)) == 5
    assert bool((scores[:, :-1] >= scores[:, 1:]).all())
    exact = m.score(w)
    assert torch.allclose(scores, exact.gather(1, items), atol=1e-5)  # a beam score is the item's exact log-probability


def test_id_output_scores_all_items_with_the_composed_vectors():
    m, _ = _model(out="id", item_in=["sid"])
    w = _window()
    s = m.score(w)
    rows, last = torch.arange(3), w["n"] - 2
    assert torch.allclose(s, m.states(w)[rows, last] @ m.item_table().T, atol=1e-5)


def test_beam_ranks_skip_history_items_and_mark_misses():
    items = torch.tensor([[5, 2, 9, 4], [7, 1, 3, 8]])
    target = torch.tensor([9, 6])
    history = torch.tensor([[5, 0, 0], [1, 2, 0]])
    assert beam_ranks(items, target, history, n_items=30).tolist() == [2, 31]  # 5 is history; 6 is not in the list
    assert beam_ranks(items, torch.tensor([5, 8]), history, n_items=30).tolist() == [31, 3]  # a target in its history misses


def test_exact_ranks_agree_with_full_width_beam_ranks():
    m, _ = _model()
    w = _window()
    rows = torch.arange(3)
    target = w["item"][rows, w["n"] - 1]
    history = w["item"].clone()
    history[rows, w["n"] - 1] = 0
    items, _ = m.beam(w, width=K ** L)
    assert beam_ranks(items, target, history, N).tolist() == ranks_from_scores(m.score(w), target, history).tolist()


def test_training_learns_a_deterministic_next_item_rule():
    rng = np.random.default_rng(0)
    users, length = 64, 8
    start = rng.integers(1, N + 1, users)
    item = ((start[:, None] - 1 + 3 * np.arange(length)[None, :]) % N + 1).reshape(-1)  # next = current + 3 (mod N)
    arrays = {"user": np.arange(users), "offset": np.arange(users + 1) * length, "video": np.arange(N),
              "item": item.astype(np.int32), "time": (T0 + np.tile(np.arange(length) * H, users)).astype(np.int64)}
    data = SeqData(arrays)
    codes = random_codes(N, L, K, seed=1)
    cfg = {**GEN_DEFAULTS, **SMALL, "dim": 16, "max_len": 8, "epochs": 60, "batch": 32, "lr": 5e-3, "eval_every": 60,
           "patience": 0, "amp": False}
    model, hist = train(cfg, data, drop=1, eval_drop=0,
                        model_fn=lambda *a: SidNextItem(*a, codes=codes, k=K), log=lambda s: None)
    assert hist[-1]["hr@10"] > 0.9
    assert summarize(evaluate(model, data, 0))["hr@10"] == pytest.approx(hist[-1]["hr@10"])


def _rule_data(users=64, length=8, seed=0):
    rng = np.random.default_rng(seed)
    start = rng.integers(1, N + 1, users)
    item = ((start[:, None] - 1 + 3 * np.arange(length)[None, :]) % N + 1).reshape(-1)
    return SeqData({"user": np.arange(users), "offset": np.arange(users + 1) * length, "video": np.arange(N),
                    "item": item.astype(np.int32), "time": (T0 + np.tile(np.arange(length) * H, users)).astype(np.int64)})


def test_keep_best_returns_the_model_of_the_best_evaluated_epoch():
    data, codes = _rule_data(), random_codes(N, L, K, seed=1)
    cfg = {**GEN_DEFAULTS, **SMALL, "max_len": 8, "epochs": 6, "batch": 32, "lr": 2e-2, "eval_every": 1, "patience": 0, "amp": False}
    model, hist = train(cfg, data, drop=2, eval_drop=1, keep_best=True,
                        model_fn=lambda *a: SidNextItem(*a, codes=codes, k=K), log=lambda s: None)
    best = max(hist, key=lambda h: h["ndcg@10"])
    assert best["epoch"] != hist[-1]["epoch"] or len({h["ndcg@10"] for h in hist}) == 1 or best is hist[-1]
    assert summarize(evaluate(model, data, 1))["ndcg@10"] == pytest.approx(best["ndcg@10"])


def test_evaluate_beam_with_full_width_matches_the_exact_evaluation():
    data, codes = _rule_data(), random_codes(N, L, K, seed=1)
    torch.manual_seed(0)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL, "max_len": 8}, N, data.t_min, data.t_max, codes=codes, k=K).eval()
    exact = evaluate(model, data, 0, batch=16)
    assert evaluate_beam(model, data, 0, width=K ** L, batch=16).tolist() == exact.tolist()
    narrow = evaluate_beam(model, data, 0, width=3, batch=16)
    # a narrow beam either loses the target or lists it no later than the exact ranking does: the items it pruned
    # on the way can only be ones that the exact ranking puts ahead of the target
    assert ((narrow <= exact) | (narrow == N + 1)).all()
    assert (narrow == N + 1).any() and (narrow <= 3).any()


def test_train_calls_on_epoch_after_every_epoch_and_without_an_evaluation_target():
    data, codes = _rule_data(), random_codes(N, L, K, seed=1)
    cfg = {**GEN_DEFAULTS, **SMALL, "max_len": 8, "epochs": 3, "batch": 32, "amp": False}
    seen = []
    model, hist = train(cfg, data, drop=0, model_fn=lambda *a: SidNextItem(*a, codes=codes, k=K), log=lambda s: None,
                        on_epoch=lambda m, epoch: seen.append((epoch, m.training)))
    assert [e for e, _ in seen] == [1, 2, 3] and hist == []


def test_snapshot_data_appends_a_request_row_and_scores_every_user():
    # two users with clicks, one without; items are 1-based ids of N videos
    u = np.array([0, 0, 0, 2, 2])
    i = np.array([4, 7, 9, 1, 4])
    t = T0 + np.array([1, 2, 3, 1, 5]) * H
    seq = click_sequences(u, i, t, n_users=3, n_items=N)
    assert seq["offset"].tolist() == [0, 3, 3, 5] and seq["item"].tolist() == [5, 8, 10, 2, 5]
    snap = with_request_row(seq, T0 + 10 * H)
    assert snap["offset"].tolist() == [0, 4, 5, 8]
    assert snap["time"][[3, 4, 7]].tolist() == [T0 + 10 * H] * 3
    data = SeqData(snap)
    torch.manual_seed(0)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL}, N, data.t_min, data.t_max, codes=random_codes(N, L, K, seed=0), k=K).eval()
    prior = torch.linspace(0, 1, N)
    s = snapshot_scores(model, data, torch.tensor([0, 1, 2]), prior)
    assert s.shape == (3, N)
    assert torch.allclose(s[1], prior)  # no history: the prior
    w = data.window(torch.tensor([0]), 0, model.cfg["max_len"])
    assert torch.allclose(s[0], model.score(w)[0, 1:], atol=1e-6)  # the state after the user's last click, at the request time
    # the request row's own item is never read: changing it leaves the scores unchanged
    snap2 = {k: v.copy() for k, v in snap.items()}
    snap2["item"][3] = 9
    assert torch.allclose(snapshot_scores(model, SeqData(snap2), torch.tensor([0]), prior), s[:1], atol=1e-6)


def test_gauc_by_item_group_ranks_inside_each_slice_of_items():
    # user 0: slice a perfectly ordered, slice b reversed; user 1: slice a has one class only (skipped), slice b ordered
    u = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y = np.array([1, 0, 1, 0, 1, 1, 1, 0])
    s = np.array([.9, .1, .2, .8, .5, .6, .7, .3])
    grp = np.array(["a", "a", "b", "b", "a", "a", "b", "b"])
    out = gauc_by_item_group(y, s, u, grp)
    assert out["a"] == (pytest.approx(1.0), 2)      # only user 0 counts: 2 rows
    assert out["b"] == (pytest.approx(0.5), 4)      # user 0: 0.0, user 1: 1.0, two rows each


def test_item_leaf_keeps_a_distribution_and_beam_search_agrees_with_exact_scoring():
    m, codes = _model(leaf="item")
    w = _window()
    s = m.score(w)
    assert torch.allclose(s[:, 1:].exp().sum(1), torch.ones(3), atol=1e-5)
    items, scores = m.beam(w, width=K ** L)
    order = s[:, 1:].argsort(1, descending=True)
    assert torch.equal(items, order + 1) and torch.allclose(scores, s[:, 1:].gather(1, order), atol=1e-5)
    narrow, ns = m.beam(w, width=5)
    assert torch.allclose(ns, s.gather(1, narrow), atol=1e-5)
    # the last level scores an item with its own vector: changing it moves that item's score, not the code tables
    # (an item that shares its prefix with another one; an only child has probability 1 at the last level whatever its vector)
    _, pair, size = torch.unique(codes[:, :-1], dim=0, return_inverse=True, return_counts=True)
    i = int((size[pair] > 1).nonzero()[0]) + 1
    torch.manual_seed(0)  # a model at its default (small) init: the softmax between the siblings is not saturated
    soft = SidNextItem({**GEN_DEFAULTS, **SMALL, "leaf": "item"}, N, T0, T0 + 30 * 24 * H, codes=codes, k=K).eval()
    before = soft.score(w)[0, i].item()
    with torch.no_grad():
        soft.leaf.weight[i] += 1.0
    assert abs(soft.score(w)[0, i].item() - before) > 1e-3


def test_item_leaf_loss_is_the_mean_negative_log_probability_of_the_targets():
    m, _ = _model(leaf="item")
    w = _window()
    h = m.states(w)
    want, count = 0.0, 0
    for b in range(3):
        for i in range(int(w["n"][b]) - 1):
            want -= float(m.item_logp(h[b, i][None])[0, w["item"][b, i + 1]])
            count += 1
    assert float(m.loss(w)) == pytest.approx(want / count, rel=1e-5)
