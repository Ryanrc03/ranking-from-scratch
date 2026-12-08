"""Second round of the generative model (kurec/pure/genrec/model.py): several prototype vectors per code, leaves tied to
the input ID table, history items masked at the leaf level, an auxiliary flat softmax and its distillation into the
levels, the hybrid ranking; and the trees built for it (kurec/pure/genrec/sid.py)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from kurec.pure.genrec.evaluate import evaluate_flat, evaluate_hybrid
from kurec.pure.genrec.model import GEN_DEFAULTS, SidNextItem
from kurec.pure.genrec.sid import anchor_assign, cluster_codes, kmeans, prefix_tables, random_codes
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import ranks_from_scores

H = 3_600_000
T0 = 1_649_433_600_000
N, K, L = 30, 4, 3
SMALL = {"dim": 8, "layers": 2, "heads": 2, "max_len": 6, "dropout": 0.0}
NEG = float("-inf")


def _window(seed=0, b=3, w=6, n=(6, 4, 5)):
    g = torch.Generator().manual_seed(seed)
    n = torch.tensor(n)
    valid = torch.arange(w)[None, :] < n[:, None]
    item = torch.randint(1, N + 1, (b, w), generator=g) * valid
    time = (T0 + torch.cumsum(torch.randint(1, 30 * H, (b, w), generator=g), 1)) * valid
    return {"n": n, "item": item, "time": time}


def _model(scale=20.0, **kw):
    torch.manual_seed(0)
    codes = random_codes(N, L, K, seed=0)
    m = SidNextItem({**GEN_DEFAULTS, **SMALL, **kw}, N, T0, T0 + 30 * 24 * H, codes=codes, k=K).eval()
    with torch.no_grad():  # the default init is too small for the scores of different items to differ visibly
        for p in m.parameters():
            if p.dim() > 1:
                p.mul_(scale)
    return m, codes


def _positions(w, skip_seen=False):
    for b in range(w["n"].numel()):
        for i in range(int(w["n"][b]) - 1):
            y = int(w["item"][b, i + 1])
            if skip_seen and y in w["item"][b, :i + 1].tolist():
                continue
            yield b, i, y


def _rule_data(users=64, length=8, seed=0):
    rng = np.random.default_rng(seed)
    start = rng.integers(1, N + 1, users)
    item = ((start[:, None] - 1 + 3 * np.arange(length)[None, :]) % N + 1).reshape(-1)
    return SeqData({"user": np.arange(users), "offset": np.arange(users + 1) * length, "video": np.arange(N),
                    "item": item.astype(np.int32), "time": (T0 + np.tile(np.arange(length) * H, users)).astype(np.int64)})


# ---- prototypes ---------------------------------------------------------------------------------------------------------
def test_prototypes_keep_a_distribution_and_a_code_logit_is_the_logsumexp_over_its_prototypes():
    m, codes = _model(protos=3)
    w = _window()
    s = m.score(w)
    assert torch.allclose(s[:, 1:].exp().sum(1), torch.ones(3), atol=1e-5)
    items, scores = m.beam(w, width=K ** L)
    order = s[:, 1:].argsort(1, descending=True)
    assert torch.equal(items, order + 1) and torch.allclose(scores, s[:, 1:].gather(1, order), atol=1e-5)
    rows, last = torch.arange(3), w["n"] - 2
    z = m._z(0, m.states(w)[rows, last])
    logit = torch.einsum("bd,kpd->bkp", z, m.proto[0].weight.view(K, 3, -1)).logsumexp(-1)
    used = torch.zeros(K, dtype=torch.bool)
    used[codes[:, 0]] = True
    first = F.softmax(logit.masked_fill(~used, NEG), -1)
    want = torch.stack([s[:, 1:].exp()[:, codes[:, 0] == c].sum(1) for c in range(K)], 1)  # p(first code) from the item scores
    assert torch.allclose(first, want, atol=1e-5)


def test_prototype_loss_is_the_mean_negative_log_probability_of_the_targets():
    m, _ = _model(protos=2, leaf="item")
    w = _window()
    h = m.states(w)
    want = [-float(m.item_logp(h[b, i][None])[0, y]) for b, i, y in _positions(w)]
    assert float(m.loss(w)) == pytest.approx(sum(want) / len(want), rel=1e-5)


# ---- tied leaves --------------------------------------------------------------------------------------------------------
def test_leaf_tie_scores_the_last_level_with_the_input_id_vectors():
    m, _ = _model(leaf="item", leaf_tie=True, item_in=["id"])
    assert m.leaf is None
    own, _ = _model(leaf="item", item_in=["id"])
    own.load_state_dict(m.state_dict(), strict=False)
    with torch.no_grad():
        own.leaf.weight.copy_(m.item_emb.weight)
    w = _window()
    assert torch.allclose(m.score(w), own.score(w), atol=1e-5)
    with pytest.raises(ValueError):
        _model(leaf="item", leaf_tie=True, item_in=["sid"])


# ---- history items masked at the leaf level -------------------------------------------------------------------------------
def test_leaf_mask_removes_history_items_and_renormalises_among_their_unseen_siblings():
    m, codes = _model(scale=5.0, leaf="item", leaf_mask=True, hist_mask=True)
    plain, _ = _model(scale=5.0, leaf="item", hist_mask=True)  # the same weights
    w = _window()
    s, p = m.score(w), plain.score(w).exp()
    _, group = torch.unique(codes[:, :-1], dim=0, return_inverse=True)
    checked = 0
    for b in range(3):
        hist = set(w["item"][b, :int(w["n"][b]) - 1].tolist())
        for i in range(1, N + 1):
            if i in hist:
                assert s[b, i] == NEG
                continue
            sib = ((group == group[i - 1]).nonzero().squeeze(1) + 1).tolist()
            unseen = [j for j in sib if j not in hist]
            want = p[b, i] * p[b, sib].sum() / p[b, unseen].sum()  # the node keeps its mass, shared by its unseen items
            assert float(s[b, i].exp()) == pytest.approx(float(want), rel=1e-4)
            checked += len(unseen) < len(sib)
    assert checked > 0  # some unseen item did have a seen sibling


def test_leaf_mask_loss_and_beam_follow_the_masked_scores():
    m, _ = _model(leaf="item", leaf_mask=True, hist_mask=True)
    w = _window()
    w["item"][0, 3] = w["item"][0, 1]
    h = m.states(w)
    want = [-float(m.item_logp(h[b, i][None], w["item"][b, :i + 1][None])[0, y]) for b, i, y in _positions(w, skip_seen=True)]
    assert float(m.loss(w)) == pytest.approx(sum(want) / len(want), rel=1e-5)
    s = m.score(w)
    items, scores = m.beam(w, width=K ** L)
    for b in range(3):
        live = torch.isfinite(scores[b])
        assert sorted(items[b][live].tolist()) == (torch.isfinite(s[b]).nonzero().squeeze(1)).tolist()
        assert torch.allclose(scores[b][live], s[b][items[b][live]], atol=1e-5)
        assert bool((scores[b][live][:-1] >= scores[b][live][1:]).all())
    with pytest.raises(ValueError):
        _model(leaf="item", leaf_mask=True, hist_mask=False)


# ---- auxiliary flat softmax and its distillation ----------------------------------------------------------------------------
def _flat_logp(m, q, seen=()):
    logit = q @ m.leaf.weight.T
    logit[0] = NEG
    for j in seen:
        logit[j] = NEG
    return F.log_softmax(logit, -1)


@pytest.mark.parametrize("hist_mask", [False, True])
def test_aux_id_adds_a_flat_softmax_over_all_items_on_the_leaf_vectors(hist_mask):
    m, _ = _model(leaf="item", aux_id=0.5, hist_mask=hist_mask)
    base, _ = _model(leaf="item", hist_mask=hist_mask)
    w = _window()
    w["item"][0, 3] = w["item"][0, 1]
    h = m.states(w)
    flat = [-float(_flat_logp(m, h[b, i], w["item"][b, :i + 1].tolist() if hist_mask else ())[y])
            for b, i, y in _positions(w, skip_seen=hist_mask)]
    assert float(m.loss(w)) == pytest.approx(float(base.loss(w)) + 0.5 * sum(flat) / len(flat), rel=1e-5)


def test_kd_distils_the_flat_head_into_every_level_along_the_true_path():
    m, codes = _model(scale=6.0, leaf="item", aux_id=1.0, kd=0.7)
    base, _ = _model(scale=6.0, leaf="item", aux_id=1.0)
    t = prefix_tables(codes, K)
    w = _window()
    h = m.states(w)
    kd, count = 0.0, 0
    for b, i, y in _positions(w):
        p = _flat_logp(m, h[b, i]).exp()[1:]
        u = h[b, i]
        for lv in range(L):
            node = t["item_prefix"][lv][y - 1]
            under = t["item_prefix"][lv] == node
            mass = torch.zeros(K).index_add_(0, codes[:, lv], p * under)
            mass = mass / mass.sum()
            logit = m._code_logits(lv, m._z(lv, u[None]), node[None])[0].masked_fill(~t["allowed"][lv][node], NEG)
            logp = F.log_softmax(logit, -1)
            kd -= float((mass[mass > 0] * logp[mass > 0]).sum())
            u = u + m.code_emb[lv].weight[codes[y - 1, lv]]
        count += 1
    assert float(m.loss(w)) == pytest.approx(float(base.loss(w)) + 0.7 * kd / count, rel=1e-4)


def test_kd_does_not_send_gradients_into_the_teacher_distribution():
    m, _ = _model(scale=6.0, leaf="item", aux_id=1.0, kd=1.0)
    g = torch.Generator().manual_seed(0)
    q, y = torch.randn(5, 8, generator=g), torch.tensor([0, 3, 7, 11, 29])  # states and 0-based targets
    logit = torch.randn(5, N + 1, generator=g).requires_grad_(True)
    m._distill(q, y, F.log_softmax(logit, -1)).backward()
    assert logit.grad is None or float(logit.grad.abs().sum()) == 0.0  # the teacher is a constant
    assert float(m.head[0][1].weight.grad.abs().sum()) > 0  # the level heads are what it trains


# ---- flat and hybrid ranking -------------------------------------------------------------------------------------------
def test_flat_score_is_the_state_times_the_leaf_vectors():
    m, _ = _model(leaf="item", aux_id=1.0)
    w = _window()
    rows, last = torch.arange(3), w["n"] - 2
    s = m.flat_score(w)
    assert torch.allclose(s[:, 1:], (m.states(w)[rows, last] @ m.leaf.weight.T)[:, 1:], atol=1e-5)
    assert bool((s[:, 0] == NEG).all())


def test_hybrid_ranking_reranks_the_beam_with_the_flat_head():
    data, codes = _rule_data(), random_codes(N, L, K, seed=1)
    torch.manual_seed(0)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL, "max_len": 8, "leaf": "item", "aux_id": 1.0}, N, data.t_min, data.t_max,
                        codes=codes, k=K).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.mul_(20.0)
    flat = evaluate_flat(model, data, 0, batch=16)
    w = data.window(torch.arange(16), 0, 8)
    rows = torch.arange(16)
    history = w["item"].clone()
    history[rows, w["n"] - 1] = 0
    assert flat[:16].tolist() == ranks_from_scores(model.flat_score(w), w["item"][rows, w["n"] - 1], history).tolist()
    assert evaluate_hybrid(model, data, 0, width=K ** L, batch=16).tolist() == flat.tolist()
    narrow = evaluate_hybrid(model, data, 0, width=3, batch=16)
    assert ((narrow <= flat) | (narrow == N + 1)).all()  # inside the beam the flat order holds; outside is a miss
    assert (narrow == N + 1).any()


# ---- trees ---------------------------------------------------------------------------------------------------------------
def test_weighted_kmeans_moves_a_center_onto_a_heavy_point():
    x = torch.tensor([[0.0], [0.05], [-0.05], [0.1], [-0.1], [1.0], [1.2], [1.25], [1.15], [1.3], [1.1]])
    weight = torch.ones(11)
    plain, _ = kmeans(x, 2, seed=0)
    assert float(plain.max()) == pytest.approx(x[5:].mean().item(), abs=1e-4)
    weight[5] = 1000.0
    heavy, assign = kmeans(x, 2, seed=0, weight=weight)
    assert float(heavy.max()) == pytest.approx(1.0, abs=0.01)
    assert assign[:5].unique().numel() == 1 and assign[5:].unique().numel() == 1


def test_kmeans_cap_limits_the_cluster_size():
    g = torch.Generator().manual_seed(0)
    x = torch.cat([torch.randn(44, 2, generator=g) * 0.1, torch.randn(8, 2, generator=g) * 0.1 + 5.0])
    _, free = kmeans(x, 4, seed=0)
    assert int(torch.bincount(free, minlength=4).max()) > 14
    _, capped = kmeans(x, 4, seed=0, cap=14)
    assert int(torch.bincount(capped, minlength=4).max()) <= 14 and int(torch.bincount(capped, minlength=4).min()) >= 1


def test_cluster_codes_number_the_items_inside_their_cluster():
    assign = torch.tensor([2, 0, 2, 1, 2, 0])
    codes = cluster_codes(assign, k=3)
    assert codes[:, 0].tolist() == assign.tolist()
    assert codes[:, 1].tolist() == [0, 0, 1, 0, 2, 1]
    assert prefix_tables(codes, 3)["n_prefix"] == [1, 3]
    with pytest.raises(ValueError):
        cluster_codes(assign, k=2)  # cluster 2 holds three items


def test_anchor_assign_gives_every_heavy_item_its_own_cluster():
    x = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.2, 0.1], [9.0, 1.0], [1.0, 8.0], [0.1, 0.3], [0.3, 0.2]])
    weight = torch.tensor([50.0, 40.0, 30.0, 1.0, 2.0, 3.0, 1.0, 1.0])
    assign = anchor_assign(x, weight, k=3)
    assert assign[:3].tolist() == [0, 1, 2]  # the anchors, heaviest first
    assert assign[3:].tolist() == [0, 1, 2, 0, 0]
    capped = anchor_assign(x, weight, k=3, cap=3)
    assert int(torch.bincount(capped, minlength=3).max()) <= 3 and capped[:3].tolist() == [0, 1, 2]


# ---- where the tree loses against the flat head ----------------------------------------------------------------------------
def test_level_report_splits_both_heads_into_the_node_and_the_item_inside_it():
    from kurec.pure.genrec.evaluate import level_report
    m, codes = _model(scale=5.0, leaf="item", leaf_mask=True, hist_mask=True, aux_id=1.0)
    w = _window()
    r = level_report(m, w)
    rows = torch.arange(3)
    target = w["item"][rows, w["n"] - 1]
    tree = m.score(w)
    flat = m.flat_score(w)
    hist = w["item"].clone()
    hist[rows, w["n"] - 1] = 0
    flat = F.log_softmax(flat.scatter(1, hist, NEG), -1)
    _, group = torch.unique(codes[:, :-1], dim=0, return_inverse=True)
    for b in range(3):
        y = int(target[b])
        if y in hist[b].tolist():
            assert not bool(r["ok"][b])
            continue
        assert bool(r["ok"][b])
        assert float(r["tree_node"][b] + r["tree_item"][b]) == pytest.approx(float(tree[b, y]), abs=1e-4)
        assert float(r["flat_node"][b] + r["flat_item"][b]) == pytest.approx(float(flat[b, y]), abs=1e-4)
        sib = ((group == group[y - 1]).nonzero().squeeze(1) + 1)
        assert float(r["flat_node"][b]) == pytest.approx(float(flat[b, sib].exp().sum().log()), abs=1e-4)
        mass = torch.zeros(int(group.max()) + 1).index_add_(0, group, flat[b, 1:].exp())
        assert int(r["flat_node_rank"][b]) == int((mass >= mass[group[y - 1]]).sum())
        live = [j for j in sib.tolist() if j not in hist[b].tolist()]
        assert int(r["tree_item_rank"][b]) == sum(float(tree[b, j]) >= float(tree[b, y]) for j in live)


def test_level_report_counts_the_history_items_that_share_the_node_of_the_target():
    from kurec.pure.genrec.evaluate import level_report
    m, codes = _model(scale=5.0, leaf="item", leaf_mask=True, hist_mask=True, aux_id=1.0)
    w = _window()
    w["item"][0, 1] = w["item"][0, 0]  # a repeated history item counts once
    r = level_report(m, w)
    _, group = torch.unique(codes[:, :-1], dim=0, return_inverse=True)
    for b in range(3):
        n = int(w["n"][b])
        y = int(w["item"][b, n - 1])
        hist = set(w["item"][b, :n - 1].tolist())
        assert int(r["touched"][b]) == sum(int(group[j - 1]) == int(group[y - 1]) for j in hist)


def _node_mass(lp, group):
    return torch.zeros(lp.shape[0], int(group.max()) + 1).index_add_(1, group, lp[:, 1:].exp())


def test_mixed_scores_blend_the_node_distributions_of_both_heads_and_keep_the_tree_inside_a_node():
    from kurec.pure.genrec.evaluate import mixed_scores
    m, codes = _model(scale=5.0, leaf="item", leaf_mask=True, hist_mask=True, aux_id=1.0)
    w = _window()
    rows = torch.arange(3)
    hist = w["item"].clone()
    hist[rows, w["n"] - 1] = 0
    tree = m.score(w).scatter(1, hist, NEG)
    flat = F.log_softmax(m.flat_score(w).scatter(1, hist, NEG), -1)
    _, group = torch.unique(codes[:, :-1], dim=0, return_inverse=True)
    # a = 0: the tree, renormalised over the unseen items (a node whose items are all seen had lost its mass)
    assert torch.allclose(mixed_scores(m, w, 0.0)[:, 1:].exp(), F.softmax(tree[:, 1:], -1), atol=1e-6)
    assert torch.allclose(_node_mass(mixed_scores(m, w, 1.0), group), _node_mass(flat, group), atol=1e-5)  # the flat head's nodes
    half = mixed_scores(m, w, 0.5)
    lt, lf = _node_mass(tree, group).clamp(min=1e-30).log(), _node_mass(flat, group).clamp(min=1e-30).log()
    assert torch.allclose(_node_mass(half, group), F.softmax(0.5 * lt + 0.5 * lf, -1), atol=1e-5)
    assert bool((half[:, 0] == NEG).all()) and bool((half.gather(1, hist)[hist > 0] == NEG).all())
    for b in range(3):  # inside a node the order and the ratios of the tree are kept
        live = torch.isfinite(tree[b, 1:])
        diff, g = (half[b, 1:] - tree[b, 1:])[live], group[live]
        for c in g.unique():
            assert float(diff[g == c].max() - diff[g == c].min()) < 1e-4


def test_evaluate_mixed_at_zero_is_the_exact_evaluation_of_the_tree():
    from kurec.pure.genrec.evaluate import evaluate_mixed
    from kurec.pure.nextitem.evaluate import evaluate
    data, codes = _rule_data(), random_codes(N, L, K, seed=1)
    torch.manual_seed(0)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL, "max_len": 8, "leaf": "item", "leaf_mask": True, "hist_mask": True, "aux_id": 1.0},
                        N, data.t_min, data.t_max, codes=codes, k=K).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.mul_(5.0)
    assert evaluate_mixed(model, data, 0, 0.0, batch=16).tolist() == evaluate(model, data, 0, 16).tolist()
    assert evaluate_mixed(model, data, 0, 1.0, batch=16).tolist() != evaluate(model, data, 0, 16).tolist()


# ---- a classifier over the codes next to the dot product --------------------------------------------------------------------
def test_cls_head_starts_as_the_plain_model_and_adds_a_full_rank_term_to_the_code_logits():
    plain, codes = _model()
    m, _ = _model(cls=True)
    w = _window()
    assert torch.allclose(m.score(w), plain.score(w), atol=1e-5)  # the extra term starts at zero
    with torch.no_grad():
        for layer in m.cls:
            layer.weight.normal_(0, 0.5, generator=torch.Generator().manual_seed(1))
            layer.bias.normal_(0, 0.5, generator=torch.Generator().manual_seed(2))
    s = m.score(w)
    assert not torch.allclose(s, plain.score(w), atol=1e-3)
    assert torch.allclose(s[:, 1:].exp().sum(1), torch.ones(3), atol=1e-5)
    items, scores = m.beam(w, width=K ** L)
    order = s[:, 1:].argsort(1, descending=True)
    assert torch.equal(items, order + 1) and torch.allclose(scores, s[:, 1:].gather(1, order), atol=1e-5)
    rows, last = torch.arange(3), w["n"] - 2
    u = m.states(w)[rows, last]
    hid = m.head[0][:3](u)  # LayerNorm, Linear, GELU
    logit = m._z(0, u) @ m.code_emb[0].weight.T + m.cls[0](hid)
    used = torch.zeros(K, dtype=torch.bool)
    used[codes[:, 0]] = True
    want = torch.stack([s[:, 1:].exp()[:, codes[:, 0] == c].sum(1) for c in range(K)], 1)
    assert torch.allclose(F.softmax(logit.masked_fill(~used, NEG), -1), want, atol=1e-5)
    h = m.states(w)
    nll = [-float(m.item_logp(h[b, i][None])[0, y]) for b, i, y in _positions(w)]
    assert float(m.loss(w)) == pytest.approx(sum(nll) / len(nll), rel=1e-5)


def test_cls_head_leaves_an_item_leaf_level_to_the_item_vectors():
    m, _ = _model(cls=True, leaf="item")
    assert len(m.cls) == L - 1


# ---- a cluster scored through its first items ---------------------------------------------------------------------------------
def _model2(scale=5.0, **kw):
    """A two-level tree: 6 clusters of 5 items, an item leaf."""
    torch.manual_seed(0)
    codes = cluster_codes(torch.arange(N) % 6, k=6)
    m = SidNextItem({**GEN_DEFAULTS, **SMALL, "leaf": "item", **kw}, N, T0, T0 + 30 * 24 * H, codes=codes, k=6).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1:
                p.mul_(scale)
    return m, codes


def test_cluster_codes_can_number_the_items_by_a_given_order():
    assign = torch.tensor([2, 0, 2, 1, 2, 0])
    count = torch.tensor([5.0, 1.0, 9.0, 3.0, 7.0, 4.0])
    codes = cluster_codes(assign, k=3, order=-count)  # the most shown item of a cluster is its item 0
    assert codes[:, 0].tolist() == assign.tolist()
    assert codes[:, 1].tolist() == [2, 1, 0, 0, 1, 0]


def test_protos_tie_scores_a_cluster_through_its_own_vector_and_its_first_items():
    m, codes = _model2(protos_tie=2)
    w = _window()
    s = m.score(w)
    assert torch.allclose(s[:, 1:].exp().sum(1), torch.ones(3), atol=1e-5)
    items, scores = m.beam(w, width=36)
    order = s[:, 1:].argsort(1, descending=True)
    assert torch.equal(items, order + 1) and torch.allclose(scores, s[:, 1:].gather(1, order), atol=1e-5)
    rows, last = torch.arange(3), w["n"] - 2
    z = m._z(0, m.states(w)[rows, last])
    logit = []
    for c in range(6):
        first = [int(((codes[:, 0] == c) & (codes[:, 1] == j)).nonzero()) + 1 for j in range(2)]  # item ids
        vec = torch.cat([m.code_emb[0].weight[c][None], m.leaf.weight[first]])
        logit.append((z @ vec.T).logsumexp(-1))
    want = torch.stack([s[:, 1:].exp()[:, codes[:, 0] == c].sum(1) for c in range(6)], 1)
    assert torch.allclose(F.softmax(torch.stack(logit, 1), -1), want, atol=1e-5)
    h = m.states(w)
    nll = [-float(m.item_logp(h[b, i][None])[0, y]) for b, i, y in _positions(w)]
    assert float(m.loss(w)) == pytest.approx(sum(nll) / len(nll), rel=1e-5)


def test_protos_tie_with_leaf_mask_scores_a_cluster_through_its_unseen_first_items_only():
    m, codes = _model2(protos_tie=2, leaf_mask=True, hist_mask=True)
    w = _window()
    w["item"][0, 0] = 1  # the first item of cluster 0 is in the history of window 0
    rows, last = torch.arange(3), w["n"] - 2
    s = m.score(w)
    z = m._z(0, m.states(w)[rows, last])
    masked = 0
    for b in range(3):
        hist = set(w["item"][b, :int(w["n"][b]) - 1].tolist())
        logit = []
        for c in range(6):
            first = [int(((codes[:, 0] == c) & (codes[:, 1] == j)).nonzero()) + 1 for j in range(2)]  # item ids
            live = [i for i in first if i not in hist]  # a seen item is no candidate: it does not speak for its cluster
            masked += len(live) < 2
            vec = torch.cat([m.code_emb[0].weight[c][None], m.leaf.weight[live]])
            logit.append((z[b] @ vec.T).logsumexp(-1))
        got = torch.stack([s[b, 1:].exp()[codes[:, 0] == c].sum() for c in range(6)])
        assert torch.allclose(F.softmax(torch.stack(logit), -1), got, atol=1e-5)
    assert masked > 0
    h = m.states(w)
    nll = [-float(m.item_logp(h[b, i][None], w["item"][b, :i + 1][None])[0, y]) for b, i, y in _positions(w, skip_seen=True)]
    assert float(m.loss(w)) == pytest.approx(sum(nll) / len(nll), rel=1e-5)
    items, scores = m.beam(w, width=36)
    for b in range(3):
        live = torch.isfinite(scores[b])
        assert sorted(items[b][live].tolist()) == (torch.isfinite(s[b]).nonzero().squeeze(1)).tolist()
        assert torch.allclose(scores[b][live], s[b][items[b][live]], atol=1e-5)


def test_protos_mask_off_lets_seen_items_keep_speaking_for_their_cluster():
    """The ablation: the leaf level still drops the seen items, the cluster score does not know about them."""
    m, codes = _model2(protos_tie=2, leaf_mask=True, hist_mask=True, protos_mask=False)
    masked, _ = _model2(protos_tie=2, leaf_mask=True, hist_mask=True)
    w = _window()
    w["item"][0, 0] = 1  # the first item of cluster 0 is in the history of window 0
    rows, last = torch.arange(3), w["n"] - 2
    s = m.score(w)
    z = m._z(0, m.states(w)[rows, last])
    for b in range(3):
        hist = set(w["item"][b, :int(w["n"][b]) - 1].tolist())
        logit = []
        for c in range(6):
            first = [int(((codes[:, 0] == c) & (codes[:, 1] == j)).nonzero()) + 1 for j in range(2)]  # item ids, seen or not
            vec = torch.cat([m.code_emb[0].weight[c][None], m.leaf.weight[first]])
            logit.append((z[b] @ vec.T).logsumexp(-1))
        got = torch.stack([s[b, 1:].exp()[codes[:, 0] == c].sum() for c in range(6)])
        assert torch.allclose(F.softmax(torch.stack(logit), -1), got, atol=1e-5)
        assert all(float(s[b, i]) == NEG for i in hist if i > 0)  # no seen item is a candidate of the leaf level
    assert not torch.allclose(s[0], masked.score(w)[0], atol=1e-4)
    h = m.states(w)
    nll = [-float(m.item_logp(h[b, i][None], w["item"][b, :i + 1][None])[0, y]) for b, i, y in _positions(w, skip_seen=True)]
    assert float(m.loss(w)) == pytest.approx(sum(nll) / len(nll), rel=1e-5)
    items, scores = m.beam(w, width=36)
    for b in range(3):
        live = torch.isfinite(scores[b])
        assert torch.allclose(scores[b][live], s[b][items[b][live]], atol=1e-5)


def test_protos_tie_handles_clusters_smaller_than_the_number_of_prototypes_and_needs_a_two_level_item_leaf():
    torch.manual_seed(0)
    assign = torch.cat([torch.zeros(1, dtype=torch.long), torch.arange(N - 1) % 5 + 1])  # cluster 0 holds one item
    codes = cluster_codes(assign, k=6)
    m = SidNextItem({**GEN_DEFAULTS, **SMALL, "leaf": "item", "protos_tie": 3}, N, T0, T0 + 30 * 24 * H, codes=codes, k=6).eval()
    s = m.score(_window())
    assert torch.isfinite(s[:, 1:]).all() and torch.allclose(s[:, 1:].exp().sum(1), torch.ones(3), atol=1e-5)
    with pytest.raises(ValueError):
        _model(protos_tie=2)  # three levels of shared codes


# ---- the item-by-day bias of the ID model on the item logits of the tree -----------------------------------------------------
# ---- the cluster step in two passes ------------------------------------------------------------------------------------------
TWO = {"leaf_tie": True, "item_in": ["id"], "leaf_mask": True, "hist_mask": True}


def _two_pass_parts(m, w):
    rows, last = torch.arange(3), w["n"] - 2
    hist = m._history(w)
    return m._z(0, m.states(w)[rows, last]), torch.zeros(3, dtype=torch.long), m._dense(hist), hist


@pytest.mark.parametrize("first", [0, 2, 5, 9])
def test_code_logits_can_read_only_the_first_members_of_each_cluster(first):
    full, _ = _model2(protos_tie=5, **TWO)
    small, _ = _model2(protos_tie=min(first, 5), **TWO)  # the same weights: the members are no parameters of their own
    small.load_state_dict(full.state_dict())
    w = _window()
    w["item"][0, 0] = 1
    z, root, dense, _ = _two_pass_parts(full, w)
    got = full._code_logits(0, z, root, None, dense, first=first)
    assert torch.allclose(got, small._code_logits(0, z, root, None, dense), atol=1e-5)
    if first < 5:
        assert not torch.allclose(got, full._code_logits(0, z, root, None, dense), atol=1e-3)


def test_prefiltered_scores_keep_the_best_clusters_of_a_cheap_pass_and_renormalise_the_model_over_them():
    from kurec.pure.genrec.evaluate import prefiltered_scores
    m, codes = _model2(protos_tie=5, **TWO)
    w = _window()
    w["item"][0, 0] = 1
    z, root, dense, hist = _two_pass_parts(m, w)
    tree = m.score(w).scatter(1, hist, NEG)
    assert torch.allclose(prefiltered_scores(m, w, first=2, keep=6), tree, atol=1e-5)  # every cluster kept: the model itself
    coarse = m._code_logits(0, z, root, None, dense, first=2)
    p = F.softmax(m._code_logits(0, z, root, None, dense), -1)  # the model's own cluster probabilities
    out = prefiltered_scores(m, w, first=2, keep=3)
    assert bool((out[:, 0] == NEG).all()) and bool((out.gather(1, hist)[hist > 0] == NEG).all())
    for b in range(3):
        kept = coarse[b].topk(3).indices
        inside = (codes[:, 0][:, None] == kept[None]).any(1)
        assert bool((out[b, 1:][~inside] == NEG).all())  # the items of a dropped cluster are gone
        live = inside & torch.isfinite(tree[b, 1:])
        assert int(live.sum()) > 0
        assert torch.allclose(out[b, 1:][live], tree[b, 1:][live] - p[b, kept].sum().log(), atol=1e-5)  # pass 2 over the kept ones
    own = prefiltered_scores(m, w, first=0, keep=1)  # pass 1 on the cluster vectors alone
    best = (z @ m.code_emb[0].weight.T).argmax(1)
    for b in range(3):
        assert set(codes[torch.isfinite(own[b, 1:]), 0].tolist()) == {int(best[b])}


def test_evaluate_prefiltered_with_every_cluster_kept_is_the_exact_evaluation():
    from kurec.pure.genrec.evaluate import evaluate_prefiltered
    from kurec.pure.nextitem.evaluate import evaluate
    data = _rule_data()
    torch.manual_seed(0)
    codes = cluster_codes(torch.arange(N) % 6, k=6)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL, "max_len": 8, "leaf": "item", "protos_tie": 5, **TWO},
                        N, data.t_min, data.t_max, codes=codes, k=6).eval()
    with torch.no_grad():
        for q in model.parameters():
            if q.dim() > 1:
                q.mul_(5.0)
    exact = evaluate(model, data, 0, 16).tolist()
    assert evaluate_prefiltered(model, data, 0, first=1, keep=6, batch=16).tolist() == exact
    assert evaluate_prefiltered(model, data, 0, first=1, keep=1, batch=16).tolist() != exact


def test_output_dot_products_count_the_cluster_pass_the_kept_clusters_and_the_expanded_leaves():
    from kurec.pure.genrec.evaluate import output_dot_products
    per = 7550 / 256  # items per cluster
    assert output_dot_products(7550, 256, first=0, beam=50) == round(256 + 50 * per)  # one vector per cluster
    assert output_dot_products(7550, 256, first=4, beam=50) == round(256 + 4 * 256 + 50 * per)
    assert output_dot_products(7550, 256, first=30, beam=50) == round(256 + 7550 + 50 * per)  # every item speaks once
    # two passes: 4 items per cluster, then the other items of 32 kept clusters; the last step can only expand those
    assert output_dot_products(7550, 256, first=4, keep=32, beam=50) == round(256 + 4 * 256 + 32 * (per - 4) + 32 * per)
    assert output_dot_products(7550, 256, first=4, keep=64, beam=50) == round(256 + 4 * 256 + 64 * (per - 4) + 50 * per)


def _with_bias(**kw):
    """Two models with the same weights, the second without its item-by-day bias; the windows span several days."""
    m, codes = _model2(tbias=["day"], **kw)
    plain, _ = _model2(tbias=["day"], **kw)
    torch.manual_seed(1)
    with torch.no_grad():
        m.tbias["day"].weight.normal_()
    w = _window()
    rows, last = torch.arange(3), w["n"] - 2
    day = m._request(w, ["day"])["day"][rows, last]
    assert day.unique().numel() > 1
    return m, plain, codes, w, m.tbias["day"].weight[day]  # [3, N + 1]: the bias of every item at each window's request


def test_tbias_shifts_the_items_of_a_cluster_and_leaves_the_plain_cluster_choice_alone():
    m, plain, codes, w, bias = _with_bias()
    s, s0 = m.score(w), plain.score(w)
    for c in range(6):
        inside = (codes[:, 0] == c).nonzero().squeeze(1) + 1  # item ids
        assert torch.allclose(s[:, inside].exp().sum(1), s0[:, inside].exp().sum(1), atol=1e-5)  # a cluster keeps its mass
        want = F.log_softmax(F.log_softmax(s0[:, inside], -1) + bias[:, inside], -1)  # inside: the logits plus the bias
        assert torch.allclose(F.log_softmax(s[:, inside], -1), want, atol=1e-4)
    assert not torch.allclose(s, s0, atol=1e-3)


def test_tbias_also_reaches_the_first_items_that_speak_for_their_cluster_and_the_flat_head():
    m, plain, codes, w, bias = _with_bias(protos_tie=2, aux_id=1.0)
    rows, last = torch.arange(3), w["n"] - 2
    s = m.score(w)
    u = m.states(w)[rows, last]
    z = m._z(0, u)
    for b in range(3):
        logit = []
        for c in range(6):
            first = [int(((codes[:, 0] == c) & (codes[:, 1] == j)).nonzero()) + 1 for j in range(2)]
            logit.append(torch.cat([(z[b] @ m.code_emb[0].weight[c])[None], z[b] @ m.leaf.weight[first].T + bias[b, first]]).logsumexp(0))
        got = torch.stack([s[b, 1:].exp()[codes[:, 0] == c].sum() for c in range(6)])
        assert torch.allclose(F.softmax(torch.stack(logit), -1), got, atol=1e-5)
    assert torch.allclose(m.flat_score(w)[:, 1:], (u @ m.leaf.weight.T + bias)[:, 1:], atol=1e-5)


def test_tbias_loss_and_beam_follow_the_biased_scores():
    m, plain, codes, w, _ = _with_bias(protos_tie=2, leaf_mask=True, hist_mask=True, aux_id=0.5)
    w["item"][0, 3] = w["item"][0, 1]
    h = m.states(w)
    day = m._request(w, ["day"])["day"]
    tree, flat = [], []
    for b, i, y in _positions(w, skip_seen=True):
        bias = m.tbias["day"].weight[day[b, i]][None]
        seen = w["item"][b, :i + 1]
        tree.append(-float(m.item_logp(h[b, i][None], seen[None], bias)[0, y]))
        logit = (h[b, i] @ m.leaf.weight.T + bias[0]).index_fill(0, torch.cat([seen, torch.zeros(1, dtype=torch.long)]), NEG)
        flat.append(-float(F.log_softmax(logit, -1)[y]))
    assert float(m.loss(w)) == pytest.approx(sum(tree) / len(tree) + 0.5 * sum(flat) / len(flat), rel=1e-5)
    s = m.score(w)
    items, scores = m.beam(w, width=36)
    for b in range(3):
        live = torch.isfinite(scores[b])
        assert sorted(items[b][live].tolist()) == (torch.isfinite(s[b]).nonzero().squeeze(1)).tolist()
        assert torch.allclose(scores[b][live], s[b][items[b][live]], atol=1e-5)


def test_code_logits_can_read_members_picked_for_each_request():
    m, _, codes, w, bias = _with_bias(protos_tie=5, **TWO)
    w["item"][0, 0] = 1
    z, root, dense, hist = _two_pass_parts(m, w)
    g = torch.Generator().manual_seed(3)
    inside = torch.stack([(codes[:, 0] == c).nonzero().squeeze(1) + 1 for c in range(6)])  # [6, 5]: the item ids of each cluster
    pick = torch.stack([torch.stack([inside[c][torch.randperm(5, generator=g)[:2]] for c in range(6)]) for _ in range(3)])  # [3, 6, 2]
    pick[0, 0, 0] = 1  # a seen item among the picked ones: it does not speak
    pick[1, 2, 1] = 0  # this cluster has one member to speak in this request
    got = m._code_logits(0, z, root, None, dense, bias, members=pick)
    for b in range(3):
        seen = set(hist[b].tolist())
        for c in range(6):
            live = [int(i) for i in pick[b, c] if int(i) > 0 and int(i) not in seen]
            parts = torch.cat([(z[b] @ m.code_emb[0].weight[c])[None], z[b] @ m._leaf_table()[live].T + bias[b, live]])
            assert float(got[b, c]) == pytest.approx(float(parts.logsumexp(0)), abs=1e-4)
    static = m.proto_items[:, :2][None].expand(3, -1, -1)  # the first two of every cluster for every request: the same as first = 2
    assert torch.allclose(m._code_logits(0, z, root, None, dense, bias, members=static),
                          m._code_logits(0, z, root, None, dense, bias, first=2), atol=1e-5)


def test_prefiltered_scores_can_pick_the_members_of_the_cheap_pass_by_the_bias_of_the_request():
    from kurec.pure.genrec.evaluate import prefiltered_scores
    m, _, codes, w, bias = _with_bias(protos_tie=5, **TWO)
    w["item"][0, 0] = 1
    z, root, dense, hist = _two_pass_parts(m, w)
    tree = m.score(w).scatter(1, hist, NEG)
    assert torch.allclose(prefiltered_scores(m, w, first=2, keep=6, by="bias"), tree, atol=1e-5)  # every cluster kept: the model itself
    out = prefiltered_scores(m, w, first=1, keep=2, by="bias")
    moved = 0
    for b in range(3):
        seen = set(hist[b].tolist())
        coarse = []
        for c in range(6):
            inside = ((codes[:, 0] == c).nonzero().squeeze(1) + 1).tolist()
            top = max(inside, key=lambda i: float(bias[b, i]))  # the member this request's bias pushes most, seen or not
            moved += int(codes[top - 1, 1]) != 0  # not the most shown item of its cluster
            parts = [(z[b] @ m.code_emb[0].weight[c])[None]]
            if top not in seen:  # a seen item does not speak, as in training
                parts.append((z[b] @ m._leaf_table()[top] + bias[b, top])[None])
            coarse.append(torch.cat(parts).logsumexp(0))
        kept = set(torch.stack(coarse).topk(2).indices.tolist())
        assert set(codes[torch.isfinite(out[b, 1:]), 0].tolist()) == kept
    assert moved > 0
    assert not torch.allclose(out, prefiltered_scores(m, w, first=1, keep=2), atol=1e-4)  # the order by count keeps other clusters
    with pytest.raises(ValueError):
        prefiltered_scores(_model2(protos_tie=5, **TWO)[0], w, first=1, keep=2, by="bias")  # no bias to order the members by


def test_cond_off_scores_the_items_of_every_cluster_with_one_query():
    """The ablation: the query of the leaf level does not see the chosen cluster (the flat softmax ranks with one query too)."""
    m, codes = _model2(protos_tie=5, cond=False, **TWO)
    on, _ = _model2(protos_tie=5, **TWO)
    on.load_state_dict(m.state_dict())
    w = _window()
    w["item"][0, 0] = 1
    rows, last = torch.arange(3), w["n"] - 2
    s, hist = m.score(w), m._history(w)
    z2 = m._z(1, m.states(w)[rows, last])  # the same query whatever the cluster
    for b in range(3):
        seen = set(hist[b].tolist())
        for c in range(6):
            inside = [i for i in ((codes[:, 0] == c).nonzero().squeeze(1) + 1).tolist() if i not in seen]
            assert torch.allclose(F.log_softmax(s[b, inside], -1), F.log_softmax(z2[b] @ m._leaf_table()[inside].T, -1), atol=1e-5)
            mass = [x.score(w)[b, inside].exp().sum() for x in (m, on)]
            assert float(mass[0]) == pytest.approx(float(mass[1]), abs=1e-5)  # the cluster step is the same model
    assert not torch.allclose(s, on.score(w), atol=1e-3)
    h = m.states(w)
    nll = [-float(m.item_logp(h[b, i][None], w["item"][b, :i + 1][None])[0, y]) for b, i, y in _positions(w, skip_seen=True)]
    assert float(m.loss(w)) == pytest.approx(sum(nll) / len(nll), rel=1e-5)
    items, scores = m.beam(w, width=36)
    for b in range(3):
        live = torch.isfinite(scores[b])
        assert sorted(items[b][live].tolist()) == (torch.isfinite(s[b]).nonzero().squeeze(1)).tolist()
        assert torch.allclose(scores[b][live], s[b][items[b][live]], atol=1e-5)


def test_tbias_needs_an_item_leaf():
    with pytest.raises(ValueError):
        _model(tbias=["day"])  # three levels of shared codes: no logit belongs to one item


def test_item_leaf_level_is_only_as_wide_as_the_largest_cluster():
    # 6 clusters of 5 items in a model whose code tables are 12 wide: the leaf level works on 5 children, not 12
    torch.manual_seed(0)
    codes = cluster_codes(torch.arange(N) % 6, k=12)
    wide = SidNextItem({**GEN_DEFAULTS, **SMALL, "leaf": "item", "hist_mask": True, "leaf_mask": True, "aux_id": 1.0, "kd": 1.0},
                       N, T0, T0 + 30 * 24 * H, codes=codes, k=12).eval()
    assert wide.child1.shape == (6, 5) and wide.allowed1.shape == (6, 5) and wide.child0.shape == (1, 12)
    w = _window()
    s = wide.score(w)
    live = torch.isfinite(s[:, 1:])
    items, scores = wide.beam(w, width=36)
    for b in range(3):
        keep = torch.isfinite(scores[b])
        assert sorted(items[b][keep].tolist()) == (live[b].nonzero().squeeze(1) + 1).tolist()
        assert torch.allclose(scores[b][keep], s[b][items[b][keep]], atol=1e-5)
    assert torch.isfinite(wide.loss(w))


@pytest.mark.parametrize("kw", [{}, {"leaf": "item"}, {"protos": 2}, {"cls": True}])
def test_exact_scoring_runs_under_mixed_precision(kw):
    # training scores inside torch.autocast: there a matmul returns half precision and must not meet a float32 scatter
    m, _ = _model(scale=3.0, **kw)
    w = _window()
    want = m.score(w)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = m.score(w)
    assert got.dtype == torch.float32
    assert torch.allclose(got[:, 1:], want[:, 1:], atol=0.1)


def test_the_final_two_level_model_trains_and_decodes_under_mixed_precision():
    # everything the finals switch on at once: tied leaves, history mask, members that speak for their cluster, the
    # item-by-day bias and the flat head
    torch.manual_seed(0)
    codes = cluster_codes(torch.arange(N) % 6, k=6)
    cfg = {**GEN_DEFAULTS, **SMALL, "leaf": "item", "leaf_tie": True, "leaf_mask": True, "hist_mask": True, "protos_tie": 5,
           "tbias": ["day"], "aux_id": 1.0, "item_in": ["id"]}
    m = SidNextItem(cfg, N, T0, T0 + 30 * 24 * H, codes=codes, k=6).eval()
    with torch.no_grad():
        m.tbias["day"].weight.normal_()
    w = _window()
    want, loss = m.score(w), float(m.loss(w))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got, half = m.score(w), m.loss(w)
        items, scores = m.beam(w, width=8)
        flat = m.flat_score(w)
    assert got.dtype == torch.float32 and torch.allclose(got[:, 1:].exp(), want[:, 1:].exp(), atol=0.02)
    assert float(half) == pytest.approx(loss, rel=0.05)
    assert items.shape == (3, 8) and bool(torch.isfinite(flat[:, 1:]).all())
    half.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


# ---- a plain way to spend fewer dot products: score only a list of items with the flat head --------------------------------
def test_evaluate_shortlist_ranks_the_target_among_the_listed_items_only():
    from kurec.pure.genrec.evaluate import evaluate_shortlist
    data, codes = _rule_data(), random_codes(N, L, K, seed=1)
    torch.manual_seed(0)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL, "max_len": 8, "leaf": "item", "aux_id": 1.0}, N, data.t_min, data.t_max,
                        codes=codes, k=K).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.mul_(20.0)
    flat = evaluate_flat(model, data, 0, batch=16)
    assert evaluate_shortlist(model, data, 0, torch.arange(1, N + 1), batch=16).tolist() == flat.tolist()  # every item listed
    listed = torch.arange(1, N + 1, 2)  # the odd items
    short = evaluate_shortlist(model, data, 0, listed, batch=16)
    w = data.window(torch.arange(data.n_users), 0, 8)
    rows = torch.arange(data.n_users)
    target, history = w["item"][rows, w["n"] - 1], w["item"].clone()
    history[rows, w["n"] - 1] = 0
    scores = model.flat_score(w)
    scores[:, 2::2] = NEG  # the even items are not scored
    inside = (target % 2 == 1).numpy()
    assert inside.any() and (~inside).any()
    assert short[inside].tolist() == ranks_from_scores(scores, target, history).numpy()[inside].tolist()
    assert (short[inside] <= flat[inside]).all()  # fewer rivals
    assert (short[~inside] == N + 1).all()  # a target outside the list is a miss


def test_rows_per_item_counts_the_rows_left_once_the_last_rows_of_every_user_are_dropped():
    from kurec.pure.genrec.sid import rows_per_item
    offset, item = np.array([0, 3, 7]), np.array([1, 2, 3, 2, 2, 4, 1])  # two users: items 1 2 3 and 2 2 4 1
    assert rows_per_item(offset, item, 4, drop=0).tolist() == [2, 3, 1, 1]
    assert rows_per_item(offset, item, 4, drop=1).tolist() == [1, 3, 0, 1]
    assert rows_per_item(offset, item, 4, drop=2).tolist() == [1, 2, 0, 0]


# ---- ablations of the query heads -----------------------------------------------------------------------------------------
def _silence(m):
    """Zero the last layer of every query head: the query of a level is then the state itself."""
    with torch.no_grad():
        for h in m.head:
            h[4].weight.zero_()
            h[4].bias.zero_()


def test_head_none_takes_the_state_itself_as_the_query_of_every_level():
    w = _window()
    ref, _ = _model2(**TWO, protos_tie=5, aux_id=1.0)
    _silence(ref)
    m, _ = _model2(**TWO, protos_tie=5, aux_id=1.0, head="none")
    assert m.head is None
    m.load_state_dict({k: v for k, v in ref.state_dict().items() if not k.startswith("head.")})
    assert torch.allclose(m.score(w), ref.score(w), atol=1e-5)
    assert torch.allclose(m.loss(w), ref.loss(w), atol=1e-5)
    items, scores = m.beam(w, width=10)
    ref_items, ref_scores = ref.beam(w, width=10)
    assert torch.equal(items, ref_items) and torch.allclose(scores, ref_scores, atol=1e-5)


def test_head_shared_reads_every_level_with_the_same_mlp():
    w = _window()
    ref, _ = _model2(**TWO, protos_tie=5)
    m, _ = _model2(**TWO, protos_tie=5, head="shared")
    assert m.head[0] is m.head[1]
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in ref.parameters()) - sum(p.numel() for p in ref.head[1].parameters())
    ref.head[1].load_state_dict(ref.head[0].state_dict())
    m.load_state_dict(ref.state_dict())
    assert torch.allclose(m.score(w), ref.score(w), atol=1e-5)


def test_out_mlp_refines_the_query_of_the_flat_head_of_the_tree_model():
    w = _window()
    m, _ = _model2(**TWO, protos_tie=5, aux_id=1.0, out_mlp=True)
    rows, last = torch.arange(3), w["n"] - 2
    u = m.states(w)[rows, last]
    q = u + m.out_head(u)
    assert torch.allclose(m.flat_score(w)[:, 1:], (q @ m.item_emb.weight.T)[:, 1:], atol=1e-5)
    assert not torch.allclose(m.flat_score(w)[:, 1:], (u @ m.item_emb.weight.T)[:, 1:], atol=1e-3)
    plain, _ = _model2(**TWO, protos_tie=5, aux_id=1.0)
    plain.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("out_head.")})
    assert torch.allclose(m.score(w), plain.score(w), atol=1e-5)  # the tree does not read the flat head's MLP
    tree = SidNextItem.loss(plain, w) - _aux_term(plain, w)
    assert torch.allclose(m.loss(w), tree + _aux_term(m, w, lp_fn=lambda h: h + m.out_head(h)), atol=1e-5)


def _aux_term(m, w, lp_fn=lambda h: h):
    """The flat head's mean negative log-probability of the unseen targets, seen items removed (query = lp_fn(state))."""
    h = m.states(w)
    tot, cnt = 0.0, 0
    for b, i, y in _positions(w, skip_seen=True):
        s = lp_fn(h[b, i]) @ m.item_emb.weight.T
        s[0] = NEG
        s[w["item"][b, :i + 1]] = NEG
        tot, cnt = tot - float(F.log_softmax(s, -1)[y]), cnt + 1
    return tot / cnt


def test_evaluate_raw_ranks_by_the_raw_state_of_a_flat_model_with_two_queries():
    from kurec.pure.genrec.evaluate import evaluate_raw
    from kurec.pure.nextitem.evaluate import evaluate
    data, codes = _rule_data(), random_codes(N, L, K, seed=1)
    torch.manual_seed(0)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL, "max_len": 8, "item_in": ["id"], "out": "id", "hist_mask": True, "out_mlp": True,
                         "out_aux": 1.0}, N, data.t_min, data.t_max, codes=codes, k=K).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.mul_(5.0)
    raw = evaluate_raw(model, data, 0, batch=16).tolist()
    assert raw != evaluate(model, data, 0, 16).tolist()
    model.out_head = None
    assert raw == evaluate(model, data, 0, 16).tolist()


def test_node_vec_off_scores_a_cluster_by_its_unseen_members_alone():
    m, codes = _model2(**TWO, protos_tie=5, node_vec=False)
    w = _window()
    w["item"][0, :5] = torch.tensor([1, 7, 13, 19, 25])  # window 0 has seen every item of cluster 0
    w["item"][0, 5] = 2
    rows, last = torch.arange(3), w["n"] - 2
    s = m.score(w)
    z = m._z(0, m.states(w)[rows, last])
    empty = 0
    for b in range(3):
        hist = set(w["item"][b, :int(w["n"][b]) - 1].tolist())
        logit = []
        for c in range(6):
            live = [i for i in ((codes[:, 0] == c).nonzero().squeeze(1) + 1).tolist() if i not in hist]
            empty += not live
            logit.append((z[b] @ m.item_emb.weight[live].T).logsumexp(-1) if live else torch.tensor(NEG))
        got = torch.stack([s[b, 1:].exp()[codes[:, 0] == c].sum() for c in range(6)])
        assert torch.allclose(F.softmax(torch.stack(logit), -1), got, atol=1e-5)
    assert empty == 1
    m.train()
    loss = m.loss(w)
    loss.backward()
    assert all(bool(torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None)  # a cluster without a live member
    assert m.code_emb[0].weight.grad is None or float(m.code_emb[0].weight.grad.abs().sum()) > 0  # (conditioning still reads it)


def test_one_query_without_node_vectors_is_the_flat_softmax_over_the_unseen_items():
    m, _ = _model2(**TWO, protos_tie=5, node_vec=False, head="shared", cond=False)
    w = _window()
    rows, last = torch.arange(3), w["n"] - 2
    u = m.states(w)[rows, last]
    hist = w["item"].clone()
    hist[rows, w["n"] - 1] = 0
    flat = F.log_softmax(((u + m.head[0](u)) @ m.item_emb.weight.T).scatter(1, hist, NEG).index_fill(1, torch.tensor([0]), NEG), -1)
    s = m.score(w)
    live = torch.isfinite(flat)
    assert torch.equal(torch.isfinite(s), live) and torch.allclose(s[live], flat[live], atol=1e-5)
    assert float(m.loss(w)) == pytest.approx(_aux_term(m, w, lp_fn=lambda h: h + m.head[0](h)), rel=1e-5)
    items, scores = m.beam(w, width=30)
    order = flat.argsort(1, descending=True)[:, :10]
    assert torch.equal(items[:, :10], order) and torch.allclose(scores[:, :10], flat.gather(1, order), atol=1e-5)


def test_node_vec_off_needs_the_members_to_speak():
    with pytest.raises(ValueError, match="node_vec"):
        _model2(**TWO, node_vec=False)


@pytest.mark.parametrize("lv", [0, 1])
def test_one_head_state_lets_a_shared_head_model_read_every_level_with_the_mlp_of_one_level(lv):
    from kurec.pure.genrec.model import one_head_state
    w = _window()
    ref, _ = _model2(**TWO, protos_tie=5, aux_id=1.0)
    state = {k: v.clone() for k, v in ref.state_dict().items()}
    m, _ = _model2(**TWO, protos_tie=5, aux_id=1.0, head="shared")
    m.load_state_dict(one_head_state(state, lv))
    ref.head[1 - lv].load_state_dict(ref.head[lv].state_dict())
    assert torch.allclose(m.score(w), ref.score(w), atol=1e-5)
    assert torch.equal(state["head.0.1.weight"], _model2(**TWO, protos_tie=5, aux_id=1.0)[0].state_dict()["head.0.1.weight"])  # input untouched


def test_query_geometry_compares_the_queries_of_the_two_steps_and_the_state():
    from kurec.pure.genrec.evaluate import query_geometry
    m, codes = _model2(**TWO, protos_tie=5, aux_id=1.0)
    w = _window()
    rows, last = torch.arange(3), w["n"] - 2
    u = m.states(w)[rows, last]
    c = codes[w["item"][rows, w["n"] - 1] - 1, 0]
    z1 = u + m.head[0](u)
    u2 = u + m.code_emb[0](c)  # the item step is conditioned on the cluster of the target
    z2 = u2 + m.head[1](u2)
    g = query_geometry(m, w)
    assert torch.allclose(g["cos12"], F.cosine_similarity(z1, z2, dim=1), atol=1e-5)
    assert torch.allclose(g["cos1u"], F.cosine_similarity(z1, u, dim=1), atol=1e-5)
    assert torch.allclose(g["cos2u"], F.cosine_similarity(z2, u, dim=1), atol=1e-5)
    assert torch.allclose(g["norm1"], z1.norm(dim=1), atol=1e-4) and torch.allclose(g["norm2"], z2.norm(dim=1), atol=1e-4)
    assert torch.allclose(g["normu"], u.norm(dim=1), atol=1e-4)
    assert float(g["cos12"].max()) < 0.999
    one, _ = _model2(**TWO, protos_tie=5, aux_id=1.0, cond=False)
    _silence(one)
    assert torch.allclose(query_geometry(one, w)["cos12"], torch.ones(3), atol=1e-5)


def test_head_mean_reads_every_level_with_the_average_of_the_queries_of_all_levels():
    """The same parameters as one MLP per level: an inference-time reading, the ensemble of the two queries."""
    w = _window()
    ref, _ = _model2(**TWO, protos_tie=5, node_vec=False, cond=False)
    m, _ = _model2(**TWO, protos_tie=5, node_vec=False, cond=False, head="mean")
    m.load_state_dict(ref.state_dict())
    rows, last = torch.arange(3), w["n"] - 2
    u = m.states(w)[rows, last]
    z = u + (ref.head[0](u) + ref.head[1](u)) / 2
    assert torch.allclose(m._z(0, u), z, atol=1e-6) and torch.allclose(m._z(1, u), z, atol=1e-6)
    hist = w["item"].clone()
    hist[rows, w["n"] - 1] = 0
    flat = F.log_softmax((z @ m.item_emb.weight.T).scatter(1, hist, NEG).index_fill(1, torch.tensor([0]), NEG), -1)
    s, live = m.score(w), torch.isfinite(flat)
    assert torch.allclose(s[live], flat[live], atol=1e-5)  # one query and no cluster vector: the flat softmax of that query
    assert not torch.allclose(ref.score(w)[live], flat[live], atol=1e-3)


def test_head_mean_cannot_carry_the_code_classifier():
    with pytest.raises(ValueError, match="cls"):
        _model2(**TWO, head="mean", cls=True)


def test_touched_calibration_sums_each_head_over_the_clusters_by_how_often_the_history_touched_them():
    from kurec.pure.genrec.evaluate import level_report, touched_calibration
    m, codes = _model2(**TWO, protos_tie=5, aux_id=1.0)
    w = _window(n=(6, 6, 6))
    w["item"][0, :5] = torch.tensor([1, 7, 13, 2, 3])  # clusters 0, 0, 0, 1, 2 (item i sits in cluster (i - 1) % 6)
    r = touched_calibration(m, w, edges=(1, 2))        # buckets: untouched, touched once, twice or more
    ref = level_report(m, w)
    assert torch.equal(r["ok"], ref["ok"])
    hist = m._history(w)
    tree = m.score(w).float().scatter(1, hist, NEG)
    flat = torch.log_softmax(m.flat_score(w).float().scatter(1, hist, NEG), -1)
    for b in range(3):
        count = torch.zeros(6)
        for i in set(hist[b].tolist()) - {0}:  # distinct items, as level_report counts them
            count[(i - 1) % 6] += 1
        bucket = count.clamp(max=2).long()
        assert int(r["target"][b]) == int(bucket[(int(w["item"][b, 5]) - 1) % 6])
        assert int(r["target"][b]) == min(int(ref["touched"][b]), 2)
        for name, lp in (("tree", tree), ("flat", flat)):
            mass = torch.zeros(3)
            for i in range(1, N + 1):
                mass[bucket[(i - 1) % 6]] += lp[b, i].exp()
            assert torch.allclose(r[f"{name}_mass"][b], mass, atol=1e-5)
        assert torch.equal(r["nodes"][b], torch.bincount(bucket, minlength=3))
    assert torch.equal(r["nodes"][0], torch.tensor([3, 2, 1]))  # row 0: cluster 0 three times, clusters 1 and 2 once
    assert torch.allclose(r["flat_mass"].sum(1), torch.ones(3), atol=1e-5)


def _flat(**kw):
    """The flat ID model built with the clusters of _model2 (6 clusters of 5 items) at hand."""
    torch.manual_seed(0)
    codes = cluster_codes(torch.arange(N) % 6, k=6)
    m = SidNextItem({**GEN_DEFAULTS, **SMALL, "item_in": ["id"], "out": "id", "hist_mask": True, **kw}, N, T0, T0 + 30 * 24 * H,
                    codes=codes, k=6).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1:
                p.mul_(5.0)
    return m


def test_repeat_bias_adds_a_learned_scalar_by_how_many_history_rows_sit_in_the_cluster_of_the_item():
    plain, m = _flat(), _flat(repeat_bias=True)
    assert m.repeat.shape == (6,) and float(m.repeat.abs().sum()) == 0.0  # starts as the plain model
    m.load_state_dict(plain.state_dict(), strict=False)
    w = _window(n=(6, 6, 6))
    w["item"][0, :5] = torch.tensor([1, 7, 13, 2, 3])  # clusters 0, 0, 0, 1, 2 (item i sits in cluster (i - 1) % 6)
    assert torch.allclose(m.score(w), plain.score(w), atol=1e-6)
    with torch.no_grad():
        m.repeat.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]))  # counts 0, 1, 2, 3-4, 5-8, 9 and more
    diff = (m.score(w) - plain.score(w))[0, 1:]
    want = torch.tensor([3.0, 1.0, 1.0, 0.0, 0.0, 0.0])[torch.arange(N) % 6]  # cluster 0 three rows -> bucket 3, clusters 1 and 2 one row
    assert torch.allclose(diff, want, atol=1e-5)
    for b in (1, 2):  # the other rows, by brute force
        count = torch.zeros(6)
        for i in w["item"][b, :5].tolist():
            count[(i - 1) % 6] += 1
        bucket = torch.bucketize(count, torch.tensor([1.0, 2.0, 3.0, 5.0, 9.0]), right=True)
        assert torch.allclose((m.score(w) - plain.score(w))[b, 1:], bucket.float()[torch.arange(N) % 6], atol=1e-5)


def test_repeat_bias_enters_the_loss_position_by_position_and_is_trained():
    plain, m = _flat(), _flat(repeat_bias=True)
    m.load_state_dict(plain.state_dict(), strict=False)
    w = _window()
    assert float(m.loss(w)) == pytest.approx(float(plain.loss(w)), rel=1e-6)
    with torch.no_grad():
        m.repeat.fill_(0.7)  # the same shift for every candidate of a position: the softmax does not change
    assert float(m.loss(w)) == pytest.approx(float(plain.loss(w)), rel=1e-5)
    with torch.no_grad():
        m.repeat.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]))
    loss = m.loss(w)
    assert abs(float(loss) - float(plain.loss(w))) > 1e-3
    loss.backward()
    assert float(m.repeat.grad.abs().sum()) > 0
    # the last position of a window is scored exactly as score() scores it: a window of two rows has one position
    two = {"n": torch.tensor([2, 2, 2]), "item": w["item"][:, :2].clone(), "time": w["time"][:, :2].clone()}
    two["item"][:, 1] = torch.tensor([9, 10, 11])
    s = m.score(two).detach()
    s[:, 0] = NEG
    s = s.scatter(1, two["item"][:, :1], NEG)
    nll = -torch.log_softmax(s, -1).gather(1, two["item"][:, 1:2]).squeeze(1)
    keep = two["item"][:, 0] != two["item"][:, 1]
    assert float(m.loss(two)) == pytest.approx(float(nll[keep].mean()), rel=1e-5)


def test_repeat_bias_is_for_the_flat_softmax_with_the_history_removed():
    with pytest.raises(ValueError, match="repeat_bias"):
        _flat(repeat_bias=True, hist_mask=False)
    with pytest.raises(ValueError, match="repeat_bias"):
        _model2(**TWO, repeat_bias=True)


def _bonus_by_hand(s, seen, a=1.0):
    """Per item: a * (log-sum-exp of the scores of every item of its cluster - that of its items outside seen); item i
    sits in cluster (i - 1) % 6."""
    out = torch.zeros_like(s)
    for b in range(s.shape[0]):
        gone = set(seen[b].tolist()) - {0}
        for i in range(1, N + 1):
            members = [j for j in range(1, N + 1) if (j - 1) % 6 == (i - 1) % 6]
            left = [j for j in members if j not in gone]
            if left:
                out[b, i] = a * (torch.logsumexp(s[b, members], 0) - torch.logsumexp(s[b, left], 0))
    return out


def test_seen_mass_bonus_is_the_log_ratio_of_the_cluster_mass_with_and_without_the_watched_items():
    m = _flat()
    g = torch.Generator().manual_seed(0)
    s = 3 * torch.randn(3, N + 1, generator=g)
    seen = torch.tensor([[1, 7, 13, 2, 0], [5, 5, 11, 0, 0], [0, 0, 0, 0, 0]])  # row 1 holds an item twice, row 2 nothing
    got = m.seen_mass_bonus(s, seen)
    want = _bonus_by_hand(s, seen)
    assert torch.allclose(got[:, 1:], want[:, 1:], atol=1e-4)
    assert float(got[2, 1:].abs().max()) < 1e-5                      # nothing watched: nothing to restore
    assert float(got[0, [4, 10, 16, 22, 28]].abs().max()) < 1e-5     # cluster 3 of row 0 is untouched
    assert float(got[0, 19]) > 0                                     # cluster 0 lost items 1, 7 and 13


def test_seen_mass_keeps_the_probability_of_the_watched_videos_inside_their_cluster():
    m = _flat()
    g = torch.Generator().manual_seed(1)
    s = 2 * torch.randn(2, N + 1, generator=g)
    seen = torch.tensor([[1, 7, 2, 0], [30, 24, 18, 3]])
    adj = (s + m.seen_mass_bonus(s, seen)).scatter(1, seen, NEG)
    adj[:, 0] = NEG
    p = torch.softmax(adj, -1)
    cluster = (torch.arange(1, N + 1) - 1) % 6
    for b in range(2):
        everything = torch.stack([torch.logsumexp(s[b, 1:][cluster == c], 0) for c in range(6)])
        mass = torch.stack([p[b, 1:][cluster == c].sum() for c in range(6)])
        assert torch.allclose(mass, torch.softmax(everything, -1), atol=1e-5)  # a cluster keeps the mass of all its items
        for c in range(6):                                                      # inside it only the unwatched compete
            inside = s[b].clone().scatter(0, seen[b], NEG)[1:][cluster == c]
            assert torch.allclose(p[b, 1:][cluster == c] / mass[c], torch.softmax(inside, -1), atol=1e-5)


def test_seen_mass_enters_the_score_and_the_loss_of_the_flat_model():
    plain, m = _flat(), _flat(seen_mass=0.5)
    m.load_state_dict(plain.state_dict())
    w = _window(n=(6, 6, 6))
    w["item"][0, :5] = torch.tensor([1, 7, 13, 2, 3])
    hist = m._history(w)
    s = plain.score(w)
    assert torch.allclose(m.score(w)[:, 1:], (s + 0.5 * _bonus_by_hand(s, hist))[:, 1:], atol=1e-4)
    assert abs(float(m.loss(w)) - float(plain.loss(w))) > 1e-4
    # a window of two rows has one position, scored exactly as score() scores it
    two = {"n": torch.tensor([2, 2, 2]), "item": w["item"][:, :2].clone(), "time": w["time"][:, :2].clone()}
    two["item"][:, 1] = torch.tensor([9, 10, 11])
    s2 = m.score(two).detach()
    s2[:, 0] = NEG
    s2 = s2.scatter(1, two["item"][:, :1], NEG)
    nll = -torch.log_softmax(s2, -1).gather(1, two["item"][:, 1:2]).squeeze(1)
    keep = two["item"][:, 0] != two["item"][:, 1]
    assert float(m.loss(two)) == pytest.approx(float(nll[keep].mean()), rel=1e-5)
    m.train()
    m.loss(w).backward()
    assert float(m.item_emb.weight.grad.abs().sum()) > 0


def test_seen_mass_is_for_the_flat_softmax_with_the_history_removed():
    with pytest.raises(ValueError, match="seen_mass"):
        _flat(seen_mass=1.0, hist_mask=False)
    with pytest.raises(ValueError, match="seen_mass"):
        _model2(**TWO, seen_mass=1.0)


def test_evaluate_flat_can_keep_the_seen_mass_in_its_cluster_at_inference():
    data, codes = _rule_data(), cluster_codes(torch.arange(N) % 6, k=6)
    torch.manual_seed(0)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL, "max_len": 8, "leaf": "item", "aux_id": 1.0}, N, data.t_min, data.t_max,
                        codes=codes, k=6).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.mul_(20.0)
    assert np.array_equal(evaluate_flat(model, data, 0, batch=16), evaluate_flat(model, data, 0, batch=16, seen_mass=0.0))
    got = evaluate_flat(model, data, 0, batch=16, seen_mass=1.0)
    w = data.window(torch.arange(data.n_users), 0, 8)
    rows = torch.arange(data.n_users)
    target, hist = w["item"][rows, w["n"] - 1], model._history(w)
    with torch.no_grad():
        s = model.flat_score(w)
        want = ranks_from_scores(s + model.seen_mass_bonus(s, hist), target, hist).numpy()
    assert np.array_equal(got, want)
    assert not np.array_equal(got, evaluate_flat(model, data, 0, batch=16))


def test_vector_gain_is_what_the_cluster_vectors_add_to_the_log_probability_of_the_target():
    from kurec.pure.genrec.evaluate import level_report, vector_gain
    m, _ = _model2(**TWO, protos_tie=5, head="shared", cond=False)  # one query for both steps, each cluster with its vector
    w = _window()
    r = vector_gain(m, w)
    ref = level_report(m, w)
    assert torch.equal(r["ok"], ref["ok"]) and torch.equal(r["touched"], ref["touched"]) and bool(r["ok"].any())
    assert m.node_vec  # switched back on
    rows, last = torch.arange(3), w["n"] - 2
    target, hist = w["item"][rows, w["n"] - 1], m._history(w)
    ok = r["ok"]
    assert torch.allclose(r["with"][ok], m.score(w).gather(1, target[:, None]).squeeze(1)[ok], atol=1e-5)
    # one query z: the vector v_c of a cluster adds softplus(z v_c - log of the mass of its unseen items) to its items,
    # on top of the flat softmax over the unseen items (which is the model without the vectors)
    u = m.states(w)[rows, last]
    z = u + m.head[0](u)
    item = (z @ m.item_emb.weight.T).scatter(1, hist, NEG).index_fill(1, torch.tensor([0]), NEG)
    flat = F.log_softmax(item, -1)
    cluster = (torch.arange(1, N + 1) - 1) % 6
    left = torch.stack([item[:, 1:][:, cluster == c].logsumexp(1) for c in range(6)], 1)  # [3, 6]
    bonus = F.softplus(z @ m._out(0).T - left)
    bonus = torch.where(torch.isfinite(left), bonus, torch.zeros_like(bonus))[:, cluster]  # [3, N]
    want = bonus[rows, target - 1] - (flat[:, 1:] + bonus).logsumexp(1)
    assert torch.allclose(r["without"][ok], flat.gather(1, target[:, None]).squeeze(1)[ok], atol=1e-5)
    assert torch.allclose((r["with"] - r["without"])[ok], want[ok], atol=1e-5)
    assert torch.allclose(r["bonus"][ok], bonus[rows, target - 1][ok], atol=1e-5)


def test_vector_gain_needs_a_model_whose_clusters_have_members_to_speak_for_them():
    from kurec.pure.genrec.evaluate import vector_gain
    m, _ = _model2(**TWO)
    with pytest.raises(ValueError, match="protos_tie"):
        vector_gain(m, _window())


def test_evaluate_flat_can_add_given_scalars_by_how_often_the_history_was_in_the_cluster_of_an_item():
    data, codes = _rule_data(), cluster_codes(torch.arange(N) % 6, k=6)
    torch.manual_seed(0)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL, "max_len": 8, "leaf": "item", "aux_id": 1.0}, N, data.t_min, data.t_max,
                        codes=codes, k=6).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.mul_(20.0)
    values = [-20.0, 10.0, 20.0, 30.0, 40.0, 50.0]  # history rows in the item's cluster: 0, 1, 2, 3-4, 5-8, 9+
    assert np.array_equal(evaluate_flat(model, data, 0, batch=16), evaluate_flat(model, data, 0, batch=16, repeat=[0.0] * 6))
    got = evaluate_flat(model, data, 0, batch=16, repeat=values)
    w = data.window(torch.arange(data.n_users), 0, 8)
    rows = torch.arange(data.n_users)
    target, hist = w["item"][rows, w["n"] - 1], model._history(w)
    with torch.no_grad():
        s = model.flat_score(w)
    bonus = torch.zeros_like(s)
    for b in range(data.n_users):
        count = [0] * 6
        for i in hist[b].tolist():
            if i:
                count[(i - 1) % 6] += 1
        for i in range(1, N + 1):
            bonus[b, i] = values[sum(count[(i - 1) % 6] >= e for e in (1, 2, 3, 5, 9))]
    assert torch.allclose(model.count_bonus(hist, torch.tensor(values))[:, 1:], bonus[:, 1:])
    assert np.array_equal(got, ranks_from_scores(s + bonus, target, hist).numpy())
    assert not np.array_equal(got, evaluate_flat(model, data, 0, batch=16))


def test_node_bonus_adds_a_cluster_term_of_the_query_alone_to_the_flat_softmax():
    plain, m = _flat(out_mlp=True, out_aux=1.0), _flat(out_mlp=True, out_aux=1.0, node_bonus=True)
    m.load_state_dict(plain.state_dict())  # the cluster vectors are the first-level code vectors: both models have them
    w = _window()
    rows, last = torch.arange(3), w["n"] - 2
    u = m.states(w)[rows, last]
    z = u + m.out_head(u)
    # softplus(z v_c - log |c|): the cluster vector of the two-level model, the mass of the cluster's unseen items
    # replaced by the size of the cluster (5 items each here)
    bonus = F.softplus(z @ m.code_emb[0].weight.T - torch.log(torch.tensor(5.0)))  # [3, 6]
    diff = (m.score(w) - plain.score(w))[:, 1:]
    assert torch.allclose(diff, bonus[:, torch.arange(N) % 6], atol=1e-5) and float(diff.std()) > 1e-3
    assert torch.allclose(m.score(w, raw=True), plain.score(w, raw=True), atol=1e-6)  # the raw-state query has no cluster term


def test_node_bonus_enters_the_loss_of_the_main_query_only_and_trains_the_cluster_vectors():
    plain, m = _flat(out_mlp=True, out_aux=1.0), _flat(out_mlp=True, out_aux=1.0, node_bonus=True)
    m.load_state_dict(plain.state_dict())
    w = _window()
    assert abs(float(m.loss(w)) - float(plain.loss(w))) > 1e-4
    m.loss(w).backward()
    assert float(m.code_emb[0].weight.grad.abs().sum()) > 0
    plain.loss(w).backward()
    assert plain.code_emb[0].weight.grad is None or float(plain.code_emb[0].weight.grad.abs().sum()) == 0.0
    # a window of two rows has one position: the loss is the main query's NLL as score() gives it plus the raw query's
    two = {"n": torch.tensor([2, 2, 2]), "item": w["item"][:, :2].clone(), "time": w["time"][:, :2].clone()}
    two["item"][:, 1] = torch.tensor([9, 10, 11])
    keep = two["item"][:, 0] != two["item"][:, 1]
    total = 0.0
    for raw in (False, True):
        s = m.score(two, raw=raw).detach()
        s[:, 0] = NEG
        s = s.scatter(1, two["item"][:, :1], NEG)
        total += float((-torch.log_softmax(s, -1).gather(1, two["item"][:, 1:2]).squeeze(1))[keep].mean())
    assert float(m.loss(two)) == pytest.approx(total, rel=1e-5)


def test_node_bonus_is_for_the_flat_softmax():
    with pytest.raises(ValueError, match="node_bonus"):
        _model2(**TWO, node_bonus=True)


def test_touched_counts_are_the_distinct_history_items_in_the_cluster_of_the_target():
    from kurec.pure.genrec.evaluate import level_report, touched_counts
    users, length = 64, 8
    rng = np.random.default_rng(0)
    item = (rng.integers(1, N + 1, users)[:, None] - 1 + 3 * np.arange(length)[None, :]) % N + 1
    item[:, 2] = item[:, 0]  # an item watched twice counts once
    data = SeqData({"user": np.arange(users), "offset": np.arange(users + 1) * length, "video": np.arange(N),
                    "item": item.reshape(-1).astype(np.int32), "time": (T0 + np.tile(np.arange(length) * H, users)).astype(np.int64)})
    codes = cluster_codes(torch.arange(N) % 6, k=6)  # item i sits in cluster (i - 1) % 6
    torch.manual_seed(0)
    model = SidNextItem({**GEN_DEFAULTS, **SMALL, "max_len": 8, "leaf": "item", "aux_id": 1.0}, N, data.t_min, data.t_max,
                        codes=codes, k=6).eval()
    for drop in (0, 1):
        got = touched_counts(data, codes, drop, 8, batch=16)
        assert np.array_equal(got, level_report(model, data.window(torch.arange(users), drop, 8))["touched"].numpy())
        for u in (0, 5):
            seq = item[u, :length - drop]
            assert got[u] == len({int(i) for i in seq[:-1] if (i - 1) % 6 == (seq[-1] - 1) % 6})
    assert got.max() >= 2


def test_node_bonus_mass_weighs_the_cluster_vector_against_the_mass_of_all_the_items_of_the_cluster():
    plain, m = _flat(out_mlp=True, out_aux=1.0), _flat(out_mlp=True, out_aux=1.0, node_bonus="mass")
    m.load_state_dict(plain.state_dict())
    w = _window()
    rows, last = torch.arange(3), w["n"] - 2
    u = m.states(w)[rows, last]
    z = u + m.out_head(u)
    cluster = torch.arange(N) % 6
    logit = z @ m.item_table()[1:].T  # [3, N]
    # softplus(z v_c - log M_c) as in the two-level model with one query, but M_c is the mass of all the items of the
    # cluster under the query, watched or not: the bonus knows the state, not what the user has left in the cluster
    mass = torch.stack([logit[:, cluster == c].logsumexp(1) for c in range(6)], 1)  # [3, 6]
    bonus = F.softplus(z @ m.code_emb[0].weight.T - mass)
    diff = (m.score(w) - plain.score(w))[:, 1:]
    assert torch.allclose(diff, bonus[:, cluster], atol=1e-5) and float(diff.std()) > 1e-3
    assert torch.allclose(m.score(w, raw=True), plain.score(w, raw=True), atol=1e-6)
    size = _flat(out_mlp=True, out_aux=1.0, node_bonus=True)
    size.load_state_dict(plain.state_dict())
    assert float((m.score(w) - size.score(w))[:, 1:].abs().max()) > 1e-3
    assert abs(float(m.loss(w)) - float(size.loss(w))) > 1e-5


def test_node_bonus_mass_trains_as_it_scores():
    m = _flat(out_mlp=True, out_aux=1.0, node_bonus="mass")
    w = _window()
    two = {"n": torch.tensor([2, 2, 2]), "item": w["item"][:, :2].clone(), "time": w["time"][:, :2].clone()}
    two["item"][:, 1] = torch.tensor([9, 10, 11])
    keep = two["item"][:, 0] != two["item"][:, 1]
    total = 0.0
    for raw in (False, True):
        s = m.score(two, raw=raw).detach()
        s[:, 0] = NEG
        s = s.scatter(1, two["item"][:, :1], NEG)
        total += float((-torch.log_softmax(s, -1).gather(1, two["item"][:, 1:2]).squeeze(1))[keep].mean())
    assert float(m.loss(two)) == pytest.approx(total, rel=1e-5)
    m.loss(w).backward()
    assert float(m.code_emb[0].weight.grad.abs().sum()) > 0


def test_node_bonus_takes_the_size_or_the_mass_of_a_cluster():
    with pytest.raises(ValueError, match="node_bonus"):
        _flat(out_mlp=True, node_bonus="unseen")
