import numpy as np
import pytest
import torch

from kurec.models import din, mtl, rank

BASE = ["tab", "user_active_degree"]  # 2 base fields: context + user


def store(n=20, seed=0):
    rng = np.random.default_rng(seed)
    items = np.stack([rng.integers(0, 6, n), rng.integers(0, 4, n)], axis=1).astype(np.int32)
    fb = rng.integers(1, 9, n).astype(np.int32)
    time = np.arange(n, dtype=np.int64) * 60_000  # one exposure a minute
    return items, fb, time


def inputs(b=5):
    g = torch.Generator().manual_seed(1)
    cat = torch.stack([torch.randint(0, 3, (b,), generator=g), torch.randint(0, 5, (b,), generator=g),
                       torch.randint(0, 6, (b,), generator=g), torch.randint(0, 4, (b,), generator=g)], 1)
    lo = torch.tensor([0, 0, 2, 5, 10])[:b]
    hi = torch.tensor([0, 3, 9, 20, 11])[:b]
    return cat, torch.randn(b, 3, generator=g), torch.stack([lo, hi, lo, hi], 1)


def small(spec, n_tasks=1, seed=0):
    items, fb, time = store()
    spec = {"dim": 4, "dropout": 0.0, **spec}
    return rank.build_model(BASE, [3, 5], 3, [6, 4], {"all": {"items": items, "fb": fb, "time": time}}, spec, n_tasks=n_tasks, seed=seed)


def test_rank_reproduces_the_day4_ple_model_parameter_for_parameter():
    items, fb, _ = store()
    old = mtl.build_model([3, 5], 3, [6, 4], items, fb, n_tasks=3, arch="ple", pooling="din", seq_len=4, dim=4,
                          expert_hidden=[8], tower_hidden=[4], n_experts=2, n_specific=1, dropout=0.0, seed=7).eval()
    new = small({"seq": [{"type": "din", "stream": "all", "len": 4}], "backbone": {"type": "dcn", "layers": 3},
                 "mtl": {"type": "ple", "n_experts": 2, "n_specific": 1, "expert_hidden": [8], "tower_hidden": [4]}},
                n_tasks=3, seed=7).eval()
    assert sum(p.numel() for p in old.parameters()) == sum(p.numel() for p in new.parameters())
    cat, dense, ptr = inputs()
    with torch.no_grad():
        torch.testing.assert_close(new(cat, dense, ptr), old(cat, dense, ptr[:, :2]))


@pytest.mark.parametrize("pooling", ["mean", "din"])
def test_rank_reproduces_the_day3_single_task_model(pooling):
    items, fb, _ = store()
    old = din.build_model([3, 5], 3, [6, 4], items, fb, pooling=pooling, seq_len=4, dim=4, hidden=[8], dropout=0.0, seed=3).eval()
    new = small({"seq": [{"type": pooling, "len": 4}], "mtl": {"type": "single", "hidden": [8]}}, seed=3).eval()
    cat, dense, ptr = inputs()
    with torch.no_grad():
        torch.testing.assert_close(new(cat, dense, ptr), old(cat, dense, ptr[:, :2]))


BACKBONES = [{"type": "dcn", "layers": 2}, {"type": "dcn", "layers": 2, "rank": 3}, {"type": "gdcn", "layers": 2},
             {"type": "dcnmix", "layers": 2, "rank": 3, "n_experts": 3}, {"type": "mlp"},
             {"type": "masknet", "blocks": 2, "width": 8}, {"type": "finalmlp", "hidden": [8], "heads": 2},
             {"type": "rankmixer", "tokens": 4, "d": 8, "layers": 2}]


@pytest.mark.parametrize("bb", BACKBONES, ids=lambda b: b["type"] + str(b.get("rank", "")))
@pytest.mark.parametrize("head", ["single", "ple"])
def test_every_backbone_trains_under_every_head(bb, head):
    spec = {"seq": [{"type": "din", "len": 4}, {"type": "state", "ks": [2, 4]}], "backbone": bb,
            "mtl": {"type": head, "hidden": [8], "expert_hidden": [8], "tower_hidden": [4], "n_experts": 2}}
    model = small(spec, n_tasks=1 if head == "single" else 3)
    cat, dense, ptr = inputs()
    out = model(cat, dense, ptr)
    assert out.shape == ((5,) if head == "single" else (5, 3))
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(p.grad is not None for n, p in model.named_parameters() if n.startswith("backbone"))


def test_state_module_matches_hand_computed_recent_rates():
    # 6 events of one user: fb codes -> (click, lv, like): 2->(1,0,0) 4->(1,1,0) 1->(0,0,0) 1 1 8->(1,1,1)
    fb = np.array([2, 4, 1, 1, 1, 8], dtype=np.int32)
    items = np.zeros((6, 2), dtype=np.int32)
    t = np.array([0, 1, 2, 3, 3_000_000, 3_000_001], dtype=np.int64) * 1000  # last two in a new session (>30 min later)
    model = rank.build_model(BASE, [3, 5], 3, [6, 4], {"all": {"items": items, "fb": fb, "time": t}},
                             {"dim": 4, "seq": [{"type": "state", "ks": [2, 8]}], "mtl": {"type": "single", "hidden": [4]}})
    hist = rank.History(model, torch.tensor([[0, 6, 0, 6], [0, 5, 0, 5]]))
    out = model.seq[0](model, None, hist)
    # sample 0, k=2: events 4,5 -> click 0.5 lv 0.5 like 0.5, fill 2/2; k=8: 6 events -> click 3/6 lv 2/6 like 1/6, fill 6/8
    # streak: newest event clicked -> 0; session: events >= t_last - 1800 s -> the last 2
    exp0 = [0.5, 0.5, 0.5, 1.0, 3 / 6, 2 / 6, 1 / 6, 6 / 8, np.log1p(0), np.log1p(2)]
    # sample 1 (first 5 events), k=2: events 3,4 -> 0 0 0 fill 1; k=8: click 2/5 lv 1/5 like 0 fill 5/8;
    # streak: events 4,3,2 not clicked -> 3; session: only event 4 within 30 min of itself -> 1
    exp1 = [0, 0, 0, 1.0, 2 / 5, 1 / 5, 0, 5 / 8, np.log1p(3), np.log1p(1)]
    torch.testing.assert_close(out, torch.tensor([exp0, exp1], dtype=torch.float32))


def test_empty_history_gives_zero_state_and_ignores_the_store():
    model = small({"seq": [{"type": "state", "ks": [2, 4]}, {"type": "din", "len": 4}], "mtl": {"type": "single", "hidden": [4]}}).eval()
    cat, dense, _ = inputs(2)
    ptr = torch.tensor([[4, 4, 4, 4], [7, 7, 7, 7]])
    before = model(cat, dense, ptr)
    with torch.no_grad():
        model.ev_items_all.zero_()
        model.ev_fb_all.fill_(8)
    torch.testing.assert_close(model(cat, dense, ptr), before)


def test_rankmixer_token_mixing_is_a_permutation_and_its_own_inverse():
    model = small({"backbone": {"type": "rankmixer", "tokens": 4, "d": 8}, "mtl": {"type": "single", "hidden": [4]}})
    x = torch.randn(3, 4, 8)
    mixed = model.backbone.mix(x)
    assert torch.equal(mixed.flatten(1).sort(1).values, x.flatten(1).sort(1).values)
    torch.testing.assert_close(model.backbone.mix(mixed), x)
    assert torch.equal(mixed[:, 1, :2], x[:, 0, 2:4])  # token 1 = head 1 of every token


def test_segments_cover_x0_in_order():
    model = small({"seq": [{"type": "din", "len": 4}, {"type": "state", "ks": [2]}]})
    seg = model.segments
    assert [s[0] for s in seg] == ["tab", "user_active_degree", "dense", "target", "seq0:din", "seq1:state"]
    assert seg[0][1] == 0 and all(a[2] == b[1] for a, b in zip(seg, seg[1:])) and seg[-1][2] == model.in_dim
    assert [s[3] for s in seg[:2]] == ["context", "user"]


SEQS = [{"type": "din", "len": 4, "time": True}, {"type": "split", "len": 4},
        {"type": "transformer", "len": 4, "time": True, "d_model": 8, "heads": 2, "layers": 1, "dropout": 0.0},
        {"type": "transformer", "len": 4, "early_fusion": True, "pool": "mean", "d_model": 8, "heads": 2, "layers": 1, "dropout": 0.0},
        {"type": "gru", "len": 4, "hidden": 8}]


@pytest.mark.parametrize("seq", SEQS, ids=lambda s: s["type"] + ("_ef" if s.get("early_fusion") else "") + ("_t" if s.get("time") else ""))
def test_sequence_modules_train_see_only_their_window_and_ignore_an_empty_history(seq):
    model = small({"seq": [seq], "mtl": {"type": "single", "hidden": [4]}})
    cat, dense, ptr = inputs()  # windows of 4: [0,0) [0,3) [5,9) [16,20) [10,11)
    out = model(cat, dense, ptr)
    out.sum().backward()
    assert torch.isfinite(out).all() and model.seq[0].fb_emb.weight.grad is not None
    model.eval()
    with torch.no_grad():
        before = model(cat, dense, ptr)
        model.ev_items_all[0:2] = (model.ev_items_all[0:2] + 1) % 4
        model.ev_fb_all[0:2] = model.ev_fb_all[0:2] % 8 + 1
        after = model(cat, dense, ptr)
    torch.testing.assert_close(before[[0, 2, 3, 4]], after[[0, 2, 3, 4]])
    assert not torch.allclose(before[1], after[1])


def test_time_buckets_are_log2_ages_relative_to_the_newest_event():
    t = torch.tensor([[0, 0, 1_000, 8_000, 9_000]], dtype=torch.int64)  # ms
    mask = torch.tensor([[False, True, True, True, True]])
    # ages 9 s, 8 s, 1 s, 0 s -> 1 + floor(log2(1 + age)) = 4, 4, 2, 1; padding -> 0
    assert rank.time_buckets(t, mask).tolist() == [[0, 4, 4, 2, 1]]


def test_split_module_routes_events_by_feedback():
    # one event per group in the window: fb 1 = skipped, 2 = clicked only, 4 = long-viewed
    items = np.zeros((3, 2), dtype=np.int32)
    model = rank.build_model(BASE, [3, 5], 3, [6, 4], {"all": {"items": items, "fb": np.array([1, 2, 4], np.int32), "time": np.zeros(3, np.int64)}},
                             {"dim": 4, "seq": [{"type": "split", "len": 3}], "mtl": {"type": "single", "hidden": [4]}})
    with torch.no_grad():
        model.seq[0].attention[-1].weight.zero_()
        model.seq[0].attention[-1].bias.fill_(1.0)  # every weight = 1: each group's output = its element
    hist = rank.History(model, torch.tensor([[0, 3, 0, 3]]))
    out = model.seq[0](model, torch.zeros(1, 8), hist).view(3, -1)
    fb = model.seq[0].fb_emb.weight
    for g, code in enumerate((1, 2, 4)):
        torch.testing.assert_close(out[g, 8:], fb[code])


def test_retrieved_stream_is_read_through_its_own_pointer_columns():
    items, fb, time = store()
    perm = np.arange(20)[::-1].copy()
    events = {"all": {"items": items, "fb": fb, "time": time}, "author": {"items": items[perm], "fb": fb[perm], "time": time[perm]}}
    model = rank.build_model(BASE, [3, 5], 3, [6, 4], events, {"dim": 4, "seq": [{"type": "din", "stream": "author", "len": 4}],
                             "mtl": {"type": "single", "hidden": [4]}}, ptr_cols={"all": (0, 1), "clicked": (2, 3), "author": (4, 5)}).eval()
    cat, dense, ptr = inputs()
    ptr6 = torch.cat([ptr, torch.tensor([[0, 0]] * 5)], 1)  # empty retrieved window for every row
    with torch.no_grad():
        a = model(cat, dense, ptr6)
        model.ev_items_all.zero_()  # the "all" stream is not read
        torch.testing.assert_close(model(cat, dense, ptr6), a)
        ptr6[:, 4:] = torch.tensor([0, 4])
        assert not torch.allclose(model(cat, dense, ptr6), a)


@pytest.mark.parametrize("gate", ["lhuc", "ppnet", "pepnet"])
def test_gates_start_as_identity_and_learn_from_their_inputs(gate):
    items, fb, time = store()
    spec = {"dim": 4, "seq": [{"type": "mean", "len": 4}], "gate": {"type": gate, "inputs": ["user", "dense:d1", "id:user_id"], "hidden": 8},
            "mtl": {"type": "ple", "n_experts": 2, "expert_hidden": [16], "tower_hidden": [16, 16]}}
    model = rank.build_model(BASE, [3, 5], 3, [6, 4], {"all": {"items": items, "fb": fb, "time": time}}, spec, n_tasks=2,
                             dense_names=["d0", "d1", "d2"], gate_id_cardinalities={"user_id": 7})
    cat, dense, ptr = inputs()
    cat = torch.cat([cat, torch.randint(0, 7, (5, 1))], 1)  # the gate's user_id column after the item fields
    x0 = model.encode(cat, dense, ptr)
    ctx = model.gate_context(x0, cat)
    assert ctx.shape == (5, 4 + 1 + 4)  # user field embedding + one dense column + user_id embedding
    gates = ([model.x0_gate] if gate != "ppnet" else []) + ([g for t in model.mtl.tower_gates for g in t] if gate != "lhuc" else [])
    assert len(gates) == (1 if gate == "lhuc" else 4 if gate == "ppnet" else 5)
    for g in gates:
        torch.testing.assert_close(g(ctx), torch.ones(5, g.net[-1].out_features))
    model(cat, dense, ptr).sum().backward()
    assert all(g.net[-1].weight.grad.abs().sum() > 0 for g in gates)
    assert model.gate_id_emb.weight.grad is not None
