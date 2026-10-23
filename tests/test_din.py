import numpy as np
import pytest
import torch

from kurec.metrics import auc
from kurec.models import deep, din
from kurec.tensors import ChunkStream


def small_model(pooling, n_items=2, seq_len=4, **kw):
    """2 base fields, 3 dense, item fields (vid, tag) with 6 / 4 values, an event store of 20 events."""
    rng = np.random.default_rng(0)
    items = np.stack([rng.integers(0, 6, 20), rng.integers(0, 4, 20)], axis=1)[:, :n_items].astype(np.int32)
    fb = rng.integers(1, 9, 20).astype(np.int8)
    return din.build_model([3, 5], 3, [6, 4][:n_items], items, fb, pooling=pooling, seq_len=seq_len, dim=4,
                           hidden=[8], dropout=0.0, seed=0, **kw)


def inputs(b=5):
    cat = torch.stack([torch.randint(0, 3, (b,)), torch.randint(0, 5, (b,)), torch.randint(0, 6, (b,)), torch.randint(0, 4, (b,))], 1)
    return cat, torch.randn(b, 3), torch.tensor([[0, 0], [0, 3], [2, 9], [5, 20], [10, 11]])[:b]


@pytest.mark.parametrize("pooling", ["none", "mean", "din"])
def test_seq_model_outputs_one_logit_per_row(pooling):
    model = small_model(pooling)
    assert model(*inputs()).shape == (5,)


def test_mean_pool_averages_valid_positions_only():
    v = torch.tensor([[[1.0], [3.0], [100.0]], [[0.0], [0.0], [0.0]]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    torch.testing.assert_close(din.mean_pool(v, mask), torch.tensor([[2.0], [0.0]]))


@pytest.mark.parametrize("pooling", ["mean", "din"])
def test_only_events_inside_the_pointer_window_reach_the_output(pooling):
    model = small_model(pooling).eval()  # seq_len 4
    cat, dense, ptr = inputs()  # windows: [0,0) [0,3) [2,9)->5..8 [5,20)->16..19 [10,11)
    before = model(cat, dense, ptr)
    with torch.no_grad():
        model.hist_items[0:2] = (model.hist_items[0:2] + 1) % 4
        model.hist_fb[0:2] = model.hist_fb[0:2] % 8 + 1
    after = model(cat, dense, ptr)
    torch.testing.assert_close(before[[0, 2, 3, 4]], after[[0, 2, 3, 4]])
    assert not torch.allclose(before[1], after[1])


def test_empty_history_ignores_the_event_store():
    model = small_model("din").eval()
    cat, dense, _ = inputs(2)
    ptr = torch.tensor([[4, 4], [7, 7]])
    out1 = model(cat, dense, ptr)
    with torch.no_grad():
        model.hist_items.zero_()
    torch.testing.assert_close(model(cat, dense, ptr), out1)


def toy(n_samples, rng, hist_len=8, n_tags=6):
    """Each sample owns events [k*L, (k+1)*L) of one store; its history mostly repeats a favourite tag. Click is likely
    iff target tag == favourite. Without the sequence the target tag alone is uninformative."""
    fav = rng.integers(1, n_tags, n_samples)
    hist = np.where(rng.random((n_samples, hist_len)) < 0.7, fav[:, None], rng.integers(1, n_tags, (n_samples, hist_len)))
    target = np.where(rng.random(n_samples) < 0.5, fav, rng.integers(1, n_tags, n_samples))
    p = np.where(target == fav, 0.8, 0.15)
    y = (rng.random(n_samples) < p).astype(np.int8)[:, None]
    items = hist.reshape(-1, 1).astype(np.int32)
    fb = np.ones(items.shape[0], dtype=np.int8)
    lo = np.arange(n_samples) * hist_len
    ptr = np.stack([lo, lo + hist_len], 1).astype(np.int32)
    cat = np.stack([np.ones(n_samples), target], 1).astype(np.int32)  # one dummy base field + the target tag
    dense = np.zeros((n_samples, 1), dtype=np.float32)
    return cat, dense, y, ptr, items, fb


@pytest.mark.parametrize("pooling,min_auc,max_auc", [("din", 0.75, 1.0), ("mean", 0.75, 1.0), ("none", 0.0, 0.6)])
def test_fit_learns_preference_only_visible_in_the_sequence(pooling, min_auc, max_auc):
    cat, dense, y, ptr, items, fb = toy(14000, np.random.default_rng(0))
    tr, va = slice(0, 12000), slice(12000, None)
    model = din.build_model([2], 1, [6], items, fb, pooling=pooling, seq_len=8, dim=8, hidden=[32, 16], dropout=0.0, seed=0)
    stream = ChunkStream(cat[tr], dense[tr], y[tr], batch_size=128, chunk_rows=4096, seed=0, extra=[ptr[tr]])
    model, info = deep.fit(model, stream, (cat[va], dense[va], y[va, 0], ptr[va]), label_col=0, lr=3e-3, epochs=3,
                           evals_per_epoch=1, patience=10, device="cpu", log_fn=None)
    p = deep.predict(model, cat[va], dense[va], ptr[va], device="cpu")
    assert min_auc < auc(y[va, 0], p) < max_auc
    assert auc(y[va, 0], p) == pytest.approx(info["best_valid_auc"], abs=1e-9)


def test_predict_uses_smaller_batches_for_long_sequences(monkeypatch):
    short, long = small_model("din", seq_len=4), small_model("din", seq_len=200)
    assert long.predict_batch_size < short.predict_batch_size <= 1 << 16
    calls = []
    orig = long.forward
    monkeypatch.setattr(long, "forward", lambda *a: calls.append(a[0].shape[0]) or orig(*a))
    n = long.predict_batch_size + 5
    cat = np.zeros((n, 4), dtype=np.int32)
    p = deep.predict(long, cat, np.zeros((n, 3), np.float32), np.tile([[0, 3]], (n, 1)), device="cpu")
    assert p.shape == (n,) and calls == [long.predict_batch_size, 5]
