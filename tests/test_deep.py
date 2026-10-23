import numpy as np
import pytest
import torch

from kurec.metrics import auc
from kurec.models import deep
from kurec.tensors import ChunkStream


def test_field_embedding_uses_separate_rows_per_field():
    emb = deep.FieldEmbedding([3, 5], dim=4)
    out = emb(torch.tensor([[0, 0], [2, 4]]))
    assert out.shape == (2, 2, 4)
    assert not torch.equal(out[0, 0], out[0, 1])  # index 0 of field 0 and of field 1 are different rows
    assert emb.weight.shape == (8, 4)


def test_fm_interaction_matches_pairwise_sum():
    torch.manual_seed(0)
    v = torch.randn(3, 5, 4)
    brute = torch.zeros(3)
    for i in range(5):
        for j in range(i + 1, 5):
            brute += (v[:, i] * v[:, j]).sum(-1)
    torch.testing.assert_close(deep.fm_interaction(v), brute)


def test_cross_layer_formula():
    layer = deep.CrossLayer(3)
    with torch.no_grad():
        layer.linear.weight.copy_(torch.eye(3) * 2)
        layer.linear.bias.copy_(torch.tensor([1.0, 0.0, -1.0]))
    x0 = torch.tensor([[1.0, 2.0, 3.0]])
    xl = torch.tensor([[0.5, 0.5, 0.5]])
    expected = x0 * (2 * xl + torch.tensor([1.0, 0.0, -1.0])) + xl
    torch.testing.assert_close(layer(x0, xl), expected)


@pytest.mark.parametrize("arch", ["mlp", "deepfm", "dcnv2"])
def test_models_output_one_logit_per_row(arch):
    model = deep.build_model(arch, cardinalities=[4, 7], n_dense=3, dim=8, hidden=[16, 8])
    logits = model(torch.randint(0, 4, (5, 2)), torch.randn(5, 3))
    assert logits.shape == (5,)


def toy(n, rng):
    """Click depends on a field interaction (a xor b) plus one dense column: only learnable with crosses."""
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    x = rng.normal(size=(n, 2)).astype(np.float32)
    logit = 2.0 * ((a ^ b) * 2 - 1) + 1.0 * x[:, 0]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    cat = np.stack([a + 1, b + 1], axis=1).astype(np.int32)
    return cat, x, y[:, None]


@pytest.mark.parametrize("arch", ["mlp", "deepfm", "dcnv2"])
def test_fit_learns_toy_interaction_and_keeps_best_weights(arch):
    rng = np.random.default_rng(0)
    cat, dense, y = toy(20000, rng)  # ~235 steps: fewer and the 0.01-std embeddings have not left the origin yet
    vcat, vdense, vy = toy(2000, rng)
    stream = ChunkStream(cat, dense, y, batch_size=256, chunk_rows=4096, seed=0)
    model = deep.build_model(arch, cardinalities=[3, 3], n_dense=2, dim=4, hidden=[32, 16], dropout=0.0, seed=0)
    model, info = deep.fit(model, stream, (vcat, vdense, vy[:, 0]), label_col=0, lr=3e-3, epochs=3,
                           evals_per_epoch=2, patience=10, device="cpu", log_fn=None)
    p = deep.predict(model, vcat, vdense, device="cpu")
    assert p.shape == (2000,) and 0 < p.min() and p.max() < 1
    assert auc(vy[:, 0], p) > 0.85  # Bayes AUC of the toy is ~0.905; the dense column alone gives ~0.63
    assert len(info["history"]) == 6
    best = max(h["valid_auc"] for h in info["history"])
    assert info["best_valid_auc"] == pytest.approx(best)
    assert auc(vy[:, 0], p) == pytest.approx(best, abs=1e-9)  # returned model = best checkpoint


def test_ips_weights_are_inverse_popularity_clipped_and_mean_one():
    from kurec.models.deep import popularity_weights
    video = np.array([1, 1, 1, 1, 2, 3, 3])
    w = popularity_weights(video, alpha=1.0, clip=None)
    np.testing.assert_allclose(w.mean(), 1.0)
    assert w[0] == w[3] and w[4] == pytest.approx(4 * w[0]) and w[5] == pytest.approx(2 * w[0])
    w = popularity_weights(video, alpha=1.0, clip=1.5)
    assert w.max() <= 1.5 * w.mean() + 1e-9 and w.mean() == pytest.approx(1.0)
    np.testing.assert_allclose(popularity_weights(video, alpha=0.0), np.ones(7))


def test_fit_with_zero_weight_rows_ignores_them():
    rng = np.random.default_rng(0)
    cat, dense, y = toy(40000, rng)
    flipped = y.copy()
    flipped[20000:] = 1 - flipped[20000:]  # second half has inverted labels but zero weight
    w = np.r_[np.ones(20000), np.zeros(20000)].astype(np.float32)
    vcat, vdense, vy = toy(2000, rng)
    stream = ChunkStream(cat, dense, flipped, batch_size=256, chunk_rows=8192, seed=0, weight=w)
    model = deep.build_model("mlp", cardinalities=[3, 3], n_dense=2, dim=4, hidden=[32, 16], dropout=0.0, seed=0)
    model, _ = deep.fit(model, stream, (vcat, vdense, vy[:, 0]), label_col=0, lr=3e-3, epochs=3, evals_per_epoch=1,
                        patience=10, device="cpu", log_fn=None)
    assert auc(vy[:, 0], deep.predict(model, vcat, vdense, device="cpu")) > 0.8
