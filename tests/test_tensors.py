import numpy as np
import polars as pl

from kurec.tensors import ChunkStream, encode, fit_encoder

NAMES = ["tab", "hour", "video_n_all", "video_ctr_all", "aspect"]
CATS = ["tab", "hour"]


def matrix(rows):
    return np.array(rows, dtype=np.float32)


def test_encoder_vocab_maps_unseen_and_missing_to_zero():
    X = matrix([[1, 9, 0, 0.5, 1.0], [1, 10, 3, 0.4, np.nan], [2, 9, 7, 0.3, 2.0]])
    ids = {"user_id": np.array([5, 5, 6]), "author_id": np.array([70, 70, 71]), "video_id": np.array([100, 100, 101])}
    enc = fit_encoder(X, NAMES, CATS, ids, id_min_count={"user_id": 1, "author_id": 2, "video_id": 2})
    assert enc["cat_fields"] == ["tab", "hour", "user_id", "author_id", "video_id"]
    assert enc["cardinalities"] == [3, 3, 3, 2, 2]  # +1 for OOV; author 71 / video 101 seen once -> OOV
    X2 = matrix([[2, 11, 1, 0.2, 1.5], [np.nan, 9, 1, 0.2, 1.5]])
    ids2 = {"user_id": np.array([6, 8]), "author_id": np.array([70, 71]), "video_id": np.array([101, 100])}
    cat, _ = encode(enc, X2, NAMES, ids2)
    assert cat.dtype == np.int32
    assert cat.tolist() == [[2, 0, 2, 1, 0], [0, 1, 0, 0, 1]]


def test_encoder_dense_log1p_standardize_and_nan_indicator():
    X = matrix([[1, 9, 0, 0.5, 1.0], [1, 10, 3, 0.4, np.nan], [2, 9, 7, 0.3, 2.0]])
    ids = {k: np.array([1, 1, 1]) for k in ("user_id", "author_id", "video_id")}
    enc = fit_encoder(X, NAMES, CATS, ids)
    assert enc["dense"] == ["video_n_all", "video_ctr_all", "aspect", "aspect__isnan"]
    _, dense = encode(enc, X, NAMES, ids)
    assert dense.dtype == np.float32
    logn = np.log1p([0.0, 3.0, 7.0])  # count column is log1p'd before standardising
    np.testing.assert_allclose(dense[:, 0], (logn - logn.mean()) / logn.std(), rtol=1e-5)
    np.testing.assert_allclose(dense[:, 1].mean(), 0.0, atol=1e-6)  # rate column: standardised, not log1p'd
    assert dense[1, 2] == 0.0 and dense[:, 3].tolist() == [0.0, 1.0, 0.0]  # NaN -> mean (0) plus a flag
    assert not np.isnan(dense).any()


def test_chunk_stream_yields_every_row_once_per_epoch_in_shuffled_order():
    n = 1003
    cat = np.arange(n * 2, dtype=np.int32).reshape(n, 2)
    dense = np.arange(n, dtype=np.float32)[:, None]
    y = (np.arange(n) % 2).astype(np.int8)[:, None]
    stream = ChunkStream(cat, dense, y, batch_size=64, chunk_rows=300, seed=0, cat_cols=[1])
    seen = []
    for c, d, t in stream.epoch(0):
        assert c.shape[1] == 1 and c.shape[0] == d.shape[0] == t.shape[0] <= 64
        np.testing.assert_array_equal(c[:, 0], d[:, 0].astype(np.int32) * 2 + 1)  # rows stay aligned across arrays
        seen.append(d[:, 0])
    order = np.concatenate(seen).astype(int)
    assert sorted(order.tolist()) == list(range(n))
    assert not np.array_equal(order, np.arange(n))
    second = np.concatenate([d[:, 0] for _, d, _ in stream.epoch(1)]).astype(int)
    assert not np.array_equal(order, second)
    assert stream.steps_per_epoch == sum(1 for _ in stream.epoch(2))


def test_chunk_stream_yields_extra_row_aligned_arrays():
    n = 500
    cat = np.arange(n, dtype=np.int32)[:, None]
    dense = np.arange(n, dtype=np.float32)[:, None]
    y = np.zeros((n, 1), dtype=np.int8)
    seq = np.stack([np.arange(n), np.arange(n) * 3], axis=1).astype(np.int32)
    stream = ChunkStream(cat, dense, y, batch_size=64, chunk_rows=128, seed=0, extra=[seq])
    for c, _, _, s in stream.epoch(0):
        np.testing.assert_array_equal(s, np.stack([c[:, 0], c[:, 0] * 3], axis=1))


def test_build_tensors_aligns_with_load_split(tmp_path, tiny_log, tiny_users, tiny_videos):
    from kurec.data import build_all
    from kurec.features import F1_FEATURES, build_rolling_features, load_split
    from kurec.split import SPLIT_CODES
    from kurec.tensors import build_tensors, load_tensors
    from tests.test_data import write_raw

    raw = write_raw(tmp_path, tiny_log, tiny_users, tiny_videos)
    proc = tmp_path / "processed"
    build_all(raw, proc)
    build_rolling_features(proc)
    out = build_tensors(proc, "F1")
    enc = out["encoder"]
    for split in ("train", "valid", "test", "random"):
        t = load_tensors(proc, "F1", split)
        X, meta = load_split(proc, [SPLIT_CODES[split]], F1_FEATURES)
        assert t["cat"].shape == (meta.height, len(enc["cat_fields"]))
        assert t["dense"].shape == (meta.height, len(enc["dense"]))
        assert t["y"].shape == (meta.height, 4)
        order = pl.DataFrame({"row_id": t["meta"]["row_id"]}).join(meta.with_row_index("i"), on="row_id", how="left")["i"].to_numpy()
        np.testing.assert_array_equal(t["y"][:, 0], meta["is_click"].to_numpy()[order])
        assert set(t["meta"].columns) >= {"row_id", "user_id", "tab", "is_click", "long_view"}


def test_chunk_stream_yields_weights_last_when_given():
    n = 300
    cat = np.arange(n, dtype=np.int32)[:, None]
    w = np.arange(n, dtype=np.float32) / 10
    stream = ChunkStream(cat, cat.astype(np.float32), np.zeros((n, 1), np.int8), batch_size=50, chunk_rows=128, seed=0,
                         extra=[cat * 2], weight=w)
    assert stream.has_weight
    for c, _, _, e, ww in stream.epoch(0):
        np.testing.assert_allclose(ww, c[:, 0] / 10, rtol=1e-6)
        np.testing.assert_array_equal(e[:, 0], c[:, 0] * 2)
