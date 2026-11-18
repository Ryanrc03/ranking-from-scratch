import numpy as np
import polars as pl
import pytest

from kurec.metrics import ranking_metrics, topk_hits
from kurec.pure.data import T_TEST, T_VALID
from kurec.pure.snapshot import EventIndex, ground_truth, seen_pairs


def test_topk_hits_looks_up_user_item_pairs():
    topk = np.array([[3, 1, 0], [2, 0, 1]])
    keys = np.sort(np.array([0 * 4 + 1, 0 * 4 + 2, 1 * 4 + 2]))  # user 0 likes {1, 2}; user 1 likes {2}
    assert topk_hits(topk, keys, n_items=4).tolist() == [[False, True, False], [True, False, False]]


def test_ranking_metrics_hand_example():
    hits = np.array([[False, True, False], [True, False, False], [False, False, False]])
    n_pos = np.array([2, 1, 0])
    m = ranking_metrics(hits, n_pos, ks=(1, 3))
    assert m["recall@1"][:2].tolist() == [0.0, 1.0]
    assert m["recall@3"][:2].tolist() == [0.5, 1.0]
    assert m["hr@3"][:2].tolist() == [1.0, 1.0]
    # user 0: dcg = 1/log2(3); idcg@3 with 2 positives = 1 + 1/log2(3)
    assert m["ndcg@3"][0] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))
    assert m["ndcg@3"][1] == pytest.approx(1.0)
    assert np.isnan(m["recall@3"][2]) and np.isnan(m["ndcg@3"][2])


def _events():
    return pl.DataFrame({
        "u": [0, 0, 0, 0, 1, 1, 1],
        "i": [5, 6, 5, 7, 5, 6, 8],
        "time_ms": [T_VALID - 10, T_VALID - 10, T_VALID + 1, T_VALID + 2, T_VALID - 5, T_TEST + 1, T_TEST + 2],
        "split": [0, 0, 1, 1, 0, 2, 2],
        "is_rand": [0, 0, 0, 1, 0, 0, 1],
        "is_click": [1, 0, 1, 1, 1, 0, 1],
        "long_view": [1, 0, 0, 1, 0, 0, 1],
        "is_hate": [0] * 7,
        "play_time_ms": [9000, 100, 8000, 20000, 8000, 5000, 30000],
    }).with_columns(pl.col("u", "i").cast(pl.UInt32), pl.col("split", "is_rand", "is_click", "long_view", "is_hate").cast(pl.Int8))


def test_ground_truth_by_window_and_exposure_type():
    ev = _events()
    keys, n_pos = ground_truth(ev, split=1, is_rand=0, label="is_click", n_users=2, n_items=10)
    assert keys.tolist() == [0 * 10 + 5] and n_pos.tolist() == [1, 0]
    keys, n_pos = ground_truth(ev, split=2, is_rand=1, label="is_click", n_users=2, n_items=10)
    assert keys.tolist() == [1 * 10 + 8] and n_pos.tolist() == [0, 1]
    keys, _ = ground_truth(ev, split=1, is_rand=0, label="long_view", n_users=2, n_items=10)
    assert keys.size == 0


def test_seen_pairs_only_before_snapshot():
    u, i = seen_pairs(_events(), T_TEST)
    assert sorted(zip(u.tolist(), i.tolist())) == [(0, 5), (0, 6), (0, 7), (1, 5)]


def test_event_index_history_is_strictly_before_and_excludes_same_timestamp():
    ix = EventIndex(_events(), n_users=2)
    # user 0 at the time of its two tied train rows: nothing earlier
    lo, hi = ix.pointers(np.array([0, 0, 1]), np.array([T_VALID - 10, T_VALID + 2, T_TEST + 2]))
    assert (hi - lo).tolist() == [0, 3, 2]
    hist, mask = ix.last(lo, hi, n=2)
    assert ix.item[hist[1]].tolist() == [5, 6] and mask[1].tolist() == [True, True]  # most recent first
    assert mask[0].tolist() == [False, False]
    # click-only stream
    cx = EventIndex(_events().filter(pl.col("is_click") == 1), n_users=2)
    lo, hi = cx.pointers(np.array([0]), np.array([T_TEST]))
    assert cx.item[lo[0]:hi[0]].tolist() == [5, 5, 7]
