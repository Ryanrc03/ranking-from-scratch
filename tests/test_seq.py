import numpy as np
import polars as pl
import torch

from kurec import seq


def _log(tiny_log: pl.DataFrame) -> pl.DataFrame:
    return tiny_log.with_row_index("row_id").select("row_id", "user_id", "time_ms", "is_click", "long_view", "is_like")


def test_sequence_index_orders_events_by_user_then_time(tiny_log):
    events, _, _ = seq.sequence_index(_log(tiny_log))
    assert events["row_id"].to_list() == [0, 1, 2, 5, 3, 4]


def test_feedback_code_reserves_zero_for_padding(tiny_log):
    events, _, _ = seq.sequence_index(_log(tiny_log))
    # 1 + click + 2*long_view + 4*like
    assert events["fb"].to_list() == [4, 1, 2, 1, 1, 8]


def test_pointers_exclude_the_same_request(tiny_log):
    _, _, ptr = seq.sequence_index(_log(tiny_log))
    p = {r: (a, b) for r, a, b in ptr.select("row_id", "all_lo", "all_hi").iter_rows()}
    assert p[0] == (0, 0) and p[1] == (0, 0)  # rows 0/1 share a timestamp: neither sees the other
    assert p[2] == (0, 2)
    assert p[5] == (0, 3)
    assert p[3] == (4, 4) and p[4] == (4, 4)  # user 2 starts at event 4


def test_positive_stream_keeps_only_clicked_events(tiny_log):
    _, pos_index, ptr = seq.sequence_index(_log(tiny_log))
    assert pos_index.tolist() == [0, 2, 5]
    p = {r: (a, b) for r, a, b in ptr.select("row_id", "pos_lo", "pos_hi").iter_rows()}
    assert p[0] == (0, 0) and p[1] == (0, 0)
    assert p[2] == (0, 1)
    assert p[5] == (0, 2)
    assert p[3] == (2, 2) and p[4] == (2, 2)


def test_history_index_right_aligns_the_most_recent_events():
    lo = torch.tensor([0, 10, 5])
    hi = torch.tensor([0, 13, 9])
    idx, mask = seq.history_index(lo, hi, n=3)
    assert mask.tolist() == [[False, False, False], [True, True, True], [True, True, True]]
    assert idx[1].tolist() == [10, 11, 12]
    assert idx[2].tolist() == [6, 7, 8]  # only the last 3 of 4
    idx, mask = seq.history_index(torch.tensor([7]), torch.tensor([9]), n=4)
    assert mask.tolist() == [[False, False, True, True]]
    assert idx[0, 2:].tolist() == [7, 8]
    assert (idx >= 0).all()  # padded slots point at a valid row so the gather never goes out of range


def test_history_index_handles_numpy_pointers():
    idx, mask = seq.history_index(np.array([2], dtype=np.int32), np.array([4], dtype=np.int32), n=2)
    assert idx.tolist() == [[2, 3]] and mask.all()


def test_retrieval_index_finds_the_users_earlier_events_with_the_same_key():
    from kurec.seq import retrieval_index

    # events: (user, key, time)
    ev_user = np.array([1, 1, 1, 1, 2, 1])
    ev_key = np.array([7, 8, 7, 7, 7, 7])
    ev_time = np.array([10, 11, 12, 20, 5, 20])
    # samples: user 1 key 7 at t=20 (events at 10, 12; the two at t=20 are its own request), user 1 key 8 at t=11
    # (nothing strictly earlier), user 2 key 7 at t=6, user 3 (no events), user 1 key 9 (no such key)
    s_user, s_key, s_time = np.array([1, 1, 2, 3, 1]), np.array([7, 8, 7, 7, 9]), np.array([20, 11, 6, 50, 50])
    perm, lo, hi = retrieval_index(ev_user, ev_key, ev_time, s_user, s_key, s_time)
    assert sorted(perm.tolist()) == list(range(6))
    got = [sorted(perm[a:b].tolist()) for a, b in zip(lo, hi)]
    assert got == [[0, 2], [], [4], [], []]
    # in time order within a sample's window
    assert ev_time[perm[lo[0]:hi[0]]].tolist() == [10, 12]
