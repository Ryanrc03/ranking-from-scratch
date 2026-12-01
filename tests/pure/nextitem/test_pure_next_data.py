"""Public next-item benchmark on KuaiRand-Pure: sequences and training / evaluation windows (kurec/pure/nextitem/data.py)."""
import numpy as np
import polars as pl
import torch

from kurec.pure.nextitem.data import SeqData, build_sequences, stats


def _df():
    """User 7 has 6 rows (two share a timestamp), user 3 has 5, user 9 has 4 and is dropped at min_len 5."""
    rows = [
        (7, 50, 100, 1), (7, 40, 300, 0), (3, 40, 10, 1), (7, 60, 200, 0), (7, 70, 300, 1), (9, 99, 1, 0),
        (3, 50, 20, 0), (3, 60, 30, 1), (9, 98, 2, 0), (7, 80, 400, 0), (3, 70, 40, 0), (9, 97, 3, 1),
        (3, 80, 50, 1), (9, 96, 4, 0), (7, 40, 500, 1),
    ]
    return pl.DataFrame(rows, schema=["user_id", "video_id", "time_ms", "is_click"], orient="row")


def _arrays():
    return build_sequences(_df(), min_len=5, events=["is_click"])


def test_build_keeps_users_with_at_least_min_len_rows():
    a = _arrays()
    assert a["user"].tolist() == [3, 7]
    assert a["offset"].tolist() == [0, 5, 11]
    assert a["video"].tolist() == [40, 50, 60, 70, 80]  # videos of dropped users are not items
    assert stats(a) == {"users": 2, "items": 5, "rows": 11, "avg_len": 5.5}


def test_build_orders_by_time_and_keeps_file_order_on_ties():
    a = _arrays()
    assert a["item"][:5].tolist() == [1, 2, 3, 4, 5]
    assert a["item"][5:].tolist() == [2, 3, 1, 4, 5, 1]  # video 40 precedes video 70 in the file at time 300
    assert a["time"][5:].tolist() == [100, 200, 300, 300, 400, 500]


def test_build_carries_event_columns_row_by_row():
    a = _arrays()
    assert a["is_click"][5:].tolist() == [1, 0, 0, 1, 0, 1]


def test_window_takes_the_last_rows_before_the_dropped_ones():
    d = SeqData(_arrays())
    w = d.window(torch.tensor([1]), drop=1, max_len=3)  # user 7 without its last row, last 3 + 1 rows
    assert w["n"].tolist() == [4]
    assert w["item"].tolist() == [[3, 1, 4, 5]]
    assert w["time"].tolist() == [[200, 300, 300, 400]]
    assert w["is_click"].tolist() == [[0, 0, 1, 0]]


def test_window_is_left_aligned_and_zero_padded_to_the_longest_row():
    d = SeqData(_arrays())
    w = d.window(torch.tensor([0, 1]), drop=0, max_len=10)
    assert w["n"].tolist() == [5, 6]
    assert w["item"].tolist() == [[1, 2, 3, 4, 5, 0], [2, 3, 1, 4, 5, 1]]
    assert w["time"][0].tolist() == [10, 20, 30, 40, 50, 0]


def test_lengths_and_sizes():
    d = SeqData(_arrays())
    assert (d.n_users, d.n_items) == (2, 5)
    assert d.lengths(drop=2).tolist() == [3, 4]
    assert (d.t_min, d.t_max) == (10, 500)


def test_window_carries_the_user_index():
    d = SeqData(_arrays())
    assert d.window(torch.tensor([1, 0]), drop=0, max_len=3)["user"].tolist() == [1, 0]


def test_build_can_order_rows_by_other_columns():
    # a what-if for unpublished preprocessing: a coarser clock, ties in file order
    df = _df().with_columns((pl.col("time_ms") // 450).alias("bucket"))  # user 7: five rows in bucket 0, the last in 1
    a = build_sequences(df, min_len=5, events=["is_click"], order=["bucket"])
    assert a["item"][5:].tolist() == [2, 1, 3, 4, 5, 1]  # videos 50, 40, 60, 70, 80 as stored, then 40
    assert a["time"][5:].tolist() == [100, 300, 200, 300, 400, 500]  # each row keeps its own time
