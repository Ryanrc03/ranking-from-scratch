import numpy as np
import polars as pl
import torch

from kurec.pure.rank.data import DAY_MS, RankData, Stream, count_code, gap_code, rate_code

T0 = 10 * DAY_MS


def _events():
    # user 0: two tied std rows at T0 (click, no click), one random click at T0+5, a std long view at T0+10
    # user 1: one std click on item 2 at T0+1; valid-window rows for both exposure types
    rows = [
        # u, i, time,              split, rand, tab, click, lv, like, play_ms, duration_ms
        (0, 0, T0,                 0, 0, 1, 1, 0, 0, 3000, 10000),
        (0, 1, T0,                 0, 0, 0, 0, 0, 0, 0, 10000),
        (0, 2, T0 + 5,             0, 1, 1, 1, 1, 0, 9000, 10000),
        (0, 2, T0 + 10,            0, 0, 1, 1, 1, 1, 12000, 10000),
        (1, 2, T0 + 1,             0, 0, 1, 1, 0, 0, 5000, 0),
        (0, 1, T0 + 3 * DAY_MS,    1, 0, 1, 0, 0, 0, 100, 10000),
        (0, 0, T0 + 3 * DAY_MS,    1, 0, 4, 1, 1, 0, 9000, 10000),
        (1, 0, T0 + 3 * DAY_MS,    1, 1, 1, 1, 0, 0, 4000, 10000),
        (1, 1, T0 + 3 * DAY_MS,    1, 1, 11, 0, 0, 0, 0, 10000),
    ]
    cols = ["u", "i", "time_ms", "split", "is_rand", "tab", "is_click", "long_view", "is_like", "play_time_ms", "duration_ms"]
    return pl.DataFrame(rows, schema=cols, orient="row")


def _data():
    return RankData(_events(), user_cat=np.zeros((2, 1), dtype=np.int64), item_cat=np.array([[0], [1], [1]]),
                    item_tag=np.array([0, 1, 1]), n_users=2, n_items=3, device="cpu")


def t(*x):
    return torch.tensor(x, dtype=torch.long)


def test_stream_counts_events_strictly_before_and_inside_the_window():
    s = Stream(np.array([0, 0, 1, 0]), np.array([10, 20, 15, 20]), {"c": np.array([1, 0, 1, 1])}, n_entities=3, device="cpu")
    lo, hi = s.window(t(0, 0, 0, 1, 2), t(10, 20, 21, 99, 99))
    assert (hi - lo).tolist() == [0, 1, 3, 1, 0]
    assert s.sums(lo, hi)["c"].tolist() == [0, 1, 2, 1, 0]
    lo, hi = s.window(t(0, 0), t(21, 21), since=t(20, 11))
    assert (hi - lo).tolist() == [2, 2]
    assert s.last_gap(t(0, 0, 2), t(10, 25, 25)).tolist() == [-1, 5, -1]
    assert s.first_age(t(0, 0), t(10, 25)).tolist() == [-1, 15]


def test_codes():
    assert count_code(t(0, 1, 2, 3, 4, 1000), cap=5).tolist() == [0, 1, 1, 2, 2, 4]
    # (c + a * p0) / (n + a): no events -> the prior; bins over [0, top]
    assert rate_code(t(0, 10), t(0, 10), p0=0.5, a=10.0, top=1.0, bins=20).tolist() == [10, 15]
    assert rate_code(t(5), t(10), p0=0.0, a=0.0, top=0.1, bins=20).tolist() == [20]
    hour = 3_600_000
    assert gap_code(t(-1, 0, hour, 3 * hour, 10 ** 12), n=6).tolist() == [6, 0, 1, 2, 5]


def test_stats_use_standard_exposures_strictly_before_the_row():
    d = _data()
    # user 0 at T0: the tied row is not visible to itself
    r = d.raw(t(0), t(0), t(T0))
    assert r["u_n"].item() == 0 and r["i_n"].item() == 0 and r["u_gap"].item() == -1
    # user 0 at T0+10: two std rows before it; the random click at T0+5 is ignored
    r = d.raw(t(0), t(2), t(T0 + 10))
    assert (r["u_n"].item(), r["u_click"].item(), r["u_gap"].item()) == (2, 1, 10)
    assert (r["i_n"].item(), r["i_click"].item()) == (1, 1)  # user 1's std click on item 2 at T0+1
    assert r["i_age"].item() == 9
    # user x tag: items 1 and 2 share tag 1; user 0 saw item 1 (no click) before
    assert (r["ut_n"].item(), r["ut_click"].item()) == (1, 0)
    # one-day window drops events older than a day
    r = d.raw(t(0), t(2), t(T0 + 3 * DAY_MS))
    assert (r["u_n"].item(), r["u_n1d"].item(), r["i_n"].item(), r["i_n1d"].item()) == (3, 0, 2, 0)


def test_row_sets_and_history_pointers():
    d = _data()
    assert d.rows["train"]["u"].numel() == 4  # std rows of the train split, every tab
    assert d.rows["valid_std"]["u"].numel() == 1 and d.rows["valid_rand"]["u"].numel() == 1  # tab 1 only
    tr = d.rows["train"]
    assert tr["y"].shape == (4, 3) and tr["stats"].shape == (4, len(d.stat_card))
    assert int(tr["stats"].max()) < max(d.stat_card)
    # history = the user's std clicks strictly before t, most recent first
    b = d.pairs(t(0, 1), t(0, 0), T0 + 3 * DAY_MS)
    items, mask = d.history(b["lo"], b["hi"], 3)
    assert items[0][mask[0]].tolist() == [2, 0] and items[1][mask[1]].tolist() == [2]
    assert b["tab"].tolist() == [1, 1] and b["stats"].shape == (2, len(d.stat_card))
    # a batch of stored rows carries the same fields
    bb = d.batch(tr, t(0, 2))
    assert bb["u"].tolist() == [0, 0] and bb["stats"].dtype == torch.long


def test_recent_and_tab1_counters():
    d = _data()
    r = d.raw(t(0), t(2), t(T0 + 3 * DAY_MS))  # user 0: std rows click, no click, click (random row ignored)
    assert (r["u_n10"].item(), r["u_click10"].item(), r["u_n1h"].item()) == (3, 2, 0)
    assert r["u_cgap"].item() == 3 * DAY_MS - 10
    # tab-1 streams: item 1's only earlier row was on tab 0; user 0 has two tab-1 rows, both clicks
    assert d.raw(t(0), t(1), t(T0 + 3 * DAY_MS))["i1_n"].item() == 0
    assert (r["u1_n"].item(), r["u1_click"].item()) == (2, 2)
    assert d.raw(t(0), t(0), t(T0 + 5 * 3_600_000))["hour"].item() == 5


def test_cf_fields_use_clicks_before_the_day_starts():
    d = RankData(_events(), user_cat=np.zeros((2, 1), dtype=np.int64), item_cat=np.array([[0], [1], [1]]),
                 item_tag=np.array([0, 1, 1]), n_users=2, n_items=3, device="cpu", anchor=0, cf=True)
    assert d.cf_sim.shape[0] == 4 and float(d.cf_sim[0].abs().sum()) == 0.0
    # user 0 clicked items 0 and 2 on day T0, so from the next day on they are similar
    assert float(d.cf_sim[1][0, 2]) > 0 and float(d.cf_sim[1][0, 1]) == 0
    v = d.cf_raw(t(1, 1), t(0, 1), t(T0 + 3 * DAY_MS, T0 + 3 * DAY_MS))  # user 1 clicked item 2
    assert v[0, 0] > 0 and v[1].abs().sum() == 0
    assert d.cf_raw(t(1), t(0), t(T0 + 20))[0, 0] == 0  # same day: the similarity does not exist yet
    c = d.stats(t(1, 1), t(0, 1), t(T0 + 3 * DAY_MS, T0 + 3 * DAY_MS))[:, 27:30]
    assert c[0].min() >= 1 and c[1].tolist() == [0, 0, 0]


def test_stale_pairs_move_the_feature_time_back():
    d = _data()
    torch.manual_seed(0)
    b = d.stale_pairs(t(0, 0, 0, 0), t(2, 2, 2, 2), t(*[T0 + 3 * DAY_MS] * 4), t(1, 1, 1, 1), prob=1.0, days=2.0)
    assert (b["t"] < T0 + 3 * DAY_MS).all() and (b["stale"] >= 1).all() and (b["stale"] <= 2).all()
    b = d.stale_pairs(t(0), t(2), t(T0 + 3 * DAY_MS), t(1), prob=0.0, days=2.0)
    assert b["t"].item() == T0 + 3 * DAY_MS and b["stale"].item() == 0


def test_tt_field_takes_the_latest_snapshot_before_the_sample():
    from kurec.pure.rank.cascade import N_RANK, rank_codes
    codes = rank_codes(torch.tensor([[0.1, 0.9, 0.5], [3.0, 2.0, 1.0]]))
    assert codes.tolist() == [[3, 0, 2], [0, 2, 3]]  # floor(2.4 * log2(rank + 1))
    two = np.stack([codes.numpy(), np.flip(codes.numpy(), 1)])
    d = RankData(_events(), user_cat=np.zeros((2, 1), dtype=np.int64), item_cat=np.array([[0], [1], [1]]),
                 item_tag=np.array([0, 1, 1]), n_users=2, n_items=3, device="cpu", tt=([T0 + 5, T0 + DAY_MS], two))
    got = d.tt_code(t(0, 0, 0, 0), t(1, 1, 1, 1), t(T0, T0 + 5, T0 + DAY_MS - 1, T0 + 2 * DAY_MS))[:, 0].tolist()
    assert got == [N_RANK, 0, 0, 0] and d.tt_code(t(0), t(0), t(T0 + DAY_MS))[0, 0].item() == 2
    assert d.stats(t(0), t(1), t(T0))[0, -1].item() == N_RANK and _data().stats(t(0), t(1), t(T0 + DAY_MS))[0, -1].item() == N_RANK


def test_fold_data_moves_late_train_rows_out_of_the_training_split():
    from types import SimpleNamespace
    from kurec.pure.rank.cascade import fold_data
    ev = _events().with_columns(pl.col("split").cast(pl.Int8))
    src = SimpleNamespace(ev=ev, n_items=3, train_pos=ev.filter((pl.col("split") == 0) & (pl.col("is_click") == 1) & (pl.col("is_rand") == 0)))
    f = fold_data(src, T0 + 1)
    assert f.ev.filter(pl.col("split") == 0)["time_ms"].max() == T0 and f.ev.filter(pl.col("split") == 3).height == 3
    assert f.train_pos.height == 1 and f.item_clicks.tolist() == [1.0, 0.0, 0.0] and src.ev.filter(pl.col("split") == 3).height == 0


def test_sequence_events_carry_the_play_ratio_and_the_tab_of_each_event():
    from kurec.pure.rank.data import N_PLAY, play_code
    # 0 = not played; 1.. = bins of play time / duration; the last code = unknown duration
    assert play_code(np.array([0, 100, 3000, 12000, 99999, 5000]), np.array([10000] * 5 + [0])).tolist() == [0, 1, 4, 7, 8, N_PLAY - 1]
    d = _data()
    late = T0 + 3 * DAY_MS
    e = d.seq_events("expo", d.pairs(t(0, 1), t(2, 2), late), 4)
    # user 0, most recent first: item 2 (tab 1, ratio 1.2), then the tied items 0 (tab 1, ratio 0.3) and 1 (tab 0, not played)
    assert e["items"][0, 0].item() == 2 and e["play"][0, 0].item() == 7 and e["tab"][0, 0].item() == 1
    assert sorted(zip(e["items"][0, 1:3].tolist(), e["play"][0, 1:3].tolist(), e["tab"][0, 1:3].tolist())) == [(0, 4, 1), (1, 0, 0)]
    assert e["play"][1, 0].item() == N_PLAY - 1 and e["mask"][1].tolist() == [True, False, False, False]
    items, fb, gap, mask = d.seq("expo", d.pairs(t(0, 1), t(2, 2), late), 4)
    assert torch.equal(items, e["items"]) and torch.equal(fb, e["fb"]) and torch.equal(gap, e["gap"]) and torch.equal(mask, e["mask"])
    c = d.seq_events("click", d.pairs(t(0), t(2), late), 4)  # user 0's clicks: item 2 then item 0
    assert c["items"][0, :2].tolist() == [2, 0] and c["play"][0, :2].tolist() == [7, 4] and c["tab"][0, :2].tolist() == [1, 1]
    g = d.seq_events("tag", d.pairs(t(0), t(2), late), 4)  # same tag as item 2: items 2 and 1
    assert g["items"][0, :2].tolist() == [2, 1] and g["play"][0, :2].tolist() == [7, 0] and g["tab"][0, :2].tolist() == [1, 0]
    assert d.seq_events("expo", d.pairs(t(0), t(2), T0), 4)["play"].shape == (1, 4)
