import polars as pl

from kurec.pure.data import T_TEST, T_VALID, bj_date_expr, bj_ms, clean_events, split_expr


def test_bj_ms_is_midnight_beijing():
    # 2022-04-22 00:00 +08:00 == 2022-04-21 16:00 UTC
    assert bj_ms("2022-04-22") == 1650556800000
    assert T_TEST - T_VALID == 7 * 86400 * 1000


def test_split_by_time_not_date_column():
    df = pl.DataFrame({"time_ms": [T_VALID - 1, T_VALID, T_TEST - 1, T_TEST], "date": [20220508] * 4})
    out = df.with_columns(split_expr(), bj_date_expr())
    assert out["split"].to_list() == [0, 1, 1, 2]
    assert out["bj_date"].to_list() == [20220421, 20220422, 20220428, 20220429]


def test_clean_events_drops_exact_duplicates_and_sorts():
    df = pl.DataFrame({
        "user_id": [2, 1, 1, 1], "video_id": [5, 7, 7, 3],
        "time_ms": [T_VALID, T_VALID + 5, T_VALID + 5, T_VALID + 1], "is_click": [1, 0, 0, 1],
    })
    out = clean_events(df)
    assert out.height == 3
    assert out["user_id"].to_list() == [1, 1, 2]
    assert out["video_id"].to_list() == [3, 7, 5]
