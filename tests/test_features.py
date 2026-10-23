import numpy as np
import polars as pl
import pytest

from kurec.data import build_all
from kurec.features import F1_FEATURES, build_rolling_features, load_split, strictly_before_stats
from kurec.split import SPLIT_CODES
from tests.test_data import write_raw

H = 3_600_000  # ms per hour


def frame(ts_ms, key, click, lv):
    return pl.DataFrame({
        "row_id": pl.Series(range(len(ts_ms)), dtype=pl.UInt32),
        "k": key,
        "ts": pl.Series(ts_ms, dtype=pl.Int64),
        "is_click": pl.Series(click, dtype=pl.Int8),
        "long_view": pl.Series(lv, dtype=pl.Int8),
    }).with_columns(pl.from_epoch("ts", time_unit="ms").cast(pl.Datetime("ms")))


def test_strictly_before_excludes_ties_and_respects_windows():
    df = frame([0, 0, 25 * H, 26 * H, 0], [1, 1, 1, 1, 2], [1, 0, 1, 1, 1], [1, 1, 0, 1, 0])
    out = strictly_before_stats(df, ["k"], "v", {"1d": "1d", "7d": "7d", "all": None}).sort("row_id")
    assert out["v_n_all"].to_list() == [0, 0, 2, 3, 0]
    assert out["v_click_all"].to_list() == [0, 0, 1, 2, 0]
    assert out["v_lv_all"].to_list() == [0, 0, 2, 2, 0]
    assert out["v_n_1d"].to_list() == [0, 0, 0, 1, 0]
    assert out["v_click_1d"].to_list() == [0, 0, 0, 1, 0]
    assert out["v_lv_1d"].to_list() == [0, 0, 0, 0, 0]
    assert out["v_n_7d"].to_list() == [0, 0, 2, 3, 0]
    assert out["v_n_all"].dtype == pl.Int32


def test_strictly_before_matches_brute_force_with_random_ties():
    rng = np.random.default_rng(3)
    n = 300
    ts = rng.integers(0, 10 * 24, n) * H  # hourly grid -> many ties
    key = rng.integers(0, 5, n)
    click = rng.integers(0, 2, n)
    lv = rng.integers(0, 2, n)
    df = frame(ts.tolist(), key.tolist(), click.tolist(), lv.tolist())
    out = strictly_before_stats(df, ["k"], "x", {"1d": "1d", "all": None}).sort("row_id")
    for w, span in [("1d", 24 * H), ("all", None)]:
        for i in range(n):
            m = (key == key[i]) & (ts < ts[i])
            if span is not None:
                m &= ts >= ts[i] - span
            assert out[f"x_n_{w}"][i] == m.sum()
            assert out[f"x_click_{w}"][i] == click[m].sum()


@pytest.fixture
def processed(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = write_raw(tmp_path, tiny_log, tiny_users, tiny_videos)
    proc = tmp_path / "processed"
    build_all(raw, proc)
    build_rolling_features(proc)
    return proc


def test_build_rolling_features_aligns_on_row_id(processed):
    v = pl.read_parquet(processed / "feat_video.parquet")
    assert v["row_id"].to_list() == [0, 1, 2, 3, 4, 5]
    # row 3 = (t=3000, user 2, video 10); earlier video-10 rows: row0 (click) and row2 (click)
    assert v["video_n_all"][3] == 2 and v["video_click_all"][3] == 2
    u = pl.read_parquet(processed / "feat_user.parquet")
    assert u["user_gap_s"][0] is None and u["user_gap_s"][2] == pytest.approx(1.0)
    assert u["user_n_7d"][2] == 2  # user 1 saw rows 0,1 before t=2000
    for p in ["author", "utab", "ua", "utag", "uv"]:
        assert (processed / f"feat_{p}.parquet").exists()


def test_load_split_builds_float32_matrix(processed):
    X, meta = load_split(processed, [SPLIT_CODES["test"]], F1_FEATURES)
    assert X.dtype == np.float32 and X.shape == (2, len(F1_FEATURES))
    assert meta["row_id"].to_list() == [3, 4] and meta["user_id"].to_list() == [2, 2]
    col = {c: i for i, c in enumerate(F1_FEATURES)}
    assert X[0, col["hour"]] == 8 and X[0, col["tab"]] == 1
    assert X[0, col["video_n_all"]] == 2 and X[0, col["video_ctr_all"]] == pytest.approx((2 + 20 * 0.5) / (2 + 20))
    assert X[0, col["duration_ms"]] == 11000 and np.isnan(X[1, col["duration_ms"]])  # row 4 = video 12, duration 0
    assert np.isnan(X[1, col["video_age_days"]])  # video 12 has no upload_dt
    assert X[0, col["tab_prior_click"]] == pytest.approx(0.5)  # train rows (0,1) are tab 1 with clicks 1,0
    assert X[0, col["video_age_days"]] == 22  # 2022-04-29 - 2022-04-07
    assert X[0, col["user_active_degree"]] == 4 and X[0, col["is_live_streamer"]] == 1
    X1, _ = load_split(processed, [SPLIT_CODES["train"], SPLIT_CODES["valid"]], ["video_n_all"])
    assert X1.shape == (3, 1)
