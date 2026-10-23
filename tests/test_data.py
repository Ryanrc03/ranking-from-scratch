import json

import polars as pl

from kurec.config import LOG_FILES, USER_FILE, VIDEO_FILE
from kurec.data import build_log, build_user, build_video


def write_raw(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = tmp_path / "raw"
    raw.mkdir()
    std = tiny_log.filter(pl.col("is_rand") == 0)
    std = pl.concat([std, std.head(1)])  # one exact duplicate row, like tab 5/6 in the real data
    std.filter(pl.col("date") <= 20220421).write_csv(raw / LOG_FILES["standard"][0])
    std.filter(pl.col("date") > 20220421).write_csv(raw / LOG_FILES["standard"][1])
    tiny_log.filter(pl.col("is_rand") == 1).write_csv(raw / LOG_FILES["random"][0])
    tiny_users.write_csv(raw / USER_FILE)
    tiny_videos.write_csv(raw / VIDEO_FILE)
    return raw


def test_build_log_dedupes_sorts_and_labels(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = write_raw(tmp_path, tiny_log, tiny_users, tiny_videos)
    out = tmp_path / "log.parquet"
    stats = build_log(raw, out)
    df = pl.read_parquet(out)
    assert stats["rows_raw"] == 7 and stats["rows"] == 6 and stats["duplicates_removed"] == 1
    assert df["time_ms"].is_sorted()
    assert df["row_id"].to_list() == [0, 1, 2, 3, 4, 5]
    assert df["split"].to_list() == [0, 0, 1, 2, 2, 3]
    assert df["ts"].dtype == pl.Datetime("ms")
    assert df["user_id"].dtype == pl.UInt32 and df["is_click"].dtype == pl.Int8 and df["tab"].dtype == pl.Int8
    assert stats["rows_by_split"] == {"train": 2, "valid": 1, "test": 2, "random": 1}


def test_build_user_encodes_sentinels(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = write_raw(tmp_path, tiny_log, tiny_users, tiny_videos)
    build_user(raw, tmp_path / "user.parquet")
    u = pl.read_parquet(tmp_path / "user.parquet")
    assert u["user_active_degree"].to_list() == [0, 4]
    assert u["is_live_streamer"].to_list() == [2, 1]  # -124 -> 2 (unknown)
    assert u["onehot_feat0"].to_list() == [0, -1]  # null -> -1
    assert "is_lowactive_period" not in u.columns and "follow_user_num_range" not in u.columns
    assert u["user_id"].dtype == pl.UInt32


def test_build_video_encodes_tags_types_dates(tmp_path, tiny_log, tiny_users, tiny_videos):
    raw = write_raw(tmp_path, tiny_log, tiny_users, tiny_videos)
    build_video(raw, tmp_path / "video.parquet", tmp_path / "video_vocab.json")
    v = pl.read_parquet(tmp_path / "video.parquet").sort("video_id")
    vocab = json.loads((tmp_path / "video_vocab.json").read_text())
    assert v["tag_first"].to_list() == [12, 3, -1, 7]
    assert v["n_tags"].to_list() == [2, 1, 0, 3]
    assert v["video_type"].to_list() == [0, 1, 2, 0]
    assert vocab["upload_type"]["LongImport"] == 0  # most frequent first
    assert v["upload_type"].to_list() == [0, vocab["upload_type"]["Kmovie"], 0, vocab["upload_type"]["UNKNOWN"]]
    assert v["upload_dt"].dtype == pl.Date and v["upload_dt"][2] is None
    assert v["aspect"][1] is None and abs(v["aspect"][0] - 1280 / 720) < 1e-6
    assert v["music_type"].to_list() == [9, -1, 4, 4]
    assert v["author_id"].dtype == pl.UInt32
