"""Synthetic fixtures. tiny_log has a timestamp tie (rows 0/1 = one request) and one random row."""
import polars as pl
import pytest


@pytest.fixture
def tiny_log() -> pl.DataFrame:
    return pl.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 1],
        "video_id": [10, 11, 10, 12, 10, 13],
        "date": [20220408, 20220408, 20220422, 20220429, 20220429, 20220430],
        "hourmin": [900, 900, 1200, 800, 800, 2300],
        "time_ms": [1000, 1000, 2000, 3000, 3000, 4000],
        "is_click": [1, 0, 1, 0, 1, 0],
        "is_like": [0, 0, 0, 0, 1, 0],
        "is_follow": [0] * 6,
        "is_comment": [0] * 6,
        "is_forward": [0] * 6,
        "is_hate": [0] * 6,
        "long_view": [1, 0, 0, 0, 1, 0],
        "is_profile_enter": [0] * 6,
        "play_time_ms": [5000, 0, 9000, 0, 20000, 0],
        "duration_ms": [7000, 8000, 9000, 0, 11000, 12000],
        "profile_stay_time": [0] * 6,
        "comment_stay_time": [0] * 6,
        "is_rand": [0, 0, 0, 0, 0, 1],
        "tab": [1, 1, 0, 1, 1, 1],
    })


@pytest.fixture
def tiny_users() -> pl.DataFrame:
    onehot = {f"onehot_feat{i}": [i % 3, None] for i in range(18)}
    return pl.DataFrame({
        "user_id": [1, 2],
        "user_active_degree": ["full_active", "2_14_day_new"],
        "is_lowactive_period": [0, 0],
        "is_live_streamer": [-124, 1],
        "is_video_author": [1, 0],
        "follow_user_num": [514, 3],
        "follow_user_num_range": ["500+", "(0,10]"],
        "fans_user_num": [150, 0],
        "fans_user_num_range": ["[100,1k)", "0"],
        "friend_user_num": [34, 0],
        "friend_user_num_range": ["[30,60)", "0"],
        "register_days": [799, 25],
        "register_days_range": ["730+", "15-30"],
        **onehot,
    })


@pytest.fixture
def tiny_videos() -> pl.DataFrame:
    return pl.DataFrame({
        "video_id": [10, 11, 12, 13],
        "author_id": [100, 100, 200, 300],
        "video_type": ["NORMAL", "AD", None, "NORMAL"],
        "upload_dt": ["2022-04-07", "2022-04-01", None, "2022-04-30"],
        "upload_type": ["LongImport", "Kmovie", "LongImport", None],
        "visible_status": [0.0, 1.0, None, 0.0],
        "video_duration": [7000.0, 8000.0, None, 12000.0],
        "server_width": [720.0, 0.0, 1080.0, None],
        "server_height": [1280.0, 1280.0, 1920.0, 1280.0],
        "music_id": [1, 2, 3, 4],
        "music_type": [9.0, None, 4.0, 4.0],
        "tag": ["12,65", "3", None, "7,8,9"],
    })
