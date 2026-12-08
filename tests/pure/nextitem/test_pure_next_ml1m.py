"""MovieLens-1M in the benchmark layout, used to calibrate the implementation (kurec/pure/nextitem/ml1m.py)."""
import pytest

from kurec.pure.nextitem.data import build_sequences, stats
from kurec.pure.nextitem.ml1m import read_movie_ids, read_ratings, tie_order

# user 1 rates movie 30 at second 100, then movies 10 and 20 in the same second (10 first in the file)
RATINGS = "1::10::5::300\n1::30::3::100\n2::20::4::50\n1::20::4::300\n2::10::1::60\n"
MOVIES = "10::Toy Story (1995)::Animation|Comedy\n20::Caf\xe9 (1996)::Drama\n25::Never Rated (1997)::Drama\n30::Heat (1995)::Action\n"


def _ratings(tmp_path):
    (tmp_path / "ratings.dat").write_text(RATINGS)
    return read_ratings(tmp_path / "ratings.dat")


def test_read_ratings_keeps_file_order_and_converts_seconds_to_ms(tmp_path):
    df = _ratings(tmp_path)
    assert df.columns == ["user_id", "video_id", "rating", "time_ms"]
    assert df["video_id"].to_list() == [10, 30, 20, 20, 10]
    assert df["time_ms"].to_list() == [300_000, 100_000, 50_000, 300_000, 60_000]


def test_read_movie_ids_reads_latin1_titles(tmp_path):
    (tmp_path / "movies.dat").write_bytes(MOVIES.encode("latin-1"))
    assert read_movie_ids(tmp_path / "movies.dat").tolist() == [10, 20, 25, 30]


def test_build_with_a_given_vocabulary_counts_unrated_movies_as_items(tmp_path):
    a = build_sequences(_ratings(tmp_path), min_len=1, events=[], videos=[10, 20, 25, 30])
    assert a["video"].tolist() == [10, 20, 25, 30]
    assert a["item"].tolist() == [4, 1, 2, 2, 1]  # user 1: 30, then 10 before 20 (file order on the tie); user 2: 20, 10
    assert stats(a)["items"] == 4


def test_build_rejects_a_row_outside_the_given_vocabulary(tmp_path):
    with pytest.raises(ValueError):
        build_sequences(_ratings(tmp_path), min_len=1, events=[], videos=[10, 20])


def test_tie_order_file_leaves_the_rows_as_they_are(tmp_path):
    df = _ratings(tmp_path)
    assert tie_order(df, "file").equals(df)


def test_tie_order_reverse_flips_the_rows_that_share_a_timestamp(tmp_path):
    a = build_sequences(tie_order(_ratings(tmp_path), "reverse"), min_len=1, events=[])
    assert a["item"].tolist() == [3, 2, 1, 2, 1]  # user 1: 30, then 20 before 10; nothing else changes


def test_tie_order_quicksort_sorts_by_time_and_keeps_every_row(tmp_path):
    df = _ratings(tmp_path)
    q = tie_order(df, "quicksort")  # what the public preprocessing computes; ties land wherever the sort leaves them
    assert q["time_ms"].to_list() == sorted(df["time_ms"].to_list())
    assert sorted(q.rows()) == sorted(df.rows())


def test_tie_order_random_is_seeded_and_keeps_every_row(tmp_path):
    df = _ratings(tmp_path)
    a, b = tie_order(df, "random", seed=3), tie_order(df, "random", seed=3)
    assert a.equals(b)
    assert sorted(a.rows()) == sorted(df.rows())
