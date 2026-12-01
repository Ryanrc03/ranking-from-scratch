"""MovieLens-1M in the layout of the next-item benchmark, to calibrate this implementation against published numbers.

The public code base (HSTU, generative-recommenders) ships its ML-1M preprocessing and training configs, so the same
recipe can be compared number for number there: every rating is one interaction, a user's ratings are ordered by
timestamp, the last one is the test target and the candidates are all movies of movies.dat (3,883, of which 177 have
no rating). The public code orders ratings with an unstable sort, so the order of ratings that share a second is not
reproducible; `tie_order` builds the variants used to measure how much that matters.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import polars as pl

from kurec.config import DATA_DIR

ML1M_RAW = DATA_DIR / "raw" / "ml-1m" / "extracted"
ML1M_DIR = DATA_DIR / "processed" / "ml1m"


def read_ratings(path: Path = ML1M_RAW / "ratings.dat") -> pl.DataFrame:
    """ratings.dat (user::movie::rating::second) in file order, with the column names `build_sequences` expects."""
    raw = Path(path).read_bytes().replace(b"::", b",")
    df = pl.read_csv(io.BytesIO(raw), has_header=False, new_columns=["user_id", "video_id", "rating", "second"])
    return df.select("user_id", "video_id", "rating", (pl.col("second") * 1000).alias("time_ms"))


def read_movie_ids(path: Path = ML1M_RAW / "movies.dat") -> np.ndarray:
    """Ids of every movie of movies.dat (movie::title::genres, latin-1), sorted."""
    lines = Path(path).read_bytes().splitlines()
    return np.array(sorted(int(line.split(b"::", 1)[0]) for line in lines if line), dtype=np.int64)


def tie_order(df: pl.DataFrame, mode: str, seed: int = 0) -> pl.DataFrame:
    """Reorder the rows so that `build_sequences` (file order on equal timestamps) breaks ties as `mode` says.

    "file": as stored; "reverse": the later row of the file first; "random": a seeded shuffle; "quicksort": where
    numpy's default (unstable) argsort of the timestamps leaves them, which is what the public preprocessing computes
    (pandas sort_values) and depends on the numpy build and the CPU.
    """
    if mode == "file":
        return df
    if mode == "quicksort":
        return df[np.argsort(df["time_ms"].to_numpy(), kind="quicksort")]
    if mode == "reverse":
        return df.reverse()
    if mode == "random":
        return df.sample(fraction=1.0, shuffle=True, seed=seed)
    raise ValueError(f"unknown tie order {mode!r}")
