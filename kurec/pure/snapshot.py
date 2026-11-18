"""Snapshot protocol pieces: ground truth per window, seen pairs before T, and per-user event pointers."""
from __future__ import annotations

import numpy as np
import polars as pl

from kurec.pure.data import PURE_DIR

TIME_BITS = 42  # time_ms < 2**41 until 2039


def load_events(processed_dir=PURE_DIR) -> pl.DataFrame:
    return pl.read_parquet(processed_dir / "events.parquet")


def ground_truth(ev: pl.DataFrame, split: int, is_rand: int, label: str, n_users: int, n_items: int):
    """Sorted unique keys `u * n_items + i` of positives in the window, and the per-user positive count."""
    pos = ev.filter((pl.col("split") == split) & (pl.col("is_rand") == is_rand) & (pl.col(label) == 1)).select("u", "i").unique()
    u = pos["u"].to_numpy().astype(np.int64)
    keys = np.sort(u * n_items + pos["i"].to_numpy().astype(np.int64))
    return keys, np.bincount(u, minlength=n_users).astype(np.int32)


def seen_pairs(ev: pl.DataFrame, t: int):
    """Unique (u, i) exposed strictly before t."""
    s = ev.filter(pl.col("time_ms") < t).select("u", "i").unique()
    return s["u"].to_numpy().astype(np.int64), s["i"].to_numpy().astype(np.int64)


class EventIndex:
    """One event stream sorted by (u, time). pointers(u, t) -> [lo, hi) = that user's events strictly before t."""

    def __init__(self, ev: pl.DataFrame, n_users: int):
        ev = ev.sort(["u", "time_ms", "i"])
        self.user = ev["u"].to_numpy().astype(np.int64)
        self.item = ev["i"].to_numpy().astype(np.int64)
        self.time = ev["time_ms"].to_numpy().astype(np.int64)
        self.key = (self.user << TIME_BITS) | self.time
        self.start = np.searchsorted(self.user, np.arange(n_users + 1))
        self.frame = ev

    def pointers(self, u, t):
        u = np.asarray(u, dtype=np.int64)
        hi = np.searchsorted(self.key, (u << TIME_BITS) | np.asarray(t, dtype=np.int64), side="left")
        return self.start[u], hi

    @staticmethod
    def last(lo, hi, n: int):
        """Indices of the n most recent events (most recent first) and a validity mask."""
        idx = np.asarray(hi)[:, None] - 1 - np.arange(n)[None, :]
        mask = idx >= np.asarray(lo)[:, None]
        return np.where(mask, idx, 0), mask
