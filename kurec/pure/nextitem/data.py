"""Sequences of the public next-item benchmark on KuaiRand-Pure.

The benchmark (FuXi-alpha, FuXi-gamma; data handling of the HSTU code base) uses every row of the two standard logs as
one interaction, keeps the users with at least 5 rows and orders each user's rows by time: 25,634 users, 7,550 items,
1,432,897 rows. The last row of a user is the test target, everything before it is training data.

Rows live in flat arrays with one offset per user; a batch slices its windows out of them (no user x length matrix).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from kurec.pure.data import PURE_DIR, PURE_LOGS, PURE_RAW_DIR

NEXT_DIR = PURE_DIR / "nextitem"
STD_LOGS = PURE_LOGS[:2]
MIN_LEN = 5
EVENTS = ["is_click", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "tab", "play_time_ms", "duration_ms"]


def read_standard(raw_dir: Path = PURE_RAW_DIR) -> pl.DataFrame:
    """The standard-policy rows in file order (no de-duplication: the published row count keeps repeated rows)."""
    return pl.concat([pl.read_csv(raw_dir / f) for f in STD_LOGS])


def build_sequences(df: pl.DataFrame, min_len: int = MIN_LEN, events=EVENTS, videos=None,
                    order=("time_ms",)) -> dict[str, np.ndarray]:
    """Users with >= min_len rows, rows ordered by (user, time, file order); items are 1..N in video-id order (0 pads).

    The items are the videos of the kept rows, or `videos` when given (a candidate list that includes videos no row has).
    `order` replaces time_ms as the sort key (what-if checks of a coarser clock; the rows keep their own time).
    Returns user [U], offset [U + 1], video [N] and one value per row: item, time (ms) and the event columns.
    """
    df = df.with_row_index("_row").filter(pl.len().over("user_id") >= min_len).sort(["user_id", *order, "_row"])
    video = np.unique(df["video_id"].to_numpy())
    if videos is not None:
        if not np.isin(video, videos).all():
            raise ValueError("a row has a video outside the given vocabulary")
        video = np.unique(np.asarray(videos, dtype=video.dtype))
    user, count = np.unique(df["user_id"].to_numpy(), return_counts=True)
    out = {
        "user": user,
        "offset": np.concatenate([[0], np.cumsum(count)]).astype(np.int64),
        "video": video,
        "item": (np.searchsorted(video, df["video_id"].to_numpy()) + 1).astype(np.int32),
        "time": df["time_ms"].to_numpy().astype(np.int64),
    }
    for c in events:
        out[c] = df[c].to_numpy().astype(np.int32)
    return out


def stats(a: dict) -> dict:
    users, rows = len(a["user"]), len(a["item"])
    return {"users": users, "items": len(a["video"]), "rows": rows, "avg_len": round(rows / users, 2)}


class SeqData:
    """Per-row tensors plus user offsets on one device."""

    def __init__(self, arrays: dict, device="cpu"):
        self.device = torch.device(device)
        self.user = np.asarray(arrays["user"])
        self.n_users, self.n_items = len(arrays["user"]), len(arrays["video"])
        self.offset = torch.as_tensor(np.asarray(arrays["offset"]), dtype=torch.long, device=self.device)
        self.cols = {k: torch.as_tensor(np.asarray(v), dtype=torch.long, device=self.device)
                     for k, v in arrays.items() if k not in ("user", "offset", "video")}
        self.t_min, self.t_max = int(self.cols["time"].min()), int(self.cols["time"].max())

    @classmethod
    def load(cls, path: Path | None = None, device="cpu") -> "SeqData":
        with np.load(path or NEXT_DIR / "seq.npz") as z:
            return cls({k: z[k] for k in z.files}, device)

    def lengths(self, drop: int = 0) -> torch.Tensor:
        return self.offset[1:] - self.offset[:-1] - drop

    def window(self, users: torch.Tensor, drop: int, max_len: int) -> dict[str, torch.Tensor]:
        """The last max_len + 1 rows of each user's sequence once its last `drop` rows are removed, left-aligned.

        Returns n [B] (rows per user) and every column as [B, W], W = the longest window of the batch, zeros after n.
        """
        users = users.to(self.device)
        end = self.offset[users + 1] - drop
        start = torch.maximum(self.offset[users], end - (max_len + 1))
        n = end - start
        idx = start[:, None] + torch.arange(int(n.max()), device=self.device)[None, :]
        valid = idx < end[:, None]
        idx = idx.clamp(max=self.cols["item"].numel() - 1)
        out = {"n": n, "user": users}
        for k, v in self.cols.items():
            out[k] = v[idx] * valid
        return out
