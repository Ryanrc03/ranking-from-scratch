"""User behaviour sequences without materialising a (samples x seq_len) matrix (CLAUDE.md rule 4, docs/DIN_SEQ.zh-CN.md §2).

Every exposure is an event in one array sorted by (user_id, time_ms, row_id). A sample only stores pointers
[lo, hi) into that array: lo = the user's first event, hi = the first event of the sample's own request, so the
history is strictly earlier in time and the same request is excluded (same rule as the rolling features).
A second "positive" stream keeps only clicked events: pos_index lists their positions in the event array and
pos_lo / pos_hi point into pos_index. The model slices the last N events per batch with history_index().
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from kurec.tensors import _lookup, load_encoder, tensor_dir


def sequence_index(log: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame]:
    """log(row_id, user_id, time_ms, is_click, long_view, is_like) -> (events, pos_index, pointers).

    events: the log columns plus fb, in event order; fb = 1 + click + 2*long_view + 4*like (0 is padding).
    pointers: row_id, all_lo, all_hi, pos_lo, pos_hi (int32), one row per log row.
    """
    ev = (
        log.sort(["user_id", "time_ms", "row_id"])
        .with_row_index("ev")
        .with_columns(
            fb=(1 + pl.col("is_click") + 2 * pl.col("long_view") + 4 * pl.col("is_like")).cast(pl.Int8),
            clicks_before=(pl.col("is_click").cast(pl.Int64).cum_sum() - pl.col("is_click")),  # clicked events at index < ev
        )
    )
    # Group-by + join rather than .over(): (user, time_ms) has millions of groups. Both columns are non-decreasing in
    # event order, so the group minimum is the value at the group's first event.
    by_user = ev.group_by("user_id").agg(all_lo=pl.col("ev").min(), pos_lo=pl.col("clicks_before").min())
    by_request = ev.group_by("user_id", "time_ms").agg(all_hi=pl.col("ev").min(), pos_hi=pl.col("clicks_before").min())
    ptr = (
        ev.select("row_id", "user_id", "time_ms")
        .join(by_user, on="user_id", how="left")
        .join(by_request, on=["user_id", "time_ms"], how="left")
        .select("row_id", *[pl.col(c).cast(pl.Int32) for c in ("all_lo", "all_hi", "pos_lo", "pos_hi")])
    )
    pos_index = ev.filter(pl.col("is_click") == 1)["ev"].to_numpy().astype(np.int32)
    return ev.drop("ev", "clicks_before"), pos_index, ptr


def history_index(lo, hi, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices of the last n events in [lo, hi), right-aligned: [B, n] index (padding -> 0) and [B, n] mask."""
    lo = torch.as_tensor(np.asarray(lo) if isinstance(lo, np.ndarray) else lo).long()
    hi = torch.as_tensor(np.asarray(hi) if isinstance(hi, np.ndarray) else hi).long()
    idx = hi.unsqueeze(1) - n + torch.arange(n, device=hi.device)
    mask = idx >= lo.unsqueeze(1)
    return torch.where(mask, idx, torch.zeros_like(idx)), mask


def build_sequences(processed_dir: Path, feature_set: str = "F1") -> dict:
    """Write <tensors>/seq_events.npz and <split>_seq.npy (all_lo, all_hi, pos_lo, pos_hi) aligned with <split>_meta.

    Items are encoded with the feature set's encoder, so a history video / author / tag shares its index (and the
    model its embedding row) with the same value as a target. Events cover every split: a test sample's history
    includes the valid period and earlier test days, exactly like the rolling features.
    """
    t0 = time.time()
    processed_dir = Path(processed_dir)
    out = tensor_dir(processed_dir, feature_set)
    enc = load_encoder(processed_dir, feature_set)
    log = pl.read_parquet(processed_dir / "log.parquet",
                          columns=["row_id", "user_id", "video_id", "time_ms", "is_click", "long_view", "is_like"])
    events, pos_index, ptr = sequence_index(log)
    del log
    video = pl.read_parquet(processed_dir / "video.parquet", columns=["video_id", "author_id", "tag_first"])
    items = events.select("video_id").join(video, on="video_id", how="left", maintain_order="left")
    del video

    def enc_col(field: str, values: np.ndarray) -> np.ndarray:
        return _lookup(np.asarray(enc["vocab"][field], dtype=values.dtype), values)

    arrays = {
        "row_id": events["row_id"].to_numpy(), "user": events["user_id"].to_numpy(), "time_ms": events["time_ms"].to_numpy(),
        "vid": enc_col("video_id", items["video_id"].to_numpy()),
        "aid": enc_col("author_id", items["author_id"].fill_null(0).to_numpy()),
        "tag": enc_col("tag_first", items["tag_first"].cast(pl.Float32).fill_null(-1).to_numpy()),
        "fb": events["fb"].to_numpy(), "pos_index": pos_index,
    }
    np.savez(out / "seq_events.npz", **arrays)
    stats = {"events": int(events.height), "positive": int(pos_index.size)}
    for split in ("train", "valid", "test", "random"):
        meta = pl.read_parquet(out / f"{split}_meta.parquet", columns=["row_id"])
        p = meta.join(ptr, on="row_id", how="left", maintain_order="left").drop("row_id").to_numpy().astype(np.int32)
        np.save(out / f"{split}_seq.npy", p)
        stats[split] = int(meta.height)
    print(f"sequences {feature_set}: {events.height} events, {pos_index.size} positive in {time.time() - t0:.0f}s",
          file=sys.stderr, flush=True)
    return stats


def load_sequences(processed_dir: Path, feature_set: str = "F1") -> dict[str, np.ndarray]:
    with np.load(tensor_dir(processed_dir, feature_set) / "seq_events.npz") as z:
        return {k: z[k] for k in z.files}
