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


def retrieval_index(ev_user, ev_key, ev_time, s_user, s_key, s_time) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Search-based history (SIM-hard, Pi et al. 2020): for each sample, the user's events that share the sample's key
    (e.g. the target's author) and are strictly earlier in time.

    Returns perm (event positions ordered by user, key, time, position) and per-sample [lo, hi) into perm (int32);
    no matching history gives lo = hi. Events of the sample's own request (same time) are excluded.
    """
    ev_user, ev_key, ev_time = (np.asarray(a).astype(np.int64) for a in (ev_user, ev_key, ev_time))
    s_user, s_key, s_time = (np.asarray(a).astype(np.int64) for a in (s_user, s_key, s_time))
    kspan = int(max(ev_key.max(initial=0), s_key.max(initial=0))) + 1
    if (int(max(ev_user.max(initial=0), s_user.max(initial=0))) + 1) * kspan >= 2 ** 62:
        raise ValueError("user x key does not fit an int64 composite")
    perm = np.lexsort((np.arange(ev_user.size), ev_time, ev_key, ev_user)).astype(np.int64)
    pair = ev_user[perm] * kspan + ev_key[perm]  # non-decreasing
    groups, group_of = np.unique(pair, return_inverse=True)
    times = np.unique(np.concatenate([ev_time, s_time]))
    tspan = times.size + 1
    if groups.size * tspan >= 2 ** 62:
        raise ValueError("groups x times does not fit an int64 composite")
    composite = group_of.astype(np.int64) * tspan + np.searchsorted(times, ev_time[perm])  # sorted: (group, time)
    s_pair = s_user * kspan + s_key
    g = np.searchsorted(groups, s_pair)
    found = (g < groups.size) & (groups[np.minimum(g, groups.size - 1)] == s_pair)
    lo = np.searchsorted(composite, g * tspan, side="left")
    hi = np.searchsorted(composite, g * tspan + np.searchsorted(times, s_time), side="left")  # time strictly earlier
    lo, hi = np.where(found, lo, 0), np.where(found, hi, 0)
    return perm.astype(np.int32), lo.astype(np.int32), hi.astype(np.int32)


RETRIEVAL_KEYS = {"author": ("aid", "author_id"), "tag": ("tag", "tag_first")}  # stream: (event array, cat field)


def build_retrieval(processed_dir: Path, feature_set: str = "F1") -> dict:
    """Write <tensors>/ret_events.npz (perm_<stream>) and <split>_ret.npy = [author_lo, author_hi, tag_lo, tag_hi],
    row-aligned with the tensors, for the search-based streams of kurec.models.rank."""
    t0 = time.time()
    processed_dir = Path(processed_dir)
    out = tensor_dir(processed_dir, feature_set)
    enc = load_encoder(processed_dir, feature_set)
    ev = load_sequences(processed_dir, feature_set)
    times = pl.read_parquet(processed_dir / "log.parquet", columns=["row_id", "time_ms"])
    splits = ("train", "valid", "test", "random")
    samples = {}
    for split in splits:
        meta = pl.read_parquet(out / f"{split}_meta.parquet", columns=["row_id", "user_id"])
        t = meta.join(times, on="row_id", how="left", maintain_order="left")["time_ms"].to_numpy()
        cat = np.load(out / f"{split}_cat.npy", mmap_mode="r")
        samples[split] = (meta["user_id"].to_numpy(), t, {s: np.asarray(cat[:, enc["cat_fields"].index(f)]) for s, (_, f) in RETRIEVAL_KEYS.items()})
    perms, ptrs = {}, {split: [] for split in splits}
    for stream, (arr, _) in RETRIEVAL_KEYS.items():
        s_user = np.concatenate([samples[s][0] for s in splits])
        s_time = np.concatenate([samples[s][1] for s in splits])
        s_key = np.concatenate([samples[s][2][stream] for s in splits])
        perm, lo, hi = retrieval_index(ev["user"], ev[arr], ev["time_ms"], s_user, s_key, s_time)
        perms[f"perm_{stream}"] = perm
        at = 0
        for split in splits:
            n = samples[split][0].size
            ptrs[split] += [lo[at:at + n], hi[at:at + n]]
            at += n
    np.savez(out / "ret_events.npz", **perms)
    for split in splits:
        np.save(out / f"{split}_ret.npy", np.stack(ptrs[split], axis=1).astype(np.int32))
    print(f"retrieval {feature_set}: {', '.join(RETRIEVAL_KEYS)} in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return {split: int(samples[split][0].size) for split in splits}


def load_retrieval(processed_dir: Path, feature_set: str = "F1") -> dict[str, np.ndarray]:
    with np.load(tensor_dir(processed_dir, feature_set) / "ret_events.npz") as z:
        return {k: z[k] for k in z.files}
