"""Feature matrix -> model tensors for the deep models (Day 2+), cached per feature set.

Same columns as the LightGBM feature set, encoded differently (docs/DEEP_CTR.zh-CN.md §2):
  categorical fields + id fields -> int32 indices into per-field vocabularies built on train (0 = unseen / missing)
  numeric columns -> log1p for count-like columns, standardised with train mean/std, NaN -> 0 plus an indicator column
Layout on disk: <processed>/tensors/<feature_set>/<split>_{cat,dense,y}.npy + <split>_meta.parquet + encoder.json.
The train split is written in a fixed shuffled row order so ChunkStream can read contiguous memmap chunks.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from kurec.features import FEATURE_SETS, LABELS_EVAL, load_split
from kurec.split import SPLIT_CODES

ID_FIELDS = ["user_id", "author_id", "video_id"]
ID_MIN_COUNT = {"user_id": 1, "author_id": 2, "video_id": 2}  # ids seen once in train get no embedding (§1)
EXTRA_CATEGORICAL = ["hour"]  # numeric for LightGBM, a field for the deep models
COUNT_LIKE = re.compile(r"^(video|author|user|utab|ua|utag|uv)_(n|click|lv)_|^(follow_user_num|fans_user_num|friend_user_num|"
                        r"register_days|duration_ms|user_gap_s|video_age_days)$")


def _vocab(values: np.ndarray, min_count: int = 1) -> np.ndarray:
    values = values[~np.isnan(values)] if values.dtype.kind == "f" else values
    uniq, counts = np.unique(values, return_counts=True)
    return uniq[counts >= min_count]


def _lookup(vocab: np.ndarray, values: np.ndarray) -> np.ndarray:
    """1-based index into the sorted vocab, 0 for values not in it (NaN included)."""
    out = np.zeros(values.shape[0], dtype=np.int32)
    if vocab.size == 0:
        return out
    pos = np.searchsorted(vocab, values).clip(0, vocab.size - 1)
    hit = vocab[pos] == values
    out[hit] = pos[hit] + 1
    return out


def fit_encoder(X: np.ndarray, names: list[str], categorical: list[str], ids: dict[str, np.ndarray],
                id_min_count: dict[str, int] | None = None) -> dict:
    min_count = {**ID_MIN_COUNT, **(id_min_count or {})}
    col = {c: i for i, c in enumerate(names)}
    cats = [c for c in categorical if c in col]
    vocab = {c: _vocab(X[:, col[c]]).tolist() for c in cats}
    vocab.update({k: _vocab(np.asarray(ids[k]), min_count[k]).tolist() for k in ID_FIELDS})
    dense, log1p, mean, std, nan_cols = [], [], [], [], []
    for c in names:
        if c in cats:
            continue
        v = X[:, col[c]].astype(np.float64)
        lg = bool(COUNT_LIKE.match(c))
        if lg:
            v = np.log1p(np.maximum(v, 0))
        s = float(np.nanstd(v)) if np.isfinite(v).any() else 0.0
        dense.append(c)
        log1p.append(lg)
        mean.append(float(np.nanmean(v)) if np.isfinite(v).any() else 0.0)
        std.append(s if s > 0 else 1.0)
        if np.isnan(v).any():
            nan_cols.append(c)
    return {
        "cat_fields": cats + ID_FIELDS,
        "cardinalities": [len(vocab[c]) + 1 for c in cats + ID_FIELDS],
        "vocab": vocab,
        "numeric": dense,
        "dense": dense + [f"{c}__isnan" for c in nan_cols],
        "log1p": log1p, "mean": mean, "std": std, "nan_cols": nan_cols,
    }


def encode(enc: dict, X: np.ndarray, names: list[str], ids: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    col = {c: i for i, c in enumerate(names)}
    n = X.shape[0]
    cat = np.empty((n, len(enc["cat_fields"])), dtype=np.int32)
    for j, c in enumerate(enc["cat_fields"]):
        values = np.asarray(ids[c]) if c in ID_FIELDS else X[:, col[c]]
        cat[:, j] = _lookup(np.asarray(enc["vocab"][c], dtype=values.dtype), values)
    dense = np.empty((n, len(enc["dense"])), dtype=np.float32)
    for j, c in enumerate(enc["numeric"]):
        v = X[:, col[c]].astype(np.float64)
        if enc["log1p"][j]:
            v = np.log1p(np.maximum(v, 0))
        v = (v - enc["mean"][j]) / enc["std"][j]
        dense[:, j] = np.nan_to_num(v, nan=0.0)
    for k, c in enumerate(enc["nan_cols"]):
        dense[:, len(enc["numeric"]) + k] = np.isnan(X[:, col[c]])
    return cat, dense


def tensor_dir(processed_dir: Path, feature_set: str) -> Path:
    return Path(processed_dir) / "tensors" / feature_set


def _ids(processed_dir: Path, meta: pl.DataFrame) -> dict[str, np.ndarray]:
    video = pl.read_parquet(Path(processed_dir) / "video.parquet", columns=["video_id", "author_id"])
    author = meta.select("video_id").join(video, on="video_id", how="left")["author_id"]
    return {"user_id": meta["user_id"].to_numpy(), "author_id": author.fill_null(0).to_numpy(), "video_id": meta["video_id"].to_numpy()}


def build_tensors(processed_dir: Path, feature_set: str = "F1", seed: int = 0) -> dict:
    """Fit the encoder on train, write every split. Peak memory = one split's float32 matrix + its encoded copy."""
    names, categorical = FEATURE_SETS[feature_set]
    categorical = [*categorical, *EXTRA_CATEGORICAL]
    out = tensor_dir(processed_dir, feature_set)
    out.mkdir(parents=True, exist_ok=True)
    enc, stats = None, {}
    for split in ("train", "valid", "test", "random"):
        t0 = time.time()
        X, meta = load_split(processed_dir, [SPLIT_CODES[split]], names)
        ids = _ids(processed_dir, meta)
        if enc is None:
            enc = fit_encoder(X, names, categorical, ids)
        cat, dense = encode(enc, X, names, ids)
        del X
        y = meta.select(LABELS_EVAL).to_numpy().astype(np.int8)
        if split == "train":
            perm = np.random.default_rng(seed).permutation(meta.height)
            cat, dense, y, meta = cat[perm], dense[perm], y[perm], meta[perm]
        np.save(out / f"{split}_cat.npy", cat)
        np.save(out / f"{split}_dense.npy", dense)
        np.save(out / f"{split}_y.npy", y)
        meta.write_parquet(out / f"{split}_meta.parquet")
        stats[split] = {"rows": int(meta.height), "seconds": round(time.time() - t0, 1)}
        print(f"tensors {feature_set}/{split}: {meta.height} rows in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        del cat, dense, y, meta
    (out / "encoder.json").write_text(json.dumps(enc))
    return {"encoder": enc, "splits": stats, "dir": str(out)}


def load_encoder(processed_dir: Path, feature_set: str) -> dict:
    return json.loads((tensor_dir(processed_dir, feature_set) / "encoder.json").read_text())


def load_tensors(processed_dir: Path, feature_set: str, split: str, mmap: bool = True) -> dict:
    d = tensor_dir(processed_dir, feature_set)
    mode = "r" if mmap else None
    return {
        "cat": np.load(d / f"{split}_cat.npy", mmap_mode=mode),
        "dense": np.load(d / f"{split}_dense.npy", mmap_mode=mode),
        "y": np.load(d / f"{split}_y.npy", mmap_mode=mode),
        "meta": pl.read_parquet(d / f"{split}_meta.parquet"),
    }


class ChunkStream:
    """Mini-batches over (memmapped) row-aligned arrays: chunks in random order, rows shuffled inside each chunk.

    Only one chunk is materialised at a time, so the same loop works when the split does not fit in memory.
    `extra` arrays (e.g. the sequence pointers of kurec.seq) are row-aligned with cat and yielded after y.
    `weight` (per-row loss weights, e.g. IPS) is yielded last when given; `has_weight` tells the training loop.
    `groups` (e.g. request ids): rows are shuffled by whole groups inside a chunk, so a group's rows are contiguous
    in the batches; the group ids are yielded after extra (before weight) and `has_groups` is set. Use one chunk
    (chunk_rows >= n) when a group's rows are spread over the file.
    """

    def __init__(self, cat, dense, y, batch_size: int, chunk_rows: int = 1 << 20, seed: int = 0, cat_cols=None, extra=(),
                 weight=None, groups=None):
        self.cat, self.dense, self.y = cat, dense, y
        self.has_weight, self.has_groups = weight is not None, groups is not None
        self.extra = list(extra) + ([groups] if self.has_groups else []) + ([weight] if self.has_weight else [])
        self.batch_size, self.chunk_rows, self.seed = batch_size, chunk_rows, seed
        self.cat_cols = None if cat_cols is None else np.asarray(cat_cols)
        self.n = cat.shape[0]
        starts = range(0, self.n, chunk_rows)
        self.steps_per_epoch = sum(-(-min(chunk_rows, self.n - s) // batch_size) for s in starts)

    def epoch(self, e: int):
        rng = np.random.default_rng((self.seed, e))
        starts = np.arange(0, self.n, self.chunk_rows)
        for s in rng.permutation(starts):
            sl = slice(int(s), int(min(s + self.chunk_rows, self.n)))
            # np.array copies: one sequential read per chunk. A memmap view here turns the shuffled gather below into
            # random page faults, which on an HDD is ~50x slower than the GPU step.
            cat = np.array(self.cat[sl])
            if self.cat_cols is not None:
                cat = cat[:, self.cat_cols]
            dense, y = np.array(self.dense[sl]), np.array(self.y[sl])
            extra = [np.array(a[sl]) for a in self.extra]
            if self.has_groups:  # random order of groups, rows of a group together
                g = extra[len(self.extra) - 1 - int(self.has_weight)]
                _, inv = np.unique(g, return_inverse=True)
                perm = np.argsort(rng.permutation(inv.max() + 1)[inv], kind="stable")
            else:
                perm = rng.permutation(cat.shape[0])
            for b in range(0, perm.size, self.batch_size):
                idx = perm[b:b + self.batch_size]
                yield cat[idx], dense[idx], y[idx], *[a[idx] for a in extra]
