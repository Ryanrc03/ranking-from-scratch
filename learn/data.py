"""Inputs for the learning track: the cached F1 tensors of kurec (same split, same 84 features), plus extra targets.

load(split, tasks) -> Split(cat, dense, Y, meta). cat = categorical field indices [n, F], dense = standardised numeric
columns [n, 61], Y = float targets [n, T], one column per task. The id fields (user / author / video id) are dropped
unless ids=True: the F1 reference runs (#5-#10) do not use them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from kurec.config import PROCESSED_DIR
from kurec.features import LABELS_EVAL
from kurec.tensors import ID_FIELDS, load_encoder, load_tensors

FEATURE_SET = "F1"


def log_columns(meta: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Raw log columns (e.g. play_time_ms, duration_ms, is_comment) row-aligned with meta, joined on row_id."""
    log = pl.read_parquet(PROCESSED_DIR / "log.parquet", columns=["row_id", *cols])
    return meta.select("row_id").join(log, on="row_id", how="left", maintain_order="left").drop("row_id")


# Targets that are not one of the four cached labels: name -> function(meta) -> float array in [0, 1].
# BCE-with-logits accepts soft targets, so a regression target squashed into [0, 1] trains with the same loop.
# E1.4 (排序04) adds "play_time" here: y = t / (1 + t), and exp(logit) is then the predicted play time t.
TARGETS: dict = {}


@dataclass
class Split:
    cat: np.ndarray
    dense: np.ndarray
    Y: np.ndarray
    meta: pl.DataFrame


def fields(ids: bool = False) -> tuple[list[int], list[str], list[int]]:
    """(column indices into the cached cat matrix, field names, cardinalities) of the fields a model sees."""
    enc = load_encoder(PROCESSED_DIR, FEATURE_SET)
    keep = [j for j, f in enumerate(enc["cat_fields"]) if ids or f not in ID_FIELDS]
    return keep, [enc["cat_fields"][j] for j in keep], [enc["cardinalities"][j] for j in keep]


def n_dense() -> int:
    return len(load_encoder(PROCESSED_DIR, FEATURE_SET)["dense"])


def targets(y: np.ndarray, meta: pl.DataFrame, tasks: list[str]) -> np.ndarray:
    out = np.empty((meta.height, len(tasks)), dtype=np.float32)
    for k, t in enumerate(tasks):
        out[:, k] = y[:, LABELS_EVAL.index(t)] if t in LABELS_EVAL else TARGETS[t](meta)
    return out


def load(split: str, tasks: list[str], ids: bool = False, tab: int | None = None) -> Split:
    """One split in memory. tab=1 keeps only tab-1 rows (the biased test set, PLAN §4)."""
    t = load_tensors(PROCESSED_DIR, FEATURE_SET, split, mmap=False)  # one sequential read; D: is an HDD
    meta, cat, dense, y = t["meta"], t["cat"], t["dense"], t["y"]
    if tab is not None:
        keep = (meta["tab"] == tab).to_numpy()
        meta, cat, dense, y = meta.filter(pl.Series(keep)), cat[keep], dense[keep], y[keep]
    cols, _, _ = fields(ids)
    return Split(np.ascontiguousarray(cat[:, cols]), dense, targets(y, meta, tasks), meta)
