"""Fixed evaluation protocol (PLAN §4): time split by `date`; random-exposure rows are their own split."""
from __future__ import annotations

import polars as pl

TRAIN_END = 20220421
VALID_END = 20220428
SPLIT_CODES = {"train": 0, "valid": 1, "test": 2, "random": 3}
SPLIT_NAMES = {v: k for k, v in SPLIT_CODES.items()}


def split_expr(date: str = "date", is_rand: str = "is_rand") -> pl.Expr:
    return (
        pl.when(pl.col(is_rand) == 1).then(pl.lit(SPLIT_CODES["random"]))
        .when(pl.col(date) <= TRAIN_END).then(pl.lit(SPLIT_CODES["train"]))
        .when(pl.col(date) <= VALID_END).then(pl.lit(SPLIT_CODES["valid"]))
        .otherwise(pl.lit(SPLIT_CODES["test"]))
        .cast(pl.UInt8)
        .alias("split")
    )
