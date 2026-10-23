"""Paired GAUC gain of run b over run a, split by (1) user activity quartile (train exposures per user) and
(2) the share of the user's last 50 exposures that carry the target's tag (row level). DIN_SEQ §4 (f).

Usage: python scripts/seq_bucket_breakdown.py <run_a> <run_b> [set=random|test_tab1 ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import numpy as np
import polars as pl

from kurec.compare import predictions
from kurec.config import PROCESSED_DIR
from kurec.metrics import gauc_diff_bootstrap
from kurec.seq import history_index, load_sequences
from kurec.split import SPLIT_CODES
from kurec.tensors import load_encoder, load_tensors, tensor_dir
from scripts.compare_runs import resolve


def tag_share(split: str, tab, n: int = 50, chunk: int = 1 << 18) -> pl.DataFrame:
    """row_id -> share of the last n exposures (all stream) whose tag equals the target's tag."""
    t = load_tensors(PROCESSED_DIR, "F1", split)
    keep = np.ones(t["meta"].height, bool) if tab is None else (t["meta"]["tab"] == tab).to_numpy()
    tcol = load_encoder(PROCESSED_DIR, "F1")["cat_fields"].index("tag_first")
    target = np.asarray(t["cat"][:, tcol])[keep]
    ptr = np.load(tensor_dir(PROCESSED_DIR, "F1") / f"{split}_seq.npy")[keep]
    tags = load_sequences(PROCESSED_DIR)["tag"]
    share = np.empty(target.size, dtype=np.float32)
    for a in range(0, target.size, chunk):
        idx, mask = history_index(ptr[a:a + chunk, 0], ptr[a:a + chunk, 1], n)
        idx, mask = idx.numpy(), mask.numpy()
        share[a:a + chunk] = ((tags[idx] == target[a:a + chunk, None]) & mask).sum(1) / np.maximum(mask.sum(1), 1)
    return pl.DataFrame({"row_id": t["meta"]["row_id"].filter(pl.Series(keep)), "tag_share": share})


if __name__ == "__main__":
    a, b = resolve(sys.argv[1]), resolve(sys.argv[2])
    sets = sys.argv[3:] or ["random", "test_tab1"]
    log = pl.read_parquet(PROCESSED_DIR / "log.parquet", columns=["user_id", "split"])
    activity = log.filter(pl.col("split") == SPLIT_CODES["train"]).group_by("user_id").len("n_train")
    q = np.quantile(activity["n_train"].to_numpy(), [0.25, 0.5, 0.75])
    print(f"user activity quartile edges (train exposures): {q.astype(int).tolist()}")
    activity = activity.with_columns(act=pl.col("n_train").cut(q.tolist(), labels=["Q1 low", "Q2", "Q3", "Q4 high"]))
    for set_name in sets:
        pa = predictions(a, set_name)
        pb = predictions(b, set_name).select("row_id", p_b="p")
        df = pa.join(pb, on="row_id").join(activity.select("user_id", "act"), on="user_id", how="left")
        df = df.join(tag_share(set_name.split("_")[0], 1 if set_name == "test_tab1" else None), on="row_id")
        df = df.with_columns(
            tag_bucket=pl.when(pl.col("tag_share") == 0).then(pl.lit("share=0"))
            .when(pl.col("tag_share") < 0.1).then(pl.lit("0<share<0.1")).otherwise(pl.lit("share>=0.1")),
            act=pl.col("act").cast(pl.Utf8).fill_null("no train rows"),
        )
        for lab in ("is_click", "long_view"):
            for col, levels in (("act", ["Q1 low", "Q2", "Q3", "Q4 high", "no train rows"]), ("tag_bucket", ["share=0", "0<share<0.1", "share>=0.1"])):
                for level in levels:
                    s = df.filter(pl.col(col) == level)
                    if s.height == 0:
                        continue
                    d, lo, hi = gauc_diff_bootstrap(s[lab].to_numpy(), s["p_b"].to_numpy(), s["p"].to_numpy(), s["user_id"].to_numpy(), n_boot=300)
                    print(f"{set_name:9s} {lab:9s} {col:10s} {level:14s} rows={s.height / df.height:.3f} "
                          f"ctr={s[lab].mean():.3f} b-a={d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
