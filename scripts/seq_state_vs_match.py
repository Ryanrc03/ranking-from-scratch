"""Where does a sequence model's gain come from: the user's state over time, or matching the target to interests?

GAUC grouped by user rewards both (a user's exposures span four weeks). GAUC grouped by request (user, time_ms; the
9-20 videos shown together) holds the user's state fixed, so only item-vs-interest ranking counts. Also prints the
GAUC of two hand-made scalars from the last n exposures: the user's recent click rate (pure state) and the share of
recent exposures carrying the target's tag (pure matching). DIN_SEQ §7.

Usage: python scripts/seq_state_vs_match.py <run_a> <run_b>   (b - a, test tab 1; scalars also on random)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import numpy as np
import polars as pl

from kurec.compare import predictions
from kurec.config import PROCESSED_DIR
from kurec.metrics import gauc, gauc_diff_bootstrap
from kurec.seq import history_index, load_sequences
from kurec.tensors import load_encoder, load_tensors, tensor_dir
from scripts.compare_runs import resolve


def recent_scalars(split: str, tab, n: int = 10, chunk: int = 1 << 18) -> pl.DataFrame:
    """row_id -> recent click rate and target-tag share over the last n exposures (all stream)."""
    t = load_tensors(PROCESSED_DIR, "F1", split)
    keep = np.ones(t["meta"].height, bool) if tab is None else (t["meta"]["tab"] == tab).to_numpy()
    tcol = load_encoder(PROCESSED_DIR, "F1")["cat_fields"].index("tag_first")
    target = np.asarray(t["cat"][:, tcol])[keep]
    ptr = np.load(tensor_dir(PROCESSED_DIR, "F1") / f"{split}_seq.npy")[keep]
    ev = load_sequences(PROCESSED_DIR)
    clicked = (ev["fb"] % 2 == 0)
    ctr = np.empty(target.size, np.float32)
    share = np.empty(target.size, np.float32)
    for a in range(0, target.size, chunk):
        idx, mask = history_index(ptr[a:a + chunk, 0], ptr[a:a + chunk, 1], n)
        idx, mask = idx.numpy(), mask.numpy()
        cnt = np.maximum(mask.sum(1), 1)
        ctr[a:a + chunk] = (clicked[idx] & mask).sum(1) / cnt
        share[a:a + chunk] = ((ev["tag"][idx] == target[a:a + chunk, None]) & mask).sum(1) / cnt
    return pl.DataFrame({"row_id": t["meta"]["row_id"].filter(pl.Series(keep)), "recent_ctr": ctr, "tag_share": share})


if __name__ == "__main__":
    a, b = resolve(sys.argv[1]), resolve(sys.argv[2])
    times = pl.read_parquet(PROCESSED_DIR / "log.parquet", columns=["row_id", "time_ms"])
    df = (predictions(a, "test_tab1").join(predictions(b, "test_tab1").select("row_id", p_b="p"), on="row_id")
          .join(times, on="row_id", how="left"))
    request = df.select(pl.struct("user_id", "time_ms").hash()).to_series().to_numpy()
    sizes = df.group_by("user_id", "time_ms").len()["len"]
    print(f"test_tab1: {df.height} rows, {sizes.len()} requests, median {sizes.median():.0f} rows/request")
    for lab in ("is_click", "long_view"):
        y = df[lab].to_numpy()
        for name, g in (("by user", df["user_id"].to_numpy()), ("by request", request)):
            d, lo, hi = gauc_diff_bootstrap(y, df["p_b"].to_numpy(), df["p"].to_numpy(), g, n_boot=300)
            print(f"{lab:9s} {name:10s} gauc a={gauc(y, df['p'].to_numpy(), g):.4f} b={gauc(y, df['p_b'].to_numpy(), g):.4f} "
                  f"b-a={d:+.4f} [{lo:+.4f}, {hi:+.4f}]  (bootstrap over {'users' if name == 'by user' else 'requests'})", flush=True)
    for set_name, split, tab in (("test_tab1", "test", 1), ("random", "random", None)):
        sc = recent_scalars(split, tab)
        meta = load_tensors(PROCESSED_DIR, "F1", split)["meta"].select("row_id", "user_id", "is_click", "long_view")
        s = meta.join(sc, on="row_id").join(times, on="row_id", how="left")
        req = s.select(pl.struct("user_id", "time_ms").hash()).to_series().to_numpy()
        for col in ("recent_ctr", "tag_share"):
            for lab in ("is_click", "long_view"):
                y, x = s[lab].to_numpy(), s[col].to_numpy()
                by_req = gauc(y, x, req) if set_name == "test_tab1" else float("nan")
                print(f"{set_name:9s} scalar {col:10s} {lab:9s} gauc by user={gauc(y, x, s['user_id'].to_numpy()):.4f} by request={by_req:.4f}", flush=True)
