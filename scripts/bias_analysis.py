"""Day 5 bias decomposition (DEBIAS §2):

1. Item pool vs selection: GAUC / calibration on test tab 1, on the test-tab-1 rows whose video is in the random pool,
   and on random. If the drop survives on the same videos, it comes from *which user* gets the video (selection),
   not from the random pool being different videos.
2. Day 2 hypothesis: paired gain of run b over run a on random, bucketed by video age and by the video's prior
   exposure count (strictly before the row), quartiles of the random set.

Usage: python scripts/bias_analysis.py [--part1] <lgbm_run> <run> [more runs...]   (first run is the baseline a of part 2)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import numpy as np
import polars as pl

from kurec.compare import predictions
from kurec.config import PROCESSED_DIR
from kurec.features import load_split
from kurec.metrics import calibration_ratio, gauc_bootstrap, gauc_diff_bootstrap, per_group_auc
from kurec.split import SPLIT_CODES
from scripts.compare_runs import resolve

if __name__ == "__main__":
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    runs = [resolve(r) for r in sys.argv[1:] if not r.startswith("--")]
    log = pl.read_parquet(PROCESSED_DIR / "log.parquet", columns=["row_id", "video_id", "split"])
    pool = log.filter(pl.col("split") == SPLIT_CODES["random"])["video_id"].unique()
    vid = log.select("row_id", "video_id")
    preds = {}
    for run in runs:
        for set_name in ("test_tab1", "random"):
            df = predictions(run, set_name).join(vid, on="row_id", how="left").with_columns(in_pool=pl.col("video_id").is_in(pool.implode()))
            preds[(run.name, set_name)] = df
    t = preds[(runs[0].name, "test_tab1")]
    print(f"test tab1 rows with a random-pool video: {t['in_pool'].mean():.4f} ({t['in_pool'].sum()} rows, "
          f"{t.filter('in_pool')['video_id'].n_unique()} videos); click rate {t.filter('in_pool')['is_click'].mean():.3f} vs all {t['is_click'].mean():.3f}")
    print("\n1) item pool vs selection")
    for run in runs:
        for lab in ("is_click", "long_view"):
            cells = []
            for name, df in (("tab1 all", preds[(run.name, "test_tab1")]), ("tab1 pool videos", preds[(run.name, "test_tab1")].filter("in_pool")),
                             ("random", preds[(run.name, "random")])):
                col = f"p_{lab}" if f"p_{lab}" in df.columns else "p"
                y, p = df[lab].to_numpy(), df[col].to_numpy()
                pt, lo, hi = gauc_bootstrap(y, p, df["user_id"].to_numpy(), n_boot=500)
                cells.append(f"{name}: gauc={pt:.4f} [{lo:.4f}, {hi:.4f}] calib={calibration_ratio(y, p):.2f} rate={y.mean():.3f} "
                             f"users={int(per_group_auc(y, p, df['user_id'].to_numpy())[1].size)}")
            print(f"{run.name[:60]:60s} {lab:9s} | " + " | ".join(cells), flush=True)

    if "--part1" in flags:
        sys.exit(0)
    print("\n2) paired gain on random by video age / prior exposures (baseline = first run)")
    X, meta = load_split(PROCESSED_DIR, [SPLIT_CODES["random"]], ["video_age_days", "video_n_all"])
    feats = pl.DataFrame({"row_id": meta["row_id"], "age": X[:, 0], "n_all": X[:, 1]})
    base = preds[(runs[0].name, "random")].join(feats, on="row_id")
    for col in ("age", "n_all"):
        q = np.nanquantile(base[col].to_numpy(), [0.25, 0.5, 0.75])
        print(f"{col} quartile edges: {np.round(q, 1).tolist()}")
        bucket = np.searchsorted(q, base[col].fill_nan(None).fill_null(-1).to_numpy(), side="right")
        for run in runs[1:]:
            other = preds[(run.name, "random")].select("row_id", p_b=pl.col("p_is_click") if "p_is_click" in preds[(run.name, "random")].columns else pl.col("p"))
            j = base.with_columns(bucket=pl.Series(bucket)).join(other, on="row_id")
            for b in range(4):
                s = j.filter(pl.col("bucket") == b)
                d, lo, hi = gauc_diff_bootstrap(s["is_click"].to_numpy(), s["p_b"].to_numpy(), s["p"].to_numpy(), s["user_id"].to_numpy(), n_boot=300)
                print(f"  {col:5s} Q{b + 1} rows={s.height:5d} ctr={s['is_click'].mean():.3f}  {run.name[16:]:40s} - base: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
