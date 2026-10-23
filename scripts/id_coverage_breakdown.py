"""GAUC of two runs on rows whose video_id is in / not in the train vocabulary (random and test-tab1).

Usage: python scripts/id_coverage_breakdown.py <run_without_vid> <run_with_vid>
Answers DEEP_CTR §5.2: does the video_id embedding help only where it can be looked up?
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import numpy as np

from kurec.config import PROCESSED_DIR
from kurec.metrics import gauc, gauc_diff_bootstrap
from kurec.tensors import load_encoder, load_tensors
from kurec.train import EVAL_SETS, load_predictor
from scripts.compare_runs import resolve

if __name__ == "__main__":
    a, b = resolve(sys.argv[1]), resolve(sys.argv[2])
    enc = load_encoder(PROCESSED_DIR, "F1")
    vcol = enc["cat_fields"].index("video_id")
    for set_name in ("random", "test_tab1"):
        splits, tab = EVAL_SETS[set_name]
        t = load_tensors(PROCESSED_DIR, "F1", set_name.split("_")[0])
        keep = np.ones(t["meta"].height, bool) if tab is None else (t["meta"]["tab"] == tab).to_numpy()
        seen = np.asarray(t["cat"][:, vcol])[keep] > 0
        pa, meta = load_predictor(a)(splits, tab)
        pb, meta_b = load_predictor(b)(splits, tab)
        assert meta["row_id"].equals(meta_b["row_id"])
        g = meta["user_id"].to_numpy()
        for lab in ("is_click", "long_view"):
            y = meta[lab].to_numpy()
            for name, m in (("vid seen", seen), ("vid OOV", ~seen), ("all", np.ones_like(seen))):
                d, lo, hi = gauc_diff_bootstrap(y[m], pb[m], pa[m], g[m], n_boot=300)
                print(f"{set_name:9s} {lab:9s} {name:8s} rows={m.mean():.3f} gauc a={gauc(y[m], pa[m], g[m]):.4f} "
                      f"b={gauc(y[m], pb[m], g[m]):.4f} b-a={d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
