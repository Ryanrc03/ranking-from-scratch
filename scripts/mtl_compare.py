"""Paired GAUC of multi-task runs against the single-task run of each label, predictions computed once per run.

Usage: python scripts/mtl_compare.py <set> <single_click> <single_lv> <single_like> <single_follow> <mtl_run> [more mtl runs]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

from kurec.compare import predictions
from kurec.metrics import gauc_diff_bootstrap
from scripts.compare_runs import resolve

LABELS = ["is_click", "long_view", "is_like", "is_follow"]

if __name__ == "__main__":
    set_name, singles, mtls = sys.argv[1], [resolve(r) for r in sys.argv[2:6]], [resolve(r) for r in sys.argv[6:]]
    single_p = {lab: predictions(run, set_name).select("row_id", p_single="p") for lab, run in zip(LABELS, singles)}
    for run in mtls:
        df = predictions(run, set_name)
        for lab in LABELS:
            j = df.join(single_p[lab], on="row_id")
            d, lo, hi = gauc_diff_bootstrap(j[lab].to_numpy(), j[f"p_{lab}"].to_numpy(), j["p_single"].to_numpy(), j["user_id"].to_numpy(), n_boot=500)
            print(f"[{set_name}] {run.name} - single {lab}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
