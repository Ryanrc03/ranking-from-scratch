"""Every finished run: click / long_view GAUC on test tab 1 (biased) vs random (unbiased), and whether the two sets
rank the models the same way (Spearman / Kendall over runs). DEBIAS §2.

Usage: python scripts/bias_scatter.py [out.json]
Single-task runs are scored on their own label only (a like model's click GAUC is not a click model); multi-task runs
on each head. Writes the points for docs/figures/day5_bias.html when an output path is given.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

from scipy.stats import kendalltau, spearmanr

from kurec.config import RUNS_DIR


def own_labels(config: dict) -> list[str]:
    return config.get("labels", [config["label"]]) if config["model"]["type"] == "mtl" else [config["label"]]


if __name__ == "__main__":
    points = []
    for i, d in enumerate(sorted(p for p in RUNS_DIR.iterdir() if (p / "metrics.json").exists()), start=1):
        m = json.loads((d / "metrics.json").read_text())
        config = json.loads((d / "config.json").read_text())
        for lab in own_labels(config):
            if lab not in ("is_click", "long_view"):
                continue
            r = m["results"]
            points.append({"run": d.name, "n": i, "stage": config.get("stage", "Day 1"), "label": lab, "feature_set": m["feature_set"],
                           "model": config["model"]["type"], "tab1": r["test_tab1"][lab]["gauc"], "random": r["random"][lab]["gauc"],
                           "random_lo": r["random"][lab].get("gauc_lo"), "random_hi": r["random"][lab].get("gauc_hi"),
                           "calib_random": r["random"][lab].get("calib_ratio"), "calib_tab1": r["test_tab1"][lab].get("calib_ratio")})
    for lab in ("is_click", "long_view"):
        pts = [p for p in points if p["label"] == lab and p["model"] != "column"]
        x, y = [p["tab1"] for p in pts], [p["random"] for p in pts]
        print(f"{lab}: {len(pts)} learned models, spearman={spearmanr(x, y)[0]:.3f} kendall={kendalltau(x, y)[0]:.3f}")
        for p in sorted(pts, key=lambda p: -p["tab1"])[:5]:
            print(f"   top tab1: {p['run']:52s} tab1={p['tab1']:.4f} random={p['random']:.4f}")
        for p in sorted(pts, key=lambda p: -p["random"])[:5]:
            print(f"   top rand: {p['run']:52s} tab1={p['tab1']:.4f} random={p['random']:.4f}")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(points, indent=1))
