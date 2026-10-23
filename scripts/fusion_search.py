"""Fusion weights for a multi-task run (MTL §4): grid search w_lv, w_like on valid (w_click = 1, follow left out),
objective = mean GAUC(click, long_view, like); report the frozen weights on test tab1 and random, then search again on
random to see whether unbiased data picks different weights.

Usage: python scripts/fusion_search.py <mtl_run>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import numpy as np

from kurec.config import PROCESSED_DIR
from kurec.fusion import fuse, grid_search
from kurec.metrics import gauc
from kurec.split import SPLIT_CODES
from kurec.train import EVAL_SETS, load_predictor
from scripts.compare_runs import resolve

LABELS = ["is_click", "long_view", "is_like"]
GRID = {1: [0.0, 0.5, 1.0, 2.0, 4.0], 2: [0.0, 0.25, 0.5, 1.0, 2.0]}


def scored(predict, splits, tab, tasks):
    p, meta = predict(splits, tab)
    cols = [tasks.index(lab) for lab in LABELS]
    return p[:, cols], meta.select(LABELS).to_numpy().astype(np.int8), meta["user_id"].to_numpy()


def row(name, P, Y, g, w):
    s = fuse(P, [w[0], w[1], w[2]])
    ga = [gauc(Y[:, k], s, g) for k in range(3)]
    return f"{name:28s} w=(1, {w[1]:.2f}, {w[2]:.2f})  " + "  ".join(f"{lab}={x:.4f}" for lab, x in zip(LABELS, ga)) + f"  mean={np.mean(ga):.4f}"


if __name__ == "__main__":
    run = resolve(sys.argv[1])
    config = json.loads((run / "config.json").read_text())
    tasks = config["labels"]
    predict = load_predictor(run, PROCESSED_DIR)
    sets = {"valid": scored(predict, [SPLIT_CODES["valid"]], None, tasks)}
    for name in ("test_tab1", "random"):
        sets[name] = scored(predict, *EVAL_SETS[name], tasks)
    best_valid, table = grid_search(*sets["valid"], grid=GRID)
    print("valid grid (top 5 by objective):")
    for r in sorted(table, key=lambda r: -r["objective"])[:5]:
        print(f"  w={tuple(round(r['w'][k], 2) for k in range(3))} gauc={[round(x, 4) for x in r['gauc']]} objective={r['objective']:.4f}")
    best_random, table_r = grid_search(*sets["random"], grid=GRID)
    print("random grid (top 5 by objective):")
    for r in sorted(table_r, key=lambda r: -r["objective"])[:5]:
        print(f"  w={tuple(round(r['w'][k], 2) for k in range(3))} gauc={[round(x, 4) for x in r['gauc']]} objective={r['objective']:.4f}")
    click_only = {0: 1.0, 1: 0.0, 2: 0.0}
    for name in ("valid", "test_tab1", "random"):
        print(row(f"{name}: click head only", *sets[name], click_only))
        print(row(f"{name}: weights from valid", *sets[name], best_valid))
        print(row(f"{name}: weights from random", *sets[name], best_random))
