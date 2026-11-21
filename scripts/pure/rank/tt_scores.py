"""Out-of-fold two-tower rank codes for the ranker's "tt" feature (kurec/pure/rank/cascade.py).

    python scripts/pure/rank/tt_scores.py            # -> runs/<ts>_pure_rank_ttscores/{codes.npy, times.npy}

One tower per cut inside the train window (fitted on the events before the cut, scored at the cut), and one fitted on
the whole train window, scored at the valid and at the test snapshot. Configuration: the retrieval stage's g_std.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.pure.data import SNAPSHOT, bj_ms
from kurec.pure.evaluate import Evaluator, PureData, fmt
from kurec.pure.rank.cascade import fold_data, score_matrix
from kurec.pure.recall.two_tower import DEFAULTS, TTData, scorer, train
from kurec.pure.runlog import Run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", default="2022-04-12,2022-04-15,2022-04-18")
    ap.add_argument("--base", default="configs/pure/recall/tt_base.json")
    ap.add_argument("--sweep", default="configs/pure/recall/sweeps/g_hist_std.json")
    ap.add_argument("--name", default="g_std")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    item = next(i for i in json.loads(Path(a.sweep).read_text()) if i["name"] == a.name)
    cfg = {**DEFAULTS, **json.loads(Path(a.base).read_text()), **{k: v for k, v in item.items() if k not in ("name", "seeds")},
           "seed": a.seed, "epochs": a.epochs, "eval_every": a.epochs, "patience": 99}
    run = Run("pure_rank_ttscores", {**cfg, "cuts": a.cuts})
    data = PureData()
    ev = Evaluator(data, "valid")
    times, codes, out = [], [], {}
    for day in a.cuts.split(","):  # fold towers: no early stopping (the valid snapshot is only logged)
        cut = bj_ms(day)
        tt = TTData(fold_data(data, cut))
        model, best, _ = train(cfg, tt, ev, run.log)
        run.log(f"cut {day}: {tt.pos_rows.numel()} positive rows; at the valid snapshot {fmt(best)}")
        times.append(cut)
        codes.append(score_matrix(scorer(model, tt, cut), data.n_users).cpu().numpy())
        out[f"cut_{day}"] = best
        del tt, model
        torch.cuda.empty_cache()
    tt = TTData(data)
    model, best, _ = train(cfg, tt, ev, run.log)
    run.log(f"full train window: at the valid snapshot {fmt(best)}")
    out["full"] = best
    for name in ("valid", "test"):
        times.append(SNAPSHOT[name])
        codes.append(score_matrix(scorer(model, tt, SNAPSHOT[name]), data.n_users).cpu().numpy())
    np.save(run.dir / "times.npy", np.asarray(times, dtype=np.int64))
    np.save(run.dir / "codes.npy", np.stack(codes))
    run.metrics(out)


if __name__ == "__main__":
    main()
