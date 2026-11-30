"""Listwise ranker over the retrieval candidates (kurec/pure/rank/listwise.py). A sweep file is a JSON list of
{"name": ..., "seeds": [...], **overrides}; one run per (item, seed), named pure_rank_<name>_s<seed>.

    python scripts/pure/rank/listwise.py --sweep configs/pure/rank/sweeps/l0_probe.json --fuse 0.25
    python scripts/pure/rank/listwise.py --sweep ... --final      # also score the test window

Training lists: the fold towers of scripts/pure/rank/tt_scores.py (one per cut inside the train window, fitted on the
events before the cut), each user's first 241 items, labelled by the clicks of the lw_span_days after the cut.
Evaluation: the first --width retrieval candidates at the valid / test snapshot, re-ordered by the list scores.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.config import RUNS_DIR
from kurec.pure.data import SNAPSHOT
from kurec.pure.evaluate import Evaluator, PureData
from kurec.pure.rank.analysis import collect
from kurec.pure.rank.cascade import candidate_lists
from kurec.pure.rank.data import DAY_MS, RankData
from kurec.pure.rank.listwise import LW_DEFAULTS, SnapshotLists, list_funnel, snapshot_grid, train_lists
from kurec.pure.rank.model import DEFAULTS
from kurec.pure.runlog import Run

CANDS = "20261118_095521_pure_recall_merge_k1000/top1000_{split}_rrf_tt_std_x4.npy"
CAND_CODE = 18  # rank code of the fold towers up to which an item is a training candidate: the first 241 per user
SHOW = ["f/std/hr@10", "f/std/ndcg@10", "f/std/recall@50", "f/rand/gauc", "f/fuse0.25/std/hr@10", "f/fuse0.25/std/ndcg@10"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--width", type=int, default=200, help="retrieval candidates per user handed to the ranker")
    ap.add_argument("--fuse", default="0.25", help="comma list of weights for fusing the ranker order with the retrieval order")
    ap.add_argument("--resume", action="store_true", help="skip the (name, seed) pairs that already have a finished run")
    ap.add_argument("--save-model", action="store_true")
    args = ap.parse_args()
    base = {**DEFAULTS, **LW_DEFAULTS, "select_on": "f/std/ndcg@10", "epochs": 6, "evals_per_epoch": 2, "patience": 3}
    fuse = tuple(float(w) for w in args.fuse.split(",") if w)
    sweep = json.loads(Path(args.sweep).read_text())
    pure = PureData()
    uses = lambda g: any(g in item.get("feats", base["feats"]) for item in sweep)  # noqa: E731
    tt_dir = sorted(RUNS_DIR.glob("*_pure_rank_ttscores"))[-1]
    data = RankData.from_pure(pure, cf=uses("cf"), tt_dir=tt_dir if uses("tt") else None)
    times, codes = np.load(tt_dir / "times.npy"), np.load(tt_dir / "codes.npy", mmap_mode="r")
    cuts = [k for k, tm in enumerate(times) if tm < SNAPSHOT["valid"]]
    fold_lists = torch.stack([candidate_lists(codes[k], CAND_CODE) for k in cuts])
    splits = ["valid", "test"] if args.final else ["valid"]
    ev = {s: Evaluator(pure, s) for s in splits}
    cands = {s: np.load(RUNS_DIR / CANDS.format(split=s)) for s in splits}
    done = collect(RUNS_DIR) if args.resume else {}
    lists, summary = {}, {}
    for item in sweep:
        cfg0 = {**base, **{k: v for k, v in item.items() if k not in ("name", "seeds")}}
        span = (cfg0["lw_span_days"], cfg0["lw_step_days"])
        if span not in lists:  # labels: clicks within lw_span_days after the snapshot, inside the train window
            lists.clear()  # one set of lists on the GPU at a time
            snap_t, snap_lists = snapshot_grid(times[cuts], fold_lists, int(span[1] * DAY_MS), SNAPSHOT["valid"])
            lists[span] = SnapshotLists(data, pure.ev, snap_t, snap_lists, int(span[0] * DAY_MS), SNAPSHOT["valid"])
        for seed in item.get("seeds", [cfg0["seed"]]):
            if seed in done.get(item["name"], {}):
                continue
            cfg = {**cfg0, "seed": seed}
            run = Run(f"pure_rank_{item['name']}_s{seed}", cfg)
            try:
                t0 = time.time()
                run.log(f"{len(lists[span])} training lists of {fold_lists.shape[2]} candidates, "
                        f"{int(lists[span].y.sum())} positives")
                model, best, hist = train_lists(cfg, data, lists[span], lambda m: list_funnel(m, ev["valid"], cands["valid"], args.width), run.log)
                out = {"history": hist, "best_epoch": best["epoch"], "train_seconds": hist[-1]["seconds"],
                       "wall_seconds": time.time() - t0, "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                       "n_lists": len(lists[span])}
                for s in splits:
                    pu = {}
                    out[s] = list_funnel(model, ev[s], cands[s], args.width, fuse=fuse, per_user=pu)
                    np.save(run.dir / f"top_{s}.npy", pu.pop("top"))
                    np.savez(run.dir / f"fuser_{s}.npz", **pu)
                    run.log(f"{s.upper():5s} " + " ".join(f"{k} {out[s][k]:.4f}" for k in SHOW if k in out[s]))
                run.metrics(out)
                if args.save_model:
                    torch.save(model.state_dict(), run.dir / "model.pt")
                summary.setdefault(item["name"], []).append(out)
            except Exception as e:  # keep the sweep alive
                run.log(f"FAILED {type(e).__name__}: {e}")
            torch.cuda.empty_cache()
    for s in splits:
        print(f"== {s}: mean over seeds (std) | " + " | ".join(SHOW) + " | best ep | params | train s")
        for name, outs in summary.items():
            cells = [f"{np.mean([o[s][k] for o in outs]):.4f} ({np.std([o[s][k] for o in outs]):.4f})" for k in SHOW if k in outs[0][s]]
            print(f"{name:28s} n={len(outs)} " + " ".join(cells) + f" | {np.mean([o['best_epoch'] for o in outs]):.2f} | "
                  f"{outs[0]['n_params'] / 1e6:.2f}M | {np.mean([o['train_seconds'] for o in outs]):.0f}")


if __name__ == "__main__":
    main()
