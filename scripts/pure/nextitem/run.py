"""Runs of the public next-item benchmark on KuaiRand-Pure. A sweep file is a JSON list of
{"name": ..., "seeds": [...], **overrides}; one run per (item, seed), named pure_next_<name>_s<seed>.

    python scripts/pure/nextitem/run.py --sweep configs/pure/nextitem/sweeps/a0_recipe.json
    python scripts/pure/nextitem/run.py --sweep ... --final

Validation phase: train on every sequence without its last two rows, evaluate the second-to-last row, keep the epoch
with the best ndcg@10. --final then retrains from scratch without the last row only, for exactly that many epochs, and
scores the last row (the published test target) once at the end. The test curve along the way is logged for reference
("peek": what selecting the epoch on the test target, as the public code allows, would report) and never used to choose.
An item with "final_epochs" skips the validation phase and trains the test phase for that many epochs.
An item with "share_epochs": true runs the validation phase for its first seed only; the other seeds train the test phase
for the number of epochs that seed selected.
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
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import evaluate, summarize
from kurec.pure.nextitem.model import DEFAULTS
from kurec.pure.nextitem.train import train
from kurec.pure.runlog import Run

SHOW = ["hr@10", "ndcg@10", "hr@50", "ndcg@50", "mrr"]
SKIP = ("name", "seeds", "final_epochs", "share_epochs")


def finished(name):
    """metrics.json of the latest finished run called `name`, or None."""
    done = [d for d in sorted(RUNS_DIR.glob(f"*_{name}")) if (d / "metrics.json").exists()]
    return json.loads((done[-1] / "metrics.json").read_text()) if done else None


def fmt(m):
    return " ".join(f"{k} {m[k]:.4f}" for k in SHOW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip the (name, seed) pairs that already have a finished run")
    ap.add_argument("--data", default=None, help="sequence file (default: the KuaiRand-Pure benchmark)")
    ap.add_argument("--prefix", default="pure_next", help="run-name prefix; use another one for another --data")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = SeqData.load(args.data, device=device)
    for item in json.loads(Path(args.sweep).read_text()):
        cfg0 = {**DEFAULTS, **{k: v for k, v in item.items() if k not in SKIP}}
        shared = None  # epochs selected by the first seed's validation phase (share_epochs)
        for seed in item.get("seeds", [cfg0["seed"]]):
            name = f"{args.prefix}_{item['name']}_s{seed}"
            prev = finished(name) if args.resume else None
            if prev is not None:
                if shared is None and "valid" in prev:
                    shared = prev["valid"]["best"]["epoch"]
                continue
            cfg = {**cfg0, "seed": seed}
            run = Run(name, {**cfg, **{k: item[k] for k in ("final_epochs",) if k in item}})
            try:
                out, t0 = {}, time.time()
                epochs = item.get("final_epochs")
                if epochs is None and item.get("share_epochs") and shared is not None:
                    epochs = shared
                    run.log(f"epochs {epochs} from the validation phase of the first seed")
                if epochs is None:
                    model, hist = train(cfg, data, drop=2, eval_drop=1, log=run.log)
                    best = max(hist, key=lambda h: h["ndcg@10"])
                    epochs = best["epoch"]
                    out["valid"] = {"history": hist, "best": best, "seconds": time.time() - t0}
                    out["n_params"] = sum(p.numel() for p in model.parameters())
                    run.log(f"VALID best epoch {epochs}: {fmt(best)}")
                    del model
                    if item.get("share_epochs") and shared is None:
                        shared = epochs
                if args.final or "final_epochs" in item:
                    t1 = time.time()
                    model, hist = train({**cfg, "epochs": epochs, "patience": 0}, data, drop=1, eval_drop=0, log=run.log)
                    ranks = evaluate(model, data, drop=0, batch=cfg["eval_batch"])
                    np.save(run.dir / "ranks_test.npy", ranks.astype(np.int32))
                    out["test"] = {"epochs": epochs, "final": summarize(ranks), "history": hist,
                                   "peek": max(hist, key=lambda h: h["ndcg@10"]), "seconds": time.time() - t1}
                    out["n_params"] = sum(p.numel() for p in model.parameters())
                    run.log(f"TEST  after {epochs} epochs: {fmt(out['test']['final'])}")
                    run.log(f"TEST  peek (best logged epoch {out['test']['peek']['epoch']}): {fmt(out['test']['peek'])}")
                    del model
                run.metrics(out)
            except Exception as e:  # keep the sweep alive
                run.log(f"FAILED {type(e).__name__}: {e}")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
