"""Ranker runs on KuaiRand-Pure. A sweep file is a JSON list of {"name": ..., "seeds": [...], **overrides}; one run per
(item, seed), named pure_rank_<name>_s<seed>.

    python scripts/pure/rank/run.py --sweep configs/pure/rank/sweeps/r1_base.json
    python scripts/pure/rank/run.py --sweep ... --final     # also score the test window (once per final configuration)

Each run stores valid metrics on exposure rows (std / rand GAUC per task), the snapshot funnel on the retrieval
candidates, and per-user AUCs (uauc_<split>.npz) for paired comparisons (scripts/pure/rank/table.py).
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
from kurec.pure.rank.data import RankData
from kurec.pure.rank.evaluate import RowEval, funnel
from kurec.pure.rank.model import DEFAULTS
from kurec.pure.rank.train import train
from kurec.pure.runlog import Run

CANDS = "20261118_095521_pure_recall_merge_k1000/top1000_{split}_rrf_tt_std_x4.npy"
NEG_CAND_CODE = 18  # rank code of the fold towers up to which an item counts as a candidate: the first 241 per user
SHOW = ["sel", "std/gauc_click", "std/gauc_lv", "snap/gauc_click", "snap/gauc_lv", "rand/gauc_click", "rand/gauc_lv", "f/std/hr@10", "f/std/ndcg@10", "f/rand/gauc"]


def score_split(model, data, rev, ev, cands, widths, run, split, alphas=(), fuse=()):
    """Exposure-row metrics, then the snapshot funnel at each width (the first one under f/, the others under f<width>/).
    alphas: re-score the random rows and the funnel with other exponents on p(exposed) (models with an exposure head)."""
    tasks = model.cfg["tasks"]
    preds = rev.predict(model)
    m = rev.metrics(preds, tasks)
    np.savez(run.dir / f"uauc_{split}.npz", **rev.per_user(preds, tasks))
    for k, w in enumerate(widths):
        pu = {} if k == 0 else None  # per-user funnel metrics of the main width, for paired comparisons
        f = funnel(model, data, ev, cands, w, fuse=fuse, per_user=pu)
        m.update(f if k == 0 else {f"f{w}/" + key[2:]: v for key, v in f.items()})
        if pu:
            np.save(run.dir / f"top_{split}.npy", pu.pop("top"))
            np.savez(run.dir / f"fuser_{split}.npz", **pu)
    run.log(f"{split.upper():5s} " + " ".join(f"{k} {m[k]:.4f}" for k in SHOW if k in m))
    if alphas and model.expo:
        keep, m["alpha"] = model.cfg["expo_alpha"], {}
        for a in alphas:
            model.cfg["expo_alpha"] = a
            r = rev.metrics(rev.predict(model), tasks)
            r = {k: v for k, v in r.items() if k.startswith("rand/gauc")}
            r.update(funnel(model, data, ev, cands, widths[0]))
            m["alpha"][str(a)] = r
            run.log(f"{split.upper():5s} alpha {a}: " + " ".join(f"{k} {r[k]:.4f}" for k in SHOW if k in r))
        model.cfg["expo_alpha"] = keep
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--base", default="configs/pure/rank/base.json")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--width", default="200", help="retrieval candidates per user handed to the ranker; comma list, first = main")
    ap.add_argument("--alphas", default="", help="comma list of exponents on p(exposed) to re-score with")
    ap.add_argument("--fuse", default="", help="comma list of weights for fusing the ranker order with the retrieval order")
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip the (name, seed) pairs that already have a finished run")
    args = ap.parse_args()
    base = {**DEFAULTS, **json.loads(Path(args.base).read_text())}
    widths = [int(w) for w in args.width.split(",")]
    alphas = [float(a) for a in args.alphas.split(",") if a]
    fuse = tuple(float(w) for w in args.fuse.split(",") if w)
    sweep = json.loads(Path(args.sweep).read_text())
    pure = PureData()
    uses = lambda g: any(g in item.get("feats", base["feats"]) for item in sweep)  # noqa: E731
    tt_dir = sorted(RUNS_DIR.glob("*_pure_rank_ttscores"))[-1] if uses("tt") else None
    data = RankData.from_pure(pure, cf=uses("cf"), tt_dir=tt_dir)
    if any(item.get("neg_cand", base["neg_cand"]) > 0 for item in sweep):  # negatives from the fold towers' candidates
        from kurec.pure.rank.cascade import candidate_lists
        d = sorted(RUNS_DIR.glob("*_pure_rank_ttscores"))[-1]
        times, codes = np.load(d / "times.npy"), np.load(d / "codes.npy", mmap_mode="r")
        cuts = [k for k, tm in enumerate(times) if tm < SNAPSHOT["valid"]]
        data.set_candidates(times[cuts], torch.stack([candidate_lists(codes[k], NEG_CAND_CODE) for k in cuts]))
    splits = ["valid", "test"] if args.final else ["valid"]
    rev = {s: RowEval(data, s, snap_t=SNAPSHOT[s]) for s in splits}
    ev = {s: Evaluator(pure, s) for s in splits}
    cands = {s: np.load(RUNS_DIR / CANDS.format(split=s)) for s in splits}
    summary = {}
    done = collect(RUNS_DIR) if args.resume else {}
    for item in sweep:
        cfg0 = {**base, **{k: v for k, v in item.items() if k not in ("name", "seeds")}}
        for seed in item.get("seeds", [cfg0["seed"]]):
            if seed in done.get(item["name"], {}):
                continue
            cfg = {**cfg0, "seed": seed}
            run = Run(f"pure_rank_{item['name']}_s{seed}", cfg)
            try:
                t0 = time.time()
                model, best, hist = train(cfg, data, rev["valid"], run.log)
                out = {"history": hist, "best_epoch": best["epoch"], "train_seconds": hist[-1]["seconds"],
                       "wall_seconds": time.time() - t0, "n_params": sum(p.numel() for p in model.parameters()),
                       "n_fields": model.n_fields}
                for s in splits:
                    out[s] = score_split(model, data, rev[s], ev[s], cands[s], widths, run, s, alphas, fuse)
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
