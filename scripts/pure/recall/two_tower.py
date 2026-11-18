"""Two-tower runs. One run per config and seed; a sweep file is a JSON list of {"name": ..., **overrides}.

    python scripts/pure/recall/two_tower.py --sweep configs/pure/recall/sweeps/t0_base.json
    python scripts/pure/recall/two_tower.py --sweep ... --final      # also evaluate on test and save top-500 candidates

An item with "seeds": [0, 1, 2] trains one run per seed (`<name>_s<k>`) and, with more than one seed, evaluates the
score-averaged ensemble as `<name>_ens`.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from kurec.pure.evaluate import Evaluator, PureData, fmt
from kurec.pure.runlog import Run
from kurec.pure.recall.two_tower import DEFAULTS, TTData, scorer, train


def save_final(run, score_for, evs, out, k=500):
    for name, e in evs.items():
        top, rl = e.rank(score_for(e.t), k)
        np.save(run.dir / f"top{k}_{name}.npy", top)
        np.save(run.dir / f"rl_{name}.npy", rl)
        out[f"final_{name}"] = e.evaluate(top, rl)
        run.log(f"{name.upper():5s} {fmt(out[f'final_{name}'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--base", default="configs/pure/recall/tt_base.json")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--k", type=int, default=500)
    args = ap.parse_args()
    base = {**DEFAULTS, **json.loads(Path(args.base).read_text())}
    sweep = json.loads(Path(args.sweep).read_text())
    data = PureData()
    tt = TTData(data)
    ev = Evaluator(data, "valid")
    evs = {"valid": ev, "test": Evaluator(data, "test")} if args.final else {}
    summary = []
    for item in sweep:
        cfg0 = {**base, **{k: v for k, v in item.items() if k not in ("name", "seeds")}}
        seeds = item.get("seeds")
        models = []
        for seed in seeds or [cfg0["seed"]]:
            cfg = {**cfg0, "seed": seed}
            name = item["name"] + (f"_s{seed}" if seeds else "")
            run = Run(f"pure_tt_{name}", cfg)
            try:
                model, best, hist = train(cfg, tt, ev, run.log)
            except Exception as e:  # keep the sweep alive
                run.log(f"FAILED {type(e).__name__}: {e}")
                continue
            out = {"valid": best, "history": hist}
            run.log(f"VALID {fmt(best)}")
            if args.final:
                save_final(run, lambda t, m=model: scorer(m, tt, t), evs, out, args.k)
            run.metrics(out)
            bg = max(hist, key=lambda h: h["rand/gauc"])
            bs = max(hist, key=lambda h: h["std/recall@100"])
            summary.append((name, bg["rand/gauc"], bg["rand/recall@100"], bg["rand/recall@500"], bg["std/recall@100"], bg["epoch"],
                            bs["std/recall@100"], bs["rand/gauc"], bs["rand/recall@100"], bs["epoch"]))
            models.append(model)
        if len(models) > 1:
            run = Run(f"pure_tt_{item['name']}_ens", {**cfg0, "seeds": seeds})

            def ens(t):
                fs = [scorer(m, tt, t) for m in models]
                return lambda u: sum(f(u) for f in fs) / len(fs)
            m = ev.evaluate(ev.rank(ens(ev.t)))
            m["epoch"] = 0
            out = {"valid": m, "history": [m]}
            run.log(f"VALID {fmt(m)}")
            if args.final:
                save_final(run, ens, evs, out, args.k)
            run.metrics(out)
            summary.append((item["name"] + "_ens", m["rand/gauc"], m["rand/recall@100"], m["rand/recall@500"], m["std/recall@100"], 0,
                            m["std/recall@100"], m["rand/gauc"], m["rand/recall@100"], 0))
        del models
    print("== summary (valid) | at best rand GAUC: gauc, rand R@100, rand R@500, std R@100, ep | at best std R@100: std, gauc, rand R@100, ep")
    for s in sorted(summary, key=lambda r: -r[1]):
        print(f"{s[0]:34s} {s[1]:.4f} {s[2]:.4f} {s[3]:.4f} {s[4]:.4f} ep{s[5]:<2d} | {s[6]:.4f} {s[7]:.4f} {s[8]:.4f} ep{s[9]}")


if __name__ == "__main__":
    main()
