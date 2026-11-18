"""Multi-channel retrieval at a candidate budget of K per user (default 1000).

    python scripts/pure/recall/merge.py --tt tt_std=<run dir> --tt tt_rand=<run dir> [--k 1000]

Single channels at K, the union of the channels' top-500, and several ways of merging into K slots.
Merge variants are compared on the valid snapshot; the test snapshot is reported for all of them.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.config import RUNS_DIR
from kurec.pure.recall import analysis as an
from kurec.pure.recall import cf
from kurec.pure.evaluate import Evaluator, PureData
from kurec.pure.runlog import Run

CORE = ["tt_std", "tt_rand", "itemcf", "usercf"]
VARIANTS = {  # name: (channels, quotas or None, weights or None)
    "rrf equal 4": (CORE, None, None),
    "rrf tt_std x2": (CORE, None, [2, 1, 1, 1]),
    "rrf tt_std x4": (CORE, None, [4, 1, 1, 1]),
    "rrf 2 towers x2": (CORE, None, [2, 2, 1, 1]),
    "quota 250 each": (CORE, [250, 250, 250, 250], None),
    "quota 500/250/125/125": (CORE, [500, 250, 125, 125], None),
    "quota 600/200/100/100": (CORE, [600, 200, 100, 100], None),
    "quota 700/300 towers, rest rrf": (CORE, [700, 300, 0, 0], None),
    "rrf tt_std + tt_rand": (["tt_std", "tt_rand"], None, None),
    "rrf tt_std + usercf": (["tt_std", "usercf"], None, None),
    "rrf 4 + pop": (CORE + ["pop_hl2"], None, None),
}


def line(m):
    return (f"sR@100/500/1000 {m['std/recall@100']:.4f}/{m['std/recall@500']:.4f}/{m['std/recall@1000']:.4f} | "
            f"rR@100/500/1000 {m['rand/recall@100']:.4f}/{m['rand/recall@500']:.4f}/{m['rand/recall@1000']:.4f} | hr10 {m['std/hr@10']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tt", action="append", default=[])
    ap.add_argument("--k", type=int, default=1000)
    args = ap.parse_args()
    k, dev = args.k, "cuda"
    data = PureData()
    run = Run(f"pure_recall_merge_k{k}", {"tt": args.tt, "k": k})
    result = {}
    for snap in ("valid", "test"):
        ev = Evaluator(data, snap)
        tp = data.train_pos
        u, i, t = tp["u"].to_numpy(), tp["i"].to_numpy(), tp["time_ms"].to_numpy()
        x = cf.click_matrix(u, i, data.n_users, data.n_items, dev)
        pop = torch.as_tensor(data.item_clicks, device=dev, dtype=torch.float32)
        fb = 1e-6 * pop / pop.max()
        trig = cf.trigger_matrix(data.click_index, ev.t, data.n_users, data.n_items, device=dev)
        pop2 = cf.popularity(u, i, t, data.n_items, int(t.max()), 2.0)
        p2 = torch.as_tensor(pop2, device=dev, dtype=torch.float32)
        ch = {
            "pop_hl2": ev.rank(lambda uu: p2[None, :].expand(uu.numel(), -1), k)[0],
            "itemcf": ev.rank(cf.itemcf_scorer(trig, cf.itemcf_sim(x, iuf=True, alpha=0.5), fb), k)[0],
            "usercf": ev.rank(cf.usercf_scorer(x, trig, k=200, iif=True, power=2.0, fallback=fb), k)[0],
        }
        del x, trig
        torch.cuda.empty_cache()
        for spec in args.tt:
            name, d = spec.split("=")
            ch[name] = np.load(RUNS_DIR / d.rstrip("/") / f"top{k}_{snap}.npy")
        res = {"single": {}, "merge": {}}
        run.log(f"== {snap}: single channels")
        for n, top in ch.items():
            res["single"][n] = ev.evaluate(top)
            run.log(f"{n:32s} {line(res['single'][n])}")

        # union of the core channels' top-500: size and recall if every unique candidate were kept
        core = [n for n in CORE if n in ch]
        for width in (250, 500):
            member = None
            for n in core:
                m = an._member(ch[n], data.n_items, width, dev)
                member = m if member is None else member | m
            size = member.view(data.n_users, data.n_items).sum(1).float()
            row = {"mean_size": size.mean().item(), "p90_size": size.quantile(0.9).item()}
            for gt in ("std", "rand"):
                keys, n_pos = ev.gt[gt]
                hit = member[torch.as_tensor(keys, device=dev)].cpu().numpy()
                per_user = np.bincount(keys // data.n_items, weights=hit, minlength=data.n_users)[n_pos > 0] / n_pos[n_pos > 0]
                row[f"{gt}/recall"] = float(per_user.mean())
            res[f"union_top{width}"] = row
            run.log(f"union of top-{width} x {len(core)}: mean size {row['mean_size']:.0f} (p90 {row['p90_size']:.0f}) | "
                    f"std recall {row['std/recall']:.4f} | rand recall {row['rand/recall']:.4f}")
            del member

        run.log(f"== {snap}: merged into {k} slots")
        for name, (members, quotas, weights) in VARIANTS.items():
            if any(n not in ch for n in members):
                continue
            top = an.merge([ch[n] for n in members], data.n_items, k, quotas, weights, device=dev, fill=pop2)
            res["merge"][name] = ev.evaluate(top)
            run.log(f"{name:32s} {line(res['merge'][name])}")
            np.save(run.dir / f"top{k}_{snap}_{name.replace(' ', '_').replace('/', '-').replace(',', '')}.npy", top)
        result[snap] = res
        del ev
        torch.cuda.empty_cache()
    best = max(result["valid"]["merge"], key=lambda n: result["valid"]["merge"][n][f"std/recall@{k}"])
    run.log(f"best merge on valid by std recall@{k}: {best}")
    result["best_on_valid"] = best
    run.metrics(result)


if __name__ == "__main__":
    main()
