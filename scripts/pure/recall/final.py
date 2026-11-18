"""Final comparison of retrieval channels on the valid and test snapshots.

    python scripts/pure/recall/final.py --tt tt_rand=<run dir name> --tt tt_std=<run dir name> [--snap valid test]

CF / popularity channels are fit on the train window here (configs chosen on valid, see docs/RECALL_RESULTS.zh-CN.md).
Two-tower channels are read from runs saved by `two_tower.py --final`.
"""
import argparse
import json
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

ITEM_EDGES, USER_EDGES = [1, 5, 20, 100], [1, 5, 20, 50]
ITEM_NAMES = ["0", "1-4", "5-19", "20-99", "100+"]
USER_NAMES = ["0", "1-4", "5-19", "20-49", "50+"]


def cf_channels(data, ev, dev="cuda"):
    tp = data.train_pos
    u, i, t = tp["u"].to_numpy(), tp["i"].to_numpy(), tp["time_ms"].to_numpy()
    x = cf.click_matrix(u, i, data.n_users, data.n_items, dev)
    pop = torch.as_tensor(data.item_clicks, device=dev, dtype=torch.float32)
    fb = 1e-6 * pop / pop.max()
    trig = cf.trigger_matrix(data.click_index, ev.t, data.n_users, data.n_items, device=dev)
    # popularity decays relative to the end of the train window so the fit never reads beyond it
    t_end = int(t.max())
    pop2 = torch.as_tensor(cf.popularity(u, i, t, data.n_items, t_end, 2.0), device=dev, dtype=torch.float32)
    out = {
        "pop": lambda uu: pop[None, :].expand(uu.numel(), -1),
        "pop_hl2": lambda uu: pop2[None, :].expand(uu.numel(), -1),
        "itemcf": cf.itemcf_scorer(trig, cf.itemcf_sim(x, iuf=True, alpha=0.5), fb),
        "usercf": cf.usercf_scorer(x, trig, k=200, iif=True, power=2.0, fallback=fb),
    }
    return {n: ev.rank(f) for n, f in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tt", action="append", default=[])
    ap.add_argument("--snap", nargs="+", default=["valid", "test"])
    ap.add_argument("--ref", nargs="+", default=["itemcf", "tt_base"])
    ap.add_argument("--core", nargs="+", default=["tt_std", "tt_rand", "itemcf", "usercf"])
    args = ap.parse_args()
    data = PureData()
    run = Run("pure_recall_final", {"tt": args.tt, "snap": args.snap})
    item_bucket = np.searchsorted(ITEM_EDGES, data.item_clicks, side="right")
    user_clicks = np.bincount(data.train_pos["u"].to_numpy(), minlength=data.n_users)
    user_bucket = np.searchsorted(USER_EDGES, user_clicks, side="right")
    result = {}
    for snap in args.snap:
        ev = Evaluator(data, snap)
        ch = cf_channels(data, ev)
        for spec in args.tt:
            name, d = spec.split("=")
            ch[name] = (np.load(RUNS_DIR / d / f"top500_{snap}.npy"), np.load(RUNS_DIR / d / f"rl_{snap}.npy"))
        res = {"metrics": {n: ev.evaluate(top, rl) for n, (top, rl) in ch.items()}}
        run.log(f"== {snap}: main table")
        for n, m in res["metrics"].items():
            run.log(f"{n:10s} gauc {m['rand/gauc']:.4f} rR@50/100/500 {m['rand/recall@50']:.4f}/{m['rand/recall@100']:.4f}±{m['rand/recall@100_se']:.4f}/"
                    f"{m['rand/recall@500']:.4f} | sR {m['std/recall@50']:.4f}/{m['std/recall@100']:.4f}±{m['std/recall@100_se']:.4f}/{m['std/recall@500']:.4f} "
                    f"| ndcg@100 r/s {m['rand/ndcg@100']:.4f}/{m['std/ndcg@100']:.4f} hr10 {m['std/hr@10']:.4f} | lv R@100 r/s "
                    f"{m['rand_lv/recall@100']:.4f}/{m['std_lv/recall@100']:.4f} | cov {m['coverage@100']:.3f} pop {m['pop_pct@100']:.3f}")

        # paired differences against the reference channel
        pu = {n: {g: ev.per_user(top, g) for g in ("rand", "std")} for n, (top, _) in ch.items()}
        auc = {n: ev.rand_auc_per_user(rl) for n, (_, rl) in ch.items()}
        res["paired"] = {}
        for ref in args.ref:
            if ref not in ch:
                continue
            run.log(f"== {snap}: paired difference vs {ref} (95% user bootstrap)")
            for n in ch:
                if n == ref:
                    continue
                d = {
                    "rand/recall@100": an.paired_bootstrap(pu[n]["rand"]["recall@100"], pu[ref]["rand"]["recall@100"]),
                    "rand/recall@500": an.paired_bootstrap(pu[n]["rand"]["recall@500"], pu[ref]["rand"]["recall@500"]),
                    "std/recall@100": an.paired_bootstrap(pu[n]["std"]["recall@100"], pu[ref]["std"]["recall@100"]),
                    "std/recall@500": an.paired_bootstrap(pu[n]["std"]["recall@500"], pu[ref]["std"]["recall@500"]),
                    "rand/gauc": an.paired_bootstrap(auc[n][0], auc[ref][0], weights=auc[n][1]),
                }
                res["paired"][f"{n} - {ref}"] = d
                run.log(f"{n:10s} " + " | ".join(f"{k} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for k, v in d.items()))

        # slices
        res["slices"] = {}
        for gt, k in (("rand", 100), ("std", 100), ("rand", 500)):
            keys = ev.gt[gt][0]
            run.log(f"== {snap}: {gt} recall@{k} by train clicks of the video {ITEM_NAMES} / of the user {USER_NAMES}")
            for n, (top, _) in ch.items():
                hit = an.hit_mask(top, keys, data.n_items, k, "cuda")
                bi = an.bucketed_recall(hit, keys, data.n_items, bucket_of_item=item_bucket)
                bu = an.bucketed_recall(hit, keys, data.n_items, bucket_of_user=user_bucket)
                res["slices"][f"{n}/{gt}@{k}"] = {"item": bi, "user": bu}
                run.log(f"{n:10s} item " + " ".join(f"{bi.get(b, (float('nan'), 0))[0]:.4f}" for b in range(5))
                        + " | user " + " ".join(f"{bu.get(b, (float('nan'), 0))[0]:.4f}" for b in range(5)))
            if n == list(ch)[-1]:
                run.log("positives per item bucket: " + " ".join(str(bi.get(b, (0, 0))[1]) for b in range(5))
                        + " | per user bucket: " + " ".join(str(bu.get(b, (0, 0))[1]) for b in range(5)))

        # overlap and unique hits
        names = list(ch)
        run.log(f"== {snap}: top-500 overlap")
        res["overlap"] = {a: {b: an.overlap(ch[a][0], ch[b][0], data.n_items, 500, "cuda") for b in names} for a in names}
        for a in names:
            run.log(f"{a:10s} " + " ".join(f"{res['overlap'][a][b]:.3f}" for b in names))
        personal = {n: ch[n][0] for n in args.core if n in ch}
        res["unique"] = {}
        for gt in ("rand", "std"):
            uq = an.unique_hits({n: an.hit_mask(t, ev.gt[gt][0], data.n_items, 500, "cuda") for n, t in personal.items()})
            res["unique"][gt] = uq
            run.log(f"== {snap}: {gt} hits@500 among personalised channels; union {uq['_union']}")
            for n in personal:
                run.log(f"{n:10s} hits {uq[n]['hits']} unique {uq[n]['unique']} ({uq[n]['unique'] / max(uq['_union']['hits'], 1):.3%} of union)")

        # merges at K = 500
        res["merge"] = {}
        core = [n for n in args.core if n in ch]
        combos = {"itemcf+usercf": ["itemcf", "usercf"]}
        if "tt_std" in ch:
            combos.update({"tt_std+tt_rand": ["tt_std", "tt_rand"], "tt_std+itemcf": ["tt_std", "itemcf"],
                           "tt_std+usercf": ["tt_std", "usercf"], "tt_std+itemcf+usercf": ["tt_std", "itemcf", "usercf"],
                           "core4": core, "core4+pop": core + ["pop_hl2"]})
        combos = {k: [n for n in v if n in ch] for k, v in combos.items()}
        run.log(f"== {snap}: RRF merges, top-500")
        for cn, members in combos.items():
            if len(members) < 2:
                continue
            m = ev.evaluate(an.merge([ch[n][0] for n in members], data.n_items, 500))
            res["merge"][cn] = m
            run.log(f"{cn:18s} rR@100/500 {m['rand/recall@100']:.4f}/{m['rand/recall@500']:.4f} | sR@100/500 {m['std/recall@100']:.4f}/"
                    f"{m['std/recall@500']:.4f} | ndcg@100 r/s {m['rand/ndcg@100']:.4f}/{m['std/ndcg@100']:.4f} hr10 {m['std/hr@10']:.4f}")
        result[snap] = res
        for n, (top, _) in ch.items():
            np.save(run.dir / f"top500_{snap}_{n}.npy", top)
        del ev
        torch.cuda.empty_cache()
    run.metrics(result)


if __name__ == "__main__":
    main()
