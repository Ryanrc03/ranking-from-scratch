"""Popularity / ItemCF / UserCF sweeps on the valid snapshot. Usage: python scripts/pure/recall/cf.py --stage pop|icf|ucf|swing"""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.pure.recall import cf
from kurec.pure.evaluate import Evaluator, PureData, fmt
from kurec.pure.runlog import Run

KEY = "rand/recall@100"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    args = ap.parse_args()
    dev = "cuda"
    data = PureData()
    ev = Evaluator(data, "valid", dev)
    tp = data.train_pos
    u, i, t = tp["u"].to_numpy(), tp["i"].to_numpy(), tp["time_ms"].to_numpy()
    x = cf.click_matrix(u, i, data.n_users, data.n_items, dev)
    pop = torch.as_tensor(data.item_clicks, device=dev, dtype=torch.float32)
    fallback = 1e-6 * pop / pop.max()
    run = Run(f"pure_cf_{args.stage}", {"stage": args.stage, "snapshot": "valid", "select_on": KEY})
    best = (-1.0, None)

    def go(cfg, scorer):
        nonlocal best
        m = ev.evaluate(ev.rank(scorer))
        run.row(cfg, m)
        run.log(f"{cfg} :: {fmt(m)}")
        if m[KEY] > best[0]:
            best = (m[KEY], cfg)
        return m

    if args.stage == "pop":
        for hl in [None, 0.5, 1, 2, 4, 7]:
            p = torch.as_tensor(cf.popularity(u, i, t, data.n_items, ev.t, hl), device=dev, dtype=torch.float32)
            go({"model": "pop", "half_life": hl}, lambda uu, p=p: p[None, :].expand(uu.numel(), -1))
        rnd = torch.rand(data.n_items, device=dev)
        go({"model": "random"}, lambda uu: rnd[None, :].expand(uu.numel(), -1))

    if args.stage == "ctr":
        # item click rate under standard exposure, shrunk towards the global rate: the non-personalised estimate of p(click | exposed)
        import polars as pl
        tr = data.ev.filter((pl.col("split") == 0) & (pl.col("is_rand") == 0))
        expo = torch.as_tensor(np.bincount(tr["i"].to_numpy(), minlength=data.n_items), device=dev, dtype=torch.float32)
        lv = torch.as_tensor(np.bincount(tr["i"].to_numpy(), weights=tr["long_view"].to_numpy(), minlength=data.n_items),
                             device=dev, dtype=torch.float32)
        p0 = (pop.sum() / expo.sum()).item()
        for a in [0, 5, 20, 50, 100, 300]:
            ctr = (pop + a * p0) / (expo + a).clamp(min=1e-9)
            go({"model": "ctr", "shrink": a}, lambda uu, c=ctr: c[None, :].expand(uu.numel(), -1))
        for a in [20, 100]:
            lvr = (lv + a * lv.sum() / expo.sum()) / (expo + a)
            go({"model": "lv_rate", "shrink": a}, lambda uu, c=lvr: c[None, :].expand(uu.numel(), -1))
        go({"model": "pop"}, lambda uu: pop[None, :].expand(uu.numel(), -1))
        go({"model": "expo"}, lambda uu: expo[None, :].expand(uu.numel(), -1))

    if args.stage == "icf_final":
        trig_all = cf.trigger_matrix(data.click_index, ev.t, data.n_users, data.n_items, device=dev)
        for iuf, alpha, shrink in [(True, 0.5, 0.0), (False, 0.5, 0.0), (True, 0.3, 0.0), (True, 0.7, 0.0), (True, 0.9, 0.0), (True, 0.5, 3.0)]:
            sim = cf.itemcf_sim(x, iuf=iuf, alpha=alpha, shrink=shrink)
            go({"model": "icf", "iuf": iuf, "alpha": alpha, "shrink": shrink}, cf.itemcf_scorer(trig_all, sim, fallback))
        sim = cf.itemcf_sim(x, iuf=True, alpha=0.5)
        for n_recent, hl in [(20, None), (None, 7), (None, 3), (50, 7)]:
            trig = cf.trigger_matrix(data.click_index, ev.t, data.n_users, data.n_items, n_recent, hl, dev)
            go({"model": "icf", "iuf": True, "alpha": 0.5, "n_recent": n_recent, "hl": hl}, cf.itemcf_scorer(trig, sim, fallback))
        # mean-normalised trigger (average similarity instead of sum) removes the "active users get bigger scores" effect
        trig_n = trig_all / trig_all.sum(1, keepdim=True).clamp(min=1.0)
        go({"model": "icf", "iuf": True, "alpha": 0.5, "trigger": "mean"}, cf.itemcf_scorer(trig_n, sim, fallback))

    if args.stage == "icf":
        trig_all = cf.trigger_matrix(data.click_index, ev.t, data.n_users, data.n_items, device=dev)
        # stage 1: similarity
        for iuf, alpha, shrink in itertools.product([True, False], [0.3, 0.5, 0.7, 0.9], [0.0, 1.0, 3.0, 10.0]):
            sim = cf.itemcf_sim(x, iuf=iuf, alpha=alpha, shrink=shrink)
            go({"model": "icf", "iuf": iuf, "alpha": alpha, "shrink": shrink, "topk": None, "n_recent": None, "hl": None},
               cf.itemcf_scorer(trig_all, sim, fallback))
        b = dict(best[1])
        run.log(f"best sim: {b} {best[0]:.4f}")
        # stage 2: neighbours kept per trigger
        for topk in [10, 20, 50, 100, 200, 500]:
            sim = cf.itemcf_sim(x, iuf=b["iuf"], alpha=b["alpha"], shrink=b["shrink"], topk=topk)
            go({**b, "topk": topk}, cf.itemcf_scorer(trig_all, sim, fallback))
        b = dict(best[1])
        sim = cf.itemcf_sim(x, iuf=b["iuf"], alpha=b["alpha"], shrink=b["shrink"], topk=b["topk"])
        # stage 3: trigger window and decay
        for n_recent, hl in itertools.product([None, 5, 10, 20, 50], [None, 1, 3, 7, 14]):
            if n_recent is None and hl is None:
                continue
            trig = cf.trigger_matrix(data.click_index, ev.t, data.n_users, data.n_items, n_recent, hl, dev)
            go({**b, "n_recent": n_recent, "hl": hl}, cf.itemcf_scorer(trig, sim, fallback))
            del trig
        # stage 4: normalise trigger rows (mean instead of sum) and popularity blend
        b = dict(best[1])
        trig = cf.trigger_matrix(data.click_index, ev.t, data.n_users, data.n_items, b["n_recent"], b["hl"], dev)
        pn = pop / pop.sum()
        for lam in [0.01, 0.03, 0.1, 0.3]:
            def sc(uu, lam=lam):
                s = trig[uu] @ sim
                s = s / s.sum(1, keepdim=True).clamp(min=1e-9)
                return (1 - lam) * s + lam * pn
            go({**b, "pop_blend": lam}, sc)

    if args.stage == "ucf":
        q = cf.trigger_matrix(data.click_index, ev.t, data.n_users, data.n_items, device=dev)
        for iif, k, power in itertools.product([True, False], [20, 50, 100, 200, 500, 1000], [1.0, 2.0]):
            go({"model": "ucf", "iif": iif, "k": k, "power": power},
               cf.usercf_scorer(x, q, k=k, iif=iif, power=power, fallback=fallback))
        b = dict(best[1])
        for power in [3.0, 5.0]:
            go({**b, "power": power}, cf.usercf_scorer(x, q, k=b["k"], iif=b["iif"], power=power, fallback=fallback))
        b = dict(best[1])
        for hl in [1, 3, 7]:
            w = np.power(0.5, (ev.t - t) / (hl * cf.DAY_MS)).astype(np.float32)
            xs = torch.zeros(data.n_users * data.n_items, device=dev)
            xs.scatter_reduce_(0, torch.as_tensor(u.astype(np.int64) * data.n_items + i, device=dev),
                               torch.as_tensor(w, device=dev), reduce="amax")
            go({**b, "score_hl": hl}, cf.usercf_scorer(x, q, k=b["k"], iif=b["iif"], power=b["power"],
                                                         x_score=xs.view(data.n_users, data.n_items), fallback=fallback))
            del xs

    if args.stage == "swing":
        trig_all = cf.trigger_matrix(data.click_index, ev.t, data.n_users, data.n_items, device=dev)
        for a in [1.0, 5.0]:
            sim = cf.swing_sim(x, alpha=a)
            torch.save(sim.cpu(), run.dir / f"swing_a{a}.pt")
            go({"model": "swing", "alpha": a}, cf.itemcf_scorer(trig_all, sim, fallback))
            pen = sim / pop.clamp(min=1.0).pow(0.3)[None, :]
            go({"model": "swing", "alpha": a, "pop_pen": 0.3}, cf.itemcf_scorer(trig_all, pen, fallback))

    run.log(f"BEST {best[1]} {KEY}={best[0]:.4f}")
    run.metrics({"best_config": best[1], KEY: best[0]})


if __name__ == "__main__":
    main()
