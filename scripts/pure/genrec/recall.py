"""The generative model as a retrieval channel of the KuaiRand-Pure funnel: trained on the click sequences of the
training window (4/08-4/21), scored at the validation snapshot (4/22) with the funnel's evaluator, so its numbers sit
next to the two-tower / CF tables of docs/RECALL_RESULTS (standard-exposure and random-exposure clicks side by side).

    python scripts/pure/genrec/recall.py --sweep configs/pure/genrec/sweeps/r0_recall.json
    python scripts/pure/genrec/recall.py --refs pure_tt_g_base_s0,pure_tt_g_std_s0     # saved candidates, same tables
    python scripts/pure/genrec/recall.py --sweep ... --snap test                       # train as above, score 4/29 once

A sweep item is {"name", "seeds", "sid" (a pure_* file of data/processed/pure/genrec/sid), **overrides}; one run per
(item, seed), pure_genrecall_<name>_s<seed>. Every eval_every epochs all users are scored and the metrics and the
recall by item popularity (training clicks of the positive's video) are logged; metrics.json keeps the whole history.
History is the user's clicks on standard exposures before the snapshot (RECALL_RESULTS section 7).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import polars as pl
import torch

from kurec.config import RUNS_DIR
from kurec.pure.data import PURE_DIR, SNAPSHOT
from kurec.pure.evaluate import Evaluator, PureData
from kurec.pure.genrec.model import GEN_DEFAULTS, SidNextItem
from kurec.pure.genrec.recall import click_sequences, gauc_by_item_group, snapshot_scores, with_request_row
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.train import train
from kurec.pure.recall import analysis as an
from kurec.pure.runlog import Run

SID_DIR = PURE_DIR / "genrec" / "sid"
ITEM_EDGES, BUCKETS = [1, 5, 20, 100], ["0", "1-4", "5-19", "20-99", "100+"]
SHOW = ["rand/gauc", "rand/recall@100", "rand/recall@500", "std/recall@100", "std/recall@500", "std/hr@10", "std/ndcg@100", "coverage@100"]
SKIP = ("name", "seeds", "sid", "k")
BASE = {"rope": ["pos", "time"], "pos": "none", "hist_mask": True, "max_len": 50, "epochs": 20, "eval_every": 2, "batch": 256,
        "eval_batch": 256}


def buckets(ev, data, top) -> dict:
    """Recall@100 (rand, std) and recall@500 (rand) by the training clicks of the positive's video: {name: {bucket: [recall, n]}}."""
    item_bucket = np.searchsorted(ITEM_EDGES, data.item_clicks, side="right")
    out = {}
    for gt, k in (("rand", 100), ("std", 100), ("rand", 500)):
        keys = ev.gt[gt][0]
        got = an.bucketed_recall(an.hit_mask(top, keys, data.n_items, k, "cuda"), keys, data.n_items, bucket_of_item=item_bucket)
        out[f"{gt}@{k}"] = {BUCKETS[int(b)]: [float(v[0]), int(v[1])] for b, v in sorted(got.items())}
    return out


def slice_gauc(ev, data, rl) -> dict:
    """rand GAUC inside three slices of the randomly exposed videos, by their training clicks: {slice: [gauc, rows]}.
    Unlike recall@K it does not compare a cold video against the hot ones, only cold against cold for the same user."""
    names = np.array(["<20", "<20", "<20", "20-99", "100+"])[np.searchsorted(ITEM_EDGES, data.item_clicks, side="right")]
    got = gauc_by_item_group(ev.rl_y["click"], rl, ev.rl_u, names[ev.rl_i])
    return {k: [got[k][0], got[k][1]] for k in ("<20", "20-99", "100+") if k in got}


def slice_line(g):
    return "rand GAUC by item clicks: " + " | ".join(f"{k} {v[0]:.4f} (rows={v[1]})" for k, v in g.items())


def line(m):
    return " ".join(f"{k} {m[k]:.4f}" for k in SHOW if k in m)


def bucket_line(b, key="rand@100"):
    return f"{key} by item clicks: " + " | ".join(f"{name} {v[0]:.4f} (n={v[1]})" for name, v in b[key].items())


def refs(names, snap):
    data = PureData()
    ev = Evaluator(data, snap)
    for name in names:
        d = sorted(RUNS_DIR.glob(f"*_{name}"))[-1]
        top, rl = np.load(d / f"top500_{snap}.npy"), np.load(d / f"rl_{snap}.npy")
        m, b = ev.evaluate(top, rl), buckets(ev, data, top)
        print(f"{name:28s} {line(m)}")
        print(f"{'':28s} {slice_line(slice_gauc(ev, data, rl))}")
        for key in b:
            print(f"{'':28s} {bucket_line(b, key)}")


def table(prefix, select_prefix):
    """Mean (std over seeds) per variant of the runs <prefix>_<variant>_s<seed>. The epoch is the one that
    <select_prefix>_<variant>_s<seed> (default: the run itself) selected: for a test-snapshot run pass the prefix of the
    validation-snapshot runs, so that nothing is chosen on the test window."""
    import collections
    runs = collections.defaultdict(dict)
    for d in sorted(RUNS_DIR.glob(f"*_{prefix}_*")):
        if (d / "metrics.json").exists():
            name, seed = d.name.split(f"_{prefix}_")[1].rsplit("_s", 1)
            runs[name][int(seed)] = json.loads((d / "metrics.json").read_text())
    sel = runs
    if select_prefix != prefix:
        sel = collections.defaultdict(dict)
        for d in sorted(RUNS_DIR.glob(f"*_{select_prefix}_*")):
            if (d / "metrics.json").exists():
                name, seed = d.name.split(f"_{select_prefix}_")[1].rsplit("_s", 1)
                sel[name][int(seed)] = json.loads((d / "metrics.json").read_text())
    cell = lambda v: f"{np.mean(v):.4f}" + (f"+-{np.std(v):.4f}" if len(v) > 1 else "")  # noqa: E731
    for by, cols in (("rand/gauc", ["rand/gauc", "slice:<20", "slice:20-99", "slice:100+", "rand/recall@500"]),
                     ("std/recall@100", ["std/recall@100", "std/recall@500", "std/hr@10", "rand/gauc", "coverage@100"])):
        print(f"epoch selected by {by} on {select_prefix}")
        print(f"  {'variant':22s} n | " + " | ".join(f"{c:>15s}" for c in cols) + " | epochs")
        for name, seeds in runs.items():
            rows, eps = [], []
            for seed, m in seeds.items():
                if seed not in sel.get(name, {}):
                    continue
                ep = sel[name][seed]["best"][by]
                h = next(x for x in m["history"] if x["epoch"] == ep)
                rows.append(h)
                eps.append(ep)
            if not rows:
                continue
            get = lambda h, c: h.get("slice_gauc", {}).get(c[6:], [float("nan")])[0] if c.startswith("slice:") else h[c]  # noqa: E731
            print(f"  {name:22s} {len(rows)} | " + " | ".join(f"{cell([get(h, c) for h in rows]):>15s}" for c in cols) + f" | {eps}")


def history_rows(data, t):
    """Clicks on standard exposures strictly before t (u, i, time_ms)."""
    ev = data.ev.filter((pl.col("is_click") == 1) & (pl.col("is_hate") == 0) & (pl.col("is_rand") == 0) & (pl.col("time_ms") < t))
    return ev["u"].to_numpy().astype(np.int64), ev["i"].to_numpy().astype(np.int64), ev["time_ms"].to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--refs", default=None)
    ap.add_argument("--snap", default="valid", choices=["valid", "test"])
    ap.add_argument("--prefix", default="pure_genrecall")
    ap.add_argument("--table", action="store_true", help="summarise the finished runs of --prefix")
    ap.add_argument("--select", default=None, help="--table: take each run's epoch from the runs of this prefix")
    args = ap.parse_args()
    if args.table:
        return table(args.prefix, args.select or args.prefix)
    if args.refs:
        return refs(args.refs.split(","), args.snap)
    device = "cuda"
    data = PureData()
    ev = Evaluator(data, args.snap)
    tp = data.train_pos
    u, i, t = tp["u"].to_numpy().astype(np.int64), tp["i"].to_numpy().astype(np.int64), tp["time_ms"].to_numpy()
    count = np.bincount(u, minlength=data.n_users)
    ok, remap = count[u] >= 2, np.cumsum(count >= 2) - 1  # training users: at least one click to predict
    train_data = SeqData(click_sequences(remap[u[ok]], i[ok], t[ok], int((count >= 2).sum()), data.n_items), device)
    snap_data = SeqData(with_request_row(click_sequences(*history_rows(data, SNAPSHOT[args.snap]), data.n_users, data.n_items),
                                         SNAPSHOT[args.snap]), device)
    prior = torch.log1p(torch.as_tensor(data.item_clicks, dtype=torch.float32))
    print(f"train users {train_data.n_users} clicks {int(ok.sum())} | items {data.n_items} | snapshot {args.snap}")
    for item in json.loads(Path(args.sweep).read_text()):
        cfg0 = {**GEN_DEFAULTS, **BASE, **{k: v for k, v in item.items() if k not in SKIP}}
        codes = torch.as_tensor(np.load(SID_DIR / f"{item['sid']}.npy").astype(np.int64))
        k = item.get("k", int(codes.max()) + 1)
        for seed in item.get("seeds", [0]):
            cfg = {**cfg0, "seed": seed}
            run = Run(f"{args.prefix}_{item['name']}_s{seed}", {**cfg, "sid": item["sid"], "snap": args.snap})
            hist = []

            def on_epoch(model, epoch):
                if epoch % cfg["eval_every"] and epoch != cfg["epochs"]:
                    return
                model.eval()
                with torch.autocast(device, dtype=torch.float16, enabled=bool(cfg["amp"])):
                    top, rl = ev.rank(lambda users: snapshot_scores(model, snap_data, users, prior), k=500, chunk=cfg["eval_batch"])
                m = ev.evaluate(top, rl)
                b, g = buckets(ev, data, top), slice_gauc(ev, data, rl)
                hist.append({"epoch": epoch, **{key: float(v) for key, v in m.items()}, "buckets": b, "slice_gauc": g})
                run.log(f"epoch {epoch:3d} | {line(m)}")
                run.log(f"          | {slice_line(g)}")
                model.train()

            try:
                model, _ = train(cfg, train_data, drop=0, log=run.log, on_epoch=on_epoch,
                                 model_fn=lambda *a: SidNextItem(*a, codes=codes, k=k))
                best = {sel: max(hist, key=lambda h: h[sel]) for sel in ("rand/gauc", "std/recall@100", "rand/recall@500")}
                for sel, h in best.items():
                    run.log(f"BEST by {sel} (epoch {h['epoch']}): {line(h)}")
                    run.log(f"          | {bucket_line(h['buckets'])} || {bucket_line(h['buckets'], 'std@100')}")
                    run.log(f"          | {slice_line(h['slice_gauc'])}")
                run.metrics({"history": hist, "best": {sel: h["epoch"] for sel, h in best.items()},
                             "n_params": sum(p.numel() for p in model.parameters())})
                del model
            except Exception as e:  # keep the sweep alive
                run.log(f"FAILED {type(e).__name__}: {e}")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
