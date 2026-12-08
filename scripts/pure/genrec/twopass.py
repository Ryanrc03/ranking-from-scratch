"""The cluster step of a saved "protos_tie" model in two passes (kurec/pure/genrec/evaluate.py: prefiltered_scores):
pass 1 scores every cluster from its own vector and its first m unseen items and keeps the best C clusters, pass 2
scores only those with all their items. No training: the same weights, a cheaper first step. Prints hr@10 / ndcg@10 of
the items ranked that way, the share of the exact top-10 hits that survive, how often the target's cluster is kept, and
the dot products of the output side per request (the flat softmax costs one per item).

    python scripts/pure/genrec/twopass.py --run h7_pt30_aux [--seed 0] [--drop 1] [--device cpu]
    python scripts/pure/genrec/twopass.py --run h11_pt30_aux_c --by count,bias     # pass 1 on the items the day's bias pushes most
    python scripts/pure/genrec/twopass.py --run h7_pt30_aux --shortlist 1024,2048,3020   # control: the flat head on the N most shown items

Needs a run of scripts/pure/genrec/run.py with "save": true and "protos_tie" > 0. Writes twopass_drop<d>.json into the run.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.config import RUNS_DIR
from kurec.pure.data import PURE_DIR
from kurec.pure.genrec.evaluate import evaluate_flat, evaluate_prefiltered, evaluate_shortlist, output_dot_products
from kurec.pure.genrec.model import GEN_DEFAULTS, SidNextItem
from kurec.pure.genrec.sid import rows_per_item
from kurec.pure.nextitem.data import NEXT_DIR, SeqData
from kurec.pure.nextitem.evaluate import evaluate, summarize

SID_DIR = PURE_DIR / "genrec" / "sid"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", type=int, default=1, help="1 = validation target, 0 = test target")
    ap.add_argument("--prefix", default="pure_gen")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--first", default="0,1,2,4,8")
    ap.add_argument("--keep", default="8,16,32,64,128")
    ap.add_argument("--by", default="count", help="count: pass 1 reads the most shown items; bias: those the request's item-by-time bias pushes most")
    ap.add_argument("--beam", type=int, default=50, help="clusters the last step expands (for the cost column only)")
    ap.add_argument("--shortlist", default="", help="control instead of the two passes: the flat head scores only the N most shown items (comma-separated N)")
    ap.add_argument("--device", default=None, help="cpu to leave the GPU to a training run")
    args = ap.parse_args()
    d = [x for x in sorted(RUNS_DIR.glob(f"*_{args.prefix}_{args.run}_s{args.seed}")) if (x / "model.pt").exists()][-1]
    saved = json.loads((d / "config.json").read_text())
    cfg = {**GEN_DEFAULTS, **{k: v for k, v in saved.items() if k in GEN_DEFAULTS}}
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = SeqData.load(device=device)
    codes = torch.as_tensor(np.load(SID_DIR / f"{saved['sid']}.npy").astype(np.int64))
    model = SidNextItem(cfg, data.n_items, data.t_min, data.t_max, data.n_users, codes=codes, k=int(codes.max()) + 1).to(device)
    model.load_state_dict(torch.load(d / "model.pt", map_location=device, weights_only=True))
    k, cap = int(model.allowed0[0].sum()), model.tied

    def run(fn, *a, **kw):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            return fn(model, data, args.drop, *a, args.batch, **kw)

    exact = run(evaluate)
    m, top, inside = summarize(exact), exact <= 10, exact <= data.n_items
    if args.shortlist:
        return shortlist(args, d, model, data, run, m, top)
    flat = data.n_items
    full = output_dot_products(flat, k, cap, beam=args.beam)
    print(f"{d.name}: {k} clusters, up to {cap} items speak for one; exact hr@10 {m['hr@10']:.4f} ndcg@10 {m['ndcg@10']:.4f}; "
          f"dot products per request: flat softmax {flat}, one pass with all items {full} ({full / flat:.0%})")
    out = {"exact": {x: m[x] for x in ("hr@10", "ndcg@10")}, "dot_flat": flat, "dot_full": full, "clusters": k, "cap": cap, "rows": []}
    print("pass 1 reads       | clusters kept | hr@10  ndcg@10 | exact top-10 hits kept | target's cluster kept | dot products (of the flat softmax)")
    for by in args.by.split(","):
        for first in [int(x) for x in args.first.split(",")]:
            if by != "count" and first == 0:
                continue  # the cluster vectors alone: the same pass whatever the order of the items
            for keep in [int(x) for x in args.keep.split(",")]:
                r = run(evaluate_prefiltered, first, keep, by=by)
                s, cost = summarize(r), output_dot_products(flat, k, first, keep, args.beam)
                row = {"by": by, "first": first, "keep": keep, "hr@10": s["hr@10"], "ndcg@10": s["ndcg@10"], "kept_top10": float((r[top] <= 10).mean()),
                       "cluster_kept": float((r[inside] <= data.n_items).mean()), "dot": cost}
                out["rows"].append(row)
                print(f"vector + {first:2d} ({by:5s}) | {keep:13d} | {s['hr@10']:.4f} {s['ndcg@10']:.4f} | {row['kept_top10']:22.3f} | {row['cluster_kept']:21.3f} | "
                      f"{cost:5d} ({cost / flat:.0%})")
    name = f"twopass_drop{args.drop}" + ("" if args.by == "count" else "_" + args.by.replace(",", "_"))
    (d / f"{name}.json").write_text(json.dumps(out, indent=1))


def shortlist(args, d, model, data, run, m, top):
    """The control: the flat head of the same model on the N most shown items (one dot product per listed item)."""
    with np.load(NEXT_DIR / "seq.npz") as z:  # the rows the model was trained on: without the target and what follows it
        count = rows_per_item(z["offset"], z["item"], data.n_items, drop=args.drop + 1)
    order = torch.as_tensor(np.argsort(-count, kind="stable") + 1)
    f = summarize(run(evaluate_flat))
    print(f"{d.name}: tree hr@10 {m['hr@10']:.4f} ndcg@10 {m['ndcg@10']:.4f}; flat head on all {data.n_items} items hr@10 {f['hr@10']:.4f} ndcg@10 {f['ndcg@10']:.4f}")
    out = {"exact": {x: m[x] for x in ("hr@10", "ndcg@10")}, "flat": {x: f[x] for x in ("hr@10", "ndcg@10")}, "rows": []}
    print("items scored | hr@10  ndcg@10 | top-10 hits of the tree kept | targets listed | share of the training rows")
    for n in [int(x) for x in args.shortlist.split(",")]:
        r = run(evaluate_shortlist, order[:n])
        s = summarize(r)
        row = {"items": n, "hr@10": s["hr@10"], "ndcg@10": s["ndcg@10"], "kept_top10": float((r[top] <= 10).mean()),
               "target_listed": float((r <= data.n_items).mean()), "row_share": float(count[order[:n].numpy() - 1].sum() / count.sum()), "dot": n}
        out["rows"].append(row)
        print(f"{n:5d} ({n / data.n_items:4.0%}) | {s['hr@10']:.4f} {s['ndcg@10']:.4f} | {row['kept_top10']:28.3f} | {row['target_listed']:14.3f} | {row['row_share']:.3f}")
    (d / f"shortlist_drop{args.drop}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
