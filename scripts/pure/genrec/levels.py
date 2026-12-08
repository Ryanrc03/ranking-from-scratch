"""Where a tree model loses against the flat head that shares its backbone: the validation target of every user,
split into "which node" and "which item inside the node" (kurec/pure/genrec/evaluate.py: level_report), the node part
by how many history items sit in the node of the target, and the ranking when the node is drawn from a mixture of the
two heads' node distributions (mixed_scores: a = 0 the tree, a = 1 the flat head's nodes with the tree's items inside).

    python scripts/pure/genrec/levels.py --run h1_tie_mask_aux [--seed 0] [--drop 1] [--device cpu]

Needs a run of scripts/pure/genrec/run.py with "save": true and a flat head ("aux_id" > 0).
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
from kurec.pure.genrec.evaluate import evaluate_mixed, level_report
from kurec.pure.genrec.model import GEN_DEFAULTS, SidNextItem
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import summarize

SID_DIR = PURE_DIR / "genrec" / "sid"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", type=int, default=1, help="1 = validation target, 0 = test target")
    ap.add_argument("--prefix", default="pure_gen")
    ap.add_argument("--batch", type=int, default=256)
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
    parts = []
    for users in torch.arange(data.n_users).split(args.batch):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            parts.append({k: v.cpu() for k, v in level_report(model, data.window(users, args.drop, cfg["max_len"])).items()})
    r = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    ok = r["ok"]
    n = int(ok.sum())
    print(f"{d.name}: {n} of {ok.numel()} targets outside their history; nodes of the last inner level: {model.n_prefix[-1]}")
    print(f"{'':6s} | -log p: node   item   total | node in top 1 / 5 / 10 / 50   | item first / top 3 in its node")
    for name in ("tree", "flat"):
        a, b = -r[f"{name}_node"][ok].double(), -r[f"{name}_item"][ok].double()
        nr, ir = r[f"{name}_node_rank"][ok], r[f"{name}_item_rank"][ok]
        tops = " / ".join(f"{float((nr <= k).double().mean()):.3f}" for k in (1, 5, 10, 50))
        print(f"{name:6s} | {a.mean():12.3f} {b.mean():6.3f} {(a + b).mean():7.3f} | {tops} | {float((ir <= 1).double().mean()):.3f} / {float((ir <= 3).double().mean()):.3f}")
    out = {name: {"node_nll": float(-r[f"{name}_node"][ok].double().mean()), "item_nll": float(-r[f"{name}_item"][ok].double().mean())}
           for name in ("tree", "flat")}
    t = r["touched"][ok]
    out["touched"] = {}
    print("history items in the node of the target | share of the targets | -log p of the node: tree  flat")
    for name, m in (("none", t == 0), ("one", t == 1), ("two or more", t >= 2)):
        row = {"share": float(m.double().mean()), **{h: float(-r[f"{h}_node"][ok][m].double().mean()) for h in ("tree", "flat")}}
        out["touched"][name] = row
        print(f"{name:39s} | {row['share']:20.3f} | {row['tree']:28.3f} {row['flat']:5.3f}")
    out["mixed"] = {}
    print("node from tree^(1 - a) * flat^a, item inside from the tree:")
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            m = summarize(evaluate_mixed(model, data, args.drop, a, args.batch))
        out["mixed"][str(a)] = {k: m[k] for k in ("hr@10", "ndcg@10")}
        print(f"  a = {a:4.2f}: hr@10 {m['hr@10']:.4f} ndcg@10 {m['ndcg@10']:.4f}")
    (d / f"levels_drop{args.drop}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
