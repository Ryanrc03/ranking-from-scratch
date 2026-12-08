"""What a trained two-level model uses, read off at inference without retraining: the same weights scored with the
cluster vector left out of the cluster score ("node_vec": false), with both steps reading the query MLP of one level
(kurec/pure/genrec/model.py: one_head_state) or the average of the two ("head": "mean", the ensemble of the two
queries), and with both. Exact scoring of the validation (or test) target; the
paired user bootstrap is against the model as trained. Each reading also gets the target's -log p split into "its
cluster" and "inside its cluster" (level_report): which query is good at which step. And how far apart the two queries
are (query_geometry), and how much probability each head gives to the clusters the history has already touched next to
how often the target falls there (touched_calibration).

    python scripts/pure/genrec/reread.py --run h7_pt30_aux [--seed 0] [--drop 1] [--device cpu]
    python scripts/pure/genrec/reread.py --run h7_pt30_aux --vector-gain    what the cluster vectors add to the target's
                                                                           log-probability, by how many distinct history
                                                                           items sit in its cluster (vector_gain)
    python scripts/pure/genrec/reread.py --run h7_pt30_aux --repeat=-0.18,0.13,0.22,0.28,0.35,0.45
                                                                           only the flat head plus those scalars by how many
                                                                           history rows sit in the item's cluster (count_bonus)
    python scripts/pure/genrec/reread.py --run h7_pt30_aux --seen-mass      only the flat head with the mass of the watched
                                                                           items kept in their cluster (seen_mass_bonus),
                                                                           added to the stored reread_drop<k>.json

Needs a run of scripts/pure/genrec/run.py with "save": true, "protos_tie" and one query MLP per level. A hint about
where the trained model keeps its information, not a substitute for retraining each variant (docs/GENREC3_GAIN.zh-CN.md).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.config import RUNS_DIR
from kurec.metrics import rank_metrics
from kurec.pure.data import PURE_DIR
from kurec.pure.genrec.evaluate import evaluate_flat, level_report, query_geometry, touched_calibration, vector_gain
from kurec.pure.genrec.model import GEN_DEFAULTS, SidNextItem, one_head_state
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import evaluate, summarize
from kurec.pure.recall.analysis import paired_bootstrap

SID_DIR = PURE_DIR / "genrec" / "sid"
VARIANTS = [("as trained", {}, None),
            ("no cluster vector in the cluster score", {"node_vec": False}, None),
            ("both steps read the MLP of step 1", {"head": "shared"}, 0),
            ("both steps read the MLP of step 2", {"head": "shared"}, 1),
            ("MLP of step 1 for both, no cluster vector", {"head": "shared", "node_vec": False}, 0),
            ("MLP of step 2 for both, no cluster vector", {"head": "shared", "node_vec": False}, 1),
            ("both steps read the mean of the two MLPs", {"head": "mean"}, None),
            ("mean of the two MLPs for both, no cluster vector", {"head": "mean", "node_vec": False}, None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", type=int, default=1, help="1 = validation target, 0 = test target")
    ap.add_argument("--prefix", default="pure_gen")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default=None, help="cpu to leave the GPU to a training run")
    ap.add_argument("--seen-mass", action="store_true", help="only the flat head read with seen_mass_bonus x 0.25 / 0.5 / 1")
    ap.add_argument("--repeat", default="", help="six scalars a,b,c,d,e,f (history rows in the item's cluster: 0, 1, 2, 3-4, 5-8, "
                                                 "9+): only the flat head read with them x 0.1 / 0.25 / 0.5 / 1 added (count_bonus)")
    ap.add_argument("--vector-gain", action="store_true", help="only the reading of evaluate.vector_gain, by bucket of touched")
    args = ap.parse_args()
    d = [x for x in sorted(RUNS_DIR.glob(f"*_{args.prefix}_{args.run}_s{args.seed}")) if (x / "model.pt").exists()][-1]
    saved = json.loads((d / "config.json").read_text())
    base = {**GEN_DEFAULTS, **{k: v for k, v in saved.items() if k in GEN_DEFAULTS}}
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = SeqData.load(device=device)
    codes = torch.as_tensor(np.load(SID_DIR / f"{saved['sid']}.npy").astype(np.int64))
    state = torch.load(d / "model.pt", map_location=device, weights_only=True)

    def score(fn, model):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            r = fn(model, data, args.drop, args.batch)
        return summarize(r), rank_metrics(r, (10,), 2500)["ndcg@10"]

    def line(name, m, per, ref):
        row = {"hr@10": m["hr@10"], "ndcg@10": m["ndcg@10"]}
        if ref is not None:
            diff, lo, hi = paired_bootstrap(per, ref, 2000)
            row.update(diff=float(diff), lo=float(lo), hi=float(hi))
        tail = f"  {row['diff']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}]" if ref is not None else ""
        print(f"{name:42s} hr@10 {m['hr@10']:.4f} ndcg@10 {m['ndcg@10']:.4f}{tail}", flush=True)
        return row

    def steps(model, head="tree"):
        """The target's -log p split into "its cluster" and "inside the cluster" (level_report), mean over the users
        whose target is outside their history; how often the cluster is in the top 10 and the item first in its cluster."""
        parts = []
        for users in torch.arange(data.n_users).split(args.batch):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                parts.append({k: v.cpu() for k, v in level_report(model, data.window(users, args.drop, base["max_len"])).items()})
        r = {k: torch.cat([x[k] for x in parts]) for k in parts[0]}
        ok = r["ok"]
        row = {"node_nll": float(-r[f"{head}_node"][ok].double().mean()), "item_nll": float(-r[f"{head}_item"][ok].double().mean()),
               "node_top10": float((r[f"{head}_node_rank"][ok] <= 10).double().mean()),
               "item_first": float((r[f"{head}_item_rank"][ok] <= 1).double().mean())}
        print(f"{'':42s} -log p: cluster {row['node_nll']:.4f} item {row['item_nll']:.4f} | cluster in top 10 {row['node_top10']:.4f}, "
              f"item first in its cluster {row['item_first']:.4f}", flush=True)
        return row

    out, ref, flat = {}, None, base.get("aux_id", 0.0) > 0  # level_report reads both heads
    print(f"{d.name}, drop {args.drop}; ndcg@10 against the model as trained, paired over users")
    if args.vector_gain:  # full precision: the differences are a few hundredths of a nat
        model = SidNextItem(base, data.n_items, data.t_min, data.t_max, data.n_users, codes=codes, k=int(codes.max()) + 1).to(device)
        model.load_state_dict(state)
        parts = [{k: v.cpu() for k, v in vector_gain(model, data.window(users, args.drop, base["max_len"])).items()}
                 for users in torch.arange(data.n_users).split(args.batch)]
        r = {k: torch.cat([x[k] for x in parts]).numpy() for k in parts[0]}
        ok = r["ok"]
        gain, bonus, touched = (r["with"][ok] - r["without"][ok]).astype(np.float64), r["bonus"][ok].astype(np.float64), r["touched"][ok]
        rng, rows = np.random.default_rng(0), []
        print(f"{d.name}, drop {args.drop}: what the cluster vectors add, by the distinct history items in the target's cluster")
        for lo, hi, label in ((0, 0, "0"), (1, 1, "1"), (2, 4, "2-4"), (5, 10 ** 9, "5+"), (0, 10 ** 9, "all")):
            m = (touched >= lo) & (touched <= hi)
            n = int(m.sum())
            q = np.quantile(gain[m][rng.integers(0, n, (2000, n))].mean(1), [0.025, 0.975])
            rows.append({"bucket": label, "share": n / len(gain), "bonus": float(bonus[m].mean()), "bonus_sd": float(bonus[m].std()),
                         "gain": float(gain[m].mean()), "lo": float(q[0]), "hi": float(q[1])})
            print(f"{label:4s} {n / len(gain):6.1%} of the users | bonus of the target's cluster {bonus[m].mean():.3f} (sd {bonus[m].std():.3f}) | "
                  f"change of the target's log-probability {gain[m].mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]", flush=True)
        between = sum(x["share"] * (x["bonus"] - bonus.mean()) ** 2 for x in rows[:4]) / bonus.var()
        print(f"share of the variance of the bonus that the four buckets explain: {between:.1%}", flush=True)
        f = d / f"reread_drop{args.drop}.json"
        f.write_text(json.dumps({**(json.loads(f.read_text()) if f.exists() else {}), "vector gain": {"rows": rows, "between": float(between)}},
                                indent=1))
        return
    if args.repeat:
        values = [float(v) for v in args.repeat.split(",")]
        model = SidNextItem(base, data.n_items, data.t_min, data.t_max, data.n_users, codes=codes, k=int(codes.max()) + 1).to(device)
        model.load_state_dict(state)
        m, ref = score(evaluate, model)
        line("as trained", m, ref, None)
        m, per_flat = score(evaluate_flat, model)
        line("flat head (the raw state as the query)", m, per_flat, ref)
        for a in (0.1, 0.25, 0.5, 1.0):
            key = f"flat head, count bonus x{a}"
            m, per = score(lambda mo, da, dr, ba: evaluate_flat(mo, da, dr, ba, repeat=[a * v for v in values]), model)  # noqa: B023
            out[key] = line(key, m, per, ref)
            diff, lo, hi = paired_bootstrap(per, per_flat, 2000)
            out[key].update(vs_flat=float(diff), vs_flat_lo=float(lo), vs_flat_hi=float(hi), values=values)
            print(f"{'':42s} against the flat head: {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
        f = d / f"reread_drop{args.drop}.json"
        f.write_text(json.dumps({**(json.loads(f.read_text()) if f.exists() else {}), **out}, indent=1))
        return
    if args.seen_mass:
        model = SidNextItem(base, data.n_items, data.t_min, data.t_max, data.n_users, codes=codes, k=int(codes.max()) + 1).to(device)
        model.load_state_dict(state)
        m, ref = score(evaluate, model)
        line("as trained", m, ref, None)
        m, per_flat = score(evaluate_flat, model)
        line("flat head (the raw state as the query)", m, per_flat, ref)
        for a in (0.25, 0.5, 1.0):
            key = f"flat head, seen mass kept in its cluster x{a}"
            m, per = score(lambda mo, da, dr, ba: evaluate_flat(mo, da, dr, ba, seen_mass=a), model)  # noqa: B023
            out[key] = line(key, m, per, ref)
            diff, lo, hi = paired_bootstrap(per, per_flat, 2000)
            out[key].update(vs_flat=float(diff), vs_flat_lo=float(lo), vs_flat_hi=float(hi))
            print(f"{'':42s} against the flat head: {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
        f = d / f"reread_drop{args.drop}.json"
        f.write_text(json.dumps({**(json.loads(f.read_text()) if f.exists() else {}), **out}, indent=1))
        return
    for name, kw, lv in VARIANTS:
        model = SidNextItem({**base, **kw}, data.n_items, data.t_min, data.t_max, data.n_users, codes=codes,
                            k=int(codes.max()) + 1).to(device)
        model.load_state_dict(state if lv is None else one_head_state(state, lv))
        m, per = score(evaluate, model)
        out[name] = line(name, m, per, ref)
        if flat:
            out[name].update(steps(model))
        if ref is None:
            ref = per
            if flat:
                out["flat head"] = line("flat head (the raw state as the query)", *score(evaluate_flat, model), ref)
                out["flat head"].update(steps(model, "flat"))
            parts = [query_geometry(model, data.window(users, args.drop, base["max_len"]))
                     for users in torch.arange(data.n_users).split(args.batch)]
            geo = {k: float(torch.cat([p[k] for p in parts]).float().mean()) for k in parts[0]}
            out["geometry"] = geo
            print(f"the two queries: cos(z1, z2) {geo['cos12']:.3f}, cos(z1, u) {geo['cos1u']:.3f}, cos(z2, u) {geo['cos2u']:.3f}; "
                  f"norms z1 {geo['norm1']:.2f}, z2 {geo['norm2']:.2f}, u {geo['normu']:.2f}", flush=True)
            if flat:  # the probability each head gives to the clusters the history touched 0 / 1 / 2-4 / 5+ times
                parts = []
                for users in torch.arange(data.n_users).split(args.batch):
                    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                        parts.append({k: v.cpu() for k, v in touched_calibration(model, data.window(users, args.drop, base["max_len"])).items()})
                r = {k: torch.cat([x[k] for x in parts]) for k in parts[0]}
                ok = r["ok"]
                cal = {"buckets": ["0", "1", "2-4", "5+"],
                       "target": [float((r["target"][ok] == b).double().mean()) for b in range(4)],
                       "tree": r["tree_mass"][ok].double().mean(0).tolist(), "flat": r["flat_mass"][ok].double().mean(0).tolist(),
                       "nodes": r["nodes"][ok].double().mean(0).tolist()}
                out["touched"] = cal
                print("clusters the history touched 0 / 1 / 2-4 / 5+ times: share of the targets "
                      + " / ".join(f"{x:.4f}" for x in cal["target"]) + "; tree head's mass " + " / ".join(f"{x:.4f}" for x in cal["tree"])
                      + "; flat head's mass " + " / ".join(f"{x:.4f}" for x in cal["flat"])
                      + "; clusters " + " / ".join(f"{x:.1f}" for x in cal["nodes"]), flush=True)
    (d / f"reread_drop{args.drop}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
