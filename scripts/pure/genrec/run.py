"""Runs of the generative (semantic-ID) models on the public next-item benchmark. A sweep file is a JSON list of
{"name": ..., "seeds": [...], "sid": "<file in data/processed/pure/genrec/sid, without .npy>", **overrides}; one run
per (item, seed), named pure_gen_<name>_s<seed>.

    python scripts/pure/genrec/run.py --sweep configs/pure/genrec/sweeps/a0_sid.json
    python scripts/pure/genrec/run.py --sweep ... --final

Validation phase: train on every sequence without its last two rows, evaluate the second-to-last row every eval_every
epochs, keep the weights of the best ndcg@10. That model also scores the last row as it is ("test_noretrain": the test
target, by a model that never trained on the validation row), with exact scoring and with beam search at the widths of
"beam". --final then retrains from scratch without the last row only, for the selected number of epochs, and scores the
last row once (the protocol of scripts/pure/nextitem/run.py, comparable with its numbers).
"save": true keeps the validation-phase weights (model.pt); "init": "<variant>" starts the validation phase from the
saved weights of that variant (same seed), e.g. a reinforcement stage after the supervised one.
A model with a flat head ("aux_id" > 0) is also scored through it ("flat") and as generate-then-rank at the beam widths
of "hybrid" (default 50): the metrics go to <phase>["heads"], the ranks to ranks_<phase>_<head>.npy.
"twopass": [[m, c], ...] also scores a "protos_tie" model with its cluster step in two passes (the first m items of
every cluster, then all items of the c best clusters; no training involved): <phase>["twopass"]["<m>x<c>"] and
ranks_<phase>_twopass<m>x<c>.npy. [m, c, "bias"] takes the m items by the item-by-time bias of the request instead of
the tree's order (key "<m>x<c>bias").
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
from kurec.pure.data import PURE_DIR
from kurec.pure.genrec.evaluate import (evaluate_beam, evaluate_flat, evaluate_hybrid, evaluate_prefiltered, evaluate_raw,
                                        output_dot_products)
from kurec.pure.genrec.model import GEN_DEFAULTS, SidNextItem
from kurec.pure.nextitem.data import SeqData
from kurec.pure.nextitem.evaluate import evaluate, summarize
from kurec.pure.nextitem.train import train
from kurec.pure.runlog import Run

SID_DIR = PURE_DIR / "genrec" / "sid"
SHOW = ["hr@10", "ndcg@10", "hr@50", "ndcg@50", "mrr"]
SKIP = ("name", "seeds", "final_epochs", "sid", "beam", "k", "save", "init", "hybrid", "twopass")


def finished(name):
    done = [d for d in sorted(RUNS_DIR.glob(f"*_{name}")) if (d / "metrics.json").exists()]
    return json.loads((done[-1] / "metrics.json").read_text()) if done else None


def saved(name):
    done = [d for d in sorted(RUNS_DIR.glob(f"*_{name}")) if (d / "model.pt").exists()]
    if not done:
        raise FileNotFoundError(f"no saved weights for {name}")
    return torch.load(done[-1] / "model.pt", map_location="cpu")


def fmt(m):
    return " ".join(f"{k} {m[k]:.4f}" for k in SHOW)


def beams(model, data, drop, widths, batch, exact):
    """Beam-search metrics per width, and how often the beam keeps a target that exact scoring ranks in the top 10."""
    out = {}
    for width in widths:
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            r = evaluate_beam(model, data, drop, width, batch)
        m = summarize(r)
        top = exact <= 10
        out[str(width)] = {**m, "kept_top10": float((r[top] <= data.n_items).mean()), "seconds": time.time() - t0}
    return out


def heads(model, data, drop, cfg, widths, run, tag):
    """Metrics of the flat head and of generate-then-rank, for a tree model that has a flat head; of the raw-state query
    ("raw"), for a flat model trained with it as one more query (out_mlp or out_mix, with out_aux)."""
    todo = {}
    if cfg["out"] == "sid" and cfg.get("aux_id", 0.0) > 0:
        todo = {"flat": lambda: evaluate_flat(model, data, drop, cfg["eval_batch"]),
                **{f"hybrid{w}": (lambda w=w: evaluate_hybrid(model, data, drop, w, cfg["eval_batch"])) for w in widths}}
    elif cfg["out"] == "id" and (cfg.get("out_mlp") or cfg.get("out_mix", 0) > 1) and cfg.get("out_aux", 0.0) > 0:
        todo = {"raw": lambda: evaluate_raw(model, data, drop, cfg["eval_batch"])}
    if not todo:
        return None
    out = {}
    with torch.autocast("cuda", dtype=torch.float16, enabled=bool(cfg["amp"]) and torch.cuda.is_available()):
        for name, fn in todo.items():
            r = fn()
            np.save(run.dir / f"ranks_{tag}_{name}.npy", r.astype(np.int32))
            out[name] = summarize(r)
    run.log(f"{tag} heads " + " | ".join(f"{k}: hr@10 {m['hr@10']:.4f} ndcg@10 {m['ndcg@10']:.4f}" for k, m in out.items()))
    return out


def twopass(model, data, drop, pairs, cfg, exact, run, tag):
    """Metrics with the cluster step in two passes per (first, keep) pair, the share of the exact top-10 hits that
    survive and the output-side dot products per request (the flat softmax: one per item)."""
    out, k = {}, int(model.allowed0[0].sum())
    with torch.autocast("cuda", dtype=torch.float16, enabled=bool(cfg["amp"]) and torch.cuda.is_available()):
        for first, keep, *by in pairs:
            name = f"{first}x{keep}{by[0] if by else ''}"
            r = evaluate_prefiltered(model, data, drop, first, keep, cfg["eval_batch"], *by)
            np.save(run.dir / f"ranks_{tag}_twopass{name}.npy", r.astype(np.int32))
            out[name] = {**summarize(r), "kept_top10": float((r[exact <= 10] <= 10).mean()),
                         "dot": output_dot_products(data.n_items, k, first, keep)}
    run.log(f"{tag} two-pass " + " | ".join(f"{k}: hr@10 {m['hr@10']:.4f} ndcg@10 {m['ndcg@10']:.4f} kept {m['kept_top10']:.3f}" for k, m in out.items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--prefix", default="pure_gen")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = SeqData.load(device=device)
    for item in json.loads(Path(args.sweep).read_text()):
        cfg0 = {**GEN_DEFAULTS, **{k: v for k, v in item.items() if k not in SKIP}}
        codes = torch.as_tensor(np.load(SID_DIR / f"{item['sid']}.npy").astype(np.int64))
        k = item.get("k", int(codes.max()) + 1)
        make = lambda *a: SidNextItem(*a, codes=codes, k=k)  # noqa: E731
        widths = item.get("beam", [])
        hyb = item.get("hybrid", [50])
        two = item.get("twopass", [])
        for seed in item.get("seeds", [cfg0["seed"]]):
            name = f"{args.prefix}_{item['name']}_s{seed}"
            if args.resume and finished(name) is not None:
                continue
            cfg = {**cfg0, "seed": seed}
            run = Run(name, {**cfg, **{f: item[f] for f in ("sid", "beam", "final_epochs") if f in item}})
            try:
                out, t0 = {}, time.time()
                epochs = item.get("final_epochs")
                if epochs is None:
                    init = saved(f"{args.prefix}_{item['init']}_s{seed}") if "init" in item else None
                    model, hist = train(cfg, data, drop=2, eval_drop=1, log=run.log, model_fn=make, keep_best=True, init=init)
                    if item.get("save"):
                        torch.save(model.state_dict(), run.dir / "model.pt")
                    best = max(hist, key=lambda h: h["ndcg@10"])
                    epochs = best["epoch"]
                    out["valid"] = {"history": hist, "best": best, "seconds": time.time() - t0}
                    out["n_params"] = sum(p.numel() for p in model.parameters())
                    run.log(f"VALID best epoch {epochs}: {fmt(best)}")
                    with torch.autocast(device, dtype=torch.float16, enabled=bool(cfg["amp"]) and device == "cuda"):
                        ranks_v = evaluate(model, data, 1, cfg["eval_batch"])
                        ranks = evaluate(model, data, 0, cfg["eval_batch"])
                    np.save(run.dir / "ranks_valid.npy", ranks_v.astype(np.int32))
                    np.save(run.dir / "ranks_test_noretrain.npy", ranks.astype(np.int32))
                    out["test_noretrain"] = {"epochs": epochs, "final": summarize(ranks)}
                    for tag, drop in (("valid", 1), ("test_noretrain", 0)):
                        h = heads(model, data, drop, cfg, hyb, run, tag)
                        if h is not None:
                            out[tag]["heads"] = h
                    if widths:
                        out["valid"]["beam"] = beams(model, data, 1, widths, cfg["eval_batch"], ranks_v)
                        run.log("VALID beam " + " | ".join(f"{w}: hr@10 {m['hr@10']:.4f} ndcg@10 {m['ndcg@10']:.4f} kept {m['kept_top10']:.3f}"
                                                           for w, m in out["valid"]["beam"].items()))
                    if two:
                        out["valid"]["twopass"] = twopass(model, data, 1, two, cfg, ranks_v, run, "valid")
                    del model
                if args.final or "final_epochs" in item:
                    t1 = time.time()
                    model, hist = train({**cfg, "epochs": epochs, "patience": 0}, data, drop=1, eval_drop=0, log=run.log, model_fn=make)
                    with torch.autocast(device, dtype=torch.float16, enabled=bool(cfg["amp"]) and device == "cuda"):
                        ranks = evaluate(model, data, 0, cfg["eval_batch"])
                    np.save(run.dir / "ranks_test.npy", ranks.astype(np.int32))
                    out["test"] = {"epochs": epochs, "final": summarize(ranks), "history": hist,
                                   "peek": max(hist, key=lambda h: h["ndcg@10"]), "seconds": time.time() - t1}
                    out["n_params"] = sum(p.numel() for p in model.parameters())
                    run.log(f"TEST  after {epochs} epochs: {fmt(out['test']['final'])}")
                    if getattr(model, "repeat", None) is not None:  # the learned scalars of the repeat-cluster bias
                        out["test"]["repeat"] = [float(v) for v in model.repeat.detach().cpu()]
                        run.log("TEST  repeat bias (cluster touched 0, 1, 2, 3-4, 5-8, 9+ times): " + " ".join(f"{v:+.3f}" for v in out["test"]["repeat"]))
                    h = heads(model, data, 0, cfg, hyb, run, "test")
                    if h is not None:
                        out["test"]["heads"] = h
                    if widths:
                        out["test"]["beam"] = beams(model, data, 0, widths, cfg["eval_batch"], ranks)
                        run.log("TEST  beam " + " | ".join(f"{w}: hr@10 {m['hr@10']:.4f} ndcg@10 {m['ndcg@10']:.4f} kept {m['kept_top10']:.3f}"
                                                           for w, m in out["test"]["beam"].items()))
                    if two:
                        out["test"]["twopass"] = twopass(model, data, 0, two, cfg, ranks, run, "test")
                    del model
                run.metrics(out)
            except Exception as e:  # keep the sweep alive
                run.log(f"FAILED {type(e).__name__}: {e}")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
