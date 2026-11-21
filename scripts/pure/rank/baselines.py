"""Reference points for the ranker that need no training: single counters on the exposure rows, and the retrieval order
or a counter as the snapshot ranking of the retrieval candidates.

    python scripts/pure/rank/baselines.py [--final] [--width 200]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.config import RUNS_DIR
from kurec.metrics import gauc
from kurec.pure.evaluate import Evaluator, PureData
from kurec.pure.rank.data import PRIOR_N, RankData
from kurec.pure.rank.evaluate import rerank
from kurec.pure.runlog import Run

CANDS = "20261118_095521_pure_recall_merge_k1000/top1000_{split}_rrf_tt_std_x4.npy"
KEEP = ["std/hr@10", "std/ndcg@10", "std/recall@10", "std/recall@50", "std/recall@100", "rand/recall@50", "rand/recall@100",
        "std_lv/ndcg@10", "std_lv/recall@50", "rand/gauc", "rand/gauc_lv"]


def counters(d: RankData, u, i, t) -> dict[str, torch.Tensor]:
    r, p = d.raw(u, i, t), d.p0
    return {
        "item clicks": r["i_click"].float(), "item exposures": r["i_n"].float(),
        "item click rate": (r["i_click"] + PRIOR_N * p["click"]) / (r["i_n"] + PRIOR_N),
        "item long-view rate": (r["i_lv"] + PRIOR_N * p["lv"]) / (r["i_n"] + PRIOR_N),
        "item clicks, last day": r["i_click1d"].float(),
        "user x tag click rate": (r["ut_click"] + PRIOR_N * p["click"]) / (r["ut_n"] + PRIOR_N),
        "user x tag exposures": r["ut_n"].float(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--width", type=int, default=200)
    args = ap.parse_args()
    pure = PureData()
    d = RankData.from_pure(pure)
    run = Run("pure_rank_baselines", {"width": args.width, "final": args.final})
    out = {}
    for split in (["valid", "test"] if args.final else ["valid"]):
        res = {}
        for ruler in ("std", "rand"):
            rows = d.rows[f"{split}_{ruler}"]
            y, g = rows["y"].cpu().numpy(), rows["u"].cpu().numpy()
            for name, s in counters(d, rows["u"], rows["i"], rows["t"]).items():
                s = s.cpu().numpy()
                res[f"rows/{name}/{ruler}"] = {"gauc_click": gauc(y[:, 0], s, g), "gauc_lv": gauc(y[:, 1], s, g)}
                run.log(f"{split} rows {ruler:4s} {name:24s} GAUC click {res[f'rows/{name}/{ruler}']['gauc_click']:.4f} "
                        f"lv {res[f'rows/{name}/{ruler}']['gauc_lv']:.4f}")
        ev = Evaluator(pure, split)
        cands = np.load(RUNS_DIR / CANDS.format(split=split))[:, :args.width]
        rl_u, rl_i = torch.as_tensor(ev.rl_u, device="cuda"), torch.as_tensor(ev.rl_i, device="cuda")
        tt = lambda u: torch.full_like(u, ev.t)  # noqa: E731
        m = ev.evaluate(cands[:, :100])
        res["funnel/retrieval order"] = {k: m[k] for k in KEEP if k in m}
        for name in ("item clicks", "item click rate", "item clicks, last day"):
            top = rerank(cands, lambda u, i, n=name: counters(d, u, i, tt(u))[n], k=100)
            m = ev.evaluate(top, counters(d, rl_u, rl_i, tt(rl_u))[name].cpu().numpy())
            res[f"funnel/{name}"] = {k: m[k] for k in KEEP if k in m}
        for name in [k for k in res if k.startswith("funnel/")]:
            run.log(f"{split} {name:32s} " + " ".join(f"{k} {v:.4f}" for k, v in res[name].items()))
        out[split] = res
        del ev
        torch.cuda.empty_cache()
    run.metrics(out)


if __name__ == "__main__":
    main()
