"""Where the candidate token of a sequence-transformer ranker looks (tf_mode target; run saved with --save-model).

    python scripts/pure/rank/attention.py --run fin5_e0_bst --seed 0 --split valid --rows rand

Prints, per layer (heads averaged), the weight the candidate keeps on itself and the relative weight of events by
recency rank, feedback, time gap, same tag as the candidate and same video as the candidate (1.0 = a uniform spread
over the row's events). Writes attention_<split>_<rows>.json into the run directory.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from kurec.config import RUNS_DIR
from kurec.pure.evaluate import PureData
from kurec.pure.rank.analysis import attention_profile, collect
from kurec.pure.rank.data import RankData
from kurec.pure.rank.model import DEFAULTS, Ranker

FB = {0: "未点击", 1: "点击", 2: "长观看"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="variant name")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--rows", default="rand", choices=["std", "rand"])
    ap.add_argument("--batch", type=int, default=8192)
    a = ap.parse_args()
    run = collect(RUNS_DIR)[a.run][a.seed]
    cfg = {**DEFAULTS, **json.loads((run / "config.json").read_text())}
    pure = PureData()
    tt_dir = sorted(RUNS_DIR.glob("*_pure_rank_ttscores"))[-1] if "tt" in cfg["feats"] else None
    data = RankData.from_pure(pure, cf="cf" in cfg["feats"], tt_dir=tt_dir)
    model = Ranker(cfg, data).to(data.device)
    model.load_state_dict(torch.load(run / "model.pt", map_location=data.device))
    model.eval()
    rows = data.rows[f"{a.split}_{a.rows}"]
    n = rows["u"].numel()
    parts = {k: [] for k in ("w", "mask", "fb", "gap", "same_tag", "same_item")}
    with torch.no_grad():
        for lo in range(0, n, a.batch):
            b = data.batch(rows, torch.arange(lo, min(lo + a.batch, n), device=data.device))
            e = data.seq_events(cfg["seq_src"], b, cfg["hist_len"])
            items, fb, gap, mask = e["items"], e["fb"], e["gap"], e["mask"]
            w = model.att["tf"].candidate_attention(model.token(items, data, fb, gap, e), model.token(b["i"], data), mask)
            parts["w"].append(w.mean(2).cpu().numpy())  # [B, layers, 1 + n]
            parts["mask"].append(mask.cpu().numpy())
            parts["fb"].append(fb.cpu().numpy())
            parts["gap"].append(gap.cpu().numpy())
            parts["same_tag"].append((data.item_tag[items] == data.item_tag[b["i"]][:, None]).long().cpu().numpy())
            parts["same_item"].append((items == b["i"][:, None]).long().cpu().numpy())
    p = {k: np.concatenate(v) for k, v in parts.items()}
    groups = {k: p[k] for k in ("fb", "gap", "same_tag", "same_item")}
    out = {}
    for layer in range(p["w"].shape[1]):
        prof = out[f"layer{layer}"] = attention_profile(p["w"][:, layer], p["mask"], groups)
        print(f"\n== {a.run} s{a.seed}, {a.split} {a.rows}, layer {layer}: {prof['rows']} rows with history; "
              f"weight on the candidate itself {prof['self']:.3f}")
        print("recency rank 1..10: " + " ".join(f"{v:.2f}" for v in prof["rank"][:10]))
        print("recency rank 11..50 (every 5th): " + " ".join(f"{v:.2f}" for v in prof["rank"][10::5]))
        print("feedback: " + ", ".join(f"{FB[k]} {v:.2f} (n={prof['fb_n'][k]})" for k, v in prof["fb"].items()))
        print("same tag: " + ", ".join(f"{'同' if k else '不同'} {v:.2f} (n={prof['same_tag_n'][k]})" for k, v in prof["same_tag"].items()))
        print("same video: " + ", ".join(f"{'同' if k else '不同'} {v:.2f} (n={prof['same_item_n'][k]})" for k, v in prof["same_item"].items()))
        print("gap code (log2 hours): " + " ".join(f"{k}:{v:.2f}" for k, v in prof["gap"].items()))
    (run / f"attention_{a.split}_{a.rows}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
