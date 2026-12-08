"""What the LHUC gates of a saved ranker do (cfg lhuc; run saved with --save-model).

    python scripts/pure/rank/gates.py --run fin7_g_uid_bottom --seed 0 --split valid --rows rand

Prints, per gate position, the mean gate, its spread across rows (context-dependent part), across units (a fixed
rescaling) and the 1% / 50% / 99% quantiles, over a random sample of rows. Writes gates_<split>_<rows>.json into the
run directory.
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
from kurec.pure.rank.analysis import collect, gate_summary
from kurec.pure.rank.data import RankData
from kurec.pure.rank.model import DEFAULTS, Ranker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="comma list of variant names")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--rows", default="rand", choices=["std", "rand"])
    ap.add_argument("--sample", type=int, default=50_000)
    a = ap.parse_args()
    runs, pure, data = collect(RUNS_DIR), PureData(), None
    for name in a.run.split(","):
        run = runs[name][a.seed]
        cfg = {**DEFAULTS, **json.loads((run / "config.json").read_text())}
        if data is None:
            data = RankData.from_pure(pure)
        model = Ranker(cfg, data).to(data.device)
        model.load_state_dict(torch.load(run / "model.pt", map_location=data.device, weights_only=True))
        model.eval()
        rows = data.rows[f"{a.split}_{a.rows}"]
        n = rows["u"].numel()
        idx = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:a.sample].to(data.device)
        parts: dict[str, list] = {}
        for lo in range(0, idx.numel(), 8192):
            for k, g in model.gate_values(data.batch(rows, idx[lo:lo + 8192]), data).items():
                parts.setdefault(k, []).append(g.cpu().numpy())
        out = {k: gate_summary(np.concatenate(v)) for k, v in parts.items()}
        print(f"\n== {name} s{a.seed}, {a.split} {a.rows}, {idx.numel()} rows; gates read {cfg['lhuc_in']}")
        print(f"{'position':14s} {'mean':>6s} {'across rows':>12s} {'across units':>13s} {'q01':>6s} {'q50':>6s} {'q99':>6s}")
        for k, s in out.items():
            print(f"{k:14s} {s['mean']:6.3f} {s['across_rows']:12.3f} {s['across_units']:13.3f} {s['q01']:6.3f} {s['q50']:6.3f} {s['q99']:6.3f}")
        (run / f"gates_{a.split}_{a.rows}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
