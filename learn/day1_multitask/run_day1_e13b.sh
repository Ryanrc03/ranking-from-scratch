#!/usr/bin/env bash
# Day 1 · E1.3b capacity control: MMoE's 4 experts with every gate fixed to 1/4 (no per-task gating). ~15 min.
# MMoE minus this = what the gates add beyond 3.2x the parameters.   bash learn/day1_multitask/run_day1_e13b.sh
set -euo pipefail

PY=D:/code/miniconda3/envs/rec/python.exe
cd "$(dirname "$0")/../.."
FIG=learn/day1_multitask/figures
ALL=is_click,long_view,is_like,is_follow

for S in 0 1 2; do
  echo; echo "=== L1_moe_uniform_4t_s$S ==="
  "$PY" -m learn.run --model mmoe --tasks $ALL --name L1_moe_uniform_4t_s$S --seed $S --kw '{"n_experts": 4, "learned_gate": false}'
done

"$PY" -m learn.variants --out "$FIG/seeds_e13b.md" L1_moe_uniform_4t L1_mmoe_4t L1_mmoe_4t_gdrop
"$PY" -m learn.variants --out "$FIG/seeds_e13b_vs_shared.md" L1_shared_4t L1_moe_uniform_4t
# gate heatmaps of the 6 learned-gate runs -> figures/e13_gates.png
"$PY" - <<'PY'
import glob
from pathlib import Path
from learn.plots import plot_gates
runs = [Path(sorted(glob.glob(f"learn/runs/*_{v}_s{s}"))[-1]) for v in ("L1_mmoe_4t", "L1_mmoe_4t_gdrop") for s in range(3)]
plot_gates(runs, Path("learn/day1_multitask/figures/e13_gates.png"), labels=[r.name.split("_", 3)[-1] for r in runs])
PY
echo done
