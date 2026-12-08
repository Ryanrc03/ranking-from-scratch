#!/usr/bin/env bash
# Day 1 · E1.3c longer training: 6 epochs instead of 3 for shared-bottom, MMoE and the equal-gate control (3 seeds each).
# Question: was the 3x larger MMoE just undertrained (8 of 9 large runs picked the last checkpoint at 3 epochs)? ~55 min.
#   bash learn/day1_multitask/run_day1_e13c.sh
set -euo pipefail

PY=D:/code/miniconda3/envs/rec/python.exe
cd "$(dirname "$0")/../.."
FIG=learn/day1_multitask/figures
ALL=is_click,long_view,is_like,is_follow

run() { echo; echo "=== $1 ==="; "$PY" -m learn.run --tasks $ALL --epochs 6 --name "$@"; }

for S in 0 1 2; do
  run L1_shared_4t_ep6_s$S      --seed $S --model shared_bottom
  run L1_mmoe_4t_ep6_s$S        --seed $S --model mmoe --kw '{"n_experts": 4}'
  run L1_moe_uniform_4t_ep6_s$S --seed $S --model mmoe --kw '{"n_experts": 4, "learned_gate": false}'
done

"$PY" -m learn.variants --out "$FIG/seeds_e13c.md" L1_shared_4t_ep6 L1_mmoe_4t_ep6 L1_moe_uniform_4t_ep6
"$PY" -m learn.variants --out "$FIG/seeds_e13c_vs_ep3.md" L1_shared_4t L1_shared_4t_ep6 L1_mmoe_4t_ep6
"$PY" -m learn.variants --out "$FIG/seeds_e13c_mmoe_vs_uniform.md" L1_moe_uniform_4t_ep6 L1_mmoe_4t_ep6
"$PY" -m learn.report --out "$FIG/e13c" L1_shared_4t_ep6_s0 L1_mmoe_4t_ep6_s0 L1_moe_uniform_4t_ep6_s0
echo done
