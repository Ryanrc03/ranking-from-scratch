#!/usr/bin/env bash
# Day 1 · E1.3 MMoE vs shared-bottom (baseline L1_shared_4t, 3 seeds already run). ~50 min.
# Needs learn/models/mmoe.py written (and diagnose() if you want the gate weights in diagnostics.json).
# Run from anywhere in Git Bash:   bash learn/day1_multitask/run_day1_e13.sh
set -euo pipefail

PY=D:/code/miniconda3/envs/rec/python.exe
cd "$(dirname "$0")/../.."
FIG=learn/day1_multitask/figures
ALL=is_click,long_view,is_like,is_follow

run() { echo; echo "=== $1 ==="; "$PY" -m learn.run --model mmoe --tasks $ALL --name "$@"; }

for S in 0 1 2; do
  run L1_mmoe_4t_s$S       --seed $S --kw '{"n_experts": 4}'
  run L1_mmoe_4t_gdrop_s$S --seed $S --kw '{"n_experts": 4, "gate_dropout": 0.1}'   # 排序02: dropout on the gate output
done

"$PY" -m learn.variants --out "$FIG/seeds_e13.md" L1_shared_4t L1_mmoe_4t L1_mmoe_4t_gdrop
"$PY" -m learn.report --out "$FIG/e13" L1_shared_4t L1_mmoe_4t_s0 L1_mmoe_4t_gdrop_s0
for S in 0 1 2; do
  for V in L1_mmoe_4t L1_mmoe_4t_gdrop; do
    D=$(ls -d learn/runs/*_${V}_s$S | tail -1)
    [ -f "$D/diagnostics.json" ] && { echo "--- $V seed $S gates"; cat "$D/diagnostics.json"; }
  done
done
echo done
