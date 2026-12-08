#!/usr/bin/env bash
# Day 1 · shared-bottom wrap-up before MMoE (~35 min):
#   1. seeds 1, 2 for the four 排序01 variants (seed 0 = run_day1_e11b_e12.sh + E1.1), so the single-seed findings
#      (like calibration 0.785 vs 0.935, alpha = 0.5 +0.0008) get a seed-noise check
#   2. checkpoint selection: which valid number picks the weights of a multi-task model, 3 seeds each
#      (same training trajectory per seed as L1_shared_4t; only the chosen snapshot changes)
# Run from anywhere in Git Bash:   bash learn/day1_multitask/run_day1_seeds_select.sh
set -euo pipefail

PY=D:/code/miniconda3/envs/rec/python.exe
cd "$(dirname "$0")/../.."
FIG=learn/day1_multitask/figures
ALL=is_click,long_view,is_like,is_follow

run() { echo; echo "=== $1 ==="; "$PY" -m learn.run --model shared_bottom --name "$@"; }

for S in 1 2; do
  run L1_shared_4t_s$S    --tasks $ALL      --seed $S
  run L1_single_click_s$S --tasks is_click  --seed $S
  run L1_single_like_s$S  --tasks is_like   --seed $S
  run L1_click_neg05_s$S  --tasks is_click  --seed $S --neg-rate 0.5
done

for S in 0 1 2; do
  run L1_shared_4t_selmean_s$S  --tasks $ALL --seed $S --select mean                # mean valid GAUC of the 4 tasks, all tabs
  run L1_shared_4t_seltab1_s$S  --tasks $ALL --seed $S --select first --select-tab 1 # click valid GAUC on tab 1
  run L1_shared_4t_seltab1mean_s$S --tasks $ALL --seed $S --select mean --select-tab 1
done

echo; echo "=== seed summaries and paired diffs -> $FIG/seeds_*.md ==="
"$PY" -m learn.variants --out "$FIG/seeds_e11b.md"   L1_shared_4t L1_single_click L1_single_like
"$PY" -m learn.variants --out "$FIG/seeds_e12.md"    L1_single_click L1_click_neg05
"$PY" -m learn.variants --out "$FIG/seeds_select.md" L1_shared_4t L1_shared_4t_selmean L1_shared_4t_seltab1 L1_shared_4t_seltab1mean
echo done
