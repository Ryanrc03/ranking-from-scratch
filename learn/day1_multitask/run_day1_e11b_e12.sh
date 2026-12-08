#!/usr/bin/env bash
# Day 1 · E1.1b (single task vs multi-task) + E1.2 (negative down-sampling + calibration). ~10 min on the RTX 3060.
# Run from anywhere in Git Bash:   bash learn/day1_multitask/run_day1_e11b_e12.sh
# Re-running is fine: learn.compare / learn.report always pick the latest run of each name.
# Close the browser first: each run holds ~3 GB of RAM and ~3 GB of GPU memory while it loads the train split.
set -euo pipefail

PY=D:/code/miniconda3/envs/rec/python.exe
cd "$(dirname "$0")/../.."           # project root, so `import kurec` / `import learn` work
FIG=learn/day1_multitask/figures
mkdir -p "$FIG"

run() { echo; echo "=== $1 ==="; "$PY" -m learn.run --model shared_bottom --name "$@"; }

# E1.1b: the same shared-bottom, one task at a time (E1.1 L1_shared_4t is the 4-task run)
run L1_single_click --tasks is_click
run L1_single_like  --tasks is_like

# E1.2: keep a fraction alpha of the negatives in the loss, calibrate predictions back at evaluation
run L1_click_neg05 --tasks is_click --neg-rate 0.5
run L1_click_neg02 --tasks is_click --neg-rate 0.2
run L1_like_neg01  --tasks is_like  --neg-rate 0.1

echo; echo "=== report: tables + figures -> $FIG ==="
"$PY" -m learn.report --out "$FIG/e11b"      L1_shared_4t L1_single_click L1_single_like
"$PY" -m learn.report --out "$FIG/e12_click" L1_single_click L1_click_neg05 L1_click_neg02
"$PY" -m learn.report --out "$FIG/e12_like"  L1_single_like L1_like_neg01

echo; echo "=== paired GAUC differences (test tab1 and random) -> $FIG/day1_paired.txt ==="
{
  for SET in test_tab1 random; do
    # E1.1b: single-task head minus the matching head of the 4-task model
    "$PY" -m learn.compare --set $SET --labels is_click L1_shared_4t L1_single_click
    "$PY" -m learn.compare --set $SET --labels is_like  L1_shared_4t L1_single_like
    # E1.2: down-sampled minus alpha = 1
    "$PY" -m learn.compare --set $SET --labels is_click L1_single_click L1_click_neg05 L1_click_neg02
    "$PY" -m learn.compare --set $SET --labels is_like  L1_single_like  L1_like_neg01
  done
} | tee "$FIG/day1_paired.txt"

echo; echo "done. tables: $FIG/e11b_table.md $FIG/e12_click_table.md $FIG/e12_like_table.md"
