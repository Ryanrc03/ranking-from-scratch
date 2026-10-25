"""Markdown results table of seed variants vs a baseline variant for docs/MODULES.zh-CN.md.

Usage: python scripts/module_table.py <baseline> <variant> [more variants...]
Each comparison is cached in runs/_variant_cache.json (keyed by baseline, variant and the run directories), so only
new or re-run variants are compared again. Cells: diff vs baseline on seed-averaged scores; * = significant with
seed noise included (kurec/variants.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `kurec` importable without install

import json

from kurec.config import RUNS_DIR
from kurec.variants import compare, seed_runs, summary

CACHE = RUNS_DIR / "_variant_cache.json"


def cell(v) -> str:
    return f"{v['diff']:+.4f}{'*' if v['significant'] else ''}"


def row(base: str, name: str, cache: dict) -> dict:
    base_runs, runs = seed_runs(base), seed_runs(name)
    key = f"{base}|{name}|{','.join(r.name for r in base_runs[:len(runs)])}|{','.join(r.name for r in runs)}"
    if key not in cache:
        tab1 = compare(base_runs, runs, "test_tab1", labels=("is_click", "long_view", "is_like"))
        rnd = compare(base_runs, runs, "random", labels=("is_click", "long_view"))
        cache[key] = {"n": len(runs), "summary": summary(runs), "tab1": tab1, "random": rnd}
        CACHE.write_text(json.dumps(cache, indent=1))
    return cache[key]


if __name__ == "__main__":
    base, names = sys.argv[1], sys.argv[2:]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    print("| 变体 | 种子 | click tab1 | Δ click tab1 | Δ click 按请求 | Δ click random | lv tab1 | Δ lv tab1 | Δ lv random | like tab1 | Δ like tab1 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name in names:
        r = row(base, name, cache)
        s, t, x = r["summary"], r["tab1"], r["random"]
        print(f"| {name} | {r['n']} | {s['click_tab1'][0]:.4f} | {cell(t['is_click']['user'])} | {cell(t['is_click']['request'])} | "
              f"{cell(x['is_click']['user'])} | {s['lv_tab1'][0]:.4f} | {cell(t['long_view']['user'])} | {cell(x['long_view']['user'])} | "
              f"{s['like_tab1'][0]:.4f} | {cell(t['is_like']['user'])} |", flush=True)
