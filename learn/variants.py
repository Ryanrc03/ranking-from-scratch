"""Seed variants of learning runs: mean ± std over seeds, and paired diffs against a baseline variant. From the project root:

    D:/code/miniconda3/envs/rec/python.exe -m learn.variants --out learn/day1_multitask/figures/seeds.md \
        L1_shared_4t L1_single_click L1_single_like

A variant `<name>` is the runs named `<name>` (its seed taken from config.json, so the first seed-0 runs count) and
`<name>_s<k>`; the latest run per seed wins. Diffs reuse kurec.variants.compare: paired user bootstrap on the
seed-averaged scores (both sides average the same number of seeds), with an interval widened by the baseline's seed
noise; * = that combined interval excludes 0. Only labels both variants were trained on are compared.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from kurec.variants import compare
from learn.train import RUNS_DIR

COLUMNS = [("click tab1", "is_click/test_tab1/gauc"), ("click 按请求", "is_click/test_tab1/gauc_request"),
           ("click random", "is_click/random/gauc"), ("lv tab1", "long_view/test_tab1/gauc"),
           ("lv random", "long_view/random/gauc"), ("like tab1", "is_like/test_tab1/gauc"), ("follow tab1", "is_follow/test_tab1/gauc"),
           ("click 校准比 tab1", "is_click/test_tab1/calib_ratio"), ("like 校准比 tab1", "is_like/test_tab1/calib_ratio")]


def seed_runs(name: str) -> list[Path]:
    pat = re.compile(r"^\d{8}_\d{6}_" + re.escape(name) + r"(_s\d+)?$")
    latest: dict[int, Path] = {}
    for d in sorted(RUNS_DIR.iterdir()):  # timestamp order: a later run of the same seed replaces an earlier one
        if pat.match(d.name) and (d / "metrics.json").exists():
            latest[json.loads((d / "config.json").read_text())["model"]["seed"]] = d
    return [latest[k] for k in sorted(latest)]


def tasks_of(runs: list[Path]) -> list[str]:
    return json.loads((runs[0] / "config.json").read_text())["labels"]


def summary_row(name: str, runs: list[Path]) -> str:
    tasks = tasks_of(runs)
    cells = []
    for _, key in COLUMNS:
        if key.split("/")[0] not in tasks:
            cells.append("—")
            continue
        v = np.array([json.loads((r / "metrics.json").read_text())["summary"][key] for r in runs], dtype=float)
        fmt = ".3f" if "calib" in key else ".4f"
        cells.append(f"{v.mean():{fmt}} ± {v.std(ddof=1):{fmt}}" if len(v) > 1 else f"{v.mean():{fmt}}")
    seeds = ",".join(str(json.loads((r / "config.json").read_text())["model"]["seed"]) for r in runs)
    return f"| `{name}` | {seeds} | " + " | ".join(cells) + " |"


def diff_cell(v: dict) -> str:
    return f"{v['diff']:+.4f} [{v['lo_all']:+.4f}, {v['hi_all']:+.4f}]{'*' if v['significant'] else ''}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="write the markdown here as well")
    ap.add_argument("baseline")
    ap.add_argument("variants", nargs="*")
    a = ap.parse_args()
    names = [a.baseline, *a.variants]
    runs = {n: seed_runs(n) for n in names}
    for n, r in runs.items():
        assert r, f"no runs for variant {n!r} in {RUNS_DIR}"
    lines = ["均值 ± 种子标准差（每个变体的种子见第二列）：", "",
             "| 变体 | 种子 | " + " | ".join(c[0] for c in COLUMNS) + " |", "|" + " --- |" * (2 + len(COLUMNS))]
    lines += [summary_row(n, runs[n]) for n in names]
    if a.variants:
        lines += ["", f"对 `{a.baseline}` 的配对差（种子平均后的分数；区间含种子噪声，* = 不含 0）：", "",
                  "| 变体 | 标签 | tab1 按用户 | tab1 按请求 | random |", "| --- | --- | --- | --- | --- |"]
        base = runs[a.baseline]
        for n in a.variants:
            labels = [t for t in tasks_of(runs[n]) if t in tasks_of(base) and t in ("is_click", "long_view", "is_like", "is_follow")]
            tab1 = compare(base, runs[n], "test_tab1", labels=labels)
            rnd = compare(base, runs[n], "random", labels=[t for t in labels if t in ("is_click", "long_view")])
            for lab in labels:
                r = diff_cell(rnd[lab]["user"]) if lab in rnd else "—"
                lines.append(f"| `{n}` | {lab} | {diff_cell(tab1[lab]['user'])} | {diff_cell(tab1[lab]['request'])} | {r} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
