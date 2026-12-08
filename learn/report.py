"""Collect runs into a report folder: a metrics table and the figures, ready to link from REPORT.md. From the project root:

    D:/code/miniconda3/envs/rec/python.exe -m learn.report --out learn/day1_multitask/figures/e11b L1_shared_4t L1_single_click

writes <out>_table.md      one row per run: best epoch, click / lv / like / follow GAUC, calibration ratios
       <out>_valid.png     valid GAUC and LogLoss curves of all runs, per task
       <out>__<run>_curves.png / _calibration.png   each run's own figures, copied out of learn/runs/ (which git ignores)
Run names resolve as in learn.compare (learn/runs/ first, then runs/).
"""
import argparse
import json
import shutil
from pathlib import Path

from learn.compare import resolve
from learn.plots import plot_compare

COLUMNS = [("click tab1", "test_tab1", "is_click", "gauc"), ("click 按请求", "test_tab1", "is_click", "gauc_request"),
           ("click random", "random", "is_click", "gauc"), ("lv tab1", "test_tab1", "long_view", "gauc"),
           ("lv random", "random", "long_view", "gauc"), ("like tab1", "test_tab1", "is_like", "gauc"),
           ("follow tab1", "test_tab1", "is_follow", "gauc"), ("click 校准比 tab1 / random", None, "is_click", "calib_ratio"),
           ("like 校准比 tab1", "test_tab1", "is_like", "calib_ratio")]


def _cell(results: dict, set_name, lab: str, metric: str, own: bool) -> str:
    if not own:
        return "—"  # the run has no head for this label; its score would be another task's head
    if set_name is None:
        return f"{results['test_tab1'][lab][metric]:.3f} / {results['random'][lab][metric]:.2f}"
    v = results[set_name][lab][metric]
    return f"{v:.3f}" if metric == "calib_ratio" else f"{v:.4f}"


def _raw_to_cal(res: dict, metric: str, fmt: str) -> str:
    """'raw → calibrated' for a run trained with --neg-rate (E1.2), else the single value."""
    raw = res.get(f"{metric}_raw")
    return f"{raw:{fmt}} → {res[metric]:{fmt}}" if raw is not None else f"{res[metric]:{fmt}}"


def table(run_dirs: list[Path]) -> str:
    head = ("| 运行 | 任务 | neg-rate | best epoch | " + " | ".join(c[0] for c in COLUMNS)
            + " | 主任务 tab1 校准比（未校准 → 校准后） | 主任务 tab1 LogLoss（未校准 → 校准后） |")
    lines = [head, "|" + " --- |" * (6 + len(COLUMNS))]
    for r in run_dirs:
        m = json.loads((r / "metrics.json").read_text())
        cfg = json.loads((r / "config.json").read_text())
        tasks, neg = cfg["labels"], cfg.get("train", {}).get("neg_rate")
        cells = [_cell(m["results"], s, lab, metric, lab in tasks) for _, s, lab, metric in COLUMNS]
        main = m["results"]["test_tab1"][tasks[0]] if tasks[0] in m["results"]["test_tab1"] else None
        extra = [_raw_to_cal(main, "calib_ratio", ".3f"), _raw_to_cal(main, "logloss", ".4f")] if main else ["—", "—"]
        lines.append(f"| `{r.name}` | {','.join(tasks)} | {','.join(map(str, neg)) if neg else '—'} | {m['train']['best_epoch']} | "
                     + " | ".join(cells + extra) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="path prefix inside the day folder, e.g. learn/day1_multitask/figures/e11b")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    runs = [resolve(r) for r in a.runs]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / f"{out.name}_table.md").write_text(table(runs), encoding="utf-8")
    plot_compare(runs, out.parent / f"{out.name}_valid.png")
    for r in runs:
        for fig in ("curves", "calibration"):
            if (r / f"{fig}.png").exists():
                shutil.copy(r / f"{fig}.png", out.parent / f"{out.name}__{r.name.split('_', 2)[-1]}_{fig}.png")
    print(table(runs))
    print(f"figures in {out.parent}")
