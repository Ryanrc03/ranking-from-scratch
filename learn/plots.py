"""Figures for the learning-track reports (static PNGs, read in the IDE / on GitHub next to REPORT.md).

plot_run(run_dir)        -> <run>/curves.png       per task: train vs valid loss, valid GAUC (best point marked)
                            <run>/calibration.png  per task: reliability curve on test tab 1 and random
plot_compare(runs, out)  -> out                    per task: valid GAUC and valid LogLoss of several runs, one line each
plot_gates(runs, out)    -> out                    MMoE: mean gate weight per task (rows) and expert (cols), one panel per run
Colours: the reference categorical palette in fixed slot order (validated for CVD separation); every series is also
direct-labelled, so identity never rests on colour alone.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # categorical slots 1-6, in order
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.markersize": 4,
})


def _tasks(run_dir: Path) -> list[str]:
    return json.loads((Path(run_dir) / "config.json").read_text())["labels"]


def _end_labels(ax, x, ends: list[tuple[float, str, str]], gap: float = 0.07):
    """A dot at each line's last point and its name to the right; names closer than `gap` of the axis height are
    pushed apart (upwards from the lowest), so lines that end together stay readable."""
    lo, hi = ax.get_ylim()
    placed = []
    for y, text, color in sorted(ends):
        pos = max(y, placed[-1] + gap * (hi - lo)) if placed else y
        placed.append(pos)
        ax.plot([x], [y], "o", color=color, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(text, (x, y), xytext=(4, pos), textcoords=("offset points", "data"), va="center", fontsize=8, color=INK_2)


def plot_run(run_dir: Path) -> None:
    run_dir = Path(run_dir)
    tasks, curve = _tasks(run_dir), pl.read_csv(run_dir / "curve.csv")
    x = curve["epoch"].to_list()
    fig, axes = plt.subplots(2, len(tasks), figsize=(max(3.2 * len(tasks), 6.4), 5.2), squeeze=False, sharex=True)
    for k, t in enumerate(tasks):
        ax, ends = axes[0, k], []
        for j, (col, lab) in enumerate(((f"train_loss/{t}", "train"), (f"valid_logloss/{t}", "valid"))):
            ax.plot(x, curve[col].to_list(), color=SERIES[j], label=lab)
            ends.append((curve[col][-1], lab, SERIES[j]))
        _end_labels(ax, x[-1], ends)
        ax.set_title(t)
        ax.set_ylabel("LogLoss" if k == 0 else None)
        ax = axes[1, k]
        g = curve[f"valid_gauc/{t}"].to_list()
        if all(v == v for v in g):  # soft targets have no GAUC (NaN)
            ax.plot(x, g, color=SERIES[0], marker="o")
            b = max(range(len(g)), key=g.__getitem__)
            ax.annotate(f"best {g[b]:.4f} @ {x[b]}", (x[b], g[b]), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=8, color=INK)
        ax.set_ylabel("valid GAUC" if k == 0 else None)
        ax.set_xlabel("epoch")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle(run_dir.name, fontsize=10, color=INK_2)
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=130)
    plt.close(fig)

    if (run_dir / "calibration.csv").exists():
        cal = pl.read_csv(run_dir / "calibration.csv")
        ctasks = cal["task"].unique(maintain_order=True).to_list()
        fig, axes = plt.subplots(1, len(ctasks), figsize=(max(3.2 * len(ctasks), 6.4), 3.3), squeeze=False)
        for k, t in enumerate(ctasks):
            ax, sub = axes[0, k], cal.filter(pl.col("task") == t)
            pos = sub.filter((pl.col("p_mean") > 0) & (pl.col("y_rate") > 0))
            lo, hi = min(pos["p_mean"].min(), pos["y_rate"].min()), max(pos["p_mean"].max(), pos["y_rate"].max())
            ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
            for j, s in enumerate(("test_tab1", "random")):
                d = sub.filter((pl.col("set") == s) & (pl.col("y_rate") > 0))
                if d.height:
                    ax.plot(d["p_mean"].to_list(), d["y_rate"].to_list(), color=SERIES[j], marker="o", label=s)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(t)
            ax.set_xlabel("mean predicted")
            ax.set_ylabel("observed rate" if k == 0 else None)
        axes[0, 0].legend(loc="upper left")
        fig.suptitle(f"{run_dir.name} · reliability (20 equal-count bins; diagonal = calibrated)", fontsize=10, color=INK_2)
        fig.tight_layout()
        fig.savefig(run_dir / "calibration.png", dpi=130)
        plt.close(fig)


def plot_compare(run_dirs: list[Path], out: Path, labels: list[str] | None = None) -> None:
    """Valid GAUC (top) and valid LogLoss (bottom) per task, one line per run; tasks = union over runs, in order."""
    run_dirs = [Path(r) for r in run_dirs]
    labels = labels or [r.name.split("_", 2)[-1] for r in run_dirs]
    tasks = list(dict.fromkeys(t for r in run_dirs for t in _tasks(r)))
    fig, axes = plt.subplots(2, len(tasks), figsize=(max(3.4 * len(tasks), 5.0), 5.4), squeeze=False, sharex=True)
    ends: dict = {}
    for j, (r, lab) in enumerate(zip(run_dirs, labels)):
        curve, color = pl.read_csv(r / "curve.csv"), SERIES[j % len(SERIES)]
        cfg = json.loads((r / "config.json").read_text())
        # runs from before valid LogLoss was calibrated during training (E1.2's first runs) logged it uncalibrated
        raw_ll = bool(cfg.get("train", {}).get("neg_rate")) and not any(c.startswith("valid_logloss_raw/") for c in curve.columns)
        for k, t in enumerate(tasks):
            for row, col in enumerate((f"valid_gauc/{t}", f"valid_logloss/{t}")):
                if col in curve.columns and curve[col].is_not_nan().all():
                    name = f"{lab} (uncalibrated)" if row == 1 and raw_ll else lab
                    axes[row, k].plot(curve["epoch"].to_list(), curve[col].to_list(), color=color, label=lab)
                    ends.setdefault((row, k), []).append((curve[col][-1], name, color))
    if len(run_dirs) <= 4:  # beyond 4 lines the end labels crowd out; the legend carries identity
        for (row, k), e in ends.items():
            _end_labels(axes[row, k], max(pl.read_csv(r / "curve.csv")["epoch"].max() for r in run_dirs), e)
    for k, t in enumerate(tasks):
        axes[0, k].set_title(t)
        axes[1, k].set_xlabel("epoch")
    axes[0, 0].set_ylabel("valid GAUC")
    axes[1, 0].set_ylabel("valid LogLoss")
    if len(run_dirs) > 4:  # otherwise every line already carries its end label; a legend would only cover data
        axes[0, 0].legend(loc="lower right")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_gates(run_dirs: list[Path], out: Path, labels: list[str] | None = None, ncols: int = 3) -> None:
    """One heatmap per run from its diagnostics.json: rows = tasks, columns = experts, cell = mean gate weight on valid.
    Title carries the mean row-wise max weight (1/n_experts = uniform, 1 = fully polarized)."""
    from matplotlib.colors import LinearSegmentedColormap

    run_dirs = [Path(r) for r in run_dirs]
    labels = labels or [r.name.split("_", 2)[-1] for r in run_dirs]
    cmap = LinearSegmentedColormap.from_list("blue", [SURFACE, SERIES[0]])
    nrows = -(-len(run_dirs) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.5 * nrows), squeeze=False)
    for ax in axes.flat[len(run_dirs):]:
        ax.axis("off")
    for ax, r, lab in zip(axes.flat, run_dirs, labels):
        d = json.loads((r / "diagnostics.json").read_text())
        tasks = list(d)
        m = [d[t]["mean"] for t in tasks]
        ax.imshow(m, cmap=cmap, vmin=0, vmax=0.6, aspect="auto")
        for i, row in enumerate(m):
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color=SURFACE if v > 0.4 else INK)
        ax.set_xticks(range(len(m[0])), [f"E{j + 1}" for j in range(len(m[0]))])
        ax.set_yticks(range(len(tasks)), [t.removeprefix("is_") for t in tasks])
        ax.grid(False)
        ax.set_title(f"{lab}\nmax weight {sum(d[t]['max_mean'] for t in tasks) / len(tasks):.2f}", fontsize=9)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
