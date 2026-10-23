"""Multi-objective score fusion (docs/MTL.zh-CN.md §4): score = sum_t w_t * log p_t, i.e. prod_t p_t^w_t.

Multiplicative fusion is scale free per task (multiplying every p_t by a constant does not change the order) and only
the ratios of the weights matter. Weights are chosen by grid search on one set and then frozen for the others.
"""
from __future__ import annotations

import itertools

import numpy as np

from kurec.metrics import gauc

EPS = 1e-7


def fuse(p: np.ndarray, w) -> np.ndarray:
    """p [n, T] probabilities, w [T] weights -> [n] fused score."""
    return np.log(np.clip(p, EPS, 1.0)) @ np.asarray(w, dtype=np.float64)


def grid_search(p: np.ndarray, Y: np.ndarray, g: np.ndarray, grid: dict[int, list[float]], base: dict[int, float] | None = None,
                objective_tasks=None):
    """Try every combination of grid weights (tasks not in grid keep base weight, default 1 for task 0, else 0).

    Objective = mean GAUC over objective_tasks (default all T columns of Y). Returns (best weights, table of
    {w, gauc (per task), objective}) in grid order.
    """
    T = p.shape[1]
    base = base or {0: 1.0}
    objective_tasks = list(range(T)) if objective_tasks is None else list(objective_tasks)
    keys = sorted(grid)
    table = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        w = {t: base.get(t, 0.0) for t in range(T)}
        w.update(dict(zip(keys, combo)))
        s = fuse(p, [w[t] for t in range(T)])
        ga = [gauc(Y[:, t], s, g) for t in range(T)]
        table.append({"w": w, "gauc": ga, "objective": float(np.mean([ga[t] for t in objective_tasks]))})
    best = max(table, key=lambda r: r["objective"])["w"]
    return best, table
