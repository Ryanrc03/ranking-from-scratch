import numpy as np
import pytest

from kurec import fusion


def test_fused_score_is_weighted_sum_of_log_probabilities():
    p = np.array([[0.5, 0.1], [0.2, 0.4]])
    s = fusion.fuse(p, [1.0, 2.0])
    np.testing.assert_allclose(s, np.log(p[:, 0]) + 2 * np.log(p[:, 1]))


def test_zero_weight_drops_a_task_and_ranking_is_scale_free():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, (50, 3))
    a = np.argsort(fusion.fuse(p, [1.0, 0.0, 0.5]))
    b = np.argsort(fusion.fuse(p, [2.0, 0.0, 1.0]))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.argsort(fusion.fuse(p, [1.0, 0.0, 0.0])), np.argsort(p[:, 0]))


def test_grid_search_finds_the_weight_that_ranks_the_composite_target():
    rng = np.random.default_rng(0)
    n = 4000
    g = rng.integers(0, 40, n)
    y0 = rng.random(n) < 0.3
    y1 = rng.random(n) < 0.3
    # head 0 knows y0 perfectly-ish, head 1 knows y1: the best composite needs both
    p = np.stack([np.where(y0, 0.6, 0.3), np.where(y1, 0.6, 0.3)], 1) * rng.uniform(0.9, 1.1, (n, 2))
    Y = np.stack([y0, y1], 1).astype(np.int8)
    best, table = fusion.grid_search(p, Y, g, grid={1: [0.0, 1.0, 5.0]})  # weight of head 0 fixed at 1
    assert best == {0: 1.0, 1: 1.0}
    assert len(table) == 3 and {"w", "gauc", "objective"} <= set(table[0])
    assert table[0]["gauc"][1] < table[1]["gauc"][1]  # w1 = 0 cannot rank y1
