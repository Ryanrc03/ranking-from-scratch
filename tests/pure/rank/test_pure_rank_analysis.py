import json

import numpy as np
import pytest

from kurec.pure.rank.analysis import collect, paired_seed_diff, seed_mean_auc, seed_stats


def _run(tmp_path, name, metrics):
    d = tmp_path / name
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps(metrics))
    return d


def test_collect_groups_seeds_and_keeps_the_latest_finished_run(tmp_path):
    _run(tmp_path, "20261120_100000_pure_rank_x_base_s0", {"valid": {"sel": 0.1}})
    _run(tmp_path, "20261120_110000_pure_rank_x_base_s0", {"valid": {"sel": 0.2}})
    _run(tmp_path, "20261120_100500_pure_rank_x_base_s1", {"valid": {"sel": 0.4}})
    _run(tmp_path, "20261120_100900_pure_rank_x_dim8_s0", {"valid": {"sel": 0.3}, "n_params": 5})
    (tmp_path / "20261120_101000_pure_rank_x_dim8_s1").mkdir()  # crashed: no metrics.json
    _run(tmp_path, "20261120_101100_pure_rank_baselines", {})
    runs = collect(tmp_path)
    assert sorted(runs) == ["x_base", "x_dim8"] and sorted(runs["x_base"]) == [0, 1] and sorted(runs["x_dim8"]) == [0]
    assert runs["x_base"][0].name.startswith("20261120_110000")
    s = seed_stats(list(runs["x_base"].values()), "valid", ["sel", "missing"])
    assert s["sel"] == pytest.approx((0.3, 0.1)) and "missing" not in s
    assert seed_stats(list(runs["x_dim8"].values()), "valid", ["n_params"])["n_params"][0] == 5


def test_paired_seed_diff_averages_equal_seed_counts():
    n = np.array([10.0, 30.0, 5.0])
    a = [{"k": np.array([0.8, 0.6, np.nan]), "k_n": n}, {"k": np.array([0.6, 0.6, np.nan]), "k_n": n}, {"k": np.array([9.0, 9.0, 9.0]), "k_n": n}]
    b = [{"k": np.array([0.5, 0.5, np.nan]), "k_n": n}, {"k": np.array([0.5, 0.5, np.nan]), "k_n": n}]
    mean, cnt = seed_mean_auc(a[:2], "k")
    assert mean[:2].tolist() == pytest.approx([0.7, 0.6]) and cnt is n
    d, lo, hi = paired_seed_diff(a, b, "k", n_boot=200)  # third seed of a is not used; NaN user dropped
    assert d == pytest.approx((0.2 * 10 + 0.1 * 30) / 40) and lo <= d <= hi


def test_attention_profile_is_the_share_relative_to_uniform():
    from kurec.pure.rank.analysis import attention_profile

    # two rows; weights of the candidate over [itself, event 0 (most recent), event 1, event 2]
    w = np.array([[0.4, 0.3, 0.2, 0.1], [0.5, 0.5, 0.0, 0.0]])
    mask = np.array([[True, True, True], [True, False, False]])
    fb = np.array([[1, 0, 0], [2, 0, 0]])
    same = np.array([[True, False, False], [False, False, False]])
    p = attention_profile(w, mask, {"fb": fb, "same_tag": same.astype(int)})
    assert p["self"] == pytest.approx(0.45) and p["rows"] == 2
    # row 0: event shares 0.5, 1/3, 1/6 of the attention on events, times 3 events -> 1.5, 1.0, 0.5; row 1: 1.0
    assert p["rank"][:3] == pytest.approx([1.25, 1.0, 0.5])
    assert p["fb"] == pytest.approx({0: 0.75, 1: 1.5, 2: 1.0}) and p["fb_n"] == {0: 2, 1: 1, 2: 1}
    assert p["same_tag"] == pytest.approx({0: (1.0 + 0.5 + 1.0) / 3, 1: 1.5})


def test_gate_summary_separates_variation_across_rows_from_fixed_rescaling():
    from kurec.pure.rank.analysis import gate_summary
    fixed = np.tile(np.array([0.5, 1.0, 1.5]), (4, 1))  # every unit has its own constant gate: nothing depends on the row
    s = gate_summary(fixed)
    assert s["mean"] == 1.0 and s["across_rows"] == 0.0 and np.isclose(s["across_units"], np.std([0.5, 1.0, 1.5]))
    moving = np.array([[0.5, 0.5], [1.5, 1.5]])  # the same for every unit, different per row
    s = gate_summary(moving)
    assert s["across_rows"] == 0.5 and s["across_units"] == 0.0 and (s["q01"], s["q99"]) == (0.5, 1.5)
