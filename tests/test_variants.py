import json

import numpy as np
import polars as pl
import pytest

from kurec import variants
from kurec.metrics import gauc


def fake_run(runs, stamp, name, seed, tab1_click, p_tab1, p_rand, frame_tab1, frame_rand):
    d = runs / f"{stamp}_{name}_s{seed}"
    d.mkdir(parents=True)
    res = {s: {lab: {"gauc": tab1_click + 0.01 * k, "gauc_request": 0.5, "logloss": 0.5}
               for k, lab in enumerate(("is_click", "long_view", "is_like", "is_follow"))} for s in ("test", "test_tab1", "random")}
    (d / "metrics.json").write_text(json.dumps({"results": res, "model": {"train_seconds": 100}}))
    (d / "config.json").write_text(json.dumps({"name": f"{name}_s{seed}", "label": "is_click", "labels": ["is_click", "long_view"]}))
    frame_tab1.with_columns(p_is_click=pl.Series(p_tab1), p_long_view=pl.Series(p_tab1)).write_parquet(d / "pred_test_tab1.parquet")
    frame_rand.with_columns(p_is_click=pl.Series(p_rand), p_long_view=pl.Series(p_rand)).write_parquet(d / "pred_random.parquet")
    return d


@pytest.fixture
def setup(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    frame = pl.DataFrame({"row_id": np.arange(n), "user_id": rng.integers(0, 30, n),
                          "is_click": (rng.random(n) < 0.4).astype(np.int8), "long_view": (rng.random(n) < 0.3).astype(np.int8),
                          "is_like": np.zeros(n, np.int8), "is_follow": np.zeros(n, np.int8)})
    pl.DataFrame({"row_id": np.arange(n), "time_ms": rng.integers(0, 5, n)}).write_parquet(tmp_path / "log.parquet")
    runs = tmp_path / "runs"
    y = frame["is_click"].to_numpy()
    preds = {}
    for name, signal in (("base", 0.0), ("better", 0.5)):
        for seed in range(3):
            p = rng.random(n) + signal * y
            preds[(name, seed)] = p
            fake_run(runs, f"20261023_10000{seed}", name, seed, 0.6 + signal / 10 + seed / 100, p, p, frame, frame)
    fake_run(runs, "20261023_090000", "better", 0, 0.0, rng.random(n), rng.random(n), frame, frame)  # older rerun, ignored
    fake_run(runs, "20261023_100009", "better_x", 0, 0.0, rng.random(n), rng.random(n), frame, frame)  # other variant
    return tmp_path, runs, frame, preds


def test_seed_runs_take_the_latest_run_per_seed_and_only_this_variant(setup):
    _, runs, _, _ = setup
    found = variants.seed_runs("better", runs)
    assert [r.name for r in found] == [f"20261023_10000{s}_better_s{s}" for s in range(3)]


def test_seeded_config_sets_seed_and_suffixes_name():
    c = variants.seeded({"name": "b0", "model": {"seed": 0, "dim": 16}}, 2)
    assert c["name"] == "b0_s2" and c["model"] == {"seed": 2, "dim": 16}


def test_summary_is_mean_and_std_over_seeds(setup):
    _, runs, _, _ = setup
    s = variants.summary(variants.seed_runs("better", runs))
    mean, std, n = s["click_tab1"]
    assert n == 3 and mean == pytest.approx(0.66) and std == pytest.approx(np.std([0.65, 0.66, 0.67], ddof=1))
    assert s["lv_random"][0] == pytest.approx(0.67)


def test_compare_pairs_the_seed_averaged_scores(setup):
    root, runs, frame, preds = setup
    out = variants.compare(variants.seed_runs("base", runs), variants.seed_runs("better", runs), "test_tab1",
                           labels=("is_click",), processed_dir=root, n_boot=50)
    pa = np.mean([preds[("better", s)] for s in range(3)], axis=0)
    pb = np.mean([preds[("base", s)] for s in range(3)], axis=0)
    y, u = frame["is_click"].to_numpy(), frame["user_id"].to_numpy()
    assert out["is_click"]["user"]["diff"] == pytest.approx(gauc(y, pa, u) - gauc(y, pb, u), abs=1e-6)
    assert out["is_click"]["user"]["lo"] > 0
    assert "request" in out["is_click"]
    assert "request" not in variants.compare(variants.seed_runs("base", runs), variants.seed_runs("better", runs), "random",
                                             labels=("is_click",), processed_dir=root, n_boot=20)["is_click"]


def test_compare_widens_the_bootstrap_interval_by_the_seed_noise(setup):
    root, runs, _, _ = setup
    base, var = variants.seed_runs("base", runs), variants.seed_runs("better", runs)
    out = variants.compare(base, var, "test_tab1", labels=("is_click",), processed_dir=root, n_boot=50)["is_click"]["user"]
    # fake metrics: click tab1 gauc per seed 0.60, 0.61, 0.62 (base) -> std 0.01; se = 0.01 * sqrt(1/3 + 1/3)
    se = 0.01 * np.sqrt(2 / 3)
    hw = (out["hi"] - out["lo"]) / 2
    assert out["seed_se"] == pytest.approx(se)
    assert out["hi_all"] - out["lo_all"] == pytest.approx(2 * np.sqrt(hw ** 2 + (1.96 * se) ** 2))
    assert out["significant"] == (out["lo_all"] > 0 or out["hi_all"] < 0)


def test_compare_averages_the_same_number_of_baseline_seeds(setup):
    root, runs, frame, preds = setup
    base = variants.seed_runs("base", runs)
    out = variants.compare(base, variants.seed_runs("better", runs)[:2], "test_tab1", labels=("is_click",), processed_dir=root, n_boot=20)
    pa = np.mean([preds[("better", s)] for s in range(2)], axis=0)
    pb = np.mean([preds[("base", s)] for s in range(2)], axis=0)  # seeds 0, 1 of the baseline only
    y, u = frame["is_click"].to_numpy(), frame["user_id"].to_numpy()
    assert out["is_click"]["user"]["diff"] == pytest.approx(gauc(y, pa, u) - gauc(y, pb, u), abs=1e-6)
    assert out["is_click"]["user"]["seed_se"] == pytest.approx(0.01 * np.sqrt(1 / 2 + 1 / 2))
