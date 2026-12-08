# kuairank — working conventions

Industrial-style ranking experiments on KuaiRand-1K (Kuaishou short-video exposure logs with random-exposure
subset). Goal: a resume-grade, reproducible study (GBDT → deep CTR → sequence → multi-task → unbiased
evaluation), then scale to KuaiRand-27K on Kaggle and move toward generative/sequence models (SASRec/HSTU).
Plan and evaluation protocol: `docs/PLAN.zh-CN.md`. Every run gets a row in `docs/EXPERIMENT_LOG.md`.

## Layout

| What | Where |
| --- | --- |
| Package: data pipeline, split, features, metrics, models, training loop (all logic, pytest-covered) | `kurec/` |
| Learning track: hand-written models on the same F1 tensors / split / metrics (plan, runs, per-day notes and reports all inside: `learn/README.md`) | `learn/` |
| Tests | `tests/` |
| CLI scripts (thin): EDA, run experiment from config | `scripts/` |
| Experiment configs (one file per run) | `configs/` |
| Run archives (git-ignored): `runs/<timestamp>_<name>/{config.json,metrics.json,log.txt,model}` | `runs/` |
| Raw data (git-ignored): official KuaiRand-1K CSVs | `data/raw/data/` |
| Processed parquet (git-ignored) | `data/processed/` |
| Notes (Chinese): plan, experiment log, final write-up | `docs/` |

## Environment

- Python: conda env `rec` → `D:/code/miniconda3/envs/rec/python.exe` (py3.11, torch 2.x cu121, polars, lightgbm, sklearn, pytest).
  Fallback with working CUDA torch: env `dl` (py3.9). Never use the first `python` on PATH (unrelated venv).
- Machine: i7-12700, 16 GB RAM (close browsers before training; budget ≤10 GB peak), RTX 3060 12 GB, D: is an HDD.
- Kaggle (for scale-up): CLI auth already configured (user `rongchengli`); reuse `D:/sideProjects/otto/OTTO-RecSys/tools/kaggle_run.py` pattern.

## Rules

1. Evaluation protocol is fixed (PLAN §4): time split train 4/08–4/21, valid 4/22–4/28, test 4/29–5/08, unbiased test = `log_random`.
   Features use only data strictly before the sample's `time_ms`. `video_features_statistic_1k.csv` is excluded from the main line.
2. Primary metrics: GAUC(is_click), GAUC(long_view); always report test and test-random side by side. Metrics code lives in
   `kurec/metrics.py` with unit tests; never compute metrics ad hoc in notebooks.
3. Logic goes in `kurec/` with a failing test first; scripts stay thin. Configs are data, not code.
   Exception: `learn/` is the user's learning track — models there are written by the user by hand (stubs marked TODO);
   do not fill them in unless asked, and do not import kurec models into them. It reuses kurec data / split / metrics only.
   Its runs are named `L<day>_*`, live in `learn/runs/`, and are recorded in `learn/day*/REPORT.md`, not EXPERIMENT_LOG.
4. Memory discipline: parquet with compact dtypes; never materialise a (samples × seq_len) history matrix — keep per-user
   sorted arrays and slice in the collate function. Stream shards in DataLoader so the same code runs on 27K / Kaggle.
5. One run = one `runs/` dir. Experiment-log rows: Day 1–5 one row per run; from the module study on (docs/ROADMAP_1K.zh-CN.md)
   one row per variant = its seed runs (`<name>_s<k>`), with seed mean ± std and the paired diff vs the baseline variant.
   Compare only runs on the same split and same feature set unless the change is the feature set itself.
6. Do not commit `data/`, `runs/`. Commit only when asked.
