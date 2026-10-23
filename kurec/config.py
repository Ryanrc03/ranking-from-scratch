"""Paths and raw file names. Override DATA/RUNS dirs with env vars on Kaggle."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("KUREC_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw" / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = Path(os.environ.get("KUREC_RUNS_DIR", PROJECT_ROOT / "runs"))

LOG_FILES = {
    "standard": ["log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv"],
    "random": ["log_random_4_22_to_5_08_1k.csv"],
}
USER_FILE = "user_features_1k.csv"
VIDEO_FILE = "video_features_basic_1k.csv"
