"""Run directories for the Pure line: runs/<timestamp>_<name>/{config.json, metrics.json, sweep.jsonl, log.txt}."""
from __future__ import annotations

import json
import time
from pathlib import Path

from kurec.config import RUNS_DIR


class Run:
    def __init__(self, name: str, config: dict | None = None, runs_dir: Path = RUNS_DIR):
        self.dir = runs_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.t0 = time.time()
        if config is not None:
            (self.dir / "config.json").write_text(json.dumps(config, indent=1))

    def log(self, msg: str) -> None:
        line = f"[{time.time() - self.t0:7.1f}s] {msg}"
        print(line, flush=True)
        with open(self.dir / "log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def row(self, config: dict, metrics: dict) -> None:
        """Append one sweep row."""
        with open(self.dir / "sweep.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"config": config, "metrics": metrics}) + "\n")

    def metrics(self, metrics: dict) -> None:
        (self.dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
