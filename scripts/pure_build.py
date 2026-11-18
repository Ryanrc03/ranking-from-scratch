"""KuaiRand-Pure csv -> parquet. Usage: python scripts/pure_build.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kurec.pure.data import build_pure

if __name__ == "__main__":
    print(json.dumps(build_pure(), indent=1))
