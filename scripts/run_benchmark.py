"""Command-line launcher for the candidate benchmark runner."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run() -> int:
    from src.benchmark.runner import main

    return main()


if __name__ == "__main__":
    raise SystemExit(run())
