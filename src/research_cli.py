"""Research model runner, intentionally separate from the baseline CLI."""
from __future__ import annotations

import argparse

from src.training.research import run_research_experiments


def main():
    parser = argparse.ArgumentParser(description="Run ViPhish ML research models A–E without changing baseline outputs")
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--dataset", default=None, help="Verified dataset ZIP; SHA-256 must match the recorded archive")
    args = parser.parse_args()
    run_research_experiments(args.dataset)


if __name__ == "__main__":
    main()
