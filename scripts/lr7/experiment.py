"""Итоговые запуски ЛР7 из закоммиченного кода."""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_agent.labs.lr7.cli import CONFIGS, run_named


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=sorted(CONFIGS))
    parser.add_argument("--runs", type=int)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.name is None:
        raise SystemExit("Укажите --name или --resume")
    run_dir = run_named(
        args.name, runs=args.runs, resume_dir=args.resume
    )
    print(f"Готово: {run_dir}")


if __name__ == "__main__":
    main()
