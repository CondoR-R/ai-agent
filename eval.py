#!/usr/bin/env python
"""Оценка версии ЛР7: 30 задач × 3 прогона, трейсы MLflow и summary.json."""

from __future__ import annotations

import os

# Уникальные trace_id между сериями: см. lr7/tracing.py.
os.environ.setdefault("MLFLOW_TRACE_USE_ISOLATED_RANDOM_ID_GENERATOR", "true")

import argparse
from pathlib import Path

from ai_agent.labs.lr7.cli import CONFIGS, run_named


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        required=True,
        help=f"версия: {', '.join(sorted(CONFIGS))}",
    )
    parser.add_argument("--runs", type=int, help="число прогонов (по умолчанию из конфигурации)")
    parser.add_argument("--resume", type=Path, help="каталог прерванной серии")
    args = parser.parse_args()
    run_dir = run_named(
        args.version, runs=args.runs, resume_dir=args.resume
    )
    print(f"Готово: {run_dir}")


if __name__ == "__main__":
    main()
