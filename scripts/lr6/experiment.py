"""Запуск итоговых серий ЛР6 из закоммиченного кода."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from ai_agent import files, run
from ai_agent.labs.lr6 import data, runner

CONFIGS = {
    "single": ("configs/lr6/single.yaml", 1),
    "multi": ("configs/lr6/multi.yaml", 2),
    "full_query": ("configs/lr6/full_query.yaml", 3),
}


def input_hashes(config_path: Path, cfg: dict) -> dict[str, str]:
    paths = {
        "config.yaml": config_path,
        "data/lr6/tasks.json": data.TASKS_PATH,
        "data/manifest.json": files.MANIFEST_PATH,
        "endpoint_lr5.yaml": files.PROJECT_ROOT / cfg["model"]["endpoint_file"],
    }
    for name, path in cfg["prompts"].items():
        if isinstance(path, dict):
            for role, worker_path in path.items():
                paths[f"prompt:{name}:{role}"] = (
                    files.PROJECT_ROOT / worker_path
                )
        else:
            paths[f"prompt:{name}"] = files.PROJECT_ROOT / path
    forecast = files.PROJECT_ROOT / "reports/lr6/forecast.md"
    if forecast.exists():
        paths["reports/lr6/forecast.md"] = forecast
    return {
        name: files.get_sha256(path)
        for name, path in paths.items()
        if path.exists()
    }


def config_summary(cfg: dict) -> str:
    series = cfg["series"]
    agent = cfg["agent"]
    return (
        f"series={series['name']}, architecture={agent.get('architecture')}, "
        f"split={series.get('split')}, "
        f"n_tasks={len(series.get('task_ids') or []) or 'all'}, "
        f"full_query={agent.get('full_query_to_worker', False)}"
    )


def metrics_summary(metrics: dict) -> str:
    success = metrics.get("success", {})
    parts = []
    for group in ("all", "multi_service", "single_service"):
        row = success.get(group)
        if row:
            parts.append(f"{group}={row['passed']}/{row['n']}")
    costs = metrics.get("costs", {})
    model = (costs.get("model_calls") or {}).get("median")
    if model is not None:
        parts.append(f"model_median={model}")
    return ", ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", choices=sorted(CONFIGS))
    parser.add_argument(
        "--resume",
        type=Path,
        help="каталог прерванной серии; дозапускает только отсутствующие ключи",
    )
    args = parser.parse_args()

    if args.resume is not None:
        run_dir = args.resume
        if not (run_dir / files.CONFIG_FILENAME).exists():
            raise SystemExit(f"Нет config.yaml в {run_dir}")
        print(f"Продолжение серии: {run_dir}")
        runner.resume_run(run_dir)
        print(f"Готово: {run_dir}")
        return

    if args.series is None:
        raise SystemExit("Укажите --series или --resume")
    config_rel, experiment = CONFIGS[args.series]
    config_path = files.PROJECT_ROOT / config_rel
    cfg = files.read_yaml(config_path)
    print(f"Серия {args.series}: {config_rel}")
    run_dir = run.run(
        config_path,
        {},
        exp=experiment,
        series=args.series,
        sha256=input_hashes(config_path, cfg),
        lab_fn=partial(runner.experiment_lab),
        libs=("agentdojo", "openai", "PyYAML"),
        config_summary=config_summary,
        metrics_summary=metrics_summary,
    )
    print(f"Готово: {run_dir}")


if __name__ == "__main__":
    main()
