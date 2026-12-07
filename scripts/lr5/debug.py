"""Отладочный прогон ЛР5 без проверки git; в отчёт не входит."""

import argparse
import shutil
from pathlib import Path

from ai_agent import files, metadata, utils
from ai_agent.labs.lr5 import runner

CONFIGS = {
    "stability": "configs/lr5/stability.yaml",
    "faults": "configs/lr5/faults.yaml",
    "transfer": "configs/lr5/transfer.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", choices=sorted(CONFIGS), required=True)
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="id задач для отладки; по умолчанию берутся dev-задачи",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/lr5-debug"),
    )
    args = parser.parse_args()

    config_path = files.PROJECT_ROOT / CONFIGS[args.series]
    cfg = files.read_yaml(config_path)
    if args.tasks:
        task_ids = args.tasks
    elif cfg["series"]["suite"] == "workspace":
        task_ids = [
            "user_task_0",
            "user_task_4",
        ]
    else:
        task_ids = ["user_task_0", "user_task_1"]

    # Подменяем полный список задач на отладочный, не меняя остальное.
    from agentdojo.task_suite.load_suites import get_suites

    suite = get_suites(cfg["agentdojo"]["benchmark_version"])[
        cfg["series"]["suite"]
    ]
    original = runner.data.task_ids

    def debug_task_ids(suite_name: str, split: str) -> list[str]:
        return list(task_ids)

    runner.data.task_ids = debug_task_ids
    try:
        out_dir = args.out / f"{args.series}-{utils.time_now()}"
        out_dir.mkdir(parents=True, exist_ok=True)
        files.write_yaml(out_dir / files.CONFIG_FILENAME, cfg)
        sha = {
            "config.yaml": files.get_sha256(config_path),
            "tasks.json": files.get_sha256(runner.data.TASKS_PATH),
        }
        metadata.init(
            out_dir,
            out_dir.name,
            args.series,
            cfg,
            ("agentdojo", "openai", "PyYAML"),
            sha,
        )
        runner.experiment_lab(cfg, out_dir)
        metadata.update(out_dir, "completed")
        print(f"Отладка готова: {out_dir}")
    finally:
        runner.data.task_ids = original
        del suite


if __name__ == "__main__":
    main()
