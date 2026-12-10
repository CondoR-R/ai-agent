"""Отладочный прогон ЛР6 без проверки чистого git; в отчёт не входит."""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_agent import files, metadata, utils
from ai_agent.labs.lr6 import data, runner
from ai_agent.labs.lr6.data import TASKS_REL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/lr6/debug.yaml")
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="id задач для отладки; по умолчанию все dev-задачи",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/lr6-debug"),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="продолжить уже созданный отладочный каталог",
    )
    args = parser.parse_args()

    config_path = files.PROJECT_ROOT / args.config
    cfg = files.read_yaml(config_path)
    task_ids = args.tasks or data.task_ids(cfg["series"].get("split", "dev"))
    if not task_ids:
        raise SystemExit("Пустой список отладочных задач")
    cfg["series"]["task_ids"] = list(task_ids)
    cfg["series"]["config_id"] = "debug"

    if args.run_dir is not None:
        run_dir = args.run_dir
    else:
        run_dir = args.out / f"debug-{utils.time_now()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    files.write_yaml(run_dir / files.CONFIG_FILENAME, cfg)
    if not (run_dir / files.METADATA_FILENAME).exists():
        sha = {
            "config.yaml": files.get_sha256(run_dir / files.CONFIG_FILENAME),
            TASKS_REL: files.get_sha256(data.TASKS_PATH),
            "data/manifest.json": files.get_sha256(files.MANIFEST_PATH),
        }
        metadata.init(
            run_dir,
            run_dir.name,
            "debug",
            cfg,
            ("agentdojo", "openai", "PyYAML"),
            sha,
        )
    try:
        runner.experiment_lab(cfg, run_dir)
    except BaseException:
        metadata.update(run_dir, "failed")
        raise
    metadata.update(run_dir, "completed")
    print(f"Отладка готова: {run_dir}")


if __name__ == "__main__":
    main()
