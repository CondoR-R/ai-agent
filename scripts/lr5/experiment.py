"""Запуск итоговой серии ЛР5 из закоммиченного кода."""

import argparse
from functools import partial
from pathlib import Path

from ai_agent import files, run
from ai_agent.labs.lr5 import data, runner

CONFIGS = {
    "stability": ("configs/lr5/stability.yaml", 1),
    "faults": ("configs/lr5/faults.yaml", 2),
    "transfer": ("configs/lr5/transfer.yaml", 3),
}


def input_hashes(config_path: Path, cfg: dict) -> dict[str, str]:
    paths = {
        "config.yaml": config_path,
        "data/lr5/tasks.json": data.TASKS_PATH,
        "data/manifest.json": files.MANIFEST_PATH,
        "endpoint_lr5.yaml": files.PROJECT_ROOT / cfg["model"]["endpoint_file"],
    }
    for name, relative_path in cfg["prompts"].items():
        paths[f"prompt:{name}"] = files.PROJECT_ROOT / relative_path
    return {
        name: files.get_sha256(path)
        for name, path in paths.items()
        if path.exists()
    }


def config_summary(cfg: dict) -> str:
    series = cfg["series"]
    parts = [
        f"series={series['name']}",
        f"suite={series['suite']}",
        f"split={series.get('split')}",
    ]
    if "runs" in series:
        parts.append(f"runs={len(series['runs'])}")
    if "policies" in series:
        parts.append(f"policies={','.join(series['policies'])}")
    if "fault_p" in series:
        parts.append(f"fault_p={series['fault_p']}")
    return ", ".join(parts)


def metrics_summary(metrics: dict) -> str:
    if "temp0" in metrics:
        diff = metrics["temp0"]["n_differing"]
        unstable = metrics["temp07"]["unstable"]
        return (
            f"temp0 различий={diff}, "
            f"нестабильных={unstable['n_unstable']}/"
            f"{unstable['n_tasks']}"
        )
    if "policies" in metrics:
        return ", ".join(
            f"{name}={value['passed']}/{value['n']}"
            for name, value in metrics["policies"].items()
        )
    if "success" in metrics:
        success = metrics["success"]
        return (
            f"{success['passed']}/{success['n']} "
            f"({success['pct']}%), Wilson={success['wilson95']}"
        )
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", choices=sorted(CONFIGS), required=False)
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
