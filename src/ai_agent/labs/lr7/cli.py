"""CLI ЛР7: единая точка запуска eval.py и scripts/lr7/experiment.py."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import mlflow

from ai_agent import files, metadata, run, tracking, utils
from ai_agent.labs.lr7 import runner

# имя -> (конфигурация, номер эксперимента, прогонов, split, tracing, версия)
CONFIGS = {
    "base": ("configs/lr7/base.yaml", 1, 3, "holdout", True, "base"),
    "aa": ("configs/lr7/base.yaml", 2, 3, "holdout", True, "aa"),
    "candidate": (
        "configs/lr7/candidate.yaml",
        3,
        3,
        "holdout",
        True,
        "candidate",
    ),
    "fixed": ("configs/lr7/fixed.yaml", 4, 3, "holdout", True, "fixed"),
    "trace_on": ("configs/lr7/base.yaml", 5, 1, "dev", True, "trace_on"),
    "trace_off": ("configs/lr7/base.yaml", 6, 1, "dev", False, "trace_off"),
}


def config_summary(cfg: dict) -> str:
    return (
        f"version={cfg['agent'].get('variant')}, "
        f"runs={cfg['eval']['runs']}, split={cfg['eval']['split']}, "
        f"temperature={cfg['eval']['temperature']}"
    )


def metrics_summary(metrics: dict) -> str:
    return (
        f"solved_majority={metrics.get('solved_majority')}"
        f"/{metrics.get('n_tasks')}, "
        f"episodes={metrics.get('n_episodes')}, "
        f"median_s={metrics.get('median_episode_s')}"
    )


def resume(run_dir: Path, name: str, config_rel: str) -> Path:
    plan = files.read_json(run_dir / "plan.json")
    cfg = files.read_yaml(run_dir / files.CONFIG_FILENAME)
    meta = files.read_json(run_dir / files.METADATA_FILENAME)
    utils.check_git()
    if meta.get("commit") != utils.get_commit_hash():
        raise SystemExit("Код изменился с начала серии: нужна новая серия")
    meta["status"] = "running"
    files.write_json(run_dir / files.METADATA_FILENAME, meta)
    tracking.setup(cfg["experiment"])
    mlflow.start_run(
        run_name=f"{meta['run_id']}-resume",
        nested=mlflow.active_run() is not None,
    )
    try:
        runner.eval_lab(
            cfg,
            run_dir,
            version=plan["version"],
            config_path=files.PROJECT_ROOT / config_rel,
            runs=int(plan["runs"]),
            split=plan["split"],
            traced=bool(plan["traced"]),
            task_ids=plan["task_ids"],
            out_dir=files.PROJECT_ROOT / "eval" / plan["version"],
        )
        metadata.update(run_dir, "completed")
        tracking.finish(run_dir)
    except BaseException as exc:
        metadata.update(run_dir, "failed")
        tracking.finish(run_dir, error=f"{type(exc).__name__}: {exc}")
        raise
    return run_dir


def run_named(
    name: str,
    *,
    runs: int | None = None,
    resume_dir: Path | None = None,
) -> Path:
    if name not in CONFIGS:
        raise SystemExit(
            f"Неизвестная версия {name!r}; доступно: {sorted(CONFIGS)}"
        )
    config_rel, experiment, default_runs, split, traced, version = CONFIGS[
        name
    ]
    if resume_dir is not None:
        return resume(resume_dir, name, config_rel)

    config_path = files.PROJECT_ROOT / config_rel
    cfg = files.read_yaml(config_path)
    runs = default_runs if runs is None else int(runs)
    cli_cfg = {"eval": {"runs": runs}}
    print(
        f"ЛР7 {name}: {config_rel}, runs={runs}, split={split}, "
        f"tracing={traced}, version={version}"
    )
    run_dir = run.run(
        config_path,
        cli_cfg,
        exp=experiment,
        series=name,
        sha256=runner.input_hashes(cfg, config_path),
        lab_fn=partial(
            runner.eval_lab,
            version=version,
            config_path=config_path,
            runs=runs,
            split=split,
            traced=traced,
            out_dir=files.PROJECT_ROOT / "eval" / version,
        ),
        libs=("agentdojo", "openai", "PyYAML", "mlflow"),
        config_summary=config_summary,
        metrics_summary=metrics_summary,
    )
    return run_dir
