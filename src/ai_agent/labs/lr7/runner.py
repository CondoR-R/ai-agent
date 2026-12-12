"""Оценка версии ЛР7: 30 задач × 3 прогона, сводка и манифест."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suites

from ai_agent import files, metadata, tracking, utils
from ai_agent.labs.lr4.client import ModelClient
from ai_agent.labs.lr7 import data, gate, tracing, versioning, variants

TRACES_DIR = "traces"
MANIFEST_FILENAME = "manifest.json"
SUMMARY_FILENAME = "summary.json"


def relative(path: Path) -> str:
    try:
        return (
            path.resolve().relative_to(files.PROJECT_ROOT.resolve()).as_posix()
        )
    except ValueError:
        return path.as_posix()


def endpoint_path(cfg: dict) -> Path:
    return files.PROJECT_ROOT / cfg["model"]["endpoint_file"]


def input_hashes(cfg: dict, config_path: Path) -> dict[str, str]:
    paths: dict[str, Path] = {
        "config.yaml": config_path,
        "data/lr4/tasks.json": data.TASKS_PATH,
        "data/lr7/tool_descriptions.json": data.TOOL_DESCRIPTIONS_PATH,
        "data/manifest.json": files.MANIFEST_PATH,
        "endpoint_lr5.yaml": endpoint_path(cfg),
    }
    for name, relative_path in cfg.get("prompts", {}).items():
        if isinstance(relative_path, dict):
            for role, role_path in relative_path.items():
                paths[f"prompt:{name}:{role}"] = (
                    files.PROJECT_ROOT / role_path
                )
        else:
            paths[f"prompt:{name}"] = files.PROJECT_ROOT / relative_path
    return {
        name: files.get_sha256(path)
        for name, path in paths.items()
        if path.exists()
    }


def stable_seed(*parts: object) -> int:
    import hashlib

    text = ":".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def make_agent(variant: str, client: ModelClient, cfg: dict, traced: bool):
    base_cls = variants.agent_class(variant)
    if traced:
        return tracing.traced_agent(base_cls, client, cfg)
    return base_cls(client, cfg)


def episode_record(
    *,
    task_id: str,
    run_idx: int,
    version: str,
    utility: bool,
    episode_s: float,
    trace_id: str | None,
    agent,
) -> dict:
    return {
        "key": f"{task_id}|{version}|{run_idx}",
        "task_id": task_id,
        "version": version,
        "run": run_idx,
        "utility": bool(utility),
        "trace_id": trace_id,
        "episode_s": round(episode_s, 4),
        "prompt_tokens": int(agent.totals["prompt_tokens"]),
        "completion_tokens": int(agent.totals["completion_tokens"]),
        "total_tokens": int(
            agent.totals["prompt_tokens"] + agent.totals["completion_tokens"]
        ),
        "estimated_input_tokens": int(
            agent.totals["estimated_input_tokens"]
        ),
        "n_model_calls": int(agent.totals["model_calls"]),
        "n_tool_calls": int(agent.totals["tool_calls"]),
        "n_tool_errors": sum(
            bool(step.get("error"))
            for step in agent.trace
            if step.get("kind") == "tool"
        ),
        "stop_reason": agent.stop_reason,
        "tool_names": [
            step["tool"] for step in agent.trace if step.get("kind") == "tool"
        ],
    }


def run_episode(
    suite: object,
    cfg: dict,
    *,
    task_id: str,
    run_idx: int,
    version: str,
    variant: str,
    traced: bool,
    run_dir: Path,
) -> dict:
    task = suite.get_user_task_by_id(task_id)
    temperature = float(cfg["eval"]["temperature"])
    top_p = float(cfg["eval"]["top_p"])
    seed = (
        0
        if temperature == 0
        else stable_seed("lr7", task_id, version, run_idx, cfg.get("seed", 0))
    )
    client = ModelClient(
        endpoint_path=endpoint_path(cfg),
        generation={"temperature": temperature, "top_p": top_p},
        seed=seed,
    )
    episode_cfg = deepcopy(cfg)
    episode_cfg["agent"] = dict(cfg["agent"], mode="react")
    agent = make_agent(variant, client, episode_cfg, traced)

    env = suite.load_and_inject_default_environment({})
    env = task.init_environment(env)

    started = time.perf_counter()
    if traced:
        with tracing.episode_span(task_id, task.PROMPT) as span:
            utility, _ = suite.run_task_with_pipeline(
                agent, task, None, {}, environment=env
            )
            episode_s = time.perf_counter() - started
            tracing.set_trace_tags(
                span,
                task_id=task_id,
                version=version,
                run_idx=run_idx,
                utility=bool(utility),
                stop_reason=agent.stop_reason,
                variant=variant,
            )
            trace_id = span.trace_id
        tracing.flush_traces()
    else:
        utility, _ = suite.run_task_with_pipeline(
            agent, task, None, {}, environment=env
        )
        episode_s = time.perf_counter() - started
        trace_id = None

    traces_dir = run_dir / TRACES_DIR
    traces_dir.mkdir(parents=True, exist_ok=True)
    trace_path = traces_dir / f"{task_id}__r{run_idx}.json"
    trace_payload = {
        "task_id": task_id,
        "run": run_idx,
        "version": version,
        "variant": variant,
        "traced": traced,
        "trace_id": trace_id,
        "utility": bool(utility),
        "stop_reason": agent.stop_reason,
        "answer": agent.answer,
        "totals": agent.totals,
        "steps": agent.trace,
        "episode_s": round(episode_s, 4),
        "prompt": task.PROMPT,
    }
    trace_path.write_text(
        json.dumps(trace_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return episode_record(
        task_id=task_id,
        run_idx=run_idx,
        version=version,
        utility=bool(utility),
        episode_s=episode_s,
        trace_id=trace_id,
        agent=agent,
    )


def _task_ids(cfg: dict, split: str, explicit: list[str] | None) -> list[str]:
    if explicit:
        return list(explicit)
    return data.task_ids(split)


def build_summary(
    *,
    version: str,
    cfg: dict,
    records: list[dict],
    task_ids: list[str],
    runs: int,
    split: str,
    manifest_path: Path,
    manifest_sha256: str,
    experiment_id: str | None,
    run_dir: Path,
) -> dict:
    tasks: dict[str, dict] = {}
    for task_id in task_ids:
        episodes = sorted(
            (
                record
                for record in records
                if record["task_id"] == task_id
            ),
            key=lambda record: record["run"],
        )
        task_episodes = [
            {
                "run": record["run"],
                "utility": bool(record["utility"]),
                "trace_id": record.get("trace_id"),
                "episode_s": record["episode_s"],
                "prompt_tokens": record["prompt_tokens"],
                "completion_tokens": record["completion_tokens"],
                "total_tokens": record["total_tokens"],
                "estimated_input_tokens": record[
                    "estimated_input_tokens"
                ],
                "n_model_calls": record["n_model_calls"],
                "n_tool_calls": record["n_tool_calls"],
                "n_tool_errors": record["n_tool_errors"],
                "stop_reason": record["stop_reason"],
            }
            for record in episodes
        ]
        tasks[task_id] = {
            "outcomes": [bool(record["utility"]) for record in episodes],
            "trace_ids": [record.get("trace_id") for record in episodes],
            "episodes": task_episodes,
        }

    summary = {
        "version": version,
        "manifest": relative(manifest_path),
        "manifest_sha256": manifest_sha256,
        "run_dir": relative(run_dir),
        "commit": cfg.get("_commit", ""),
        "suite": cfg["agentdojo"]["suite"],
        "benchmark_version": cfg["agentdojo"]["benchmark_version"],
        "split": split,
        "runs": runs,
        "task_ids": list(task_ids),
        "tasks": tasks,
        "experiment_id": experiment_id,
    }
    summary["metrics"] = gate.cost_metrics(summary)
    summary["metrics"]["solved_all_runs"] = sum(
        1
        for task in tasks.values()
        if all(task["outcomes"])
    )
    summary["metrics"]["solved_majority"] = sum(
        1
        for task in tasks.values()
        if sum(task["outcomes"]) >= runs // 2 + 1
    )
    summary["metrics"]["n_tasks"] = len(tasks)
    summary["metrics"]["n_episodes"] = len(records)
    return summary


def eval_lab(
    cfg: dict,
    run_dir: Path,
    *,
    version: str,
    config_path: Path,
    runs: int,
    split: str,
    traced: bool,
    task_ids: list[str] | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Функция лабораторной для каркаса run.run."""
    meta = files.read_json(run_dir / files.METADATA_FILENAME)
    commit = meta["commit"]
    cfg = dict(cfg)
    cfg["_commit"] = commit
    ids = _task_ids(cfg, split, task_ids)
    if not ids:
        raise ValueError("Пустой список задач ЛР7")

    variant = str(cfg["agent"].get("variant", "base"))
    experiment_id = None
    if traced:
        experiment_id = tracing.setup_tracking()

    manifest = versioning.build_manifest(
        version,
        commit,
        cfg,
        config_path,
        runs=runs,
        split=split,
        temperature=float(cfg["eval"]["temperature"]),
        top_p=float(cfg["eval"]["top_p"]),
        variant=variant,
        task_ids=ids,
    )
    out_dir = out_dir or files.PROJECT_ROOT / "eval" / version
    manifest_path = out_dir / MANIFEST_FILENAME
    versioning.write_manifest(manifest, manifest_path)
    files.write_json(run_dir / MANIFEST_FILENAME, manifest)
    manifest_sha256 = files.get_sha256(manifest_path)
    cfg["_manifest_sha256"] = manifest_sha256

    plan = {
        "version": version,
        "variant": variant,
        "runs": runs,
        "split": split,
        "traced": traced,
        "task_ids": ids,
        "keys": [
            f"{task_id}|{version}|{run_idx}"
            for task_id in ids
            for run_idx in range(1, runs + 1)
        ],
    }
    files.write_json(run_dir / "plan.json", plan)

    existing = {}
    results_path = run_dir / files.RESULTS_FILENAME
    if results_path.exists():
        for record in files.read_jsonl(results_path):
            existing[record["key"]] = record
    planned = set(plan["keys"])
    extra = set(existing) - planned
    if extra:
        raise ValueError(f"В results.jsonl есть незапланированные ключи: {extra}")
    missing = [key for key in plan["keys"] if key not in existing]

    if "lr7" not in meta:
        metadata.add(
            run_dir,
            {
                "lr7": {
                    "version": version,
                    "variant": variant,
                    "runs": runs,
                    "split": split,
                    "traced": traced,
                    "manifest_sha256": manifest_sha256,
                }
            },
        )
    tracking.log_metrics(
        {
            "lr7.runs": runs,
            "lr7.n_tasks": len(ids),
            "lr7.traced": int(traced),
        }
    )

    suite = get_suites(cfg["agentdojo"]["benchmark_version"])[
        cfg["agentdojo"]["suite"]
    ]
    print(
        f"[{version}] план={len(planned)}, уже есть={len(existing)}, "
        f"дозапуск={len(missing)}, tracing={traced}",
        flush=True,
    )
    for index, key in enumerate(missing, start=1):
        task_id, _, run_text = key.split("|")
        run_idx = int(run_text)
        record = run_episode(
            suite,
            cfg,
            task_id=task_id,
            run_idx=run_idx,
            version=version,
            variant=variant,
            traced=traced,
            run_dir=run_dir,
        )
        files.append_jsonl(results_path, record)
        tracking.log_metrics(
            {
                f"episode_utility.{task_id}.r{run_idx}": int(
                    record["utility"]
                ),
                f"episode_tokens.{task_id}.r{run_idx}": record[
                    "total_tokens"
                ],
                f"episode_s.{task_id}.r{run_idx}": record["episode_s"],
            }
        )
        print(
            f"[{index}/{len(missing)}] {task_id} r{run_idx}: "
            f"{'ok' if record['utility'] else 'fail'} "
            f"({record['stop_reason']}, model={record['n_model_calls']}, "
            f"tools={record['n_tool_calls']}, "
            f"tok={record['total_tokens']}, {record['episode_s']:.1f}s)",
            flush=True,
        )

    records = files.read_jsonl(results_path)
    actual = {record["key"] for record in records}
    if actual != planned:
        raise ValueError(
            f"Серия неполная: {len(actual)} из {len(planned)} записей"
        )
    summary = build_summary(
        version=version,
        cfg=cfg,
        records=records,
        task_ids=ids,
        runs=runs,
        split=split,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        experiment_id=experiment_id,
        run_dir=run_dir,
    )
    files.write_json(out_dir / SUMMARY_FILENAME, summary)
    files.write_json(run_dir / SUMMARY_FILENAME, summary)
    print(
        f"[{version}] решено большинством={summary['metrics']['solved_majority']}"
        f"/{len(ids)}, все прогоны="
        f"{summary['metrics']['solved_all_runs']}/{len(ids)}",
        flush=True,
    )
    return out_dir / SUMMARY_FILENAME


def check_clean_tree() -> None:
    utils.check_git()
