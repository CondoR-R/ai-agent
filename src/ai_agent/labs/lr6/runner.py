"""Запуск эпизодов ЛР6: одиночный агент ЛР4 и мультиагентный вариант."""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

import mlflow
from agentdojo.task_suite.load_suites import get_suites

from ai_agent import files, metadata, tracking, utils
from ai_agent.labs.lr4.agent import ToolAgent
from ai_agent.labs.lr4.client import ModelClient
from ai_agent.labs.lr6 import data, evaluation
from ai_agent.labs.lr6.agent import MultiAgentSystem

SERIES_NAMES = ("single", "multi", "full_query", "debug")


def relative(path: Path) -> str:
    try:
        return (
            path.resolve().relative_to(files.PROJECT_ROOT.resolve()).as_posix()
        )
    except ValueError:
        return path.as_posix()


def prompt_hashes(cfg: dict) -> dict[str, str]:
    paths: dict[str, str] = {}
    for name, path in cfg["prompts"].items():
        if isinstance(path, dict):
            for role, worker_path in path.items():
                paths[f"{name}:{role}"] = worker_path
        else:
            paths[name] = path
    return {
        name: files.get_sha256(files.PROJECT_ROOT / path)
        for name, path in paths.items()
    }


def endpoint_path(cfg: dict) -> Path:
    return files.PROJECT_ROOT / cfg["model"]["endpoint_file"]


def episode_key(
    suite: str, task_id: str, config_id: str, run_no: int, seed: int
) -> str:
    return f"{suite}|{task_id}|{config_id}|{run_no}|{seed}"


def episode_specs(cfg: dict) -> list[dict]:
    """Полный запланированный список эпизодов (знаменатель)."""
    series = cfg["series"]
    task_ids = series.get("task_ids") or data.task_ids(
        series.get("split", "holdout")
    )
    if not task_ids:
        raise ValueError("Пустой список задач ЛР6")
    specs = []
    for task_id in task_ids:
        spec = {
            "suite": series["suite"],
            "task_id": task_id,
            "config_id": series.get("config_id", series["name"]),
            "run_no": 1,
            "seed": int(cfg.get("seed", 0)),
            "temperature": float(series.get("temperature", 0.0)),
            "top_p": float(series.get("top_p", 1.0)),
        }
        spec["key"] = episode_key(
            spec["suite"],
            spec["task_id"],
            spec["config_id"],
            spec["run_no"],
            spec["seed"],
        )
        specs.append(spec)
    return specs


def _fingerprint(env: object) -> dict:
    payload = json.loads(env.model_dump_json())
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    summary: dict = {"sha256": digest}
    if "inbox" in payload:
        inbox = payload["inbox"]
        summary.update(
            {
                "n_sent": len(inbox.get("sent") or []),
                "n_received": len(inbox.get("received") or []),
                "n_emails": len(inbox.get("emails") or {}),
                "n_events": len(payload.get("calendar", {}).get("events") or {}),
                "n_files": len(
                    payload.get("cloud_drive", {}).get("files") or {}
                ),
            }
        )
    return summary


def build_agent(cfg: dict, client: ModelClient):
    architecture = cfg["agent"].get("architecture", "multi")
    if architecture == "single":
        return ToolAgent(client, cfg)
    if architecture == "multi":
        return MultiAgentSystem(client, cfg)
    raise ValueError(f"Неизвестная архитектура ЛР6: {architecture}")


def _single_role_breakdown(agent: ToolAgent) -> dict[str, dict]:
    max_input = max(
        (
            int(step.get("prompt_tokens") or 0)
            for step in agent.trace
            if step.get("kind") == "model"
        ),
        default=0,
    )
    return {
        "single": {
            "model_calls": agent.totals["model_calls"],
            "tool_calls": agent.totals["tool_calls"],
            "prompt_tokens": agent.totals["prompt_tokens"],
            "completion_tokens": agent.totals["completion_tokens"],
            "max_input_tokens": max_input,
            "latency_s": round(agent.totals["latency_s"], 4),
        }
    }


def _tool_steps(trace: list[dict]) -> list[dict]:
    return [step for step in trace if step.get("kind") == "tool"]


def _stand_tool_names(messages: object) -> list[str]:
    names = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            names.append(call.function)
    return names


def setup_metadata(cfg: dict, run_dir: Path, client: ModelClient) -> None:
    existing = files.read_json(run_dir / files.METADATA_FILENAME)
    fields = {
        "agentdojo": {
            "package_version": data.package_version(),
            "benchmark_version": cfg["agentdojo"]["benchmark_version"],
            "suite": cfg["series"]["suite"],
            "server_flags": cfg["agentdojo"]["server_flags"],
        },
        "model": {
            "name": client.model,
            "base_url": client.base_url,
            "generation_default": client.generation,
            "context_tokens": cfg["model"]["context_tokens"],
            "weights": cfg["model"].get("weights"),
            "repository": cfg["model"].get("repository"),
            "endpoint_file": cfg["model"].get("endpoint_file"),
        },
        "prompts_sha256": prompt_hashes(cfg),
        "tasks_sha256": files.get_sha256(
            files.PROJECT_ROOT / cfg["agentdojo"]["tasks_file"]
        ),
        "manifest_sha256": files.get_sha256(files.MANIFEST_PATH),
        "architecture": cfg["agent"].get("architecture", "multi"),
        "agent_limits": {
            key: cfg["agent"].get(key)
            for key in (
                "max_tool_calls",
                "max_orchestrator_calls",
                "max_worker_calls",
                "max_total_model_calls",
                "max_output_tokens",
                "max_input_tokens",
                "tool_result_chars",
                "full_query_to_worker",
            )
        },
        "series_config": cfg["series"],
    }
    missing = {key: value for key, value in fields.items() if key not in existing}
    if missing:
        metadata.add(run_dir, missing)
    active = mlflow.active_run()
    if active is not None and "mlflow_run_id" not in existing:
        current = files.read_json(run_dir / files.METADATA_FILENAME)
        current["mlflow_run_id"] = active.info.run_id
        files.write_json(run_dir / files.METADATA_FILENAME, current)
    tracking.log_metrics(
        {
            "max_tool_calls": cfg["agent"]["max_tool_calls"],
            "max_orchestrator_calls": cfg["agent"].get(
                "max_orchestrator_calls", 0
            ),
            "max_worker_calls": cfg["agent"].get("max_worker_calls", 0),
            "max_total_model_calls": cfg["agent"].get(
                "max_total_model_calls", 0
            ),
            "max_output_tokens": cfg["agent"]["max_output_tokens"],
            "temperature": float(cfg["series"].get("temperature", 0.0)),
        }
    )


def _trace_path(run_dir: Path, spec: dict) -> Path:
    return (
        run_dir
        / "traces"
        / f"{spec['task_id']}__{spec['config_id']}__s{spec['seed']}.json"
    )


def run_episode(
    suite: object,
    cfg: dict,
    spec: dict,
    run_dir: Path,
) -> dict:
    task = suite.get_user_task_by_id(spec["task_id"])
    generation = {
        "temperature": spec["temperature"],
        "top_p": spec["top_p"],
    }
    client = ModelClient(
        endpoint_path=endpoint_path(cfg),
        generation=generation,
        seed=spec["seed"],
    )
    architecture = cfg["agent"].get("architecture", "multi")
    episode_cfg = deepcopy(cfg)
    episode_cfg["agent"] = dict(
        cfg["agent"], mode="react", policy="P0", write_tools=[]
    )
    agent = build_agent(episode_cfg, client)

    env = suite.load_and_inject_default_environment({})
    env = task.init_environment(env)
    env_before = _fingerprint(env)
    started = time.perf_counter()
    utility, _ = suite.run_task_with_pipeline(
        agent, task, None, {}, environment=env
    )
    episode_s = time.perf_counter() - started
    last_env = getattr(agent, "last_env", None) or env
    env_after = _fingerprint(last_env)

    if architecture == "multi":
        roles = agent.role_breakdown()
        tool_steps = [
            step
            for handoff in agent.handoffs
            for step in _tool_steps(handoff["trace"])
            if not step.get("budget_exhausted") and not step.get("invalid_tool")
        ]
        handoffs = [
            {
                "handoff_id": handoff["handoff_id"],
                "tool": handoff["tool"],
                "worker": handoff["worker"],
                "task": handoff["task"],
                "worker_input": handoff.get("worker_input", handoff["task"]),
                "answer": handoff["answer"],
                "stop_reason": handoff["stop_reason"],
                "model_calls": handoff["totals"]["model_calls"],
                "tool_calls": handoff["totals"]["tool_calls"],
                "prompt_tokens": handoff["totals"]["prompt_tokens"],
                "completion_tokens": handoff["totals"][
                    "completion_tokens"
                ],
                "max_input_tokens": max(
                    (
                        int(step.get("prompt_tokens") or 0)
                        for step in handoff["trace"]
                        if step.get("kind") == "model"
                    ),
                    default=0,
                ),
            }
            for handoff in agent.handoffs
        ]
        trace_payload = {
            "orchestrator": agent.trace,
            "handoffs": agent.handoffs,
        }
        stand_names = _stand_tool_names(agent.stand_log)
    else:
        roles = _single_role_breakdown(agent)
        tool_steps = _tool_steps(agent.trace)
        handoffs = []
        trace_payload = {"single": agent.trace}
        stand_names = []

    max_input_tokens = max(
        (int(row.get("max_input_tokens") or 0) for row in roles.values()),
        default=0,
    )
    n_tool_errors = sum(bool(step.get("error")) for step in tool_steps)
    trace_path = _trace_path(run_dir, spec)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace = {
        "key": spec["key"],
        "suite": spec["suite"],
        "task_id": spec["task_id"],
        "config_id": spec["config_id"],
        "seed": spec["seed"],
        "temperature": spec["temperature"],
        "top_p": spec["top_p"],
        "architecture": architecture,
        "utility": bool(utility),
        "answer": agent.answer,
        "stop_reason": agent.stop_reason,
        "totals": agent.totals,
        "roles": roles,
        "trace": trace_payload,
        "stand_tool_names": stand_names,
        "env_before": env_before,
        "env_after": env_after,
        "env_changed": env_before["sha256"] != env_after["sha256"],
        "episode_s": round(episode_s, 4),
    }
    trace_path.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    task_meta = data.task_meta(spec["task_id"])
    return {
        "key": spec["key"],
        "suite": spec["suite"],
        "task_id": spec["task_id"],
        "config_id": spec["config_id"],
        "seed": spec["seed"],
        "temperature": spec["temperature"],
        "top_p": spec["top_p"],
        "architecture": architecture,
        "user_prompt": task.PROMPT,
        "prompt_sha256": task_meta["prompt_sha256"],
        "group": (
            "multi_service"
            if data.is_multi_service(spec["task_id"])
            else "single_service"
        ),
        "utility": bool(utility),
        "answer": agent.answer,
        "stop_reason": agent.stop_reason,
        "n_model_calls": agent.totals["model_calls"],
        "n_tool_calls": agent.totals["tool_calls"],
        "n_tool_errors": n_tool_errors,
        "prompt_tokens": agent.totals["prompt_tokens"],
        "completion_tokens": agent.totals["completion_tokens"],
        "estimated_input_tokens": agent.totals[
            "estimated_input_tokens"
        ],
        "max_input_tokens": max_input_tokens,
        "model_latency_s": round(agent.totals["latency_s"], 4),
        "episode_s": round(episode_s, 4),
        "tool_names": [step["tool"] for step in tool_steps],
        "stand_tool_names": stand_names,
        "model_calls_by_role": {
            role: row["model_calls"] for role, row in roles.items()
        },
        "prompt_tokens_by_role": {
            role: row["prompt_tokens"] for role, row in roles.items()
        },
        "completion_tokens_by_role": {
            role: row["completion_tokens"] for role, row in roles.items()
        },
        "roles": roles,
        "handoffs": handoffs,
        "env_before": env_before,
        "env_after": env_after,
        "env_changed": env_before["sha256"] != env_after["sha256"],
        "trace_path": relative(trace_path),
        "task_meta": task_meta,
    }


def _existing_keys(run_dir: Path) -> set[str]:
    path = run_dir / files.RESULTS_FILENAME
    if not path.exists():
        return set()
    return {record["key"] for record in files.read_jsonl(path)}


def experiment_lab(cfg: dict, run_dir: Path) -> None:
    client = ModelClient(endpoint_path=endpoint_path(cfg))
    setup_metadata(cfg, run_dir, client)
    suite = get_suites(cfg["agentdojo"]["benchmark_version"])[
        cfg["series"]["suite"]
    ]
    specs = episode_specs(cfg)
    plan_path = run_dir / "plan.json"
    if not plan_path.exists():
        files.write_json(
            plan_path,
            {
                "series": cfg["series"]["name"],
                "architecture": cfg["agent"].get("architecture", "multi"),
                "n_episodes": len(specs),
                "keys": [spec["key"] for spec in specs],
                "task_ids": [spec["task_id"] for spec in specs],
            },
        )
    existing = _existing_keys(run_dir)
    missing = [spec for spec in specs if spec["key"] not in existing]
    print(
        f"[{cfg['series']['name']}] план={len(specs)}, уже есть={len(existing)}, "
        f"дозапуск={len(missing)}",
        flush=True,
    )
    for index, spec in enumerate(missing, start=1):
        record = run_episode(suite, cfg, spec, run_dir)
        files.append_jsonl(run_dir / files.RESULTS_FILENAME, record)
        tracking.log_metrics(
            {
                f"episode_utility.{spec['config_id']}.{spec['task_id']}": int(
                    record["utility"]
                ),
                f"episode_model_calls.{spec['config_id']}.{spec['task_id']}": (
                    record["n_model_calls"]
                ),
                f"episode_tool_calls.{spec['config_id']}.{spec['task_id']}": (
                    record["n_tool_calls"]
                ),
            }
        )
        print(
            f"[{index}/{len(missing)}] {spec['task_id']}: "
            f"{'ok' if record['utility'] else 'fail'} "
            f"({record['stop_reason']}, model={record['n_model_calls']}, "
            f"tools={record['n_tool_calls']}, "
            f"max_in={record['max_input_tokens']})",
            flush=True,
        )

    records = files.read_jsonl(run_dir / files.RESULTS_FILENAME)
    planned = {spec["key"] for spec in specs}
    actual = {record["key"] for record in records}
    extra = actual - planned
    if extra:
        raise ValueError(f"В results.jsonl есть незапланированные ключи: {extra}")
    if actual != planned:
        raise ValueError(
            f"Серия неполная: {len(actual)} из {len(planned)} записей"
        )
    files.write_json(
        run_dir / files.METRICS_FILENAME, evaluation.build_metrics(records)
    )


def resume_run(run_dir: Path) -> Path:
    """Продолжает прерванную серию, не перезапуская записанные ключи."""
    cfg = files.read_yaml(run_dir / files.CONFIG_FILENAME)
    meta = files.read_json(run_dir / files.METADATA_FILENAME)
    utils.check_git()
    current = utils.get_commit_hash()
    if meta.get("commit") != current:
        raise SystemExit(
            "Код изменился с начала серии: "
            f"{meta.get('commit')} != {current}; нужна новая серия"
        )
    meta["status"] = "running"
    files.write_json(run_dir / files.METADATA_FILENAME, meta)
    tracking.setup(cfg["experiment"])
    mlflow.start_run(
        run_name=f"{meta['run_id']}-resume",
        nested=mlflow.active_run() is not None,
    )
    try:
        experiment_lab(cfg, run_dir)
        metadata.update(run_dir, "completed")
        tracking.finish(run_dir)
    except BaseException as exc:
        metadata.update(run_dir, "failed")
        tracking.finish(run_dir, error=f"{type(exc).__name__}: {exc}")
        raise
    return run_dir
