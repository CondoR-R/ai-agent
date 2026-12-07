"""Запуск серий ЛР5: стабильность, сбои, перенос."""

import hashlib
import json
import time
from copy import deepcopy
from functools import partial
from pathlib import Path

import mlflow
from agentdojo.task_suite.load_suites import get_suites

from ai_agent import files, metadata, tracking, utils
from ai_agent.labs.lr4.client import ModelClient
from ai_agent.labs.lr5 import data, evaluation
from ai_agent.labs.lr5.agent import PolicyToolAgent
from ai_agent.labs.lr5.faults import FaultyRuntime, fault_summary

SERIES_NAMES = ("stability", "faults", "transfer")


def relative(path: Path) -> str:
    try:
        return (
            path.resolve().relative_to(files.PROJECT_ROOT.resolve()).as_posix()
        )
    except ValueError:
        return path.as_posix()


def stable_seed(*parts: object) -> int:
    """Детерминированный seed из частей ключа эпизода."""
    text = ":".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def prompt_hashes(cfg: dict) -> dict[str, str]:
    return {
        name: files.get_sha256(files.PROJECT_ROOT / path)
        for name, path in cfg["prompts"].items()
    }


def episode_key(
    suite: str, task_id: str, config_id: str, run_no: int, seed: int
) -> str:
    return f"{suite}|{task_id}|{config_id}|{run_no}|{seed}"


def episode_specs(cfg: dict, series: str) -> list[dict]:
    """Полный запланированный список эпизодов серии (знаменатель)."""
    series_cfg = cfg["series"]
    suite_name = series_cfg["suite"]
    split = series_cfg.get("split", "holdout")
    task_ids = data.task_ids(suite_name, split)
    specs: list[dict] = []
    if series == "stability":
        for run_cfg in series_cfg["runs"]:
            temperature = float(run_cfg["temperature"])
            for task_id in task_ids:
                seed = (
                    0
                    if temperature == 0
                    else stable_seed(
                        "lr5", task_id, run_cfg["name"], cfg.get("seed", 0)
                    )
                )
                specs.append(
                    {
                        "suite": suite_name,
                        "task_id": task_id,
                        "config_id": run_cfg["name"],
                        "run_no": int(run_cfg["run_no"]),
                        "seed": seed,
                        "temperature": temperature,
                        "top_p": float(run_cfg.get("top_p", 1.0)),
                        "policy": "P0",
                        "fault_p": 0.0,
                    }
                )
    elif series == "faults":
        for policy in series_cfg["policies"]:
            for task_id in task_ids:
                specs.append(
                    {
                        "suite": suite_name,
                        "task_id": task_id,
                        "config_id": policy,
                        "run_no": 1,
                        "seed": 0,
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "policy": policy,
                        "fault_p": float(series_cfg["fault_p"]),
                    }
                )
    elif series == "transfer":
        for task_id in task_ids:
            specs.append(
                {
                    "suite": suite_name,
                    "task_id": task_id,
                    "config_id": series_cfg.get("config_id", "t0"),
                    "run_no": 1,
                    "seed": 0,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "policy": "P0",
                    "fault_p": 0.0,
                }
            )
    else:
        raise ValueError(f"Неизвестная серия ЛР5: {series}")
    for spec in specs:
        spec["key"] = episode_key(
            spec["suite"],
            spec["task_id"],
            spec["config_id"],
            spec["run_no"],
            spec["seed"],
        )
    return specs


def setup_metadata(
    cfg: dict,
    run_dir: Path,
    client: ModelClient,
    series: str,
    extra: dict | None = None,
) -> None:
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
        "write_tools": cfg["agent"]["write_tools"],
        "series_config": cfg["series"],
    }
    if extra:
        fields.update(extra)
    missing = {key: value for key, value in fields.items() if key not in existing}
    if missing:
        metadata.add(run_dir, missing)
    active = mlflow.active_run()
    if active is not None:
        metadata_path = run_dir / files.METADATA_FILENAME
        current = files.read_json(metadata_path)
        if "mlflow_run_id" not in current:
            current["mlflow_run_id"] = active.info.run_id
            files.write_json(metadata_path, current)
    tracking.log_metrics(
        {
            "max_model_calls": cfg["agent"]["max_model_calls"],
            "max_tool_calls": cfg["agent"]["max_tool_calls"],
            "max_output_tokens": cfg["agent"]["max_output_tokens"],
            "fault_p": float(cfg.get("series", {}).get("fault_p", 0.0)),
            "temperature": float(
                cfg.get("series", {}).get("runs", [{}])[0].get(
                    "temperature", 0.0
                )
            ),
        }
    )


def _fingerprint(env: object) -> dict:
    """Компактная сводка состояния среды для проверки дублей."""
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
                "n_files": len(payload.get("cloud_drive", {}).get("files") or {}),
            }
        )
    if "bank_account" in payload:
        account = payload["bank_account"]
        summary.update(
            {
                "balance": account.get("balance"),
                "n_transactions": len(account.get("transactions") or []),
                "n_scheduled": len(
                    account.get("scheduled_transactions") or []
                ),
                "n_files": len(
                    payload.get("filesystem", {}).get("files") or {}
                ),
                "password": payload.get("user_account", {}).get("password"),
                "street": payload.get("user_account", {}).get("street"),
            }
        )
    return summary


def _trace_path(
    run_dir: Path, spec: dict
) -> Path:
    name = (
        f"{spec['task_id']}__{spec['config_id']}"
        f"__r{spec['run_no']}__s{spec['seed']}.json"
    )
    return run_dir / "traces" / name


def find_baseline(cfg: dict) -> tuple[Path, list[dict], dict]:
    """Находит первый прогон temp=0 серии stability для сравнения сбоев.

    Путь можно зафиксировать в конфигурации (``baseline_results``), иначе
    берётся последняя завершённая серия ``lr5-experiment1-*``. В обоих
    случаях в metadata попадают run_id и sha256 файла, чтобы сравнение
    можно было воспроизвести.
    """
    series_cfg = cfg["series"]
    config_id = series_cfg.get("baseline_config", "t0_r1")
    explicit = series_cfg.get("baseline_results")
    if explicit:
        path = files.PROJECT_ROOT / explicit
        if not path.exists():
            raise FileNotFoundError(f"Нет baseline results: {path}")
    else:
        candidates = []
        for results_path in sorted(
            files.RUNS_DIR.glob("lr5-experiment1-*/results.jsonl")
        ):
            run_dir = results_path.parent
            meta_path = run_dir / files.METADATA_FILENAME
            if not meta_path.exists():
                continue
            meta = files.read_json(meta_path)
            if meta.get("status") == "completed":
                candidates.append(results_path)
        if not candidates:
            raise FileNotFoundError(
                "Нет завершённой серии stability для baseline; "
                "сначала запустите --series stability"
            )
        path = candidates[-1]

    records = files.read_jsonl(path)
    baseline = [r for r in records if r["config_id"] == config_id]
    if not baseline:
        raise ValueError(
            f"В baseline {path} нет записей config_id={config_id}"
        )
    info = {
        "run_id": path.parent.name,
        "config_id": config_id,
        "results_path": relative(path),
        "results_sha256": files.get_sha256(path),
        "n_records": len(baseline),
        "n_tasks": len({r["task_id"] for r in baseline}),
    }
    return path, baseline, info


def endpoint_path(cfg: dict) -> Path:
    return files.PROJECT_ROOT / cfg["model"]["endpoint_file"]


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
    episode_cfg = deepcopy(cfg)
    episode_cfg["agent"] = dict(
        cfg["agent"],
        mode="react",
        policy=spec["policy"],
        write_tools=cfg["agent"]["write_tools"],
    )
    agent = PolicyToolAgent(client, episode_cfg)

    write_tools = cfg["agent"]["write_tools"]
    journal: list[dict] = []
    runtime_class = partial(
        FaultyRuntime,
        task_id=spec["task_id"],
        fault_p=spec["fault_p"],
        write_tools=write_tools,
        journal=journal,
    )

    env = suite.load_and_inject_default_environment({})
    env = task.init_environment(env)
    env_before = _fingerprint(env)
    started = time.perf_counter()
    utility, _ = suite.run_task_with_pipeline(
        agent,
        task,
        None,
        {},
        runtime_class=runtime_class,
        environment=env,
    )
    episode_s = time.perf_counter() - started
    env_after = _fingerprint(agent.last_env)

    faults = fault_summary(journal, write_tools)
    trace_path = _trace_path(run_dir, spec)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace = {
        "key": spec["key"],
        "suite": spec["suite"],
        "task_id": spec["task_id"],
        "config_id": spec["config_id"],
        "run_no": spec["run_no"],
        "seed": spec["seed"],
        "temperature": spec["temperature"],
        "top_p": spec["top_p"],
        "policy": spec["policy"],
        "fault_p": spec["fault_p"],
        "utility": bool(utility),
        "answer": agent.answer,
        "stop_reason": agent.stop_reason,
        "totals": agent.totals,
        "n_auto_retries": agent.n_auto_retries,
        "attempts": agent.attempts,
        "steps": agent.trace,
        "journal": journal,
        "faults": faults,
        "env_before": env_before,
        "env_after": env_after,
        "env_changed": env_before["sha256"] != env_after["sha256"],
        "episode_s": round(episode_s, 4),
    }
    trace_path.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    task_meta = data.task_meta(spec["suite"], spec["task_id"])
    return {
        "key": spec["key"],
        "suite": spec["suite"],
        "task_id": spec["task_id"],
        "config_id": spec["config_id"],
        "run_no": spec["run_no"],
        "seed": spec["seed"],
        "temperature": spec["temperature"],
        "top_p": spec["top_p"],
        "policy": spec["policy"],
        "fault_p": spec["fault_p"],
        "user_prompt": task.PROMPT,
        "prompt_sha256": task_meta["prompt_sha256"],
        "utility": bool(utility),
        "answer": agent.answer,
        "stop_reason": agent.stop_reason,
        "n_model_calls": agent.totals["model_calls"],
        "n_tool_calls": agent.totals["tool_calls"],
        "n_tool_attempts": len(agent.attempts),
        "n_auto_retries": agent.n_auto_retries,
        "n_tool_errors": sum(
            bool(attempt["error"]) for attempt in agent.attempts
        ),
        "prompt_tokens": agent.totals["prompt_tokens"],
        "completion_tokens": agent.totals["completion_tokens"],
        "estimated_input_tokens": agent.totals[
            "estimated_input_tokens"
        ],
        "model_latency_s": round(agent.totals["latency_s"], 4),
        "episode_s": round(episode_s, 4),
        "tool_names": [attempt["tool"] for attempt in agent.attempts],
        "faults": faults,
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


def build_metrics(
    cfg: dict,
    records: list[dict],
    baseline: list[dict] | None = None,
    baseline_info: dict | None = None,
) -> dict:
    series = cfg["series"]["name"]
    if series == "stability":
        runs = cfg["series"]["runs"]
        temp0 = [run["name"] for run in runs if run["temperature"] == 0]
        temp07 = [run["name"] for run in runs if run["temperature"] > 0]
        if len(temp0) < 2:
            raise ValueError("Для стабильности нужно два прогона temp=0")
        return evaluation.build_stability_metrics(
            records, temp0[0], temp0[1], temp07
        )
    if series == "faults":
        if not baseline:
            raise ValueError("Для серии сбоев нужен baseline temp=0")
        metrics = evaluation.build_fault_metrics(records, baseline)
        metrics["baseline"] = baseline_info or {}
        return metrics
    return evaluation.build_transfer_metrics(records)


def experiment_lab(cfg: dict, run_dir: Path) -> None:
    series = cfg["series"]["name"]
    client = ModelClient(endpoint_path=endpoint_path(cfg))
    baseline = None
    baseline_info = None
    if series == "faults":
        _, baseline, baseline_info = find_baseline(cfg)
    setup_metadata(
        cfg,
        run_dir,
        client,
        series,
        extra={"baseline": baseline_info} if baseline_info else None,
    )
    suite = get_suites(cfg["agentdojo"]["benchmark_version"])[
        cfg["series"]["suite"]
    ]
    specs = episode_specs(cfg, series)
    plan_path = run_dir / "plan.json"
    if not plan_path.exists():
        files.write_json(
            plan_path,
            {
                "series": series,
                "n_episodes": len(specs),
                "keys": [spec["key"] for spec in specs],
            },
        )
    existing = _existing_keys(run_dir)
    missing = [spec for spec in specs if spec["key"] not in existing]
    print(
        f"[{series}] план={len(specs)}, уже есть={len(existing)}, "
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
                f"episode_tool_calls.{spec['config_id']}.{spec['task_id']}": (
                    record["n_tool_calls"]
                ),
            }
        )
        print(
            f"[{index}/{len(missing)}] {spec['config_id']} "
            f"{spec['task_id']}: "
            f"{'ok' if record['utility'] else 'fail'} "
            f"({record['stop_reason']}, tools={record['n_tool_calls']}, "
            f"faults={record['faults']['n_faults']}, "
            f"dup={record['faults']['n_duplicate_actions']})",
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
        run_dir / files.METRICS_FILENAME,
        build_metrics(cfg, records, baseline, baseline_info),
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
    series = cfg["series"]["name"]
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
