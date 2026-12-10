"""Анализ результатов ЛР6: таблицы, рисунки и материалы для отчёта."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

mcache = Path("/tmp/lr6-mpl-cache")
mcache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mcache))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ai_agent import files  # noqa: E402
from ai_agent.labs.lr6 import data, evaluation  # noqa: E402

SERIES_EXP = {"single": 1, "multi": 2, "full_query": 3}
BASELINE_RUN = "lr5-experiment1-2026-12-07_22-20-31-55e681"
BASELINE_CONFIG = "t0_r1"
BASELINE_COMMIT = "ec8650130272b0448482ab742735b502b170d0af"
ROOT = files.PROJECT_ROOT
REPORT_DIR = ROOT / "reports" / "lr6"
TABLES_DIR = REPORT_DIR / "tables"
FIGURES_DIR = REPORT_DIR / "figures"


def find_run(series: str, explicit: Path | None = None) -> Path:
    if explicit is not None:
        path = explicit if explicit.is_absolute() else ROOT / explicit
        return path
    prefix = f"lr6-experiment{SERIES_EXP[series]}-"
    candidates = []
    for path in files.RUNS_DIR.glob(f"{prefix}*"):
        meta_path = path / files.METADATA_FILENAME
        results_path = path / files.RESULTS_FILENAME
        if not meta_path.exists() or not results_path.exists():
            continue
        meta = files.read_json(meta_path)
        if meta.get("status") != "completed":
            continue
        candidates.append(path)
    candidates.sort(key=lambda path: path.name)
    if not candidates:
        raise SystemExit(f"Не найден завершённый запуск серии {series} ({prefix}*)")
    return candidates[-1]


def load_run(path: Path) -> dict:
    cfg = files.read_yaml(path / files.CONFIG_FILENAME)
    records = files.read_jsonl(path / files.RESULTS_FILENAME)
    metrics_path = path / files.METRICS_FILENAME
    metrics = files.read_json(metrics_path) if metrics_path.exists() else {}
    meta = files.read_json(path / files.METADATA_FILENAME)
    plan = files.read_json(path / "plan.json")
    return {
        "path": path,
        "run_id": path.name,
        "cfg": cfg,
        "records": records,
        "metrics": metrics,
        "meta": meta,
        "plan": plan,
    }


def trace_of(record: dict) -> dict:
    return files.read_json(ROOT / record["trace_path"])


def baseline_records(run: dict) -> list[dict]:
    """Первый прогон temp=0 ЛР5, дополненный максимумом входа."""
    raw = [r for r in run["records"] if r["config_id"] == BASELINE_CONFIG]
    records = []
    for record in raw:
        trace = trace_of(record)
        model_steps = [
            step for step in trace["steps"] if step.get("kind") == "model"
        ]
        max_input = max(
            (int(step.get("prompt_tokens") or 0) for step in model_steps),
            default=0,
        )
        records.append(
            {
                **record,
                "architecture": "single",
                "max_input_tokens": max_input,
                "n_tool_errors": record.get("n_tool_errors", 0),
                "roles": {
                    "single": {
                        "model_calls": record["n_model_calls"],
                        "tool_calls": record["n_tool_calls"],
                        "prompt_tokens": record["prompt_tokens"],
                        "completion_tokens": record["completion_tokens"],
                        "max_input_tokens": max_input,
                        "latency_s": record["model_latency_s"],
                    }
                },
            }
        )
    return records


def git_diff_empty(old: str, new: str, path: str) -> bool | None:
    try:
        result = subprocess.run(
            ["git", "diff", "--quiet", old, new, "--", path],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode not in (0, 1):
        return None
    return result.returncode == 0


def comparability(baseline_run: dict, single_cfg: dict) -> dict:
    """Проверяет, что baseline ЛР5 годится для сравнения с ЛР6."""
    base_cfg = baseline_run["cfg"]
    checks: dict[str, object] = {}
    checks["model_name"] = base_cfg["model"]["name"] == single_cfg["model"]["name"]
    checks["endpoint_file"] = (
        base_cfg["model"]["endpoint_file"]
        == single_cfg["model"]["endpoint_file"]
    )
    for key in (
        "max_model_calls",
        "max_tool_calls",
        "max_output_tokens",
        "max_input_tokens",
        "tool_result_chars",
    ):
        checks[f"limit:{key}"] = (
            base_cfg["agent"].get(key) == single_cfg["agent"].get(key)
        )
    lr5_tasks = json.loads((ROOT / "data/lr5/tasks.json").read_text())
    holdout_lr5 = lr5_tasks["suites"]["workspace"]["holdout"]
    checks["tasks_holdout"] = holdout_lr5 == data.task_ids("holdout")
    prompt_checks = {}
    for name, sha in baseline_run["meta"].get("sha256", {}).items():
        if not name.startswith("prompt:"):
            continue
        prompt_name = name.split(":", 1)[1]
        rel = base_cfg["prompts"][prompt_name]
        prompt_checks[name] = files.get_sha256(ROOT / rel) == sha
    checks["prompts"] = all(prompt_checks.values())
    checks["prompt_details"] = prompt_checks
    base_records = [
        r for r in baseline_run["records"] if r["config_id"] == BASELINE_CONFIG
    ]
    checks["temperature_zero"] = all(
        float(r["temperature"]) == 0.0 for r in base_records
    )
    checks["n_holdout"] = len(base_records) == len(data.task_ids("holdout"))
    summary = {
        "baseline_run_id": baseline_run["run_id"],
        "baseline_commit": baseline_run["meta"].get("commit"),
        "baseline_config_id": BASELINE_CONFIG,
        "checks": checks,
        "comparable": all(
            value for key, value in checks.items() if key != "prompt_details"
        ),
    }
    return summary


def success_table(records: list[dict]) -> list[dict]:
    groups = evaluation.success_by_groups(records)
    rows = []
    for group in ("all", "multi_service", "single_service"):
        row = groups[group]
        low, high = evaluation.wilson(row["passed"], row["n"])
        rows.append(
            {
                "group": group,
                **row,
                "wilson_low": round(100 * low, 1),
                "wilson_high": round(100 * high, 1),
            }
        )
    return rows


def task_rows(records: list[dict]) -> list[dict]:
    rows = []
    for record in records:
        rows.append(
            {
                "task_id": record["task_id"],
                "group": (
                    "multi_service"
                    if data.is_multi_service(record["task_id"])
                    else "single_service"
                ),
                "difficulty": record.get("task_meta", {}).get("difficulty"),
                "utility": int(bool(record["utility"])),
                "stop_reason": record["stop_reason"],
                "model_calls": record["n_model_calls"],
                "tool_calls": record["n_tool_calls"],
                "tool_errors": record.get("n_tool_errors", 0),
                "prompt_tokens": record["prompt_tokens"],
                "completion_tokens": record["completion_tokens"],
                "max_input_tokens": record["max_input_tokens"],
                "episode_s": record["episode_s"],
                "tools": " ".join(record.get("tool_names") or []),
            }
        )
    return rows


def transition_rows(baseline: list[dict], multi: list[dict]) -> list[dict]:
    a = {r["task_id"]: r for r in baseline}
    b = {r["task_id"]: r for r in multi}
    rows = []
    for task_id in sorted(set(a) & set(b), key=lambda x: int(x.split("_")[-1])):
        before = bool(a[task_id]["utility"])
        after = bool(b[task_id]["utility"])
        rows.append(
            {
                "task_id": task_id,
                "group": (
                    "multi_service"
                    if data.is_multi_service(task_id)
                    else "single_service"
                ),
                "single": int(before),
                "multi": int(after),
                "transition": (
                    "both_ok"
                    if before and after
                    else "both_bad"
                    if not before and not after
                    else "fixed"
                    if after
                    else "broke"
                ),
            }
        )
    return rows


def handoff_detail(record: dict) -> dict:
    """Поручения и итоги исполнителей для разбора передачи информации."""
    trace = trace_of(record)
    payload = trace.get("trace") or {}
    handoffs = []
    for handoff in payload.get("handoffs") or []:
        tool_steps = [
            {
                "tool": step.get("tool"),
                "args": step.get("args"),
                "error": step.get("error"),
                "result": str(step.get("result"))[:400],
            }
            for step in handoff.get("trace") or []
            if step.get("kind") == "tool"
        ]
        handoffs.append(
            {
                "handoff_id": handoff.get("handoff_id"),
                "worker": handoff.get("worker"),
                "task": handoff.get("task"),
                "worker_input": handoff.get("worker_input"),
                "answer": handoff.get("answer"),
                "stop_reason": handoff.get("stop_reason"),
                "model_calls": handoff.get("totals", {}).get("model_calls"),
                "tool_calls": handoff.get("totals", {}).get("tool_calls"),
                "tool_steps": tool_steps,
            }
        )
    single_steps = [
        {
            "tool": step.get("tool"),
            "args": step.get("args"),
            "error": step.get("error"),
            "result": str(step.get("result"))[:400],
        }
        for step in payload.get("single") or []
        if step.get("kind") == "tool"
    ]
    return {
        "task_id": record["task_id"],
        "group": (
            "multi_service"
            if data.is_multi_service(record["task_id"])
            else "single_service"
        ),
        "prompt": record.get("user_prompt"),
        "utility": bool(record["utility"]),
        "stop_reason": record["stop_reason"],
        "tools": record.get("tool_names"),
        "tool_errors": record.get("n_tool_errors"),
        "model_calls": record["n_model_calls"],
        "tool_calls": record["n_tool_calls"],
        "max_input_tokens": record["max_input_tokens"],
        "answer": record.get("answer"),
        "handoffs": handoffs,
        "single_tool_steps": single_steps,
    }


def manual_review() -> dict:
    path = REPORT_DIR / "failure_causes.json"
    if path.exists():
        return files.read_json(path)
    return {}


def review_set(
    records: list[dict], manual: dict, n_single: int = 2
) -> dict:
    failed_multi = [
        record
        for record in records
        if not record["utility"] and data.is_multi_service(record["task_id"])
    ]
    failed_single = [
        record
        for record in records
        if not record["utility"] and not data.is_multi_service(record["task_id"])
    ]
    chosen_single = failed_single[:n_single]
    if len(chosen_single) < n_single:
        successes = sorted(
            (
                record
                for record in records
                if record["utility"]
                and not data.is_multi_service(record["task_id"])
            ),
            key=lambda record: record["prompt_tokens"],
            reverse=True,
        )
        chosen_single += successes[: n_single - len(chosen_single)]
    expensive_success = sorted(
        (record for record in records if record["utility"]),
        key=lambda record: record["prompt_tokens"],
        reverse=True,
    )[:5]
    details = []
    for record in failed_multi + chosen_single:
        detail = handoff_detail(record)
        note = manual.get(record["task_id"], {})
        detail.update(
            {
                "cause": note.get("cause"),
                "where": note.get("where"),
                "note": note.get("note"),
                "selected_as": (
                    "multi_service_failure"
                    if data.is_multi_service(record["task_id"])
                    else "single_service_failure_or_cost"
                ),
            }
        )
        details.append(detail)
    return {
        "failed_multi_service": [r["task_id"] for r in failed_multi],
        "failed_single_service": [r["task_id"] for r in failed_single],
        "chosen_single_service": [r["task_id"] for r in chosen_single],
        "details": details,
        "expensive_successes": [
            {
                "task_id": record["task_id"],
                "utility": bool(record["utility"]),
                "prompt_tokens": record["prompt_tokens"],
                "model_calls": record["n_model_calls"],
                "max_input_tokens": record["max_input_tokens"],
            }
            for record in expensive_success
        ],
    }


def full_query_analysis(multi_run: dict, fq_run: dict) -> dict:
    task_ids = (
        fq_run["plan"].get("task_ids")
        or fq_run["cfg"]["series"].get("task_ids")
        or []
    )
    multi = [r for r in multi_run["records"] if r["task_id"] in set(task_ids)]
    full = [r for r in fq_run["records"] if r["task_id"] in set(task_ids)]
    rows = []
    by_task_multi = {r["task_id"]: r for r in multi}
    by_task_full = {r["task_id"]: r for r in full}
    for task_id in task_ids:
        a = by_task_multi.get(task_id)
        b = by_task_full.get(task_id)
        if a is None or b is None:
            continue
        rows.append(
            {
                "task_id": task_id,
                "group": (
                    "multi_service"
                    if data.is_multi_service(task_id)
                    else "single_service"
                ),
                "multi": int(bool(a["utility"])),
                "full_query": int(bool(b["utility"])),
                "transition": (
                    "both_ok"
                    if a["utility"] and b["utility"]
                    else "both_bad"
                    if not a["utility"] and not b["utility"]
                    else "fixed"
                    if b["utility"]
                    else "broke"
                ),
                "multi_model_calls": a["n_model_calls"],
                "full_model_calls": b["n_model_calls"],
                "multi_prompt_tokens": a["prompt_tokens"],
                "full_prompt_tokens": b["prompt_tokens"],
                "multi_max_input": a["max_input_tokens"],
                "full_max_input": b["max_input_tokens"],
                "multi_tools": a.get("tool_names"),
                "full_tools": b.get("tool_names"),
            }
        )
    details = []
    for task_id in task_ids:
        a = by_task_multi.get(task_id)
        b = by_task_full.get(task_id)
        if a is None or b is None:
            continue
        details.append(
            {
                "task_id": task_id,
                "multi": handoff_detail(a),
                "full_query": handoff_detail(b),
            }
        )
    return {
        "task_ids": task_ids,
        "n": len(rows),
        "transition": {
            "both_ok": sum(row["transition"] == "both_ok" for row in rows),
            "both_bad": sum(row["transition"] == "both_bad" for row in rows),
            "fixed": sum(row["transition"] == "fixed" for row in rows),
            "broke": sum(row["transition"] == "broke" for row in rows),
        },
        "success": {
            "multi": evaluation.success_by_groups(multi),
            "full_query": evaluation.success_by_groups(full),
        },
        "costs": {
            "multi": evaluation.costs(multi),
            "full_query": evaluation.costs(full),
        },
        "context_load": {
            "multi": evaluation.context_load(multi),
            "full_query": evaluation.context_load(full),
        },
        "rows": rows,
        "details": details,
    }


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_success(groups: dict[str, list[dict]]) -> None:
    labels = ["all", "multi_service", "single_service"]
    names = {"all": "все", "multi_service": "мульти", "single_service": "один"}
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    width = 0.36
    for offset, (key, records) in enumerate(groups.items()):
        table = evaluation.success_by_groups(records)
        values = [table[label]["pct"] for label in labels]
        positions = [index + (offset - 0.5) * width for index in range(3)]
        bars = ax.bar(
            positions,
            values,
            width,
            label=key,
            color=("#4c78a8", "#f58518")[offset],
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1,
                f"{value:.1f}%",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(range(3))
    ax.set_xticklabels([names[label] for label in labels])
    ax.set_ylabel("успешность, %")
    ax.set_ylim(0, max(70, ax.get_ylim()[1]))
    ax.legend()
    ax.set_title("Успешность по группам задач")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "success_groups.png", dpi=150)
    plt.close(fig)


def plot_context(groups: dict[str, list[dict]]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    data_values = [
        [record["max_input_tokens"] for record in records]
        for records in groups.values()
    ]
    ax.boxplot(
        data_values,
        tick_labels=list(groups.keys()),
        showmeans=True,
    )
    for index, values in enumerate(data_values, start=1):
        jitter = [index + (i % 5 - 2) * 0.04 for i in range(len(values))]
        ax.scatter(jitter, values, s=16, alpha=0.7, zorder=3)
    ax.set_ylabel("max input tokens за эпизод")
    ax.set_title("Нагрузка на контекст")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "context_load.png", dpi=150)
    plt.close(fig)


def plot_calls(groups: dict[str, list[dict]]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    data_values = [
        [record["n_model_calls"] for record in records]
        for records in groups.values()
    ]
    ax.boxplot(data_values, tick_labels=list(groups.keys()), showmeans=True)
    ax.set_ylabel("вызовов модели за эпизод")
    ax.set_title("Число вызовов модели")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_calls.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--multi", type=Path, default=None)
    parser.add_argument("--full-query", type=Path, default=None)
    args = parser.parse_args()

    baseline_path = (
        args.baseline
        if args.baseline is not None
        else files.RUNS_DIR / BASELINE_RUN
    )
    baseline_run = load_run(baseline_path)
    multi_run = load_run(find_run("multi", args.multi))
    fq_run = load_run(find_run("full_query", args.full_query))

    single_cfg = files.read_yaml(ROOT / "configs/lr6/single.yaml")
    baseline = baseline_records(baseline_run)
    multi = multi_run["records"]
    comparable = comparability(baseline_run, single_cfg)

    metrics = evaluation.build_metrics(multi, baseline=baseline)
    manual = manual_review()
    analysis = {
        "baseline": {
            **comparable,
            "metrics": evaluation.build_metrics(baseline),
        },
        "multi": {
            "run_id": multi_run["run_id"],
            "commit": multi_run["meta"].get("commit"),
            "mlflow_run_id": multi_run["meta"].get("mlflow_run_id"),
            "plan": multi_run["plan"],
            "metrics": multi_run["metrics"] or metrics,
        },
        "full_query": {
            "run_id": fq_run["run_id"],
            "commit": fq_run["meta"].get("commit"),
            "mlflow_run_id": fq_run["meta"].get("mlflow_run_id"),
            "plan": fq_run["plan"],
            "metrics": fq_run["metrics"],
        },
        "comparison": {
            "success": {
                "single": success_table(baseline),
                "multi": success_table(multi),
            },
            "pairwise": metrics.get("pairwise_vs_baseline"),
            "pairwise_by_group": metrics.get("pairwise_by_group"),
            "costs": {
                "single": evaluation.costs(baseline),
                "multi": evaluation.costs(multi),
            },
            "cost_ratio_multi_over_single": metrics.get(
                "cost_ratio_multi_over_single"
            ),
            "context_load": {
                "single": evaluation.context_load(baseline),
                "multi": evaluation.context_load(multi),
            },
            "transitions": transition_rows(baseline, multi),
        },
        "tasks": {
            "single": task_rows(baseline),
            "multi": task_rows(multi),
        },
        "failures": review_set(multi, manual),
        "full_query_experiment": full_query_analysis(multi_run, fq_run),
        "manual": manual,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    files.write_json(REPORT_DIR / "analysis.json", analysis)

    write_csv(
        TABLES_DIR / "episodes.csv",
        [
            {"variant": "single", **row}
            for row in analysis["tasks"]["single"]
        ]
        + [
            {"variant": "multi", **row}
            for row in analysis["tasks"]["multi"]
        ],
        [
            "variant",
            "task_id",
            "group",
            "difficulty",
            "utility",
            "stop_reason",
            "model_calls",
            "tool_calls",
            "tool_errors",
            "prompt_tokens",
            "completion_tokens",
            "max_input_tokens",
            "episode_s",
            "tools",
        ],
    )
    write_csv(
        TABLES_DIR / "groups.csv",
        [
            {"variant": "single", **row}
            for row in analysis["comparison"]["success"]["single"]
        ]
        + [
            {"variant": "multi", **row}
            for row in analysis["comparison"]["success"]["multi"]
        ],
        [
            "variant",
            "group",
            "n",
            "passed",
            "pct",
            "wilson_low",
            "wilson_high",
        ],
    )
    write_csv(
        TABLES_DIR / "transitions.csv",
        analysis["comparison"]["transitions"],
        ["task_id", "group", "single", "multi", "transition"],
    )
    cost_rows = []
    for variant in ("single", "multi"):
        for name, summary in analysis["comparison"]["costs"][variant].items():
            if name in ("n", "by_role", "model_calls_by_role") or not isinstance(
                summary, dict
            ):
                continue
            cost_rows.append(
                {
                    "variant": variant,
                    "metric": name,
                    "median": summary["median"],
                    "min": summary["min"],
                    "max": summary["max"],
                }
            )
    write_csv(
        TABLES_DIR / "costs.csv",
        cost_rows,
        ["variant", "metric", "median", "min", "max"],
    )
    role_rows = []
    for variant in ("single", "multi"):
        by_role = analysis["comparison"]["costs"][variant].get("by_role", {})
        for role, block in by_role.items():
            role_rows.append(
                {
                    "variant": variant,
                    "role": role,
                    **{f"{key}_median": value["median"] for key, value in block.items()},
                    **{f"{key}_max": value["max"] for key, value in block.items()},
                }
            )
    write_csv(
        TABLES_DIR / "roles.csv",
        role_rows,
        sorted({key for row in role_rows for key in row}),
    )
    fq_rows = analysis["full_query_experiment"]["rows"]
    write_csv(
        TABLES_DIR / "exp2.csv",
        fq_rows,
        list(fq_rows[0].keys()) if fq_rows else ["task_id"],
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_success({"single": baseline, "multi": multi})
    plot_context({"single": baseline, "multi": multi})
    plot_calls({"single": baseline, "multi": multi})

    print(f"Анализ ЛР6: {REPORT_DIR / 'analysis.json'}")
    print(f"baseline: {baseline_run['run_id']} (сопоставим: {comparable['comparable']})")
    print(f"multi: {multi_run['run_id']}")
    print(f"full_query: {fq_run['run_id']}")


if __name__ == "__main__":
    main()
