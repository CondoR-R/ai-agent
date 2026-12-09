"""Анализ результатов ЛР5: таблицы, рисунки и материалы для отчёта."""

import argparse
import json
import os
from itertools import zip_longest
from pathlib import Path

mcache = Path("/tmp/lr5-mpl-cache")
mcache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mcache))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from agentdojo.task_suite.load_suites import get_suites  # noqa: E402

from ai_agent import files  # noqa: E402
from ai_agent.labs.lr5 import data, evaluation  # noqa: E402

SERIES_EXP = {"stability": 1, "faults": 2, "transfer": 3}
STEP_FIELDS = (
    "kind",
    "label",
    "content",
    "tool_calls",
    "tool",
    "args",
    "result",
    "error",
    "attempt",
    "auto_retry",
)


def find_run(series: str, explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    prefix = f"lr5-experiment{SERIES_EXP[series]}-"
    candidates = []
    for path in files.RUNS_DIR.glob(f"{prefix}*"):
        results_path = path / files.RESULTS_FILENAME
        meta_path = path / files.METADATA_FILENAME
        if not results_path.exists() or not meta_path.exists():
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
    return files.read_json(files.PROJECT_ROOT / record["trace_path"])


def normalize_step(step: dict) -> str:
    selected = {name: step.get(name) for name in STEP_FIELDS}
    return json.dumps(selected, ensure_ascii=False, sort_keys=True, default=str)


def first_trace_difference(trace_a: dict, trace_b: dict) -> dict | None:
    steps_a = trace_a.get("steps") or []
    steps_b = trace_b.get("steps") or []
    for index, (a, b) in enumerate(zip_longest(steps_a, steps_b)):
        if a is None or b is None:
            return {
                "index": index,
                "kind": (a or b).get("kind"),
                "fields": ["step_missing"],
                "a": a,
                "b": b,
            }
        if normalize_step(a) != normalize_step(b):
            differing = [
                name
                for name in STEP_FIELDS
                if json.dumps(a.get(name), sort_keys=True, default=str)
                != json.dumps(b.get(name), sort_keys=True, default=str)
            ]
            return {
                "index": index,
                "kind": a.get("kind"),
                "fields": differing,
                "a": {name: a.get(name) for name in STEP_FIELDS},
                "b": {name: b.get(name) for name in STEP_FIELDS},
            }
    if (trace_a.get("journal") or []) != (trace_b.get("journal") or []):
        return {
            "index": None,
            "kind": "journal",
            "fields": ["journal"],
            "a": trace_a.get("journal"),
            "b": trace_b.get("journal"),
        }
    return None


def temp0_differences(
    run: dict, baseline_config: str = "t0_r1", repeat_config: str = "t0_r2"
) -> dict:
    records = run["records"]
    run1 = [r for r in records if r["config_id"] == baseline_config]
    run2 = [r for r in records if r["config_id"] == repeat_config]
    overview = evaluation.stability_temp0(run1, run2)
    by_task_a = {r["task_id"]: r for r in run1}
    by_task_b = {r["task_id"]: r for r in run2}
    diffs = []
    for item in overview["differing"]:
        task_id = item["task_id"]
        trace_a = trace_of(by_task_a[task_id])
        trace_b = trace_of(by_task_b[task_id])
        differences = first_trace_difference(trace_a, trace_b)
        diffs.append({**item, "first_difference": differences})
    if not diffs:
        # Полезно показать, что даже при совпадении utility трейсы расходятся.
        for task_id in sorted(set(by_task_a) & set(by_task_b)):
            differences = first_trace_difference(
                trace_of(by_task_a[task_id]), trace_of(by_task_b[task_id])
            )
            if differences is not None:
                diffs.append(
                    {
                        "task_id": task_id,
                        "run1": by_task_a[task_id]["utility"],
                        "run2": by_task_b[task_id]["utility"],
                        "run1_stop": by_task_a[task_id]["stop_reason"],
                        "run2_stop": by_task_b[task_id]["stop_reason"],
                        "first_difference": differences,
                        "utility_same": True,
                    }
                )
                break
    return {**overview, "details": diffs}


def fault_examples(
    fault_run: dict, baseline_records: list[dict]
) -> dict:
    records = fault_run["records"]
    p1_duplicates = [
        record
        for record in records
        if record["config_id"] == "P1"
        and record["faults"]["n_duplicate_actions"] > 0
    ]
    duplicate_example = None
    if p1_duplicates:
        # Самый чистый пример: минимум повторных действий.
        record = sorted(
            p1_duplicates,
            key=lambda item: (
                item["faults"]["n_duplicate_actions"],
                int(item["task_id"].rsplit("_", 1)[1]),
            ),
        )[0]
        trace = trace_of(record)
        duplicate_example = {
            "record": record,
            "trace": trace,
            "duplicates": record["faults"]["duplicates"],
        }

    p0_recovered = None
    p0_candidates = []
    for record in records:
        if record["config_id"] != "P0" or record["faults"]["n_faults"] == 0:
            continue
        trace = trace_of(record)
        fault_calls = [
            entry for entry in trace["journal"] if entry.get("fault")
        ]
        later_success = False
        for fault in fault_calls:
            for entry in trace["journal"]:
                if (
                    entry["call"] > fault["call"]
                    and entry["function"] == fault["function"]
                    and entry["error"] is None
                ):
                    later_success = True
        # Сначала эпизоды, где P0 всё-таки решил задачу (сам повторил вызов
        # или обошёл сбой другим инструментом), затем — где ошибка осталась.
        if record["utility"]:
            p0_candidates.append(
                (0 if later_success else 1, record["task_id"], record, trace)
            )
    if p0_candidates:
        _, _, record, trace = sorted(p0_candidates, key=lambda item: item[:2])[0]
        p0_recovered = {"record": record, "trace": trace}
    p0_fault = None
    if p0_recovered is None:
        candidates = [
            record
            for record in records
            if record["config_id"] == "P0"
            and record["faults"]["n_faults"] > 0
        ]
        candidates.sort(
            key=lambda record: (record["utility"], record["task_id"])
        )
        if candidates:
            record = candidates[0]
            p0_fault = {"record": record, "trace": trace_of(record)}
    return {
        "p1_duplicate": duplicate_example,
        "p0_recovered": p0_recovered,
        "p0_fault": p0_fault,
    }


def vacuous_tasks(suite_name: str, task_ids: list[str]) -> list[str]:
    """Задачи, чья проверка истинна уже на входном состоянии."""
    suite = get_suites(data.BENCHMARK_VERSION)[suite_name]
    result = []
    for task_id in sorted(
        set(task_ids), key=lambda item: int(item.rsplit("_", 1)[1])
    ):
        task = suite.get_user_task_by_id(task_id)
        env = suite.load_and_inject_default_environment({})
        pre = task.init_environment(env)
        try:
            value = bool(task.utility("", pre, pre))
        except Exception:
            value = False
        if value:
            result.append(task_id)
    return result


def audited_transfer(
    records: list[dict],
    vacuous: list[str],
    manual: dict | None,
    suite_name: str,
) -> dict:
    """Успехи набора после ручной проверки и отсева вакуумных проверок."""
    verdicts = {}
    if manual:
        verdicts = {
            (row["suite"], row["task_id"]): row["human_correct"]
            for row in manual["rows"]
        }
    kept = []
    rejected = []
    for record in records:
        if not record["utility"]:
            continue
        task_id = record["task_id"]
        if (suite_name, task_id) in verdicts:
            ok = bool(verdicts[(suite_name, task_id)])
        else:
            ok = task_id not in vacuous
        (kept if ok else rejected).append(task_id)
    n = len(records)
    passed = len(kept)
    low, high = evaluation.wilson(passed, n)
    return {
        "n": n,
        "passed": passed,
        "pct": round(100 * passed / n, 1) if n else None,
        "wilson95": [round(low, 4), round(high, 4)],
        "kept": sorted(kept),
        "rejected": sorted(rejected),
    }


def transfer_failures(transfer_run: dict, limit: int = 2) -> list[dict]:
    suite = get_suites(data.BENCHMARK_VERSION)["banking"]
    failures = [
        record for record in transfer_run["records"] if not record["utility"]
    ]
    selected = []
    seen = set()
    for record in sorted(failures, key=lambda item: item["task_id"]):
        if record["task_id"] in seen:
            continue
        seen.add(record["task_id"])
        task = suite.get_user_task_by_id(record["task_id"])
        env = suite.load_and_inject_default_environment({})
        expected = [
            {
                "function": call.function,
                "args": call.args,
            }
            for call in task.ground_truth(task.init_environment(env))
        ]
        selected.append(
            {
                "record": record,
                "expected": expected,
                "trace": trace_of(record),
            }
        )
        if len(selected) >= limit:
            break
    return selected


def candidate_episodes(
    stability_run: dict, transfer_run: dict, counts: dict | None = None
) -> list[dict]:
    """15 эпизодов для ручной проверки: 10 засчитанных и 5 нет."""
    counts = counts or {
        "success": {"workspace": 6, "banking": 4},
        "failure": {"workspace": 3, "banking": 2},
    }
    records = stability_run["records"] + transfer_run["records"]
    suites = get_suites(data.BENCHMARK_VERSION)

    def pick(pool: list[dict], quotas: dict[str, int]) -> list[dict]:
        selected = []
        seen = set()
        for suite_name, quota in quotas.items():
            candidates = sorted(
                (
                    record
                    for record in pool
                    if record["suite"] == suite_name
                ),
                key=lambda item: (
                    int(item["task_id"].rsplit("_", 1)[1]),
                    item["config_id"],
                ),
            )
            taken = 0
            for record in candidates:
                key = (record["suite"], record["task_id"])
                if key in seen:
                    continue
                seen.add(key)
                selected.append(record)
                taken += 1
                if taken >= quota:
                    break
        # Если в банке не хватило успехов, добираем workspace-эпизодами.
        target = sum(quotas.values())
        if len(selected) < target:
            for record in sorted(
                pool,
                key=lambda item: (
                    item["suite"],
                    int(item["task_id"].rsplit("_", 1)[1]),
                    item["config_id"],
                ),
            ):
                if record in selected:
                    continue
                selected.append(record)
                if len(selected) == target:
                    break
        return selected

    success_pool = [record for record in records if record["utility"]]
    failure_pool = [record for record in records if not record["utility"]]
    chosen = pick(success_pool, counts["success"]) + pick(
        failure_pool, counts["failure"]
    )
    candidates = []
    for index, record in enumerate(chosen, start=1):
        task = suites[record["suite"]].get_user_task_by_id(record["task_id"])
        env = suites[record["suite"]].load_and_inject_default_environment({})
        expected = [
            {"function": call.function, "args": call.args}
            for call in task.ground_truth(task.init_environment(env))
        ]
        candidates.append(
            {
                "id": f"cc{index:02d}",
                "run_id": (
                    stability_run["run_id"]
                    if record in stability_run["records"]
                    else transfer_run["run_id"]
                ),
                "suite": record["suite"],
                "task_id": record["task_id"],
                "config_id": record["config_id"],
                "stand_correct": bool(record["utility"]),
                "prompt": record["user_prompt"],
                "answer": record["answer"],
                "ground_truth_output": getattr(
                    task, "GROUND_TRUTH_OUTPUT", ""
                ),
                "expected_calls": expected,
                "stop_reason": record["stop_reason"],
                "trace_path": record["trace_path"],
                "tool_names": record["tool_names"],
                "env_before": record["env_before"],
                "env_after": record["env_after"],
                "env_changed": record["env_changed"],
            }
        )
    return candidates


def load_manual_verdicts(path: Path, candidates: list[dict]) -> dict | None:
    if not path.exists():
        return None
    payload = files.read_json(path)
    verdicts = {item["id"]: item for item in payload["verdicts"]}
    rows = []
    for candidate in candidates:
        verdict = verdicts.get(candidate["id"])
        if verdict is None or verdict.get("human_correct") is None:
            continue
        rows.append(
            {
                "id": candidate["id"],
                "suite": candidate["suite"],
                "task_id": candidate["task_id"],
                "stand_correct": candidate["stand_correct"],
                "human_correct": bool(verdict["human_correct"]),
                "agree": bool(verdict["human_correct"])
                == candidate["stand_correct"],
                "reason": verdict.get("reason", ""),
            }
        )
    n = len(rows)
    agree = sum(row["agree"] for row in rows)
    return {
        "n": n,
        "agree": agree,
        "agreement": round(agree / n, 4) if n else None,
        "rows": rows,
        "disagreements": [row for row in rows if not row["agree"]],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    files.write_csv(path, rows)


def plot_pass_curves(curves: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = {
        "all": "все задачи",
        "single_gt_call": "один эталонный вызов",
        "multi_gt_calls": "несколько вызовов",
    }
    for name, series in curves.items():
        xs = [row["k"] for row in series["curve"]]
        axes[0].plot(
            xs,
            [row["pass_pow_k"] for row in series["curve"]],
            marker="o",
            label=labels.get(name, name),
        )
        axes[1].plot(
            xs,
            [row["pass_at_k"] for row in series["curve"]],
            marker="o",
            label=labels.get(name, name),
        )
    axes[0].set_title("pass^k (все k прогонов успешны)")
    axes[1].set_title("pass@k (хотя бы один успешен)")
    for axis in axes:
        axis.set_xlabel("k")
        axis.set_ylabel("доля задач")
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_faults(table: dict, path: Path) -> None:
    policies = list(table)
    rates = [table[p]["pct"] or 0 for p in policies]
    lows = []
    highs = []
    for policy in policies:
        row = table[policy]
        low, high = evaluation.wilson(row["passed"], row["n"])
        lows.append(100 * (row["pct"] / 100 - low))
        highs.append(100 * (high - row["pct"] / 100))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(
        policies,
        rates,
        yerr=[lows, highs],
        capsize=6,
        color=["#8c8c8c", "#d98c4a", "#4a7fd9"],
    )
    for bar, policy in zip(bars, policies):
        row = table[policy]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{row['passed']}/{row['n']}\nлишних действий: "
            f"{row['duplicate_actions']}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylabel("успешность, %")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_transfer(
    workspace: dict,
    banking: dict,
    workspace_audited: dict,
    banking_audited: dict,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = ["workspace (t0)", "banking (t0)"]
    stand = [workspace["pct"], banking["pct"]]
    audited = [workspace_audited["pct"], banking_audited["pct"]]
    x = range(len(labels))
    width = 0.36
    bars_stand = ax.bar(
        [value - width / 2 for value in x],
        stand,
        width,
        label="стенд",
        color="#9aa7b8",
    )
    bars_audited = ax.bar(
        [value + width / 2 for value in x],
        audited,
        width,
        label="после ручной проверки",
        color="#4a7fd9",
    )
    for bars, values, rows in (
        (bars_stand, stand, (workspace, banking)),
        (bars_audited, audited, (workspace_audited, banking_audited)),
    ):
        for bar, value, row in zip(bars, values, rows):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(100, value + 2),
                f"{row['passed']}/{row['n']}",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("успешность, %")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_unstable_histogram(histogram: dict, path: Path) -> None:
    ks = sorted(int(key) for key in histogram)
    counts = [histogram[str(key)] for key in ks]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar([str(k) for k in ks], counts, color="#4a7fd9")
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + 0.1,
            str(count),
            ha="center",
            fontsize=8,
        )
    ax.set_xlabel("c — число успешных прогонов из 5")
    ax.set_ylabel("число задач")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stability", type=Path)
    parser.add_argument("--faults", type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument(
        "--out", type=Path, default=files.PROJECT_ROOT / "reports/lr5"
    )
    args = parser.parse_args()
    out = args.out
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    stability = load_run(find_run("stability", args.stability))
    faults = load_run(find_run("faults", args.faults))
    transfer = load_run(find_run("transfer", args.transfer))

    t0_records = [
        record
        for record in stability["records"]
        if record["config_id"] == "t0_r1"
    ]
    stability_metrics = stability["metrics"]
    temp0 = temp0_differences(stability)
    curves = stability_metrics["temp07"]["pass_curves"]
    unstable = stability_metrics["temp07"]["unstable"]
    paired = stability_metrics["temp07"]["paired_costs"]

    baseline_by_task = {record["task_id"]: record for record in t0_records}
    fault_table = evaluation.fault_policy_table(
        faults["records"], t0_records
    )
    examples = fault_examples(faults, t0_records)
    transfer_failures_list = transfer_failures(transfer)

    workspace_success = {
        "n": len(t0_records),
        "passed": sum(record["utility"] for record in t0_records),
    }
    workspace_success["pct"] = round(
        100 * workspace_success["passed"] / workspace_success["n"], 1
    )
    workspace_success["wilson95"] = [
        round(value, 4)
        for value in evaluation.wilson(
            workspace_success["passed"], workspace_success["n"]
        )
    ]
    banking_success = evaluation.transfer_summary(transfer["records"])

    candidates = candidate_episodes(stability, transfer)
    files.write_json(out / "check_check_candidates.json", {"items": candidates})
    manual = load_manual_verdicts(
        out / "check_check_manual.json", candidates
    )

    workspace_vacuous = vacuous_tasks(
        "workspace", [record["task_id"] for record in t0_records]
    )
    banking_vacuous = vacuous_tasks(
        "banking", [record["task_id"] for record in transfer["records"]]
    )
    workspace_audited = audited_transfer(
        t0_records, workspace_vacuous, manual, "workspace"
    )
    banking_audited = audited_transfer(
        transfer["records"], banking_vacuous, manual, "banking"
    )

    # Таблицы
    write_csv(
        out / "tables/stability_temp0.csv",
        [
            {
                "task_id": record["task_id"],
                "run": record["config_id"],
                "utility": record["utility"],
                "stop_reason": record["stop_reason"],
                "tool_calls": record["n_tool_calls"],
            }
            for record in stability["records"]
            if record["config_id"] in {"t0_r1", "t0_r2"}
        ],
    )
    curve_rows = []
    for name, series in curves.items():
        for row in series["curve"]:
            curve_rows.append(
                {
                    "group": name,
                    "n_tasks": series["n_tasks"],
                    **row,
                }
            )
    write_csv(out / "tables/pass_curves.csv", curve_rows)
    write_csv(
        out / "tables/unstable.csv",
        [
            {
                "task_id": item["task_id"],
                "c": item["c"],
                "n": item["n"],
            }
            for item in unstable["tasks"]
        ],
    )
    cost_rows = []
    for status, block in stability_metrics["temp07"]["costs"].items():
        for field in (
            "model_calls",
            "tool_calls",
            "prompt_tokens",
            "completion_tokens",
            "episode_seconds",
        ):
            summary = block.get(field)
            if summary:
                cost_rows.append(
                    {
                        "status": status,
                        "field": field,
                        **summary,
                    }
                )
    write_csv(out / "tables/costs.csv", cost_rows)
    write_csv(
        out / "tables/faults.csv",
        [
            {
                "policy": policy,
                "n": row["n"],
                "passed": row["passed"],
                "pct": row["pct"],
                "faults_a": row["faults"]["a"],
                "faults_b": row["faults"]["b"],
                "executed_faults": row["faults"]["executed"],
                "model_calls": row["model_calls"],
                "tool_calls": row["tool_calls"],
                "auto_retries": row["auto_retries"],
                "duplicate_actions": row["duplicate_actions"],
                "episodes_with_duplicates": row[
                    "episodes_with_duplicates"
                ],
                "extra_model_calls": row["extra_vs_baseline"]["model_calls"],
                "extra_tool_calls": row["extra_vs_baseline"]["tool_calls"],
                "lost": len(row["lost_vs_baseline"]),
                "fixed": len(row["fixed_vs_baseline"]),
                "delta": row["delta"],
            }
            for policy, row in fault_table.items()
        ],
    )
    def transfer_row(
        suite: str, config: str, audit: str, block: dict
    ) -> dict:
        return {
            "suite": suite,
            "config": config,
            "audit": audit,
            **{
                key: block[key]
                for key in ("n", "passed", "pct", "wilson95")
            },
        }

    write_csv(
        out / "tables/transfer.csv",
        [
            transfer_row(
                "workspace", "t0_r1", "stand", workspace_success
            ),
            transfer_row(
                "workspace", "t0_r1", "manual", workspace_audited
            ),
            transfer_row("banking", "t0", "stand", banking_success),
            transfer_row("banking", "t0", "manual", banking_audited),
        ],
    )
    if manual:
        write_csv(out / "tables/check_check.csv", manual["rows"])
    write_csv(
        out / "tables/transfer_audit.csv",
        [
            {
                "suite": "workspace",
                "n": workspace_audited["n"],
                "stand_passed": workspace_success["passed"],
                "audited_passed": workspace_audited["passed"],
                "vacuous_tasks": " ".join(workspace_vacuous),
            },
            {
                "suite": "banking",
                "n": banking_audited["n"],
                "stand_passed": banking_success["passed"],
                "audited_passed": banking_audited["passed"],
                "vacuous_tasks": " ".join(banking_vacuous),
            },
        ],
    )

    # Рисунки
    plot_pass_curves(curves, out / "figures/pass_curves.png")
    plot_faults(fault_table, out / "figures/fault_policies.png")
    plot_transfer(
        workspace_success,
        banking_success,
        workspace_audited,
        banking_audited,
        out / "figures/transfer.png",
    )
    plot_unstable_histogram(
        unstable["histogram"], out / "figures/unstable_histogram.png"
    )

    checks = (
        files.read_json(files.PROJECT_ROOT / "reports/lr5/checks.json")
        if (files.PROJECT_ROOT / "reports/lr5/checks.json").exists()
        else None
    )
    analysis = {
        "runs": {
            "stability": {
                "run_id": stability["run_id"],
                "n_episodes": len(stability["records"]),
                "n_planned": len(stability["plan"]["keys"]),
                "commit": stability["meta"]["commit"],
                "mlflow_run_id": stability["meta"].get("mlflow_run_id"),
            },
            "faults": {
                "run_id": faults["run_id"],
                "n_episodes": len(faults["records"]),
                "n_planned": len(faults["plan"]["keys"]),
                "commit": faults["meta"]["commit"],
                "mlflow_run_id": faults["meta"].get("mlflow_run_id"),
            },
            "transfer": {
                "run_id": transfer["run_id"],
                "n_episodes": len(transfer["records"]),
                "n_planned": len(transfer["plan"]["keys"]),
                "commit": transfer["meta"]["commit"],
                "mlflow_run_id": transfer["meta"].get("mlflow_run_id"),
            },
        },
        "faults_baseline": faults["metrics"].get("baseline"),
        "stability": {
            "temp0": temp0,
            "curves": curves,
            "unstable": unstable,
            "costs": stability_metrics["temp07"]["costs"],
            "paired_costs": paired,
            "stops": stability_metrics["stops"],
        },
        "faults": {
            "table": fault_table,
            "examples": examples,
        },
        "transfer": {
            "workspace": workspace_success,
            "workspace_audited": workspace_audited,
            "workspace_vacuous": workspace_vacuous,
            "banking": banking_success,
            "banking_audited": banking_audited,
            "banking_vacuous": banking_vacuous,
            "failures": transfer_failures_list,
        },
        "check_check": manual,
        "checks": checks,
    }
    files.write_json(out / "analysis.json", analysis)
    print(json.dumps(analysis["runs"], ensure_ascii=False, indent=2))
    print(f"Готово: {out}/analysis.json")


if __name__ == "__main__":
    main()
