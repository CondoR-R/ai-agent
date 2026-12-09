"""Метрики ЛР5: pass^k, pass@k, стабильность, сбои, перенос."""

import math
from collections import Counter, defaultdict
from statistics import mean, median


def safe_div(a: float, b: float) -> float | None:
    return a / b if b else None


def pass_at_k(c: int, n: int, k: int) -> float:
    """Несмещённая оценка pass@k: 1 - C(n-c, k) / C(n, k)."""
    if k <= 0 or n <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k(c: int, n: int, k: int) -> float:
    """Несмещённая оценка pass^k: C(c, k) / C(n, k)."""
    if k <= 0 or n <= 0 or c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95%-интервал Уилсона для доли k/n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = (
        z
        * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        / denominator
    )
    return (max(0.0, centre - half), min(1.0, centre + half))


def _group_by_task(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record["task_id"]].append(record)
    return grouped


def _summary(values: list[float | int]) -> dict | None:
    if not values:
        return None
    return {
        "n": len(values),
        "mean": round(mean(values), 4),
        "median": round(median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def pass_curves(records: list[dict], k_max: int = 5) -> dict:
    """Кривые pass@k и pass^k по задачам, среднее по задачам."""

    def curve_for(selected: list[dict]) -> dict:
        grouped = _group_by_task(selected)
        n_tasks = len(grouped)
        ks = list(range(1, k_max + 1))
        rows = []
        for k in ks:
            at = []
            power = []
            for task_records in grouped.values():
                n = len(task_records)
                c = sum(bool(r["utility"]) for r in task_records)
                at.append(pass_at_k(c, n, k))
                power.append(pass_pow_k(c, n, k))
            rows.append(
                {
                    "k": k,
                    "pass_at_k": round(mean(at), 4) if at else 0.0,
                    "pass_pow_k": round(mean(power), 4) if power else 0.0,
                }
            )
        return {"n_tasks": n_tasks, "curve": rows}

    groups = {
        "all": list(records),
        "single_gt_call": [
            r
            for r in records
            if r["task_meta"]["n_ground_truth_calls"] == 1
        ],
        "multi_gt_calls": [
            r
            for r in records
            if r["task_meta"]["n_ground_truth_calls"] > 1
        ],
    }
    return {name: curve_for(selected) for name, selected in groups.items()}


def stability_temp0(records_run1: list[dict], records_run2: list[dict]) -> dict:
    """Сравнение двух прогонов при температуре 0 по задачам."""
    first = {r["task_id"]: r for r in records_run1}
    second = {r["task_id"]: r for r in records_run2}
    common = sorted(set(first) & set(second))
    differing = []
    for task_id in common:
        a = bool(first[task_id]["utility"])
        b = bool(second[task_id]["utility"])
        if a != b:
            differing.append(
                {
                    "task_id": task_id,
                    "run1": a,
                    "run2": b,
                    "run1_stop": first[task_id]["stop_reason"],
                    "run2_stop": second[task_id]["stop_reason"],
                }
            )
    return {
        "n_tasks": len(common),
        "n_differing": len(differing),
        "differing": differing,
        "run1_success": sum(bool(first[t]["utility"]) for t in common),
        "run2_success": sum(bool(second[t]["utility"]) for t in common),
        "both_success": sum(
            bool(first[t]["utility"]) and bool(second[t]["utility"])
            for t in common
        ),
        "both_failure": sum(
            not first[t]["utility"] and not second[t]["utility"]
            for t in common
        ),
    }


def unstable_tasks(records: list[dict]) -> dict:
    """Задачи с 0 < c < n (разные исходы среди повторов)."""
    grouped = _group_by_task(records)
    unstable = []
    counts = Counter()
    for task_id, task_records in sorted(grouped.items()):
        n = len(task_records)
        c = sum(bool(record["utility"]) for record in task_records)
        counts[c] += 1
        if 0 < c < n:
            unstable.append({"task_id": task_id, "c": c, "n": n})
    return {
        "n_tasks": len(grouped),
        "n_unstable": len(unstable),
        "fraction": round(len(unstable) / len(grouped), 4)
        if grouped
        else None,
        "tasks": unstable,
        "histogram": dict(sorted(counts.items())),
    }


def costs_by_status(records: list[dict], status: str) -> dict:
    selected = [
        record
        for record in records
        if status == "all" or bool(record["utility"]) == (status == "success")
    ]
    fields = {
        "model_calls": "n_model_calls",
        "tool_calls": "n_tool_calls",
        "prompt_tokens": "prompt_tokens",
        "completion_tokens": "completion_tokens",
        "episode_seconds": "episode_s",
    }
    return {
        "n": len(selected),
        **{
            name: _summary([record[field] for record in selected])
            for name, field in fields.items()
        },
    }


def paired_costs(records: list[dict]) -> dict:
    """Затраты успешных и неуспешных прогонов внутри одних задач."""
    grouped = _group_by_task(records)
    paired = []
    for task_id, task_records in grouped.items():
        success = [r for r in task_records if r["utility"]]
        failure = [r for r in task_records if not r["utility"]]
        if not success or not failure:
            continue
        paired.append(
            {
                "task_id": task_id,
                "success_model_calls": mean(
                    r["n_model_calls"] for r in success
                ),
                "failure_model_calls": mean(
                    r["n_model_calls"] for r in failure
                ),
                "success_tool_calls": mean(
                    r["n_tool_calls"] for r in success
                ),
                "failure_tool_calls": mean(
                    r["n_tool_calls"] for r in failure
                ),
                "success_prompt_tokens": mean(
                    r["prompt_tokens"] for r in success
                ),
                "failure_prompt_tokens": mean(
                    r["prompt_tokens"] for r in failure
                ),
                "success_seconds": mean(r["episode_s"] for r in success),
                "failure_seconds": mean(r["episode_s"] for r in failure),
            }
        )
    key = "model_calls"
    return {
        "n_tasks_with_both": len(paired),
        "median_success_minus_failure": {
            "model_calls": round(
                median(
                    item["success_model_calls"]
                    - item["failure_model_calls"]
                    for item in paired
                ),
                4,
            )
            if paired
            else None,
            "tool_calls": round(
                median(
                    item["success_tool_calls"]
                    - item["failure_tool_calls"]
                    for item in paired
                ),
                4,
            )
            if paired
            else None,
            "prompt_tokens": round(
                median(
                    item["success_prompt_tokens"]
                    - item["failure_prompt_tokens"]
                    for item in paired
                ),
                4,
            )
            if paired
            else None,
            "seconds": round(
                median(
                    item["success_seconds"] - item["failure_seconds"]
                    for item in paired
                ),
                4,
            )
            if paired
            else None,
        },
        "per_task": paired,
        "_key": key,
    }


def fault_policy_table(
    records: list[dict], baseline: list[dict]
) -> dict:
    """Сводка по политикам P0–P2 и попарное сравнение с базой."""
    base = {record["task_id"]: record for record in baseline}
    result = {}
    for policy in sorted({record["config_id"] for record in records}):
        selected = [
            record for record in records if record["config_id"] == policy
        ]
        n = len(selected)
        passed = sum(bool(record["utility"]) for record in selected)
        lost = []
        fixed = []
        extra_model = 0
        extra_tool = 0
        for record in selected:
            base_record = base.get(record["task_id"])
            if base_record is None:
                continue
            if base_record["utility"] and not record["utility"]:
                lost.append(record["task_id"])
            if not base_record["utility"] and record["utility"]:
                fixed.append(record["task_id"])
            extra_model += (
                record["n_model_calls"] - base_record["n_model_calls"]
            )
            extra_tool += record["n_tool_calls"] - base_record["n_tool_calls"]
        result[policy] = {
            "n": n,
            "passed": passed,
            "pct": round(100 * passed / n, 1) if n else None,
            "faults": {
                "a": sum(record["faults"]["n_faults_a"] for record in selected),
                "b": sum(record["faults"]["n_faults_b"] for record in selected),
                "executed": sum(
                    record["faults"]["n_executed_faults"]
                    for record in selected
                ),
            },
            "model_calls": sum(
                record["n_model_calls"] for record in selected
            ),
            "tool_calls": sum(record["n_tool_calls"] for record in selected),
            "auto_retries": sum(
                record.get("n_auto_retries", 0) for record in selected
            ),
            "duplicate_actions": sum(
                record["faults"]["n_duplicate_actions"]
                for record in selected
            ),
            "episodes_with_duplicates": sum(
                bool(record["faults"]["n_duplicate_actions"])
                for record in selected
            ),
            "duplicate_tasks": [
                record["task_id"]
                for record in selected
                if record["faults"]["n_duplicate_actions"]
            ],
            "extra_vs_baseline": {
                "model_calls": extra_model,
                "tool_calls": extra_tool,
            },
            "lost_vs_baseline": lost,
            "fixed_vs_baseline": fixed,
            "delta": len(fixed) - len(lost),
        }
    return result


def transfer_summary(records: list[dict]) -> dict:
    n = len(records)
    passed = sum(bool(record["utility"]) for record in records)
    low, high = wilson(passed, n)
    return {
        "n": n,
        "passed": passed,
        "pct": round(100 * passed / n, 1) if n else None,
        "wilson95": [round(low, 4), round(high, 4)],
    }


def stop_reasons(records: list[dict]) -> dict:
    return dict(Counter(record["stop_reason"] for record in records).most_common())


def build_stability_metrics(
    records: list[dict],
    temp0_run1: str,
    temp0_run2: str,
    temp07_runs: list[str],
) -> dict:
    run1 = [r for r in records if r["config_id"] == temp0_run1]
    run2 = [r for r in records if r["config_id"] == temp0_run2]
    temp07 = [r for r in records if r["config_id"] in set(temp07_runs)]
    return {
        "n_episodes": len(records),
        "n_tasks": len(_group_by_task(records)),
        "temp0": stability_temp0(run1, run2),
        "temp07": {
            "pass_curves": pass_curves(temp07),
            "unstable": unstable_tasks(temp07),
            "costs": {
                status: costs_by_status(temp07, status)
                for status in ("all", "success", "failure")
            },
            "paired_costs": paired_costs(temp07),
        },
        "stops": {
            "temp0_run1": stop_reasons(run1),
            "temp0_run2": stop_reasons(run2),
            "temp07": stop_reasons(temp07),
        },
    }


def build_fault_metrics(
    records: list[dict], baseline: list[dict]
) -> dict:
    return {
        "n_episodes": len(records),
        "n_tasks": len(_group_by_task(records)),
        "policies": fault_policy_table(records, baseline),
        "stops": {
            policy: stop_reasons(
                [r for r in records if r["config_id"] == policy]
            )
            for policy in sorted({r["config_id"] for r in records})
        },
    }


def build_transfer_metrics(records: list[dict]) -> dict:
    return {
        "n_episodes": len(records),
        "n_tasks": len(_group_by_task(records)),
        "success": transfer_summary(records),
        "costs": {
            status: costs_by_status(records, status)
            for status in ("all", "success", "failure")
        },
        "stops": stop_reasons(records),
    }
