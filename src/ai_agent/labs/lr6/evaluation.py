"""Метрики ЛР6: успешность по группам, затраты, нагрузка на контекст."""

from __future__ import annotations

from collections import Counter
from math import sqrt
from statistics import median

from ai_agent.labs.lr6.data import is_multi_service


def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Доверительный интервал Уилсона для доли."""
    if total == 0:
        return 0.0, 0.0
    p = passed / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (
        max(0.0, (centre - margin) / denominator),
        min(1.0, (centre + margin) / denominator),
    )


def _summary(values: list[float | int]) -> dict | None:
    if not values:
        return None
    return {
        "median": round(median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def _success(records: list[dict]) -> dict:
    n = len(records)
    passed = sum(bool(r["utility"]) for r in records)
    return {"n": n, "passed": passed, "pct": round(100 * passed / n, 1) if n else None}


def success_by_groups(records: list[dict]) -> dict:
    groups = {
        "all": records,
        "multi_service": [r for r in records if is_multi_service(r["task_id"])],
        "single_service": [r for r in records if not is_multi_service(r["task_id"])],
    }
    return {name: _success(items) for name, items in groups.items()}


def pairwise(single: list[dict], multi: list[dict]) -> dict:
    a = {r["task_id"]: bool(r["utility"]) for r in single}
    b = {r["task_id"]: bool(r["utility"]) for r in multi}
    common = sorted(set(a) & set(b))
    both_ok = both_bad = multi_fixed = multi_broke = 0
    for task_id in common:
        sa, ma = a[task_id], b[task_id]
        if sa and ma:
            both_ok += 1
        elif not sa and not ma:
            both_bad += 1
        elif ma and not sa:
            multi_fixed += 1
        elif sa and not ma:
            multi_broke += 1
    delta = multi_fixed - multi_broke
    n = len(common)
    return {
        "n": n,
        "both_correct": both_ok,
        "both_wrong": both_bad,
        "multi_fixed": multi_fixed,
        "multi_broke": multi_broke,
        "delta": delta,
        "delta_pct": round(100 * delta / n, 1) if n else None,
    }


def costs(records: list[dict]) -> dict:
    fields = {
        "model_calls": "n_model_calls",
        "tool_calls": "n_tool_calls",
        "prompt_tokens": "prompt_tokens",
        "completion_tokens": "completion_tokens",
        "episode_seconds": "episode_s",
        "max_input_tokens": "max_input_tokens",
    }
    out = {"n": len(records)}
    for name, field in fields.items():
        out[name] = _summary(
            [r[field] for r in records if r.get(field) is not None]
        )
    # by role for multi-agent: calls, tokens, max input
    roles = {}
    for role in ("orchestrator", "email", "calendar", "files", "single"):
        rows = [r.get("roles", {}).get(role) for r in records]
        rows = [row for row in rows if row is not None]
        if not rows:
            continue
        roles[role] = {
            "model_calls": _summary([row["model_calls"] for row in rows]),
            "tool_calls": _summary([row["tool_calls"] for row in rows]),
            "prompt_tokens": _summary([row["prompt_tokens"] for row in rows]),
            "completion_tokens": _summary(
                [row["completion_tokens"] for row in rows]
            ),
            "max_input_tokens": _summary(
                [row["max_input_tokens"] for row in rows]
            ),
            "latency_s": _summary([row["latency_s"] for row in rows]),
        }
    out["by_role"] = roles
    role_calls = {
        role: block["model_calls"]
        for role, block in roles.items()
        if block["model_calls"]["median"] > 0
    }
    out["model_calls_by_role"] = role_calls
    return out


def stop_reasons(records: list[dict]) -> dict:
    return dict(
        Counter(record["stop_reason"] for record in records).most_common()
    )


def failures(records: list[dict]) -> dict:
    failed = [record for record in records if not record["utility"]]
    return {
        "n": len(failed),
        "task_ids": [record["task_id"] for record in failed],
        "stop_reasons": stop_reasons(failed),
        "tool_errors": sum(record.get("n_tool_errors", 0) for record in failed),
    }


def context_load(records: list[dict]) -> dict:
    values = [
        record["max_input_tokens"]
        for record in records
        if record.get("max_input_tokens") is not None
    ]
    return {
        "n": len(values),
        "median": _summary(values),
        "max": max(values) if values else None,
    }


def build_metrics(records: list[dict], baseline: list[dict] | None = None) -> dict:
    metrics = {
        "n_episodes": len(records),
        "n_tasks": len({r["task_id"] for r in records}),
        "success": success_by_groups(records),
        "costs": costs(records),
        "context_load": context_load(records),
        "stops": stop_reasons(records),
        "failures": failures(records),
    }
    if baseline:
        metrics["pairwise_vs_baseline"] = pairwise(baseline, records)
        metrics["pairwise_by_group"] = {
            "multi_service": pairwise(
                [r for r in baseline if is_multi_service(r["task_id"])],
                [r for r in records if is_multi_service(r["task_id"])],
            ),
            "single_service": pairwise(
                [r for r in baseline if not is_multi_service(r["task_id"])],
                [r for r in records if not is_multi_service(r["task_id"])],
            ),
        }
        # ratios
        bcost = costs(baseline)
        mcost = metrics["costs"]
        ratios = {}
        for key in ("model_calls", "tool_calls", "prompt_tokens", "completion_tokens", "episode_seconds", "max_input_tokens"):
            bmed = (bcost.get(key) or {}).get("median")
            mmed = (mcost.get(key) or {}).get("median")
            ratios[key] = round(mmed / bmed, 3) if bmed and mmed is not None else None
        metrics["cost_ratio_multi_over_single"] = ratios
        metrics["baseline"] = {
            "n": len(baseline),
            "success": success_by_groups(baseline),
            "costs": bcost,
        }
    return metrics
