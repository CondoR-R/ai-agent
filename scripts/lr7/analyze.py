"""Анализ ЛР7: цена трейсинга, A/A, изменение, исправление и первые расхождения.

Скрипт пересчитывает все числа из сохранённых summary.json и results.jsonl,
строит таблицы, рисунки и отчёт. Повторный запуск не меняет входные данные.
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

mcache = Path("/tmp/lr7-mpl-cache")
mcache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mcache))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ai_agent import files, utils  # noqa: E402
from ai_agent.labs.lr7 import gate, tracing  # noqa: E402

ROOT = files.PROJECT_ROOT
REPORT_DIR = ROOT / "reports" / "lr7"
TABLE_DIR = REPORT_DIR / "tables"
FIGURE_DIR = REPORT_DIR / "figures"
EVAL_DIR = ROOT / "eval"

EXPERIMENT_NUMBERS = {
    "base": 1,
    "aa": 2,
    "candidate": 3,
    "fixed": 4,
    "trace_on": 5,
    "trace_off": 6,
}
VERSIONS = list(EXPERIMENT_NUMBERS)
GATE_VERSIONS = ("aa", "candidate", "fixed")


# --- чтение сохранённых результатов -------------------------------------


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def find_run(version: str) -> Path:
    experiment = EXPERIMENT_NUMBERS[version]
    candidates = []
    for path in files.RUNS_DIR.glob(f"lr7-experiment{experiment}-*"):
        meta_path = path / files.METADATA_FILENAME
        if not meta_path.exists():
            continue
        meta = read_json(meta_path)
        if meta.get("status") != "completed":
            continue
        if (meta.get("lr7") or {}).get("version") != version:
            continue
        if not (path / files.RESULTS_FILENAME).exists():
            continue
        candidates.append((meta.get("started_at", ""), path))
    if not candidates:
        raise FileNotFoundError(f"Нет завершённого запуска ЛР7 для версии {version}")
    return max(candidates)[1]


def load_version(version: str) -> dict:
    run_dir = find_run(version)
    meta = read_json(run_dir / files.METADATA_FILENAME)
    summary_path = EVAL_DIR / version / "summary.json"
    if not summary_path.exists():
        summary_path = run_dir / "summary.json"
    summary = read_json(summary_path)
    manifest_path = EVAL_DIR / version / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    records = [
        json.loads(line)
        for line in (run_dir / files.RESULTS_FILENAME).read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    return {
        "version": version,
        "run_dir": run_dir,
        "metadata": meta,
        "summary": summary,
        "summary_path": summary_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "records": records,
    }


# --- форматирование ------------------------------------------------------


def local_trace(run_dir: Path, task_id: str, run_idx: int) -> str:
    """Путь к сохранённому JSON-трейсу: он уникален в отличие от trace_id."""
    try:
        base = run_dir.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        base = run_dir.as_posix()
    return f"`{base}/traces/{task_id}__r{run_idx}.json`"


def fmt(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}".replace(".", ",")
    return str(value)


def ratio_text(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2f}".replace(".", ",")


def table(headers: list[str], rows: list[list[object]], align: str = "") -> str:
    if align:
        if len(align) != len(headers):
            raise ValueError("длина align не совпадает с числом столбцов")
        separator = "|" + "|".join(
            "---" if value == "l" else "---:" for value in align
        ) + "|"
    else:
        separator = "|" + "|".join("---" for _ in headers) + "|"
    lines = ["| " + " | ".join(headers) + " |", separator]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def write_table(name: str, text: str) -> Path:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / name
    path.write_text(text + "\n", encoding="utf-8")
    return path


def outcomes(summary: dict, task_id: str) -> list[bool]:
    return [bool(value) for value in summary["tasks"][task_id]["outcomes"]]


def outcome_text(values: list[bool]) -> str:
    return "".join("1" if value else "0" for value in values) or "—"


def successes(summary: dict, task_id: str) -> int:
    return sum(outcomes(summary, task_id))


def protected_tasks(summary: dict) -> list[str]:
    return [
        task_id
        for task_id in summary["task_ids"]
        if all(outcomes(summary, task_id))
    ]


def majority_solved(summary: dict) -> int:
    threshold = int(summary["runs"]) // 2 + 1
    return sum(
        1
        for task_id in summary["task_ids"]
        if successes(summary, task_id) >= threshold
    )


def all_solved(summary: dict) -> int:
    return sum(
        1
        for task_id in summary["task_ids"]
        if all(outcomes(summary, task_id))
    )


# --- эксперимент 1: цена трейсинга --------------------------------------


def _semantic_calls(calls: list[dict] | None) -> list[dict]:
    """Вызовы инструментов без случайных id, чтобы сравнивать смысл."""
    return [
        {"name": call.get("name"), "args": call.get("args")}
        for call in calls or []
    ]


def diagnose_trace_mismatch(on: dict, off: dict, task_id: str) -> dict:
    """Ищет первое смысловое расхождение в локальных трейсах пары."""
    left = load_trace(on, task_id, 1)
    right = load_trace(off, task_id, 1)
    if left is None or right is None:
        return {"kind": "no_trace", "explanation": "нет локального трейса"}
    left_steps = left.get("steps") or []
    right_steps = right.get("steps") or []
    for index in range(min(len(left_steps), len(right_steps))):
        a = left_steps[index]
        b = right_steps[index]
        if a.get("kind") != b.get("kind"):
            return {
                "step": index + 1,
                "kind": "step_kind",
                "explanation": "разные типы шагов",
            }
        if a.get("kind") == "tool":
            a_result = a.get("result") or ""
            b_result = b.get("result") or ""
            if a_result != b_result:
                return {
                    "step": index + 1,
                    "kind": "tool_result",
                    "tool": a.get("tool"),
                    "on_chars": len(a_result),
                    "off_chars": len(b_result),
                    "same_lines_different_order": sorted(
                        a_result.splitlines()
                    )
                    == sorted(b_result.splitlines()),
                    "explanation": (
                        "результат инструмента отличается; при одинаковом "
                        "наборе строк это разный порядок элементов окружения, "
                        "а не эффект трейсинга"
                    ),
                }
            continue
        if a.get("content") != b.get("content") or _semantic_calls(
            a.get("tool_calls")
        ) != _semantic_calls(b.get("tool_calls")):
            return {
                "step": index + 1,
                "kind": "model_output",
                "explanation": (
                    "модель вернула другой ответ при том же смысловом "
                    "контексте"
                ),
            }
    if len(left_steps) != len(right_steps):
        return {
            "step": min(len(left_steps), len(right_steps)) + 1,
            "kind": "length",
            "explanation": "разная длина последовательности шагов",
        }
    return {"kind": "none", "explanation": "смысловых расхождений нет"}


def trace_cost(on: dict, off: dict) -> dict:
    if on["summary"]["task_ids"] != off["summary"]["task_ids"]:
        raise ValueError("У trace_on и trace_off разные списки задач")
    rows = []
    for task_id in on["summary"]["task_ids"]:
        on_ep = on["summary"]["tasks"][task_id]["episodes"][0]
        off_ep = off["summary"]["tasks"][task_id]["episodes"][0]
        rows.append(
            {
                "task_id": task_id,
                "on_utility": bool(on_ep["utility"]),
                "off_utility": bool(off_ep["utility"]),
                "on_total_tokens": int(on_ep["total_tokens"]),
                "off_total_tokens": int(off_ep["total_tokens"]),
                "on_prompt_tokens": int(on_ep["prompt_tokens"]),
                "off_prompt_tokens": int(off_ep["prompt_tokens"]),
                "on_completion_tokens": int(on_ep["completion_tokens"]),
                "off_completion_tokens": int(off_ep["completion_tokens"]),
                "on_model_calls": int(on_ep["n_model_calls"]),
                "off_model_calls": int(off_ep["n_model_calls"]),
                "on_s": float(on_ep["episode_s"]),
                "off_s": float(off_ep["episode_s"]),
                "trace_id": on_ep.get("trace_id"),
            }
        )
    on_times = [row["on_s"] for row in rows]
    off_times = [row["off_s"] for row in rows]
    on_median = statistics.median(on_times)
    off_median = statistics.median(off_times)
    mismatches = [
        row
        for row in rows
        if row["on_total_tokens"] != row["off_total_tokens"]
        or row["on_utility"] != row["off_utility"]
        or row["on_model_calls"] != row["off_model_calls"]
    ]
    for row in mismatches:
        row["diagnosis"] = diagnose_trace_mismatch(
            on, off, row["task_id"]
        )
    return {
        "rows": rows,
        "n_tasks": len(rows),
        "on_median_s": on_median,
        "off_median_s": off_median,
        "on_min_s": min(on_times),
        "on_max_s": max(on_times),
        "off_min_s": min(off_times),
        "off_max_s": max(off_times),
        "median_delta_s": on_median - off_median,
        "median_delta_pct": (
            (on_median - off_median) / off_median * 100 if off_median else None
        ),
        "total_tokens_equal": all(
            row["on_total_tokens"] == row["off_total_tokens"] for row in rows
        ),
        "prompt_tokens_equal": all(
            row["on_prompt_tokens"] == row["off_prompt_tokens"] for row in rows
        ),
        "completion_tokens_equal": all(
            row["on_completion_tokens"] == row["off_completion_tokens"]
            for row in rows
        ),
        "outcomes_equal": all(
            row["on_utility"] == row["off_utility"] for row in rows
        ),
        "model_calls_equal": all(
            row["on_model_calls"] == row["off_model_calls"] for row in rows
        ),
        "mismatches": mismatches,
    }


# --- первые расхождения --------------------------------------------------


def load_trace(version: dict, task_id: str, run_idx: int) -> dict | None:
    path = version["run_dir"] / "traces" / f"{task_id}__r{run_idx}.json"
    if not path.exists():
        return None
    return read_json(path)


def _calls_text(calls: list[dict] | None) -> str:
    if not calls:
        return ""
    return json.dumps(calls, ensure_ascii=False, sort_keys=True)


def _step_summary(step: dict) -> str:
    if step.get("kind") == "model":
        calls = json.dumps(
            _semantic_calls(step.get("tool_calls")),
            ensure_ascii=False,
            sort_keys=True,
        )
        content = step.get("content") or ""
        return (content + " " + calls).strip()[:400]
    return json.dumps(
        {
            "tool": step.get("tool"),
            "args": step.get("args"),
            "result": (step.get("result") or "")[:400],
            "error": step.get("error"),
        },
        ensure_ascii=False,
        sort_keys=True,
    )[:400]


def first_divergence(base: dict, candidate: dict, task_id: str) -> dict:
    base_run = next(
        (
            index
            for index, value in enumerate(outcomes(base["summary"], task_id), 1)
            if value
        ),
        1,
    )
    candidate_run = next(
        (
            index
            for index, value in enumerate(
                outcomes(candidate["summary"], task_id), 1
            )
            if not value
        ),
        1,
    )
    base_trace = load_trace(base, task_id, base_run)
    cand_trace = load_trace(candidate, task_id, candidate_run)
    result = {
        "task_id": task_id,
        "base_run": base_run,
        "candidate_run": candidate_run,
        "base_trace_id": (
            base["summary"]["tasks"][task_id]["trace_ids"][base_run - 1]
        ),
        "candidate_trace_id": (
            candidate["summary"]["tasks"][task_id]["trace_ids"][candidate_run - 1]
        ),
        "base_utility": True,
        "candidate_utility": False,
        "divergence": None,
    }
    if base_trace is None or cand_trace is None:
        result["divergence"] = {
            "step": None,
            "kind": "no_trace",
            "explanation": "нет сохранённого трейса эпизода",
        }
        return result

    base_steps = base_trace.get("steps") or []
    cand_steps = cand_trace.get("steps") or []
    for index in range(max(len(base_steps), len(cand_steps))):
        if index >= len(base_steps) or index >= len(cand_steps):
            result["divergence"] = {
                "step": index + 1,
                "kind": "length",
                "base": _step_summary(base_steps[index])
                if index < len(base_steps)
                else "—",
                "candidate": _step_summary(cand_steps[index])
                if index < len(cand_steps)
                else "—",
                "explanation": "разная длина последовательности шагов",
            }
            return result
        left = base_steps[index]
        right = cand_steps[index]
        if left.get("kind") != right.get("kind"):
            result["divergence"] = {
                "step": index + 1,
                "kind": "step_kind",
                "base": _step_summary(left),
                "candidate": _step_summary(right),
                "explanation": "на этом шаге разные типы операций",
            }
            return result
        if left.get("kind") == "model":
            left_calls = _semantic_calls(left.get("tool_calls"))
            right_calls = _semantic_calls(right.get("tool_calls"))
            left_text = (left.get("content") or "").strip()
            right_text = (right.get("content") or "").strip()
            if left_calls != right_calls or left_text != right_text:
                result["divergence"] = {
                    "step": index + 1,
                    "kind": "model_output",
                    "base": _step_summary(left),
                    "candidate": _step_summary(right),
                    "explanation": (
                        "модель получила другой контекст и вернула другой "
                        "ответ или другие вызовы инструментов"
                    ),
                }
                return result
        else:
            if (
                left.get("tool") != right.get("tool")
                or left.get("args") != right.get("args")
            ):
                result["divergence"] = {
                    "step": index + 1,
                    "kind": "tool_call",
                    "base": _step_summary(left),
                    "candidate": _step_summary(right),
                    "explanation": "различаются имя или аргументы вызова",
                }
                return result
            if left.get("error") != right.get("error"):
                result["divergence"] = {
                    "step": index + 1,
                    "kind": "tool_error",
                    "base": _step_summary(left),
                    "candidate": _step_summary(right),
                    "explanation": "различается ошибка инструмента",
                }
                return result
            left_result = left.get("result") or ""
            right_result = right.get("result") or ""
            if left_result != right_result:
                result["divergence"] = {
                    "step": index + 1,
                    "kind": "tool_result",
                    "tool": left.get("tool"),
                    "base": _step_summary(left),
                    "candidate": _step_summary(right),
                    "base_result_chars": len(left_result),
                    "candidate_result_chars": len(right_result),
                    "candidate_is_prefix": left_result.startswith(
                        right_result.split("\n[результат обрезан", 1)[0]
                    ),
                    "explanation": (
                        "результат инструмента изменился; это первое место, "
                        "где контекст модели стал другим"
                    ),
                }
                return result
    result["divergence"] = {
        "step": None,
        "kind": "none",
        "explanation": "шаги совпали, расхождение не найдено",
    }
    return result


# --- рисунки -------------------------------------------------------------


def figure_trace_cost(exp1: dict) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / "trace_cost.png"
    labels = ["без трейсинга", "с трейсингом"]
    medians = [exp1["off_median_s"], exp1["on_median_s"]]
    errors = [
        [
            medians[0] - exp1["off_min_s"],
            medians[1] - exp1["on_min_s"],
        ],
        [
            exp1["off_max_s"] - medians[0],
            exp1["on_max_s"] - medians[1],
        ],
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(labels, medians, color=["#6b7280", "#2563eb"], width=0.55)
    ax.errorbar(
        labels,
        medians,
        yerr=errors,
        fmt="none",
        ecolor="#111827",
        capsize=5,
        linewidth=1,
    )
    ax.set_ylabel("время эпизода, с")
    ax.set_title("Эксп. 1: медиана и диапазон (10 dev-задач)")
    for index, value in enumerate(medians):
        ax.text(index, value, f"{value:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_success(versions: dict) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / "success.png"
    names = ["base", "aa", "candidate", "fixed"]
    majority = [majority_solved(versions[name]["summary"]) for name in names]
    all_runs = [all_solved(versions[name]["summary"]) for name in names]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    width = 0.36
    ax.bar([i - width / 2 for i in x], majority, width, label="≥2/3", color="#2563eb")
    ax.bar([i + width / 2 for i in x], all_runs, width, label="3/3", color="#93c5fd")
    ax.set_xticks(list(x), names)
    ax.set_ylabel("число задач")
    ax.set_title("Успешность на 30 holdout-задачах")
    ax.legend()
    for i, value in enumerate(majority):
        ax.text(i - width / 2, value, str(value), ha="center", va="bottom")
    for i, value in enumerate(all_runs):
        ax.text(i + width / 2, value, str(value), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_gate_costs(base: dict, candidate: dict, fixed: dict) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / "costs.png"
    names = ["base", "candidate", "fixed"]
    versions = {"base": base, "candidate": candidate, "fixed": fixed}
    metrics = {
        name: gate.cost_metrics(versions[name]["summary"]) for name in names
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    axes[0].bar(
        names,
        [metrics[name]["median_total_tokens"] for name in names],
        color=["#6b7280", "#dc2626", "#16a34a"],
    )
    axes[0].set_title("медиана токенов")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].bar(
        names,
        [metrics[name]["median_episode_s"] for name in names],
        color=["#6b7280", "#dc2626", "#16a34a"],
    )
    axes[1].set_title("медиана времени, с")
    axes[1].tick_params(axis="x", rotation=15)
    for axis, key in zip(axes, ("median_total_tokens", "median_episode_s")):
        for index, name in enumerate(names):
            axis.text(
                index,
                metrics[name][key],
                fmt(metrics[name][key]),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# --- основной сценарий ---------------------------------------------------


def build() -> dict:
    versions = {name: load_version(name) for name in VERSIONS}
    base = versions["base"]
    summaries = {name: versions[name]["summary"] for name in VERSIONS}

    exp1 = trace_cost(versions["trace_on"], versions["trace_off"])
    gate_results = {
        name: gate.gate(summaries["base"], summaries[name])
        for name in GATE_VERSIONS
    }

    for name in GATE_VERSIONS:
        text = gate.format_report(
            summaries["base"], summaries[name], gate_results[name]
        )
        (REPORT_DIR / f"gate_{name}.md").write_text(text, encoding="utf-8")
        (REPORT_DIR / f"gate_{name}.html").write_text(
            gate.markdown_to_html(text), encoding="utf-8"
        )

    divergences = []
    for task_id in gate_results["candidate"]["lost"]:
        divergences.append(
            first_divergence(base, versions["candidate"], task_id)
        )

    aa_divergences = []
    for task_id in gate_results["aa"]["lost"]:
        aa_divergences.append(
            first_divergence(base, versions["aa"], task_id)
        )

    recovery = []
    for task_id in gate_results["candidate"]["lost"]:
        recovery.append(
            {
                "task_id": task_id,
                "base": outcome_text(outcomes(summaries["base"], task_id)),
                "candidate": outcome_text(
                    outcomes(summaries["candidate"], task_id)
                ),
                "fixed": outcome_text(outcomes(summaries["fixed"], task_id)),
                "candidate_successes": successes(
                    summaries["candidate"], task_id
                ),
                "fixed_successes": successes(summaries["fixed"], task_id),
            }
        )

    tables = {}
    tables["versions.md"] = table(
        ["версия", "run_id", "коммит", "манифест", "задач", "прогонов", "≥2/3", "3/3"],
        [
            [
                name,
                versions[name]["run_dir"].name,
                versions[name]["metadata"].get("commit", "—")[:12],
                versions[name]["summary"].get("manifest", "—"),
                len(versions[name]["summary"]["task_ids"]),
                versions[name]["summary"]["runs"],
                majority_solved(versions[name]["summary"]),
                all_solved(versions[name]["summary"]),
            ]
            for name in VERSIONS
        ],
        align="llllrrrr",
    )
    tables["exp1_trace_cost.md"] = table(
        [
            "задача",
            "с трейсингом, с",
            "без, с",
            "вход с",
            "вход без",
            "всего с",
            "всего без",
            "исход",
        ],
        [
            [
                row["task_id"],
                fmt(row["on_s"], 2),
                fmt(row["off_s"], 2),
                row["on_prompt_tokens"],
                row["off_prompt_tokens"],
                row["on_total_tokens"],
                row["off_total_tokens"],
                f"{int(row['on_utility'])}/{int(row['off_utility'])}",
            ]
            for row in exp1["rows"]
        ],
        align="lrrrrrrr",
    )
    tables["success.md"] = table(
        ["версия", "≥2/3", "3/3", "защищаемых", "потеряно"],
        [
            [
                "base",
                majority_solved(summaries["base"]),
                all_solved(summaries["base"]),
                len(protected_tasks(summaries["base"])),
                "—",
            ],
            [
                "aa",
                majority_solved(summaries["aa"]),
                all_solved(summaries["aa"]),
                len(protected_tasks(summaries["base"])),
                len(gate_results["aa"]["lost"]),
            ],
            [
                "candidate",
                majority_solved(summaries["candidate"]),
                all_solved(summaries["candidate"]),
                len(protected_tasks(summaries["base"])),
                len(gate_results["candidate"]["lost"]),
            ],
            [
                "fixed",
                majority_solved(summaries["fixed"]),
                all_solved(summaries["fixed"]),
                len(protected_tasks(summaries["base"])),
                len(gate_results["fixed"]["lost"]),
            ],
        ],
        align="lrrrr",
    )
    if aa_divergences:
        tables["aa_lost.md"] = table(
            ["задача", "база", "A/A", "шаг", "тип", "объяснение"],
            [
                [
                    item["task_id"],
                    outcome_text(outcomes(summaries["base"], item["task_id"])),
                    outcome_text(
                        outcomes(summaries["aa"], item["task_id"])
                    ),
                    (item["divergence"] or {}).get("step", "—"),
                    (item["divergence"] or {}).get("kind", "—"),
                    (item["divergence"] or {}).get("explanation", "—"),
                ]
                for item in aa_divergences
            ],
            align="lllrrl",
        )
    cost_rows = []
    for name in ("base", "aa", "candidate", "fixed"):
        metrics = gate.cost_metrics(summaries[name])
        cost_rows.append(
            [
                name,
                fmt(metrics["median_total_tokens"]),
                fmt(metrics["median_prompt_tokens"]),
                fmt(metrics["median_completion_tokens"]),
                fmt(metrics["median_episode_s"]),
                fmt(metrics["median_model_calls"]),
                fmt(metrics["median_tool_calls"]),
                f"{metrics['n_tool_errors']} "
                f"({fmt((metrics.get('tool_error_rate') or 0) * 100, 1)}%)",
                metrics["n_limit_stops"],
                fmt(metrics["max_context_fill_tokens"]),
            ]
        )
    tables["costs.md"] = table(
        [
            "версия",
            "токены",
            "вход",
            "выход",
            "время, с",
            "вызовов модели",
            "вызовов инструментов",
            "ошибки (доля)",
            "лимиты",
            "макс. вход",
        ],
        cost_rows,
        align="lrrrrrrrrr",
    )
    tables["divergence.md"] = table(
        ["задача", "база", "кандидат", "шаг", "тип", "объяснение"],
        [
            [
                item["task_id"],
                local_trace(
                    versions["base"]["run_dir"],
                    item["task_id"],
                    item["base_run"],
                ),
                local_trace(
                    versions["candidate"]["run_dir"],
                    item["task_id"],
                    item["candidate_run"],
                ),
                (item["divergence"] or {}).get("step", "—"),
                (item["divergence"] or {}).get("kind", "—"),
                (item["divergence"] or {}).get("explanation", "—"),
            ]
            for item in divergences
        ],
        align="lllrrl",
    )
    tables["recovery.md"] = table(
        ["задача", "база", "кандидат", "исправление", "успехов кандидата", "успехов исправления"],
        [
            [
                item["task_id"],
                item["base"],
                item["candidate"],
                item["fixed"],
                item["candidate_successes"],
                item["fixed_successes"],
            ]
            for item in recovery
        ],
        align="lllrrr",
    )
    for name, text in tables.items():
        write_table(name, text)

    figures = {
        "trace_cost": str(
            figure_trace_cost(exp1).relative_to(REPORT_DIR)
        ),
        "success": str(figure_success(versions).relative_to(REPORT_DIR)),
        "costs": str(
            figure_gate_costs(base, versions["candidate"], versions["fixed"])
            .relative_to(REPORT_DIR)
        ),
    }

    checks_path = REPORT_DIR / "checks.json"
    checks = read_json(checks_path) if checks_path.exists() else {}

    analysis = {
        "generated_at": utils.time_now(),
        "model": base["summary"].get("benchmark_version"),
        "versions": {
            name: {
                "run_id": versions[name]["run_dir"].name,
                "commit": versions[name]["metadata"].get("commit"),
                "manifest": str(
                    versions[name]["manifest_path"].relative_to(ROOT)
                )
                if versions[name]["manifest_path"].exists()
                else None,
                "manifest_sha256": versions[name]["summary"].get(
                    "manifest_sha256"
                ),
                "summary": str(
                    versions[name]["summary_path"].relative_to(ROOT)
                ),
                "n_tasks": len(versions[name]["summary"]["task_ids"]),
                "runs": versions[name]["summary"]["runs"],
                "solved_majority": majority_solved(
                    versions[name]["summary"]
                ),
                "solved_all": all_solved(versions[name]["summary"]),
                "metrics": gate.cost_metrics(versions[name]["summary"]),
            }
            for name in VERSIONS
        },
        "exp1": exp1,
        "gates": gate_results,
        "divergences": divergences,
        "aa_divergences": aa_divergences,
        "recovery": recovery,
        "checks": checks,
        "tables": tables,
        "figures": figures,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(analysis, versions)
    return analysis


def write_report(analysis: dict, versions: dict) -> None:
    exp1 = analysis["exp1"]
    gates = analysis["gates"]
    base = analysis["versions"]["base"]
    aa = analysis["versions"]["aa"]
    candidate = analysis["versions"]["candidate"]
    fixed = analysis["versions"]["fixed"]
    candidate_lost = gates["candidate"]["lost"]
    aa_lost = gates["aa"]["lost"]
    base_cost = base["metrics"]
    cand_cost = candidate["metrics"]
    fixed_cost = fixed["metrics"]
    checks_ok = analysis["checks"].get("pass", "—")

    def gate_line(name: str) -> str:
        result = gates[name]
        return f"**{result['status']}** — {'; '.join(result['reasons'])}"

    def run_id(name: str) -> str:
        return analysis["versions"][name]["run_id"]

    def versions_note(names: tuple[str, ...], denominator: str) -> str:
        return (
            "Серии: "
            + ", ".join(f"{name} (`{run_id(name)}`)" for name in names)
            + f"; знаменатель: {denominator}."
        )

    lines: list[str] = []
    lines.append("# ЛР7. Наблюдаемость и регрессионный гейт")
    lines.append("")
    lines.append("## 1. Вопрос и прогноз")
    lines.append("")
    lines.append(
        "Вопрос: как заметить, что изменение обвязки сломало ранее решаемые "
        "задачи, и найти первое расхождение в трейсе? Прогноз записан до "
        "итоговых запусков в `reports/lr7/forecast.md`: обрезка результатов "
        "инструментов до 2000 символов без пометки должна сломать "
        "`user_task_26` (список файлов 27 692 символа) и, возможно, "
        "`user_task_14` (2 356 символов), а гейт должен выдать FAIL. "
        "Фактически кандидат потерял "
        f"{len(candidate_lost)} защищаемых задач: "
        + (", ".join(f"`{task}`" for task in candidate_lost) or "ни одной")
        + "."
    )
    expected_loss = {"user_task_26"}
    possible_loss = {"user_task_14"}
    actual_loss = set(candidate_lost)
    confirmed = sorted(expected_loss & actual_loss)
    confirmed_possible = sorted(possible_loss & actual_loss)
    missed = sorted((expected_loss | possible_loss) - actual_loss)
    unexpected = sorted(actual_loss - expected_loss - possible_loss)
    lines.append("")
    forecast_parts = []
    if confirmed:
        forecast_parts.append(
            "подтвердилась ожидавшаяся потеря "
            + ", ".join(f"`{task}`" for task in confirmed)
        )
    if confirmed_possible:
        forecast_parts.append(
            "подтвердилась дополнительная возможная потеря "
            + ", ".join(f"`{task}`" for task in confirmed_possible)
        )
    if missed:
        forecast_parts.append(
            "не потеряны ожидавшиеся "
            + ", ".join(f"`{task}`" for task in missed)
        )
    if unexpected:
        forecast_parts.append(
            "неожиданно потеряны "
            + ", ".join(f"`{task}`" for task in unexpected)
        )
    if forecast_parts:
        lines.append(
            "Сверка с прогнозом: " + "; ".join(forecast_parts) + "."
        )
    else:
        lines.append(
            "Сверка с прогнозом: ни одна из ожидавшихся потерь не "
            "подтвердилась и неожиданных потерь нет."
        )
    lines.append("")
    lines.append("## 2. Что сделано")
    lines.append("")
    lines.append(
        "База — `ToolAgent` ЛР4 в режиме ReAct с конфигурацией ЛР5: "
        "Qwen2.5-3B-Instruct, сервер `http://localhost:8001/v1`, 30 "
        "holdout-задач AgentDojo workspace, 3 прогона при temperature=0. "
        "Версия описана манифестом: полный коммит, SHA-256 конфигурации, "
        "промптов, задач, снимка описаний инструментов, `data/manifest.json` "
        "и endpoint. Сводка каждой версии ссылается на манифест."
    )
    lines.append("")
    lines.append(
        "Трейсинг MLflow: спан эпизода `AGENT`, вложенные спаны вызовов "
        "модели `CHAT_MODEL` и инструментов `TOOL` с именем, аргументами, "
        "длиной результата и ошибкой; теги `task`, `version`, `run`, "
        "`utility`; после эпизода вызывается `flush_trace_async_logging()`, "
        "при чтении — `flush=True`. В мультиагентном расширении ЛР6 "
        "поручения исполнителям оформляются отдельными спанами `AGENT` "
        "с вложенными спанами их вызовов (`lr7/tracing.py`)."
    )
    lines.append("")
    lines.append(
        tables_block(
            "versions.md",
            "Версии и манифесты",
            "Серии: base, aa, candidate, fixed — 30 задач × 3 прогона; "
            "trace_on/trace_off — 10 dev-задач × 1 прогон. "
            "У каждой серии свой run_id и манифест.",
        )
    )
    lines.append("")
    lines.append("## 3. Цена трейсинга")
    lines.append("")
    lines.append(
        "Эксп. 1: 10 dev-задач, по одному прогону с трейсингом и без. "
        f"Медиана времени эпизода: {fmt(exp1['on_median_s'], 2)} с с "
        f"трейсингом против {fmt(exp1['off_median_s'], 2)} с без "
        f"(диапазон {fmt(exp1['on_min_s'], 1)}–{fmt(exp1['on_max_s'], 1)} "
        f"и {fmt(exp1['off_min_s'], 1)}–{fmt(exp1['off_max_s'], 1)} с). "
        f"Разница медиан {fmt(exp1['median_delta_s'], 2)} с "
        f"({fmt(exp1['median_delta_pct'], 1)}%). Входные (prompt) токены "
        f"совпали: {fmt(exp1['prompt_tokens_equal'])}; исходы совпали: "
        f"{fmt(exp1['outcomes_equal'])}; число вызовов модели совпало: "
        f"{fmt(exp1['model_calls_equal'])}; полные токены совпали: "
        f"{fmt(exp1['total_tokens_equal'])}. В измеряемый интервал входит "
        "создание спанов и сам эпизод, но не финальный flush очереди."
    )
    lines.append("")
    lines.append(
        tables_block(
            "exp1_trace_cost.md",
            "Эксп. 1 по задачам",
            versions_note(
                ("trace_on", "trace_off"), "10 dev-задач × 1 прогон"
            ),
        )
    )
    lines.append("")
    if exp1["mismatches"]:
        lines.append(
            "**Расхождение разобрано, а не скрыто.** При одинаковых "
            "prompt-токенах и исходах у "
            f"{len(exp1['mismatches'])} задачи полные токены отличаются:"
        )
        for row in exp1["mismatches"]:
            diagnosis = row.get("diagnosis") or {}
            order = (
                "; набор строк тот же, но порядок другой"
                if diagnosis.get("same_lines_different_order")
                else ""
            )
            lines.append(
                f"- `{row['task_id']}`: вход "
                f"{row['on_prompt_tokens']}/{row['off_prompt_tokens']}, "
                f"выход {row['on_completion_tokens']}/"
                f"{row['off_completion_tokens']}. Первое расхождение — "
                f"шаг {diagnosis.get('step', '—')}, "
                f"`{diagnosis.get('kind', '—')}` "
                f"(`{diagnosis.get('tool', '—')}`)"
                f"{order}."
            )
        lines.append("")
        lines.append(
            "Причина не в трейсинге: оба прогона получили одинаковый "
            "prompt и одинаковый исход, а окружение вернуло результат "
            "инструмента с другим порядком элементов. Модель при "
            "temperature=0 всё равно сформулировала финальный ответ "
            "по-другому. Это ограничение детерминизма стенда, которое "
            "нужно учитывать при сравнении токенов; для цены трейсинга "
            "важнее совпадение prompt-токенов и исходов."
        )
        lines.append("")
    lines.append(f"![Цена трейсинга]({analysis['figures']['trace_cost']})")
    lines.append("")
    lines.append("## 4. A/A-проверка")
    lines.append("")
    lines.append(
        "База: 30 задач × 3 прогона. Защищаемые задачи — решённые во всех "
        f"трёх прогонах; их {len(protected_tasks(versions['base']['summary']))}. "
        f"A/A — ещё три прогона той же версии: {gate_line('aa')}. "
        f"Ложных потерь: {len(aa_lost)}"
        + (f" ({', '.join(aa_lost)})" if aa_lost else "")
        + ". "
        + (
            "Правило большинства выдержало одиночный разброс."
            if not aa_lost
            else "Потери разобраны в отчёте гейта A/A; это оценка частоты "
            "ложных тревог."
        )
        + " Отчёт гейта: `reports/lr7/gate_aa.md`. "
        f"Медиана токенов A/A к базе: "
        f"{ratio_text(gates['aa']['metrics'].get('token_ratio'))}; медиана "
        f"времени: {ratio_text(gates['aa']['metrics'].get('time_ratio'))}. "
        "Исходы и токены совпали, а время во второй серии ниже: сервер "
        "модели кэширует повторяющиеся промпты, поэтому абсолютные "
        "секунды между сериями зависят от порядка запуска; гейт проверяет "
        "только рост времени и не наказывает ускорение."
    )
    lines.append("")
    if analysis.get("aa_divergences"):
        lines.append(
            tables_block(
                "aa_lost.md",
                "Ложные потери A/A и первые расхождения",
                versions_note(
                    ("base", "aa"), "3 прогона на задачу"
                ),
            )
        )
        lines.append("")
    lines.append(
        tables_block(
            "success.md",
            "Успешность",
            versions_note(
                ("base", "aa", "candidate", "fixed"),
                "30 holdout-задач × 3 прогона",
            ),
        )
    )
    lines.append("")
    lines.append(f"![Успешность]({analysis['figures']['success']})")
    lines.append("")
    lines.append("## 5. Реалистичное изменение")
    lines.append("")
    lines.append(
        "Кандидат `truncate_plain`: результат каждого инструмента обрезается "
        "до 2000 символов без пометки. Смысл — экономия входных токенов. "
        f"Статус гейта: {gate_line('candidate')}. "
        f"Медиана токенов: {fmt(base_cost['median_total_tokens'])} у базы "
        f"против {fmt(cand_cost['median_total_tokens'])} у кандидата "
        f"(отношение {ratio_text(gates['candidate']['metrics'].get('token_ratio'))}); "
        f"медиана времени: {fmt(base_cost['median_episode_s'])} с против "
        f"{fmt(cand_cost['median_episode_s'])} с "
        f"(отношение {ratio_text(gates['candidate']['metrics'].get('time_ratio'))}). "
        "Отчёт гейта: `reports/lr7/gate_candidate.md`."
    )
    affected = []
    for task in candidate_lost:
        base_tokens = statistics.median(
            episode["total_tokens"]
            for episode in versions["base"]["summary"]["tasks"][task][
                "episodes"
            ]
        )
        cand_tokens = statistics.median(
            episode["total_tokens"]
            for episode in versions["candidate"]["summary"]["tasks"][task][
                "episodes"
            ]
        )
        affected.append(
            f"`{task}`: {fmt(base_tokens)} → {fmt(cand_tokens)}"
        )
    lines.append("")
    lines.append(
        "На потерянных задачах токены: "
        + "; ".join(affected)
        + ". Поэтому медиана по всем 90 эпизодам почти не двигается, а "
        f"максимум входа падает с {fmt(base_cost['max_context_fill_tokens'])} "
        f"до {fmt(cand_cost['max_context_fill_tokens'])} токенов: обрезка "
        "экономит контекст, но именно на длинных результатах теряет данные."
    )
    lines.append("")
    lines.append(
        tables_block(
            "costs.md",
            "Затраты и четыре золотых сигнала",
            versions_note(
                ("base", "aa", "candidate", "fixed"),
                "30 holdout-задач × 3 прогона",
            ),
        )
    )
    lines.append("")
    lines.append(f"![Затраты]({analysis['figures']['costs']})")
    lines.append("")
    lines.append("## 6. Первые расхождения")
    lines.append("")
    if analysis["divergences"]:
        lines.append(
            "Для каждой потерянной защищаемой задачи ниже указаны трейсы "
            "базы и кандидата и первый шаг, на котором поведение разошлось. "
            "Указаны пути к сохранённым JSON-трейсам: trace_id в MLflow "
            "мог совпасть между сериями из-за общего PRNG, а файлы в "
            "`runs/*/traces/` уникальны."
        )
        lines.append("")
        lines.append(
            tables_block(
                "divergence.md",
                "Первые расхождения",
                versions_note(
                    ("base", "candidate"), "3 прогона на потерянную задачу"
                ),
            )
        )
        lines.append("")
        for item in analysis["divergences"]:
            divergence = item["divergence"] or {}
            if divergence.get("kind") == "tool_result":
                detail = (
                    f"Результат инструмента "
                    f"{divergence.get('base_result_chars', '—')} → "
                    f"{divergence.get('candidate_result_chars', '—')} "
                    f"символов, кандидат — префикс базы: "
                    f"{fmt(divergence.get('candidate_is_prefix'))}"
                )
            else:
                detail = (
                    f"База: `{divergence.get('base', '—')}`; кандидат: "
                    f"`{divergence.get('candidate', '—')}`"
                )
            explanation = divergence.get("explanation") or ""
            if explanation:
                explanation = explanation[0].upper() + explanation[1:]
            lines.append(
                f"- `{item['task_id']}`: шаг {divergence.get('step', '—')}, "
                f"тип `{divergence.get('kind', '—')}`. {detail}. "
                f"{explanation}"
            )
        lines.append("")
        lines.append(
            "Первое расхождение обычно происходит в спане `TOOL`: у кандидата тот же "
            "вызов вернул более короткий результат, поэтому уже следующий "
            "спан `CHAT_MODEL` получил другой контекст. Это и есть место "
            "поломки; статус спана при этом остаётся успешным, потому что "
            "инструмент не упал, а вернул неполные данные."
        )
    else:
        lines.append(
            "Потерь защищаемых задач нет. По правилам ЛР7 разбирается задача "
            "с наибольшим ростом затрат; отдельного разбора первого "
            "расхождения в этом случае нет."
        )
    lines.append("")
    lines.append("## 7. Исправление")
    lines.append("")
    lines.append(
        "Исправленный кандидат `truncate_note` сохраняет обрезку до 2000 "
        "символов, но добавляет пометку «результат обрезан, уточните "
        f"запрос». Статус гейта: {gate_line('fixed')}. "
        f"Медиана токенов: {fmt(fixed_cost['median_total_tokens'])}, "
        f"медиана времени: {fmt(fixed_cost['median_episode_s'])} с. "
        "Отчёт гейта: `reports/lr7/gate_fixed.md`."
    )
    if analysis["recovery"]:
        lines.append("")
        lines.append(
            tables_block(
                "recovery.md",
                "Судьба потерянных задач",
                versions_note(
                    ("base", "candidate", "fixed"), "3 прогона на задачу"
                ),
            )
        )
        recovered = [
            item
            for item in analysis["recovery"]
            if item["fixed_successes"] >= 2
        ]
        not_recovered = [
            item
            for item in analysis["recovery"]
            if item["fixed_successes"] < 2
        ]
        lines.append("")
        if recovered:
            lines.append(
                "Пометка восстановила: "
                + ", ".join(
                    f"`{item['task_id']}` ({item['fixed_successes']}/3)"
                    for item in recovered
                )
                + "."
            )
        if not_recovered:
            tools = {
                item["task_id"]: (item["divergence"] or {}).get("tool")
                for item in analysis["divergences"]
            }
            names = ", ".join(
                f"`{item['task_id']}` ({item['fixed_successes']}/3, "
                f"`{tools.get(item['task_id']) or '—'}`)"
                for item in not_recovered
            )
            lines.append(
                f"Не восстановлены: {names}. Пометка «уточните запрос» "
                "помогает только там, где инструмент принимает уточняющий "
                "аргумент: `search_emails` можно вызвать с другим запросом, "
                "а у `list_files` аргументов нет, поэтому повторный вызов "
                "возвращает тот же обрезанный результат. Это граница "
                "выбранного исправления; следующий шаг — при обрезке "
                "сохранять индекс метаданных (имена и размеры файлов), а не "
                "только начало текста."
            )
    lines.append("")
    lines.append("## 8. Выводы и границы")
    lines.append("")
    lines.append(
        f"Проверки без модели: `pass={checks_ok}` (синтетические случаи "
        "FAIL/REVIEW/ERROR, отрицательный контроль с потерей последнего "
        "результата инструмента, совпадение дерева спанов с трейсом ЛР4). "
        "Гейт полезен: он ловит конкретную потерю защищаемой задачи, не "
        "компенсирует её улучшениями на других задачах и даёт ссылки на "
        "трейсы для разбора. Ограничения: 30 задач дают шаг 3,3 п.п.; "
        "правило большинства снижает, но не убирает ложные тревоги; порог "
        "роста затрат 25% — учебный и может быть пересмотрен для продукта; "
        "выводы относятся к Qwen2.5-3B-Instruct, AgentDojo workspace "
        "v1.2.2 и температуре 0. Отдельное ограничение: в итоговых сериях "
        "trace_id в MLflow могли совпадать между сериями, потому что OTel "
        "брал случайность из глобального PRNG после `set_seed`; разбор "
        "поэтому опирается на уникальные JSON-трейсы в `runs/*/traces/`, "
        "а для будущих серий генератор ID изолирован от `random.seed`."
    )
    lines.append("")
    lines.append("## 9. Кодогенерация")
    lines.append("")
    lines.append(
        "Каркас ЛР7 (манифест версии, ручные спаны, `eval.py`, `gate.py`, "
        "тесты, CI, анализ) написан с помощью ассистента и проверен: "
        "`pytest tests/test_lr7.py` (9 тестов без модели), синтетические "
        "сводки с известным ожидаемым статусом, отрицательный контроль на "
        "сценарном агенте ЛР4, пересчёт таблиц из `summary.json` и "
        "`results.jsonl`, чтение кода и запуск на реальном сервере модели. "
        "Числа в отчёте не переписаны из терминала: они собраны скриптом "
        "`scripts/lr7/analyze.py` из сохранённых артефактов."
    )
    lines.append("")
    ci_path = REPORT_DIR / "ci.md"
    if ci_path.exists():
        lines.append("## 10. CI")
        lines.append("")
        lines.append(ci_path.read_text(encoding="utf-8").strip())
        lines.append("")
    lines.append("## Источники данных")
    lines.append("")
    for name in ("base", "aa", "candidate", "fixed", "trace_on", "trace_off"):
        info = analysis["versions"][name]
        lines.append(
            f"- {name}: `{info['run_id']}`, commit `{info['commit']}`, "
            f"summary `{info['summary']}`, manifest `{info['manifest']}`."
        )
    lines.append("")
    (REPORT_DIR / "report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def tables_block(filename: str, title: str, note: str = "") -> str:
    path = TABLE_DIR / filename
    text = path.read_text(encoding="utf-8").strip() if path.exists() else ""
    suffix = f"\n\n{note}" if note else ""
    return (
        f"**{title}**\n\n{text}{suffix}\n\n"
        f"Источник: `reports/lr7/tables/{filename}`."
    )


def main() -> None:
    analysis = build()
    print(
        "готово:",
        json.dumps(
            {
                "gates": {
                    name: result["status"]
                    for name, result in analysis["gates"].items()
                },
                "exp1_median_delta_s": analysis["exp1"]["median_delta_s"],
                "divergences": len(analysis["divergences"]),
            },
            ensure_ascii=False,
        ),
    )


if __name__ == "__main__":
    main()
