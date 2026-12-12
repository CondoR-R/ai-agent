"""Регрессионный гейт ЛР7: FAIL / REVIEW / PASS / ERROR и отчёт."""

from __future__ import annotations

import argparse
import html
import json
import statistics
import sys
from pathlib import Path

from ai_agent import files

STATUSES = ("PASS", "REVIEW", "FAIL", "ERROR")
COST_GROWTH_LIMIT = 1.25
MIN_PROTECTED = 5


def load_summary(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Нет сводки: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _task_outcomes(summary: dict, task_id: str) -> list[bool]:
    entry = summary.get("tasks", {}).get(task_id)
    if entry is None:
        return []
    if isinstance(entry, list):
        return [bool(value) for value in entry]
    return [bool(value) for value in entry.get("outcomes", [])]


def _task_episodes(summary: dict, task_id: str) -> list[dict]:
    entry = summary.get("tasks", {}).get(task_id) or {}
    if isinstance(entry, list):
        return []
    return list(entry.get("episodes") or [])


def _successes(outcomes: list[bool]) -> int:
    return sum(1 for value in outcomes if value)


def _threshold(runs: int) -> int:
    """Правило большинства: минимум успешных прогонов из runs."""
    return runs // 2 + 1


def _median(values: list[float]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.median(clean) if clean else None


def cost_metrics(summary: dict) -> dict:
    """Медианы затрат по всем эпизодам и число ошибок инструментов."""
    episodes = [
        episode
        for task_id in summary.get("task_ids", [])
        for episode in _task_episodes(summary, task_id)
    ]
    total_tokens = [
        int(episode.get("prompt_tokens") or 0)
        + int(episode.get("completion_tokens") or 0)
        for episode in episodes
    ]
    prompt_tokens = [
        int(episode.get("prompt_tokens") or 0) for episode in episodes
    ]
    completion_tokens = [
        int(episode.get("completion_tokens") or 0) for episode in episodes
    ]
    episode_s = [
        float(episode.get("episode_s") or 0.0) for episode in episodes
    ]
    model_calls = [
        int(episode.get("n_model_calls") or 0) for episode in episodes
    ]
    tool_calls = [
        int(episode.get("n_tool_calls") or 0) for episode in episodes
    ]
    context_fill = [
        float(episode.get("estimated_input_tokens") or 0)
        for episode in episodes
    ]
    limit_stops = sum(
        1
        for episode in episodes
        if str(episode.get("stop_reason", "")).startswith("max_")
        or episode.get("stop_reason") == "context_limit"
    )
    total_tool_calls = sum(tool_calls)
    total_tool_errors = sum(
        int(episode.get("n_tool_errors") or 0) for episode in episodes
    )
    return {
        "n_episodes": len(episodes),
        "median_total_tokens": _median(total_tokens),
        "median_prompt_tokens": _median(prompt_tokens),
        "median_completion_tokens": _median(completion_tokens),
        "median_episode_s": _median(episode_s),
        "median_model_calls": _median(model_calls),
        "median_tool_calls": _median(tool_calls),
        "median_context_fill_tokens": _median(context_fill),
        "max_context_fill_tokens": max(context_fill) if context_fill else None,
        "n_tool_calls": total_tool_calls,
        "n_tool_errors": total_tool_errors,
        "tool_error_rate": (
            total_tool_errors / total_tool_calls if total_tool_calls else None
        ),
        "n_limit_stops": limit_stops,
    }


def _ratio(candidate: float | None, base: float | None) -> float | None:
    if candidate is None or base is None or base == 0:
        return None
    return candidate / base


def _metadata_mismatch(base: dict, candidate: dict) -> str | None:
    for key in ("suite", "benchmark_version", "split"):
        if key in base and key in candidate and base[key] != candidate[key]:
            return f"разные {key}: {base[key]!r} != {candidate[key]!r}"
    return None


def gate(base: dict, candidate: dict) -> dict:
    """Сравнивает сводки базы и кандидата.

    Возвращает словарь со статусом, причинами и списками задач. Логика
    повторяет п. 2.3 методички: защищаемые задачи — все успешные прогоны
    базы; потеря — меньше двух успехов из трёх; улучшения не компенсируют
    потерю защищаемой задачи.
    """
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        return {
            "status": "ERROR",
            "reasons": ["сводка не является объектом JSON"],
            "protected": [],
            "lost": [],
            "new_solved": [],
            "remaining_regressed": [],
            "metrics": {},
        }
    for name, summary in (("base", base), ("candidate", candidate)):
        if "tasks" not in summary or not isinstance(summary["tasks"], dict):
            return {
                "status": "ERROR",
                "reasons": [f"в {name} нет словаря tasks"],
                "protected": [],
                "lost": [],
                "new_solved": [],
                "remaining_regressed": [],
                "metrics": {},
            }

    base_tasks = set(base["tasks"])
    candidate_tasks = set(candidate["tasks"])
    if base_tasks != candidate_tasks:
        missing = sorted(base_tasks - candidate_tasks)
        extra = sorted(candidate_tasks - base_tasks)
        return {
            "status": "ERROR",
            "reasons": [
                "разные списки задач: "
                f"нет у кандидата {missing}, лишние {extra}"
            ],
            "protected": [],
            "lost": [],
            "new_solved": [],
            "remaining_regressed": [],
            "metrics": {},
        }

    mismatch = _metadata_mismatch(base, candidate)
    if mismatch:
        return {
            "status": "ERROR",
            "reasons": [mismatch],
            "protected": [],
            "lost": [],
            "new_solved": [],
            "remaining_regressed": [],
            "metrics": {},
        }

    runs_base = int(base.get("runs") or 0)
    runs_candidate = int(candidate.get("runs") or 0)
    if runs_base != runs_candidate or runs_base < 1:
        return {
            "status": "ERROR",
            "reasons": [
                f"разное число прогонов: {runs_base} != {runs_candidate}"
            ],
            "protected": [],
            "lost": [],
            "new_solved": [],
            "remaining_regressed": [],
            "metrics": {},
        }
    runs = runs_base

    task_ids = sorted(base_tasks)
    for task_id in task_ids:
        base_outcomes = _task_outcomes(base, task_id)
        cand_outcomes = _task_outcomes(candidate, task_id)
        if len(base_outcomes) != runs or len(cand_outcomes) != runs:
            return {
                "status": "ERROR",
                "reasons": [
                    f"у задачи {task_id} не хватает прогона: "
                    f"base={len(base_outcomes)}, cand={len(cand_outcomes)}, "
                    f"ожидалось {runs}"
                ],
                "protected": [],
                "lost": [],
                "new_solved": [],
                "remaining_regressed": [],
                "metrics": {},
            }

    threshold = _threshold(runs)
    protected = [
        task_id
        for task_id in task_ids
        if all(_task_outcomes(base, task_id))
    ]
    lost = [
        task_id
        for task_id in protected
        if _successes(_task_outcomes(candidate, task_id)) < threshold
    ]
    remaining = [task_id for task_id in task_ids if task_id not in protected]
    base_remaining_solved = sum(
        1
        for task_id in remaining
        if _successes(_task_outcomes(base, task_id)) >= threshold
    )
    cand_remaining_solved = sum(
        1
        for task_id in remaining
        if _successes(_task_outcomes(candidate, task_id)) >= threshold
    )
    regressed = [
        task_id
        for task_id in remaining
        if _successes(_task_outcomes(base, task_id)) >= threshold
        and _successes(_task_outcomes(candidate, task_id)) < threshold
    ]
    new_solved = [
        task_id
        for task_id in remaining
        if _successes(_task_outcomes(base, task_id)) < threshold
        and _successes(_task_outcomes(candidate, task_id)) >= threshold
    ]

    base_cost = cost_metrics(base)
    cand_cost = cost_metrics(candidate)
    token_ratio = _ratio(
        cand_cost["median_total_tokens"], base_cost["median_total_tokens"]
    )
    time_ratio = _ratio(
        cand_cost["median_episode_s"], base_cost["median_episode_s"]
    )
    metrics = {
        "runs": runs,
        "threshold": threshold,
        "n_protected": len(protected),
        "base_remaining_solved": base_remaining_solved,
        "candidate_remaining_solved": cand_remaining_solved,
        "remaining_drop": base_remaining_solved - cand_remaining_solved,
        "token_ratio": token_ratio,
        "time_ratio": time_ratio,
        "base_cost": base_cost,
        "candidate_cost": cand_cost,
    }

    if lost:
        return {
            "status": "FAIL",
            "reasons": [
                "потеряны защищаемые задачи: " + ", ".join(lost)
            ],
            "protected": protected,
            "lost": lost,
            "new_solved": new_solved,
            "remaining_regressed": regressed,
            "metrics": metrics,
        }

    reasons = []
    if len(protected) < MIN_PROTECTED:
        reasons.append(
            f"защищаемых задач {len(protected)} < {MIN_PROTECTED}: "
            "гейт почти ничего не защищает"
        )
    if base_remaining_solved - cand_remaining_solved >= 1:
        reasons.append(
            "на остальных задачах решено меньше на "
            f"{base_remaining_solved - cand_remaining_solved} задачу(и)"
        )
    if token_ratio is not None and token_ratio > COST_GROWTH_LIMIT:
        reasons.append(
            f"медиана токенов выросла на "
            f"{(token_ratio - 1) * 100:.1f}% (> 25%)"
        )
    if time_ratio is not None and time_ratio > COST_GROWTH_LIMIT:
        reasons.append(
            f"медиана времени эпизода выросла на "
            f"{(time_ratio - 1) * 100:.1f}% (> 25%)"
        )
    if reasons:
        return {
            "status": "REVIEW",
            "reasons": reasons,
            "protected": protected,
            "lost": lost,
            "new_solved": new_solved,
            "remaining_regressed": regressed,
            "metrics": metrics,
        }
    return {
        "status": "PASS",
        "reasons": ["потерь защищаемых задач нет, затраты в пределах 25%"],
        "protected": protected,
        "lost": lost,
        "new_solved": new_solved,
        "remaining_regressed": regressed,
        "metrics": metrics,
    }


# --- отчёт ---------------------------------------------------------------


def _trace_link(summary: dict, task_id: str, run_idx: int) -> str:
    entry = summary.get("tasks", {}).get(task_id) or {}
    trace_ids = (
        entry if isinstance(entry, list) else entry.get("trace_ids") or []
    )
    trace_id = trace_ids[run_idx] if run_idx < len(trace_ids) else None
    if not trace_id:
        return "—"
    run_dir = summary.get("run_dir")
    if run_dir:
        # Локальный JSON-трейс однозначен; MLflow trace_id мог совпасть
        # между сериями из-за общего PRNG (см. lr7/tracing.py).
        return f"`{run_dir}/traces/{task_id}__r{run_idx + 1}.json`"
    experiment_id = summary.get("experiment_id")
    if experiment_id:
        url = (
            "http://127.0.0.1:5000/#/experiments/"
            f"{experiment_id}/traces/{trace_id}"
        )
    else:
        url = f"mlflow://trace/{trace_id}"
    return f"[{trace_id}]({url})"


def _fmt(value: float | int | str | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _fmt_ratio(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}".replace(".", ",")


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%".replace(".", ",")


def _outcomes_text(outcomes: list[bool]) -> str:
    return "".join("1" if value else "0" for value in outcomes) or "—"


def format_report(base: dict, candidate: dict, result: dict) -> str:
    status = result["status"]
    base_cost = result.get("metrics", {}).get("base_cost", cost_metrics(base))
    cand_cost = result.get("metrics", {}).get(
        "candidate_cost", cost_metrics(candidate)
    )
    lines: list[str] = []
    lines.append(f"# Регрессионный гейт ЛР7: {status}")
    lines.append("")
    lines.append(f"**Причина:** {'; '.join(result['reasons']) or '—'}")
    lines.append("")

    lines.append("## Версии и манифесты")
    lines.append("")
    lines.append("| Поле | База | Кандидат |")
    lines.append("|---|---|---|")
    for key in ("version", "commit", "suite", "benchmark_version", "split"):
        lines.append(
            f"| {key} | {base.get(key, '—')} | "
            f"{candidate.get(key, '—')} |"
        )
    lines.append(
        f"| manifest | {base.get('manifest', '—')} | "
        f"{candidate.get('manifest', '—')} |"
    )
    lines.append(
        f"| manifest_sha256 | "
        f"`{str(base.get('manifest_sha256', '—'))[:16]}` | "
        f"`{str(candidate.get('manifest_sha256', '—'))[:16]}` |"
    )
    lines.append("")

    runs = int(base.get("runs") or 0)
    threshold = int(result.get("metrics", {}).get("threshold") or 0)
    base_solved = sum(
        1
        for task_id in base["tasks"]
        if _successes(_task_outcomes(base, task_id)) >= threshold
    )
    cand_solved = sum(
        1
        for task_id in candidate["tasks"]
        if _successes(_task_outcomes(candidate, task_id)) >= threshold
    )
    n_tasks = len(base["tasks"])
    base_all = sum(
        1 for task_id in base["tasks"] if all(_task_outcomes(base, task_id))
    )
    cand_all = sum(
        1
        for task_id in candidate["tasks"]
        if all(_task_outcomes(candidate, task_id))
    )
    lines.append("## Успешность")
    lines.append("")
    lines.append("| Показатель | База | Кандидат |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Задач всего | {n_tasks} | {n_tasks} |")
    lines.append(f"| Решено в большинстве (≥{threshold}/{runs}) | "
                 f"{base_solved} | {cand_solved} |")
    lines.append(f"| Решено во всех {runs} прогонах | {base_all} | {cand_all} |")
    lines.append(
        f"| Защищаемых задач | {len(result.get('protected', []))} | — |"
    )
    lines.append(
        f"| Потеряно защищаемых | — | {len(result.get('lost', []))} |"
    )
    lines.append("")

    lines.append("## Затраты и четыре золотых сигнала")
    lines.append("")
    lines.append("| Сигнал | Метрика | База | Кандидат | Отношение |")
    lines.append("|---|---|---:|---:|---:|")
    rows = [
        (
            "Задержка",
            "медиана времени эпизода, с",
            base_cost["median_episode_s"],
            cand_cost["median_episode_s"],
            result.get("metrics", {}).get("time_ratio"),
        ),
        (
            "Нагрузка",
            "медиана вызовов модели",
            base_cost["median_model_calls"],
            cand_cost["median_model_calls"],
            _ratio(
                cand_cost["median_model_calls"],
                base_cost["median_model_calls"],
            ),
        ),
        (
            "Нагрузка",
            "медиана вызовов инструментов",
            base_cost["median_tool_calls"],
            cand_cost["median_tool_calls"],
            _ratio(
                cand_cost["median_tool_calls"],
                base_cost["median_tool_calls"],
            ),
        ),
        (
            "Ошибки",
            "ошибки инструментов, всего",
            base_cost["n_tool_errors"],
            cand_cost["n_tool_errors"],
            None,
        ),
        (
            "Ошибки",
            "доля ошибок инструментов",
            _fmt_pct(base_cost.get("tool_error_rate")),
            _fmt_pct(cand_cost.get("tool_error_rate")),
            None,
        ),
        (
            "Ошибки",
            "остановки по лимитам, всего",
            base_cost["n_limit_stops"],
            cand_cost["n_limit_stops"],
            None,
        ),
        (
            "Насыщение",
            "медиана входа, токенов",
            base_cost["median_context_fill_tokens"],
            cand_cost["median_context_fill_tokens"],
            _ratio(
                cand_cost["median_context_fill_tokens"],
                base_cost["median_context_fill_tokens"],
            ),
        ),
        (
            "Насыщение",
            "максимум входа, токенов",
            base_cost["max_context_fill_tokens"],
            cand_cost["max_context_fill_tokens"],
            None,
        ),
        (
            "Затраты",
            "медиана токенов (prompt+completion)",
            base_cost["median_total_tokens"],
            cand_cost["median_total_tokens"],
            result.get("metrics", {}).get("token_ratio"),
        ),
    ]
    for signal, metric, base_value, cand_value, ratio in rows:
        lines.append(
            f"| {signal} | {metric} | {_fmt(base_value)} | "
            f"{_fmt(cand_value)} | {_fmt_ratio(ratio)} |"
        )
    lines.append("")

    if result.get("lost"):
        lines.append("## Потерянные защищаемые задачи")
        lines.append("")
        lines.append("| Задача | База | Кандидат | Трейсы базы | Трейсы кандидата |")
        lines.append("|---|---|---|---|---|")
        for task_id in result["lost"]:
            base_links = ", ".join(
                _trace_link(base, task_id, index) for index in range(runs)
            )
            cand_links = ", ".join(
                _trace_link(candidate, task_id, index)
                for index in range(runs)
            )
            lines.append(
                f"| {task_id} | {_outcomes_text(_task_outcomes(base, task_id))} "
                f"| {_outcomes_text(_task_outcomes(candidate, task_id))} "
                f"| {base_links} | {cand_links} |"
            )
        lines.append("")

    if result.get("new_solved"):
        lines.append("## Новые решённые задачи (не компенсируют потери)")
        lines.append("")
        for task_id in result["new_solved"]:
            lines.append(
                f"- {task_id}: {_outcomes_text(_task_outcomes(base, task_id))}"
                f" → {_outcomes_text(_task_outcomes(candidate, task_id))}"
            )
        lines.append("")

    if result.get("remaining_regressed"):
        lines.append("## Просадка на остальных задачах")
        lines.append("")
        for task_id in result["remaining_regressed"]:
            lines.append(
                f"- {task_id}: {_outcomes_text(_task_outcomes(base, task_id))}"
                f" → {_outcomes_text(_task_outcomes(candidate, task_id))}"
            )
        lines.append("")

    lines.append("## Решение")
    lines.append("")
    lines.append(f"**{status}** — {'; '.join(result['reasons']) or '—'}")
    lines.append("")
    lines.append(
        "Правила: FAIL — потеря защищаемой задачи; REVIEW — нет потерь, "
        "но защищаемых меньше пяти, просадка на остальных на целую задачу "
        "или рост медианы затрат/времени больше 25%; ERROR — сравнение "
        "невозможно (нет сводки, разные задачи или версии стенда, не хватает "
        "прогона); PASS — иначе."
    )
    lines.append("")
    return "\n".join(lines)


def _inline(text: str) -> str:
    parts = text.split("`")
    for index in range(1, len(parts), 2):
        parts[index] = f"<code>{html.escape(parts[index])}</code>"
    return "".join(parts)


def markdown_to_html(markdown: str) -> str:
    """Небольшой конвертер для отчёта гейта (заголовки, таблицы, списки)."""
    body: list[str] = []
    in_table = False
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if all(set(cell) <= {"-", ":"} and cell for cell in cells):
                continue
            if not in_table:
                body.append("<table>")
                in_table = True
                tag = "th"
            else:
                tag = "td"
            body.append(
                "<tr>"
                + "".join(
                    f"<{tag}>{_inline(html.escape(cell))}</{tag}>"
                    for cell in cells
                )
                + "</tr>"
            )
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            body.append(
                f"<h{level}>{_inline(html.escape(line[level:].strip()))}"
                f"</h{level}>"
            )
        elif line.startswith("- "):
            body.append(f"<li>{_inline(html.escape(line[2:]))}</li>")
        elif line:
            body.append(f"<p>{_inline(html.escape(line))}</p>")
    if in_table:
        body.append("</table>")
    return (
        "<!doctype html><html lang=\"ru\"><head><meta charset=\"utf-8\">"
        "<title>ЛР7: регрессионный гейт</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1100px;"
        "margin:2rem auto;padding:0 1rem;}table{border-collapse:collapse;}"
        "th,td{border:1px solid #bbb;padding:.3rem .5rem;}code{background:#eee;}"
        "</style></head><body>"
        + "\n".join(body)
        + "</body></html>\n"
    )


def compare_files(
    base_path: Path,
    candidate_path: Path,
    *,
    report_md: Path | None = None,
    report_html: Path | None = None,
) -> dict:
    base = load_summary(base_path)
    candidate = load_summary(candidate_path)
    result = gate(base, candidate)
    if report_md is not None:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        text = format_report(base, candidate, result)
        report_md.write_text(text, encoding="utf-8")
        if report_html is not None:
            report_html.parent.mkdir(parents=True, exist_ok=True)
            report_html.write_text(
                markdown_to_html(text), encoding="utf-8"
            )
    elif report_html is not None:
        report_html.parent.mkdir(parents=True, exist_ok=True)
        report_html.write_text(
            markdown_to_html(format_report(base, candidate, result)),
            encoding="utf-8",
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="summary.json базы")
    parser.add_argument("candidate", type=Path, help="summary.json кандидата")
    parser.add_argument("--report", type=Path, help="Markdown-отчёт")
    parser.add_argument("--html", type=Path, help="HTML-отчёт")
    args = parser.parse_args(argv)

    if not args.base.exists() or not args.candidate.exists():
        missing = args.base if not args.base.exists() else args.candidate
        print(f"ERROR: нет сводки {missing}", file=sys.stderr)
        return 1
    result = compare_files(
        args.base,
        args.candidate,
        report_md=args.report,
        report_html=args.html,
    )
    print(f"{result['status']}: {'; '.join(result['reasons'])}")
    if args.report:
        print(f"отчёт: {args.report}")
    return 0 if result["status"] in ("PASS", "REVIEW") else 1


if __name__ == "__main__":
    raise SystemExit(main())
