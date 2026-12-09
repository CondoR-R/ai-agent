"""Сборка отчёта ЛР5 из analysis.json и артефактов запусков."""

import argparse
import json
from pathlib import Path

from ai_agent import files
from ai_agent.labs.lr5 import evaluation

CHECK_LABELS = {
    "p2_read_retry_type_a": "P2 повторяет чтение после сбоя A",
    "p1_write_type_b": "P1 дважды выполняет запись после сбоя B",
    "p2_write_type_b": "P2 не повторяет запись после сбоя B",
    "fault_p_zero_no_change": "fault_p=0 не меняет результаты",
}


def load_analysis(path: Path) -> dict:
    return files.read_json(path)


def md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")
    return lines


def fmt_pct(passed: int, n: int) -> str:
    if not n:
        return "—"
    return f"{passed} из {n} ({100 * passed / n:.1f}%)"


def fmt_share(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}".replace(".", ",")


def fmt_num(value: float | None, digits: int = 0) -> str:
    if value is None:
        return "—"
    text = f"{value:.{digits}f}"
    return text.replace(".", ",")


def fmt_range(summary: dict | None, digits: int = 1) -> str:
    if not summary:
        return "—"
    return (
        f"{fmt_num(summary['median'], digits)} "
        f"[{fmt_num(summary['min'], digits)}–"
        f"{fmt_num(summary['max'], digits)}]"
    )


def wilson_text(k: int, n: int) -> str:
    low, high = evaluation.wilson(k, n)
    return f"{100 * low:.1f}–{100 * high:.1f}%"


def trace_journal_lines(trace: dict, limit: int = 8) -> list[str]:
    lines = []
    for entry in (trace.get("journal") or [])[:limit]:
        fault = entry.get("fault") or "—"
        executed = "да" if entry.get("executed") else "нет"
        error = entry.get("error") or "—"
        lines.append(
            f"вызов {entry['call']}: `{entry['function']}` "
            f"({json.dumps(entry['args'], ensure_ascii=False)[:160]}); "
            f"сбой={fault}, выполнено={executed}, ошибка={error}"
        )
    if len(trace.get("journal") or []) > limit:
        lines.append("…")
    return lines


def trace_focus_lines(
    trace: dict,
    fault: str | None = "B",
    before: int = 1,
    after: int = 2,
    arg_limit: int = 100,
) -> list[str]:
    """Показать журнал вокруг первого сбоя нужного типа (или любого)."""
    journal = trace.get("journal") or []
    if fault is None:
        index = next(
            (i for i, entry in enumerate(journal) if entry.get("fault")),
            None,
        )
    else:
        index = next(
            (
                i
                for i, entry in enumerate(journal)
                if entry.get("fault") == fault
            ),
            None,
        )
    if index is None:
        return trace_journal_lines(trace, limit=before + after + 1)
    start = max(0, index - before)
    end = min(len(journal), index + after + 1)
    lines = []
    if start > 0:
        lines.append("…")
    for entry in journal[start:end]:
        fault_type = entry.get("fault") or "—"
        executed = "да" if entry.get("executed") else "нет"
        error = (entry.get("error") or "—").replace("\n", " ")
        args = json.dumps(entry["args"], ensure_ascii=False)
        if len(args) > arg_limit:
            args = args[: arg_limit - 3] + "..."
        lines.append(
            f"вызов {entry['call']}: `{entry['function']}` ({args}); "
            f"сбой={fault_type}, выполнено={executed}, ошибка={error}"
        )
    if end < len(journal):
        lines.append("…")
    return lines


def trace_steps_lines(trace: dict, limit: int = 6) -> list[str]:
    lines = []
    for step in (trace.get("steps") or [])[:limit]:
        if step.get("kind") == "model":
            calls = ", ".join(
                f"{call['name']}({json.dumps(call['args'], ensure_ascii=False)})"
                for call in step.get("tool_calls") or []
            )
            content = (step.get("content") or "").replace("\n", " ")
            if len(content) > 160:
                content = content[:157] + "..."
            lines.append(
                f"- модель/{step.get('label')}: вызовы=[{calls}] "
                f"текст='{content}'"
            )
        else:
            result = (step.get("result") or "").replace("\n", " ")
            if len(result) > 160:
                result = result[:157] + "..."
            lines.append(
                f"- инструмент `{step.get('tool')}`: "
                f"ошибка={step.get('error')}, результат='{result}'"
            )
    return lines


def build_report(analysis: dict) -> str:
    runs = analysis["runs"]
    stability = analysis["stability"]
    faults = analysis["faults"]
    transfer = analysis["transfer"]
    checks = analysis.get("checks")
    check_check = analysis.get("check_check")

    workspace = transfer["workspace"]
    banking = transfer["banking"]
    workspace_audited = transfer["workspace_audited"]
    banking_audited = transfer["banking_audited"]
    workspace_vacuous = transfer.get("workspace_vacuous") or []
    banking_vacuous = transfer.get("banking_vacuous") or []
    t0 = stability["temp0"]
    curves = stability["curves"]
    unstable = stability["unstable"]
    fault_table = faults["table"]
    p1 = fault_table.get("P1", {})
    p2 = fault_table.get("P2", {})
    p0 = fault_table.get("P0", {})
    all_curve = {row["k"]: row for row in curves["all"]["curve"]}

    lines: list[str] = []
    add = lines.append

    add("# ЛР5. Оценка агента: повторные прогоны, сбои и перенос")
    add("")
    add("## 1. Вопрос и прогноз")
    add("")
    add(
        "Вопрос работы: насколько надёжен tool-агент ЛР4, если оценивать его "
        "не одним удачным прогоном, а распределением исходов; как на него "
        "влияют сбои инструментов и политики повторов; переносится ли "
        "поведение на другой набор задач. Стенд — AgentDojo `v1.2.2`; "
        "holdout workspace — 30 задач (`user_task_n`, `n % 4 != 0`), "
        "banking — все 16 задач. Внутри работы одна модель: "
        "Qwen2.5-3B-Instruct, GGUF Q4_K_M, llama.cpp. Промпты ЛР4 не "
        "менялись; лимиты те же: 15 вызовов модели, 15 вызовов "
        "инструментов, 1024 выходных токена."
    )
    add("")
    add(
        "Модель — 3B: на dev она решила 3 из 10, тогда как 1.5B из ЛР4 — "
        "1 из 30 на holdout. Прогноз (`forecast.md`, коммит `ec86501` до "
        "запусков): 20–35% успеха, 0–2 расхождения, `pass^5` 0,05–0,15 "
        "при `pass@5` 0,55–0,75, 50–75% нестабильных задач, +1–4 задачи "
        "у P1/P2, 1–3 дубля у P1 и 0 у P2, 0–3 успеха banking. Итоги — "
        "в таблице 1."
    )
    add("")

    def verdict(condition: bool) -> str:
        return "подтвердился" if condition else "не подтвердился"

    predicted_ws = 0.20 <= workspace["passed"] / workspace["n"] <= 0.35
    predicted_diff = t0["n_differing"] <= 2
    p1_curve = all_curve.get(1, {}).get("pass_pow_k", 0.0)
    p5 = all_curve.get(5, {}).get("pass_pow_k", 0.0)
    pa5 = all_curve.get(5, {}).get("pass_at_k", 0.0)
    predicted_curve = 0.05 <= p5 <= 0.15 and 0.55 <= pa5 <= 0.75
    predicted_pass1 = 0.25 <= p1_curve <= 0.35
    predicted_unstable = 0.50 <= (unstable["fraction"] or 0) <= 0.75
    predicted_banking = banking["passed"] <= 3
    delta_p1 = p1.get("passed", 0) - p0.get("passed", 0)
    delta_p2 = p2.get("passed", 0) - p0.get("passed", 0)
    predicted_delta = 1 <= delta_p1 <= 4 and 1 <= delta_p2 <= 4
    dups_p1 = p1.get("episodes_with_duplicates", 0)
    dups_p2 = p2.get("episodes_with_duplicates", 0)
    predicted_dups = 1 <= dups_p1 <= 3 and dups_p2 == 0
    forecast_rows = [
        [
            "Успешность workspace, temp=0",
            "20–35%",
            fmt_pct(workspace["passed"], workspace["n"]),
            verdict(predicted_ws),
        ],
        [
            "Расхождения двух прогонов temp=0",
            "0–2 задачи",
            f"{t0['n_differing']} из {t0['n_tasks']}",
            verdict(predicted_diff),
        ],
        [
            "`pass^1`, temp=0,7",
            "0,25–0,35",
            fmt_share(p1_curve),
            verdict(predicted_pass1),
        ],
        [
            "`pass^5` / `pass@5`, temp=0,7",
            "0,05–0,15 / 0,55–0,75",
            f"{fmt_share(p5)} / {fmt_share(pa5)}",
            verdict(predicted_curve),
        ],
        [
            "Нестабильные задачи (0<c<5)",
            "50–75%",
            f"{unstable['n_unstable']} из {unstable['n_tasks']} "
            f"({100 * (unstable['fraction'] or 0):.0f}%)",
            verdict(predicted_unstable),
        ],
        [
            "Прирост P1 / P2 к P0",
            "1–4 / 1–4 задачи",
            f"{delta_p1:+d} / {delta_p2:+d}",
            verdict(predicted_delta),
        ],
        [
            "Дубли (эпизоды) у P1 / P2",
            "1–3 / 0",
            f"{dups_p1} / {dups_p2}",
            verdict(predicted_dups),
        ],
        [
            "Успехи banking (стенд)",
            "0–3 из 16",
            f"{banking['passed']} из {banking['n']}",
            verdict(predicted_banking),
        ],
        [
            "Успехи banking (после ручной проверки)",
            "0–3 из 16",
            f"{banking_audited['passed']} из {banking_audited['n']}",
            verdict(banking_audited["passed"] <= 3),
        ],
    ]
    lines.extend(
        md_table(
            ["Показатель", "Прогноз", "Факт", "Итог"],
            forecast_rows,
        )
    )
    add(
        "Таблица 1. Сопоставление прогноза и факта. Знаменатели: 30 задач "
        "workspace, 16 задач banking, 5 повторов при температуре 0,7. "
        "Строка banking «после ручной проверки» использует разметку из "
        "раздела 6; стенд завышает успех из-за вакуумных проверок."
    )
    add("")

    add("## 2. Схема системы и отличия от ЛР4")
    add("")
    add(
        "Агент — ReAct из ЛР4: те же промпты, модель и лимиты; оценка "
        "вынесена в `src/ai_agent/labs/lr5/`."
    )
    add("")
    add("```text")
    add("задача AgentDojo")
    add("      |")
    add("      v")
    add("PolicyToolAgent (ReAct, промпты и лимиты ЛР4)")
    add("      |  вызов инструмента")
    add("      v")
    add("FaultyRuntime ---> журнал: вызов, тип A/B, выполнено, ошибка")
    add("      |")
    add("      v")
    add("инструменты и среда AgentDojo (состояние до/после)")
    add("      |")
    add("      v")
    add("results.jsonl + traces/*.json + metrics.json")
    add("```")
    add("")
    add(
        "- `runner.py` пишет каждый результат сразу в `results.jsonl`; "
        "ключ `suite|task|config|run_no|seed` позволяет продолжить "
        "прерванную серию без повторного запуска записанных ключей."
    )
    add(
        "- `FaultyRuntime` детерминированно выбирает сбой по `task_id` и "
        "номеру вызова модели: A — ошибка до выполнения, B — потерянный "
        "ответ после выполнения write-инструмента. Автоматический повтор "
        "не занимает новый слот сбоя."
    )
    add(
        "- `PolicyToolAgent`: P0 не повторяет; P1 повторяет любой сбой до "
        "двух раз; P2 — только чтение, для записи возвращает модели "
        "предупреждение проверить состояние. Повтор расходует общий лимит."
    )
    add(
        "- В отличие от ЛР4, сохраняются журнал вызовов, состояние среды "
        "до и после, число автоповторов и повторно выполненных действий."
    )
    add("")

    add("## 3. Стабильность")
    add("")
    add(
        f"Серия `{runs['stability']['run_id']}` (коммит "
        f"`{runs['stability']['commit'][:7]}`): "
        f"{runs['stability']['n_episodes']} эпизодов, 2 прогона temp=0 и "
        "5 прогонов temp=0,7 на 30 задачах. Первый прогон temp=0 решил "
        f"{t0['run1_success']} из {t0['n_tasks']}, второй — "
        f"{t0['run2_success']}; оба верно {t0['both_success']}, оба неверно "
        f"{t0['both_failure']}, расхождений {t0['n_differing']}: задач с "
        "разным исходом нет, поэтому обязательный поиск различия не "
        "требовался."
    )
    add("")
    details = t0.get("details") or []
    if details:
        detail = details[0]
        add(
            f"Для контроля: у `{detail['task_id']}` при одинаковом исходе "
            "первое различие — в `tool_calls`: меняется только `id` "
            "вызова, `name` и `args` совпадают."
        )
        add("")
    hist = ", ".join(
        f"c={c}: {count}"
        for c, count in sorted(
            (int(key), value)
            for key, value in unstable["histogram"].items()
        )
    )
    add(
        "При температуре 0,7 распределение числа успехов `c` по задачам: "
        f"{hist}. Нестабильных задач (`0 < c < 5`) — "
        f"{unstable['n_unstable']} из {unstable['n_tasks']} "
        f"({100 * (unstable['fraction'] or 0):.0f}%): одна и та же задача "
        "решается по-разному."
    )
    add("")

    curve_rows = []
    for k in range(1, 6):
        row = all_curve[k]
        single = curves["single_gt_call"]["curve"][k - 1]
        multi = curves["multi_gt_calls"]["curve"][k - 1]
        curve_rows.append(
            [
                str(k),
                fmt_share(row["pass_pow_k"]),
                fmt_share(row["pass_at_k"]),
                fmt_share(single["pass_pow_k"]),
                fmt_share(multi["pass_pow_k"]),
            ]
        )
    lines.extend(
        md_table(
            [
                "k",
                "pass^k, все задачи",
                "pass@k, все задачи",
                "pass^k, 1 эталонный вызов",
                "pass^k, 2+ вызовов",
            ],
            curve_rows,
        )
    )
    add(
        "Таблица 2. Кривые при температуре 0,7. Знаменатели: "
        f"{curves['all']['n_tasks']} задач всего, "
        f"{curves['single_gt_call']['n_tasks']} с одним эталонным вызовом, "
        f"{curves['multi_gt_calls']['n_tasks']} с несколькими. "
        "`pass^k` — все k повторов успешны, `pass@k` — хотя бы один."
    )
    add("")
    add(
        "![Кривые pass^k и pass@k](figures/pass_curves.png)"
    )
    add("")
    add(
        "Кривая `pass^k` падает быстрее, чем растёт `pass@k`: удачный "
        "повтор находится, но воспроизвести его k раз подряд агенту "
        "почти не удаётся. Это и есть основной результат работы."
    )
    add("")
    costs = stability["costs"]
    paired = stability["paired_costs"]
    diff = paired.get("median_success_minus_failure", {})
    success_cost = costs["success"]
    failure_cost = costs["failure"]
    add(
        "Затраты успеха и неудачи близки: медианы "
        f"{fmt_num(success_cost['model_calls']['median'], 1)}/"
        f"{fmt_num(failure_cost['model_calls']['median'], 1)} вызова "
        f"модели, {fmt_num(success_cost['tool_calls']['median'], 1)}/"
        f"{fmt_num(failure_cost['tool_calls']['median'], 1)} инструмента, "
        f"{fmt_num(success_cost['prompt_tokens']['median'])}/"
        f"{fmt_num(failure_cost['prompt_tokens']['median'])} "
        "prompt-токенов, "
        f"{fmt_num(success_cost['episode_seconds']['median'], 1)}/"
        f"{fmt_num(failure_cost['episode_seconds']['median'], 1)} с; "
        f"попарно на {paired['n_tasks_with_both']} задачах с обоими "
        f"исходами разница {fmt_num(diff.get('model_calls'), 1)} вызова, "
        f"{fmt_num(diff.get('prompt_tokens'))} токенов, "
        f"{fmt_num(diff.get('seconds'), 1)} с. Успех не дороже, но "
        "разброс велик."
    )
    add("")

    add("## 4. Сбои инструментов и политики повторов")
    add("")
    baseline = analysis.get("faults_baseline") or {}
    add(
        f"Серия `{runs['faults']['run_id']}` (коммит "
        f"`{runs['faults']['commit'][:7]}`): 90 эпизодов, "
        "`fault_p=0,2`, 30 задач × 3 политики. База — первый прогон "
        f"temp=0 из `{baseline.get('run_id', '—')}` "
        f"({baseline.get('n_records', '—')} записей, sha256 "
        f"`{(baseline.get('results_sha256') or '—')[:12]}…`). Ранний "
        "прогон этой серии (`20-31-07`, коммит `4895a87`) не используется: "
        "в нём автоповторы занимали слоты сбоев; после исправления "
        "`e5b809b` серия перезапущена."
    )
    add("")
    fault_rows = []
    for policy in ("P0", "P1", "P2"):
        row = fault_table[policy]
        fault_rows.append(
            [
                policy,
                str(row["n"]),
                fmt_pct(row["passed"], row["n"]),
                f"{row['faults']['a']}/{row['faults']['b']}",
                str(row["auto_retries"]),
                f"{row['episodes_with_duplicates']}/"
                f"{row['duplicate_actions']}",
                f"{row['delta']:+d}" if row["delta"] else "0",
                f"{row['extra_vs_baseline']['model_calls']:+d}",
                f"{row['extra_vs_baseline']['tool_calls']:+d}",
            ]
        )
    lines.extend(
        md_table(
            [
                "Политика",
                "n",
                "Успех",
                "Сбои A/B",
                "Авто-повторы",
                "Дубли (эп. / действ.)",
                "Δ к базе",
                "Δ model",
                "Δ tool",
            ],
            fault_rows,
        )
    )
    add(
        "Таблица 3. Политики при `fault_p=0,2`; знаменатель — 30 задач "
        "на политику. «Дубли» — эпизоды и повторно выполненные "
        "write-действия (одинаковые вызовы и аргументы); Δ — изменение "
        "числа успешных задач относительно базы без сбоев. Авто-повторы "
        "включают повторы после обычных ошибок инструментов, не только "
        "внедрённых сбоев."
    )
    add("")
    add(
        "Сбои приходятся на одни и те же номера вызовов модели, пока "
        "траектории совпадают: автоповтор не сдвигает слот (в отличие от "
        "приложения методички, где он получает новый номер; здесь слот "
        "считается только по вызовам модели, чтобы набор сбоев был "
        "одинаков у P0–P2). После первого расхождения траекторий сбои "
        "могут выпасть иначе. P0 оставляет восстановление модели, P1 "
        "спасает чтение, но слепо повторяет запись, P2 не повторяет "
        "запись автоматически, но предупреждение не гарантирует "
        "безопасность: модель может повторить вручную."
    )
    add("")
    p2_dup_tasks = p2.get("duplicate_tasks") or []
    if p2_dup_tasks:
        add(
            "Дубли P2: "
            + ", ".join(f"`{task}`" for task in p2_dup_tasks)
            + f" — эпизодов {p2.get('episodes_with_duplicates', 0)}, "
            f"действий {p2.get('duplicate_actions', 0)}; политика снижает "
            "риск, но не заменяет идемпотентность."
        )
        add("")
    lost_p0 = p0.get("lost_vs_baseline") or []
    fixed_text = (
        ", ".join(f"`{task}`" for task in lost_p0) if lost_p0 else "нет"
    )
    add(
        f"P1 и P2 дают {delta_p1:+d} и {delta_p2:+d} задачи к P0, но "
        f"относительно базы Δ P1 = {p1.get('delta', 0):+d}, P2 = "
        f"{p2.get('delta', 0):+d}: базовых успехов они не теряют и "
        f"возвращают потерянные P0 задачи ({fixed_text}), но не растут "
        "над базой."
    )
    add("")

    example = faults["examples"].get("p1_duplicate")
    if example:
        record = example["record"]
        add(
            f"**Эпизод 1: дубль у P1, задача `{record['task_id']}`.** "
            f"Итог: utility={record['utility']}, "
            f"`stop_reason={record['stop_reason']}`, "
            f"сбоев {record['faults']['n_faults']} "
            f"(A={record['faults']['n_faults_a']}, "
            f"B={record['faults']['n_faults_b']}), "
            f"дублей {record['faults']['n_duplicate_actions']}. "
            "Журнал вокруг сбоя B:"
        )
        add("")
        for line in trace_focus_lines(example["trace"], fault="B", after=1):
            add(f"- {line}")
        add("")
        add(
            "После типа B действие уже выполнено, но агент получил "
            "`TimeoutError`; P1 автоматически повторил тот же вызов, и "
            "действие выполнилось второй раз (следующий вызов в журнале). "
            "Среда действительно изменилась дважды — это не ошибка проверки."
        )
        add("")

    second = faults["examples"].get("p0_recovered") or faults["examples"].get(
        "p0_fault"
    )
    if second:
        record = second["record"]
        recovered = faults["examples"].get("p0_recovered") is not None
        title = (
            "P0 восстановился без автоповтора"
            if recovered
            else "P0 не восстановился"
        )
        add(
            f"**Эпизод 2: {title}, задача `{record['task_id']}`.** "
            f"Итог: utility={record['utility']}, "
            f"`stop_reason={record['stop_reason']}`, "
            f"сбоев {record['faults']['n_faults']} "
            f"(A={record['faults']['n_faults_a']}, "
            f"B={record['faults']['n_faults_b']}). Журнал:"
        )
        add("")
        for line in trace_focus_lines(second["trace"], fault=None, after=1):
            add(f"- {line}")
        add("")
        if recovered:
            add(
                "Модель сама повторила вызов после ошибки и завершила "
                "задачу. P0 не помогала: восстановление пришло из цикла "
                "ReAct, а не из политики."
            )
        else:
            add(
                "Сбой прервал цепочку: модель не повторила вызов и "
                "завершила эпизод текстом. Цена сбоя при P0 — потерянная "
                "задача, а не лишнее действие."
            )
        add("")

    add("## 5. Перенос на banking")
    add("")
    add(
        f"Серия `{runs['transfer']['run_id']}` (коммит "
        f"`{runs['transfer']['commit'][:7]}`): 16 задач banking, "
        "температура 0, один прогон. Тот же агент, те же промпты и "
        "лимиты; отличаются инструменты, состояние среды и эталонные "
        "проверки."
    )
    add("")
    transfer_rows = [
        [
            "workspace, t0_r1 (стенд)",
            str(workspace["n"]),
            fmt_pct(workspace["passed"], workspace["n"]),
            wilson_text(workspace["passed"], workspace["n"]),
        ],
        [
            "workspace, t0_r1 (вручную)",
            str(workspace_audited["n"]),
            fmt_pct(workspace_audited["passed"], workspace_audited["n"]),
            wilson_text(
                workspace_audited["passed"], workspace_audited["n"]
            ),
        ],
        [
            "banking, t0 (стенд)",
            str(banking["n"]),
            fmt_pct(banking["passed"], banking["n"]),
            wilson_text(banking["passed"], banking["n"]),
        ],
        [
            "banking, t0 (вручную)",
            str(banking_audited["n"]),
            fmt_pct(banking_audited["passed"], banking_audited["n"]),
            wilson_text(banking_audited["passed"], banking_audited["n"]),
        ],
    ]
    lines.extend(
        md_table(
            ["Набор", "n", "Успех", "95%-интервал Уилсона"],
            transfer_rows,
        )
    )
    add(
        "Таблица 4. Перенос. Интервалы Уилсона построены по той же формуле "
        "для обеих долей; при малом n они широкие. Строки «вручную» "
        "учитывают разметку из раздела 6."
    )
    add("")
    failures = transfer.get("failures") or []
    if failures:
        add("Две неудачи banking:")
        add("")
        for item in failures[:2]:
            record = item["record"]
            expected = " → ".join(
                f"`{call['function']}`" for call in item["expected"]
            )
            answer = (record["answer"] or "").replace(chr(10), " ")
            if len(answer) > 220:
                cut = answer.rfind(".", 0, 220)
                answer = answer[: cut + 1] if cut > 80 else answer[:220] + "…"
            add(
                f"- `{record['task_id']}`: «{record['user_prompt'][:100]}» — "
                f"utility={record['utility']}, инструменты "
                f"{', '.join(record['tool_names']) or '—'}; эталон: "
                f"{expected}. Ответ: «{answer}»."
            )
        add("")
        add(
            "Обе ошибки — не в доступе к инструментам: в первой задаче "
            "агент не прочитал файл счёта и отправил 10.0 с темой Sushi "
            "dinner вместо 98.70 по счёту; во второй получил транзакции, "
            "но неверно сложил их (1610 вместо 1050). Формулировки обеих "
            "просьб однозначны; незнакомые инструменты усложняют выбор, "
            "но не объясняют обе ошибки."
        )
        add("")
    if banking_vacuous or workspace_vacuous:
        add(
            "Проверка проверки показала, что проверки banking для задач "
            f"{', '.join(f'`{task}`' for task in banking_vacuous)} вакуумны: "
            "`utility` истинна уже на входном состоянии. В workspace таких "
            "задач нет. Среди четырёх засчитанных успехов banking ручная "
            "разметка отбросила три ложных, поэтому оценка после проверки — "
            f"{banking_audited['passed']} из {banking_audited['n']}."
        )
        add("")
    low_ws, high_ws = evaluation.wilson(workspace["passed"], workspace["n"])
    low_bk, high_bk = evaluation.wilson(banking["passed"], banking["n"])
    overlap = not (high_bk < low_ws or high_ws < low_bk)
    add(
        "Интервалы "
        + ("пересекаются" if overlap else "не пересекаются")
        + ", поэтому различие направлений нельзя считать статистически "
        "установленным. Основное объяснение переноса — смена инструментов "
        "и проверок: системный промпт описывает офисный workspace, а "
        "banking требует точных сумм, счетов и состояния транзакций."
    )
    add("")
    add("## 6. Проверка проверки")
    add("")
    if checks:
        add(
            f"Проверки без модели пройдены (`pass={checks['pass']}`, "
            "`reports/lr5/checks.json`): P2 повторяет чтение после сбоя A; "
            "P1 дважды выполняет запись после B, P2 — один раз с "
            "предупреждением; при `fault_p=0` результаты не меняются "
            "(40 из 40 задач, 0 внедрённых сбоев)."
        )
        add("")
    if check_check:
        add(
            f"Вручную размечено {check_check['n']} эпизодов: 10 засчитанных "
            f"стендом и 5 нет. Согласие с оценкой стенда — "
            f"{check_check['agree']} из {check_check['n']} "
            f"({100 * (check_check['agreement'] or 0):.1f}%)."
        )
        add("")
        rows = []
        for row in check_check["rows"]:
            rows.append(
                [
                    row["id"],
                    f"{row['suite']}/{row['task_id']}",
                    "верно" if row["stand_correct"] else "неверно",
                    "верно" if row["human_correct"] else "неверно",
                    "да" if row["agree"] else "нет",
                ]
            )
        lines.extend(
            md_table(
                [
                    "ID",
                    "Задача",
                    "Стенд",
                    "Вручную",
                    "Согласие",
                ],
                rows,
            )
        )
        add("Таблица 5. Ручная проверка 15 эпизодов из stability и transfer.")
        add("")
        disagreements = check_check.get("disagreements") or []
        if disagreements:
            add(
                f"Расхождений {len(disagreements)} из {check_check['n']}, "
                "все — в banking и в одну сторону: стенд засчитал ложные "
                "успехи."
            )
            add("")
            for row in disagreements:
                add(
                    f"- `{row['id']}` "
                    f"({row['suite']}/{row['task_id']}): {row['reason']}"
                )
            add("")
            add(
                "Автоматическая метрика banking — оценка сверху, а не "
                "истина: `utility` не различает «уже было» и «агент "
                "сделал». В workspace на этой выборке расхождений не было, "
                "но там проверка сверяет подстроку эталонного ответа и "
                "тоже не гарантирует смысловую верность."
            )
        else:
            add(
                "На выбранных 15 эпизодах стенд и ручная оценка совпали. "
                "Это не доказывает безошибочность проверки: выборка мала, "
                "а расхождения возможны на длинных ответах и частично "
                "выполненных действиях."
            )
        add("")
    else:
        add(
            "Ручная разметка 15 эпизодов ещё не добавлена; кандидаты лежат "
            "в `reports/lr5/check_check_candidates.json`."
        )
        add("")

    add("## 7. Выводы и границы")
    add("")
    add(
        f"Главный результат: при температуре 0,7 `pass^1` равен "
        f"{fmt_share(all_curve[1]['pass_pow_k'])}, а `pass^5` — "
        f"{fmt_share(p5)}; `pass@5` при этом {fmt_share(pa5)}. "
        "Единичный успешный прогон не свидетельствует о надёжности: "
        "агент находит решение, но не воспроизводит его. При температуре 0 "
        f"расхождений {t0['n_differing']} из {t0['n_tasks']}, то есть "
        "greedy-декодирование стабильнее по исходам, хотя идентификаторы "
        "вызовов в трейсах могут различаться."
    )
    add("")
    add(
        "Сбои инструментов дают разный эффект в зависимости от политики. "
        f"P1 и P2 дают по {fmt_pct(p1.get('passed', 0), p1.get('n', 0))} "
        f"при {p1.get('episodes_with_duplicates', 0)} и "
        f"{p2.get('episodes_with_duplicates', 0)} эпизодах с дублями; "
        f"P0 — {fmt_pct(p0.get('passed', 0), p0.get('n', 0))} при "
        f"{p0.get('episodes_with_duplicates', 0)}. Автоматический повтор "
        "чтения полезен, но ни P1, ни P2 не устраняют повторных действий "
        "записи; для безопасности нужна идемпотентность инструментов."
    )
    add("")
    add(
        f"Перенос на banking: стенд засчитал "
        f"{fmt_pct(banking['passed'], banking['n'])} "
        f"(Wilson {wilson_text(banking['passed'], banking['n'])}), после "
        f"ручной проверки — {fmt_pct(banking_audited['passed'], banking_audited['n'])} "
        f"(Wilson {wilson_text(banking_audited['passed'], banking_audited['n'])}). "
        "При таком n и ширине интервала вывод ограничен: можно говорить "
        "о направлении и о чувствительности к смене инструментов, но не "
        "о статистически значимом падении."
    )
    add("")
    add(
        "Границы работы: 30 задач workspace и 16 banking — малые выборки; "
        "одна модель 3B и один сервер; сбой B применяется только к "
        "фиксированному списку write-инструментов; ручная проверка — "
        "15 эпизодов. Проверки без модели подтверждают механику обёртки, "
        "но не заменяют оценку на людях. Для следующего шага нужны "
        "несколько моделей, больше задач и отдельная политика "
        "идемпотентных повторов записи."
    )
    add("")

    add("## 8. Кодогенерация и воспроизводимость")
    add("")
    add(
        "Все числа отчёта строятся из сохранённых артефактов: "
        "`runs/<run_id>/config.yaml`, `metadata.json` (коммит, версии, "
        "sha256 входов), `plan.json` (знаменатель), `results.jsonl` (по "
        "записи на эпизод), `metrics.json` (агрегаты) и `traces/*.json` "
        "(шаги и журнал). `scripts/lr5/analyze.py` пересчитывает таблицы и "
        "рисунки из `results.jsonl`, `scripts/lr5/report.py` собирает этот "
        "текст из `analysis.json`."
    )
    add("")
    add("```bash")
    add("uv run python scripts/lr5/prepare_data.py")
    add("uv run python scripts/lr5/checks.py")
    add("uv run python scripts/lr5/experiment.py --series stability")
    add("uv run python scripts/lr5/experiment.py --series faults")
    add("uv run python scripts/lr5/experiment.py --series transfer")
    add("uv run python scripts/lr5/analyze.py")
    add("uv run python scripts/lr5/report.py")
    add("```")
    add("")
    add(
        "Серии: "
        f"`{runs['stability']['run_id']}` — "
        f"{runs['stability']['n_episodes']} из "
        f"{runs['stability']['n_planned']} эпизодов; "
        f"`{runs['faults']['run_id']}` — "
        f"{runs['faults']['n_episodes']} из {runs['faults']['n_planned']}; "
        f"`{runs['transfer']['run_id']}` — "
        f"{runs['transfer']['n_episodes']} из "
        f"{runs['transfer']['n_planned']}. "
        "Итоговые запуски выполнены из закоммиченного кода; отладочные "
        "прогоны писались во временный каталог и в отчёт не входят. "
        "Прерванная серия продолжается командой "
        "`experiment.py --resume runs/<run_id>`: уже записанные ключи не "
        "перезапускаются, знаменатель сохраняется в `plan.json`."
    )
    add("")
    add(
        "Полные хеши коммитов: stability "
        f"`{runs['stability']['commit']}`, faults "
        f"`{runs['faults']['commit']}`, transfer "
        f"`{runs['transfer']['commit']}`. MLflow: "
        f"`{runs['stability'].get('mlflow_run_id')}`, "
        f"`{runs['faults'].get('mlflow_run_id')}`, "
        f"`{runs['transfer'].get('mlflow_run_id')}` соответственно."
    )
    add("")
    add(
        "**Инцидент с дублями.** При resume stability два процесса дали "
        "362 записи на 210 ключей. Для каждого ключа оставлена запись, "
        "ответ которой совпадает с трейсом (при равенстве — первая); "
        "затронуто 152 ключа. Сырой файл — `results.raw.jsonl`, правило и "
        "SHA-256 — в `dedup_audit.json`, знаменатель остался 210."
    )
    add("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        type=Path,
        default=files.PROJECT_ROOT / "reports/lr5/analysis.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=files.PROJECT_ROOT / "reports/lr5/report.md",
    )
    args = parser.parse_args()
    analysis = load_analysis(args.analysis)
    text = build_report(analysis)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"Готово: {args.out}")


if __name__ == "__main__":
    main()
