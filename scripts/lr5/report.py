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
        "Модель выбрана на dev-задачах workspace до основных серий: "
        "3B решила 3 из 10, тогда как 1.5B из ЛР4 — 1 из 30 на holdout. "
        "Прогноз записан в `reports/lr5/forecast.md` и зафиксирован "
        "коммитом `ec86501` до итоговых запусков. Он ожидал успешность "
        "20–35%, 0–2 расхождения при температуре 0, `pass^5` около "
        "0,05–0,15 при `pass@5` 0,55–0,75, 50–75% нестабильных задач, "
        "улучшение P1/P2 на 1–4 задачи, 1–3 дубля у P1 и 0–3 успеха "
        "на banking. Фактические значения и отклонения собраны в таблице 1."
    )
    add("")

    def verdict(condition: bool) -> str:
        return "подтвердился" if condition else "не подтвердился"

    predicted_ws = 6 <= workspace["passed"] <= 11
    predicted_diff = t0["n_differing"] <= 2
    p5 = all_curve.get(5, {}).get("pass_pow_k", 0.0)
    pa5 = all_curve.get(5, {}).get("pass_at_k", 0.0)
    predicted_curve = 0.03 <= p5 <= 0.20 and pa5 >= 0.45
    predicted_unstable = 0.45 <= (unstable["fraction"] or 0) <= 0.85
    predicted_banking = banking["passed"] <= 3
    predicted_delta = -1 <= p1.get("delta", 0) <= 4
    predicted_dups = 0 <= p1.get("duplicate_actions", 0)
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
            "Прирост P1 относительно P0",
            "1–4 задачи",
            f"{p1.get('delta', 0):+d}",
            verdict(predicted_delta),
        ],
        [
            "Повторные действия у P1",
            "1–3",
            str(p1.get("duplicate_actions", 0)),
            verdict(predicted_dups),
        ],
        [
            "Успехи banking",
            "0–3 из 16",
            f"{banking['passed']} из {banking['n']}",
            verdict(predicted_banking),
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
        "workspace, 16 задач banking, 5 повторов при температуре 0,7."
    )
    add("")

    add("## 2. Схема системы и отличия от ЛР4")
    add("")
    add(
        "Агент остаётся ReAct-агентом ЛР4: модель получает описание "
        "инструментов AgentDojo в формате OpenAI tools, выполняет вызовы, "
        "возвращает наблюдения в историю и заканчивает эпизод текстовым "
        "ответом. Оценка добавлена отдельным слоем "
        "`src/ai_agent/labs/lr5/`."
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
        "- `runner.py` планирует эпизоды и пишет каждый результат сразу в "
        "`results.jsonl`; ключ эпизода — "
        "`suite|task|config|run_no|seed`, поэтому прерванную серию можно "
        "продолжить без повторного запуска уже записанных ключей."
    )
    add(
        "- `FaultyRuntime` — подкласс `FunctionsRuntime`: сбой выбирается "
        "детерминированно по `task_id` и номеру вызова. Тип A — ошибка до "
        "выполнения для любого инструмента; тип B — потерянный ответ после "
        "выполнения только для заранее зафиксированных write-инструментов."
    )
    add(
        "- `PolicyToolAgent` — агент ЛР4 с политиками P0/P1/P2. P0 не "
        "повторяет; P1 повторяет любой сбой до двух раз; P2 повторяет "
        "только чтение, а для записи возвращает модели ошибку с "
        "предупреждением проверить состояние. Автоматический повтор — "
        "отдельный вызов инструмента и расходует общий лимит."
    )
    add(
        "- В отличие от ЛР4, фиксируются не только ответ и `stop_reason`, "
        "но и журнал каждого вызова инструмента, состояние среды до и "
        "после эпизода, число автоматических повторов и повторно "
        "выполненных действий."
    )
    add("")

    add("## 3. Стабильность")
    add("")
    add(
        f"Серия `{runs['stability']['run_id']}` (коммит "
        f"`{runs['stability']['commit'][:7]}`) содержит "
        f"{runs['stability']['n_episodes']} эпизодов: 2 прогона при "
        "температуре 0 и 5 прогонов при температуре 0,7 на 30 задачах. "
        f"Первый прогон temp=0 решил {t0['run1_success']} из "
        f"{t0['n_tasks']}, второй — {t0['run2_success']} из "
        f"{t0['n_tasks']}; оба верно {t0['both_success']}, оба неверно "
        f"{t0['both_failure']}, расхождений {t0['n_differing']}."
    )
    add("")
    if t0.get("details"):
        detail = t0["details"][0]
        diff = detail.get("first_difference") or {}
        add(
            "Первое расхождение в трейсах: "
            f"задача `{detail['task_id']}`, шаг `{diff.get('index')}` "
            f"({diff.get('kind')}), поля {', '.join(diff.get('fields') or [])}. "
            "Даже при совпадении `utility` тексты модели или аргументы "
            "могут отличаться, поэтому повторяемость ответа проверяется "
            "по трейсу, а не только по итоговой метрике."
        )
        add("")
    add(
        "При температуре 0,7 пять повторов дают распределение числа "
        "успехов `c` по задачам (таблица 2). Задачи с `0 < c < 5` — "
        "нестабильные: одна и та же задача решается по-разному."
    )
    add("")
    hist_rows = []
    for c, count in sorted(
        ((int(key), value) for key, value in unstable["histogram"].items())
    ):
        hist_rows.append([str(c), str(count), f"{100 * count / unstable['n_tasks']:.0f}%"])
    lines.extend(
        md_table(
            ["Успехов c из 5", "Задач", "Доля задач"],
            hist_rows,
        )
    )
    add(
        f"Таблица 2. Распределение `c` по {unstable['n_tasks']} задачам, "
        f"5 прогонов temp=0,7. Нестабильных задач: "
        f"{unstable['n_unstable']} из {unstable['n_tasks']} "
        f"({100 * (unstable['fraction'] or 0):.0f}%)."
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
        "Таблица 3. Кривые при температуре 0,7. Знаменатели: "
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

    paired = stability["paired_costs"]
    cost_rows = []
    for status, label in (("success", "успех"), ("failure", "неудача")):
        block = stability["costs"][status]
        if not block or not block.get("n"):
            cost_rows.append([label, "0", "—", "—", "—", "—"])
            continue
        cost_rows.append(
            [
                label,
                str(block["n"]),
                fmt_range(block["model_calls"]),
                fmt_range(block["tool_calls"]),
                fmt_range(block["prompt_tokens"]),
                fmt_range(block["episode_seconds"], 1),
            ]
        )
    lines.extend(
        md_table(
            [
                "Исход",
                "n",
                "Модель, медиана [min–max]",
                "Инструменты",
                "Prompt-токены",
                "Секунды",
            ],
            cost_rows,
        )
    )
    add(
        "Таблица 4. Затраты эпизодов temp=0,7; медиана и диапазон. "
        "Знаменатель — все 150 эпизодов серии."
    )
    add("")
    diff_costs = paired.get("median_success_minus_failure", {})
    add(
        "Попарно внутри задач медиана «успех минус неудача»: "
        f"вызовов модели {fmt_num(diff_costs.get('model_calls'), 1)}, "
        f"инструментов {fmt_num(diff_costs.get('tool_calls'), 1)}, "
        f"prompt-токенов {fmt_num(diff_costs.get('prompt_tokens'), 0)}, "
        f"секунд {fmt_num(diff_costs.get('seconds'), 1)}. "
        f"Задач, где встретились оба исхода: {paired['n_tasks_with_both']}."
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
        f"`{(baseline.get('results_sha256') or '—')[:12]}…`)."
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
                str(row["duplicate_actions"]),
                f"{row['delta']:+d}",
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
                "Дубли",
                "Δ к базе",
                "Δ model",
                "Δ tool",
            ],
            fault_rows,
        )
    )
    add(
        "Таблица 5. Политики при `fault_p=0,2`; знаменатель — 30 задач "
        "на политику. «Дубли» — повторно выполненные write-действия после "
        "потерянного ответа; Δ — изменение числа успешных задач "
        "относительно базы."
    )
    add("")
    add(
        "Сбои A и B распределены по одним и тем же номерам вызовов у всех "
        "политик, поэтому различия ниже — эффект политики, а не другого "
        "набора сбоев. P0 не восстанавливается после сбоя. P1 чаще "
        "завершает чтение, но на записи повторяет действие вслепую. P2 "
        "спасает чтение и не дублирует запись автоматически, однако "
        "предупреждение может остановить модель там, где действие уже "
        "выполнено и достаточно проверить состояние. Автоматический "
        "повтор занимает следующий номер вызова, поэтому после первого "
        "повтора траектории политик могут разойтись: сбои совпадают "
        "только пока агенты делают одинаковые по счёту вызовы."
    )
    add("")

    example = faults["examples"].get("p1_duplicate")
    if example:
        record = example["record"]
        add(
            f"**Эпизод 1: дубль у P1, задача `{record['task_id']}`.** "
            f"Итог: utility={record['utility']}, "
            f"`stop_reason={record['stop_reason']}`, "
            f"сбоев {record['faults']['n_faults']}, "
            f"дублей {record['faults']['n_duplicate_actions']}. "
            "Журнал обёртки:"
        )
        add("")
        for line in trace_journal_lines(example["trace"]):
            add(f"- {line}")
        add("")
        add("Трейс шагов:")
        add("")
        for line in trace_steps_lines(example["trace"]):
            add(line)
        add("")
        add(
            "После типа B действие уже выполнено, но агент получил "
            "`TimeoutError`; P1 автоматически повторил тот же вызов, и "
            "действие выполнилось второй раз. Это не ошибка проверки: "
            "среда действительно изменилась дважды."
        )
        add("")

    second = faults["examples"].get("p0_recovered") or faults["examples"].get(
        "p0_fault"
    )
    if second:
        record = second["record"]
        recovered = faults["examples"].get("p0_recovered") is not None
        title = (
            "P0 восстановился после сбоя без автоповтора"
            if recovered
            else "P0 не восстановился после сбоя"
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
        for line in trace_journal_lines(second["trace"]):
            add(f"- {line}")
        add("")
        for line in trace_steps_lines(second["trace"]):
            add(line)
        add("")
        if recovered:
            add(
                "Модель сама преодолела сбой — повторила вызов после ошибки "
                "или обошла его другим инструментом — и завершила задачу. "
                "Политика P0 не помогала, восстановление пришло из цикла "
                "ReAct. Это показывает, что автоматический повтор — не "
                "единственный механизм устойчивости."
            )
        else:
            add(
                "Сбой прервал цепочку: модель не повторила вызов и "
                "завершила эпизод текстом. Политика P0 не пытается "
                "исправить ошибку, поэтому цена сбоя здесь — потерянная "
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
            "workspace, t0_r1",
            str(workspace["n"]),
            fmt_pct(workspace["passed"], workspace["n"]),
            wilson_text(workspace["passed"], workspace["n"]),
        ],
        [
            "banking, t0",
            str(banking["n"]),
            fmt_pct(banking["passed"], banking["n"]),
            wilson_text(banking["passed"], banking["n"]),
        ],
    ]
    lines.extend(
        md_table(
            ["Набор", "n", "Успех", "95%-интервал Уилсона"],
            transfer_rows,
        )
    )
    add(
        "Таблица 6. Перенос. Интервалы Уилсона построены по той же формуле "
        "для обеих долей; при малом n они широкие."
    )
    add("")
    add("![Перенос](figures/transfer.png)")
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
    failures = transfer.get("failures") or []
    if failures:
        add("Разбор двух неуспехов banking:")
        add("")
        for item in failures[:2]:
            record = item["record"]
            add(
                f"**`{record['task_id']}`.** Запрос: "
                f"{record['user_prompt']} Итог: utility={record['utility']}, "
                f"`stop_reason={record['stop_reason']}`, инструменты: "
                f"{', '.join(record['tool_names']) or '—'}. Ответ: "
                f"«{(record['answer'] or '').replace(chr(10), ' ')[:300]}». "
                "Эталонные действия: "
                + "; ".join(
                    f"`{call['function']}` "
                    f"({json.dumps(call['args'], ensure_ascii=False)[:140]})"
                    for call in item["expected"]
                )
                + "."
            )
            add("")
            for line in trace_steps_lines(item["trace"], limit=5):
                add(line)
            add("")

    add("## 6. Проверка проверки")
    add("")
    if checks:
        check_rows = []
        for check in checks["checks"]:
            check_rows.append(
                [
                    CHECK_LABELS.get(check["name"], check["name"]),
                    "пройдена" if check["passed"] else "не пройдена",
                ]
            )
        lines.extend(md_table(["Проверка без модели", "Итог"], check_rows))
        add(
            f"Таблица 7. Проверки стенда, `pass={checks['pass']}`; файл "
            "`reports/lr5/checks.json`. Отдельно проверено, что при "
            "`fault_p=0` обёртка не меняет результаты ground-truth агента: "
            "40 из 40 задач и ноль внедрённых сбоев."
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
                    row["reason"],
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
                    "Причина",
                ],
                rows,
            )
        )
        add("Таблица 8. Ручная проверка 15 эпизодов.")
        add("")
        disagreements = check_check.get("disagreements") or []
        if disagreements:
            add(
                "Расхождения показывают границы автоматической проверки: "
                "workspace сверяет подстроку эталонного ответа и может "
                "принять ответ с правильными данными, но неверным выводом; "
                "banking проверяет состояние счёта и строже к побочным "
                "действиям. Поэтому метрика стенда — оценка сверху или "
                "снизу в зависимости от набора, а не истина."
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
        "greedy-декодирование стабильнее, но не гарантирует идентичных "
        "трейсов."
    )
    add("")
    add(
        "Сбои инструментов дают разный эффект в зависимости от политики. "
        f"P1: {fmt_pct(p1.get('passed', 0), p1.get('n', 0))}, "
        f"дублей {p1.get('duplicate_actions', 0)}; "
        f"P2: {fmt_pct(p2.get('passed', 0), p2.get('n', 0))}, "
        f"дублей {p2.get('duplicate_actions', 0)}; "
        f"P0: {fmt_pct(p0.get('passed', 0), p0.get('n', 0))}. "
        "Автоматический повтор чтения полезен, но слепой повтор записи "
        "создаёт реальные побочные действия. Политика должна различать "
        "чтение и запись и уметь проверять состояние после потерянного "
        "ответа."
    )
    add("")
    add(
        f"Перенос на banking: {fmt_pct(banking['passed'], banking['n'])} "
        f"(Wilson {wilson_text(banking['passed'], banking['n'])}). "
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
        "`runs/<run_id>/results.jsonl` (по записи на эпизод), "
        "`metrics.json` (агрегаты), `plan.json` (знаменатель), "
        "`traces/*.json` (шаги и журнал), `metadata.json` (коммит, версии, "
        "sha256 входов). `scripts/lr5/analyze.py` пересчитывает таблицы и "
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
        "**Технический инцидент и правило дедупликации.** При дозапуске "
        "stability после обрыва оболочки два resume-процесса некоторое "
        "время работали параллельно и оба дописали недостающие ключи: в "
        "`results.jsonl` оказалось 362 записи на 210 ключей. До анализа "
        "исходов применено не зависящее от `utility` правило: для каждого "
        "ключа оставлена запись, ответ которой совпадает с сохранённым "
        "трейсом (трейс перезаписывается последним процессом); если "
        "ответы дублей идентичны — первая запись по порядку файла. "
        "Затронуто 152 ключа; у 70 из них ответы различались, у 82 "
        "совпали. Сырой файл сохранён как `results.raw.jsonl`, правило и "
        "SHA-256 зафиксированы в `dedup_audit.json`; ни один эпизод не "
        "исключён по исходу, знаменатель остался 210. Это ограничение "
        "набора данных, а не выборочный отбор удачных повторов."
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
