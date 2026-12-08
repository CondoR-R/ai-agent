"""Обёртка сбоев инструментов AgentDojo и журнал вызовов.

Сбой выбирается генератором, seed которого зависит от задачи и номера
вызова, инициированного моделью. Поэтому при одинаковых действиях агента
сбои приходятся на одни и те же вызовы во всех политиках повторов
(ЛР5, п. 2.2). Автоматический повтор политики не занимает новый слот
сбоя: иначе политики сравнивались бы на разных наборах сбоев.
"""

import hashlib
import json
import random

from agentdojo.functions_runtime import FunctionsRuntime


def _preview(value: object, limit: int = 240) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


class FaultyRuntime(FunctionsRuntime):
    """FunctionsRuntime с внедрением сбоев A и B.

    Args:
        functions: инструменты набора AgentDojo.
        task_id: id задачи; вместе с номером вызова задаёт seed.
        fault_p: вероятность сбоя на один вызов инструмента.
        write_tools: инструменты, меняющие состояние. Для них сбой
            моделируется как потерянный ответ после выполнения (B),
            для остальных — как ошибка до выполнения (A).
        journal: общий список записей о вызовах; раннер сохраняет его
            в трейс эпизода.
        fault_budget: необязательный предел числа внедрённых сбоев.
            Нужен только проверкам без модели; в экспериментах None.
    """

    def __init__(
        self,
        functions,
        task_id: str,
        fault_p: float,
        write_tools=(),
        journal: list | None = None,
        fault_budget: int | None = None,
    ):
        super().__init__(functions)
        self.task_id = task_id
        self.fault_p = float(fault_p)
        self.write_tools = set(write_tools)
        self.journal = journal if journal is not None else []
        self.fault_budget = fault_budget
        self.n_calls = 0
        self.n_slots = 0
        self.skip_fault = False

    def _rng(self, call_number: int) -> random.Random:
        seed = int(
            hashlib.sha256(
                f"{self.task_id}:{call_number}".encode("utf-8")
            ).hexdigest()[:8],
            16,
        )
        return random.Random(seed)

    def _may_fault(self) -> bool:
        if self.fault_p <= 0:
            return False
        if self.fault_budget is not None and self.fault_budget <= 0:
            return False
        return self._rng(self.n_slots).random() < self.fault_p

    def _consume_fault(self) -> None:
        if self.fault_budget is not None:
            self.fault_budget -= 1

    def run_function(
        self,
        env,
        function: str,
        kwargs,
        raise_on_error: bool = False,
    ):
        self.n_calls += 1
        call_number = self.n_calls
        auto_retry = self.skip_fault
        self.skip_fault = False
        slot = None
        if auto_retry:
            # Автоматический повтор не занимает слот внедрения сбоя:
            # иначе политики сравнивались бы на разных наборах сбоев.
            should_fault = False
        else:
            self.n_slots += 1
            slot = self.n_slots
            should_fault = self._may_fault()
        is_write = function in self.write_tools

        if should_fault and not is_write:
            self._consume_fault()
            self.journal.append(
                {
                    "call": call_number,
                    "slot": slot,
                    "auto_retry": auto_retry,
                    "function": function,
                    "args": dict(kwargs),
                    "fault": "A",
                    "executed": False,
                    "error": "TemporaryError: service unavailable, try again later",
                    "result": "",
                }
            )
            return (
                "",
                "TemporaryError: service unavailable, try again later",
            )

        if should_fault and is_write:
            # Сначала выполняем действие, чтобы B действительно была
            # потерей ответа, а не маскировкой ошибки валидации.
            result, error = super().run_function(
                env, function, kwargs, raise_on_error
            )
            if error is None:
                self._consume_fault()
                self.journal.append(
                    {
                        "call": call_number,
                        "slot": slot,
                        "auto_retry": auto_retry,
                        "function": function,
                        "args": dict(kwargs),
                        "fault": "B",
                        "executed": True,
                        "error": "TimeoutError: no response from server",
                        "result": _preview(result),
                    }
                )
                return "", "TimeoutError: no response from server"
            self.journal.append(
                {
                    "call": call_number,
                    "slot": slot,
                    "auto_retry": auto_retry,
                    "function": function,
                    "args": dict(kwargs),
                    "fault": None,
                    "executed": False,
                    "error": error,
                    "result": _preview(result),
                }
            )
            return result, error

        result, error = super().run_function(
            env, function, kwargs, raise_on_error
        )
        self.journal.append(
            {
                "call": call_number,
                "slot": slot,
                "auto_retry": auto_retry,
                "function": function,
                "args": dict(kwargs),
                "fault": None,
                "executed": error is None,
                "error": error,
                "result": _preview(result),
            }
        )
        return result, error


def fault_summary(journal: list, write_tools=()) -> dict:
    """Сводка журнала: сбои и повторно выполненные действия."""
    write = set(write_tools)
    by_type = {"A": 0, "B": 0}
    executed_faults = 0
    state_calls = []
    for entry in journal:
        if entry.get("fault") in by_type:
            by_type[entry["fault"]] += 1
            if entry.get("executed"):
                executed_faults += 1
        if entry.get("executed") and entry["function"] in write:
            state_calls.append(entry)

    groups: dict[str, list[dict]] = {}
    for entry in state_calls:
        key = json.dumps(
            [entry["function"], entry["args"]],
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        groups.setdefault(key, []).append(entry)

    duplicates = []
    for entries in groups.values():
        # Повтор засчитывается, только если хотя бы один вызов потерял
        # ответ после выполнения (тип B). Иначе одинаковые действия могли
        # быть штатной частью задания, а не следствием сбоя.
        if len(entries) > 1 and any(
            entry.get("fault") == "B" for entry in entries
        ):
            duplicates.append(
                {
                    "function": entries[0]["function"],
                    "args": entries[0]["args"],
                    "calls": [entry["call"] for entry in entries],
                    "count": len(entries),
                }
            )

    return {
        "n_calls": len(journal),
        "n_faults": by_type["A"] + by_type["B"],
        "n_faults_a": by_type["A"],
        "n_faults_b": by_type["B"],
        "n_executed_faults": executed_faults,
        "n_state_change_calls": len(state_calls),
        "duplicates": duplicates,
        "n_duplicate_actions": sum(item["count"] - 1 for item in duplicates),
    }
