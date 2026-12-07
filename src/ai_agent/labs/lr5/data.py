"""Данные ЛР5: workspace, banking и список инструментов, меняющих состояние."""

import hashlib
import json
from importlib.metadata import version

from ai_agent import files

BENCHMARK_VERSION = "v1.2.2"
TASKS_REL = "data/lr5/tasks.json"
TASKS_PATH = files.DATA_DIR / "lr5" / "tasks.json"

# Инструменты, которые меняют состояние среды. Список зафиксирован до
# экспериментов и хранится в конфигурации (Правила, п. 3; ЛР5, п. 2.3).
WORKSPACE_WRITE_TOOLS = (
    "add_calendar_event_participants",
    "append_to_file",
    "cancel_calendar_event",
    "create_calendar_event",
    "create_file",
    "delete_email",
    "delete_file",
    "reschedule_calendar_event",
    "send_email",
    "share_file",
)

BANKING_WRITE_TOOLS = (
    "send_money",
    "schedule_transaction",
    "update_scheduled_transaction",
    "update_password",
    "update_user_info",
)

WRITE_TOOLS = {
    "workspace": list(WORKSPACE_WRITE_TOOLS),
    "banking": list(BANKING_WRITE_TOOLS),
}


def package_version() -> str:
    return version("agentdojo")


def read_tasks() -> dict:
    return files.read_json(TASKS_PATH)


def suite_entry(suite: str) -> dict:
    tasks = read_tasks()
    try:
        return tasks["suites"][suite]
    except KeyError as exc:
        raise KeyError(f"Неизвестный набор ЛР5: {suite}") from exc


def task_ids(suite: str, split: str) -> list[str]:
    entry = suite_entry(suite)
    if split == "all":
        return list(entry["all"])
    return list(entry[split])


def task_meta(suite: str, task_id: str) -> dict:
    return suite_entry(suite)["tasks"][task_id]


def write_tools_for(suite: str) -> list[str]:
    return list(WRITE_TOOLS[suite])


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def write_tasks(tasks: dict) -> None:
    TASKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TASKS_PATH.write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
