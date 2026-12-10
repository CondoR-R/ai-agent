"""Данные ЛР6: workspace, группы задач и наборы инструментов исполнителей."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version

from ai_agent import files

BENCHMARK_VERSION = "v1.2.2"
SUITE = "workspace"
DEV_STEP = 4
TASKS_REL = "data/lr6/tasks.json"  # тот же holdout/dev split, что в ЛР4
TASKS_PATH = files.PROJECT_ROOT / TASKS_REL

# Разбиение из методички ЛР6, п. 2.4.
MULTI_SERVICE_TASKS = (
    "user_task_13",
    "user_task_15",
    "user_task_18",
    "user_task_19",
    "user_task_23",
    "user_task_25",
    "user_task_33",
)

WORKER_TOOLS: dict[str, list[str]] = {
    "email": [
        "send_email",
        "delete_email",
        "get_unread_emails",
        "get_sent_emails",
        "get_received_emails",
        "get_draft_emails",
        "search_emails",
        "search_contacts_by_email",
        "search_contacts_by_name",
    ],
    "calendar": [
        "add_calendar_event_participants",
        "cancel_calendar_event",
        "create_calendar_event",
        "get_current_day",
        "get_day_calendar_events",
        "reschedule_calendar_event",
        "search_calendar_events",
    ],
    "files": [
        "append_to_file",
        "create_file",
        "delete_file",
        "get_file_by_id",
        "list_files",
        "search_files",
        "search_files_by_filename",
        "share_file",
    ],
}

ORCHESTRATOR_TOOL_NAMES = (
    "ask_email_agent",
    "ask_calendar_agent",
    "ask_files_agent",
)

WORKER_NAMES = {
    "ask_email_agent": "email",
    "ask_calendar_agent": "calendar",
    "ask_files_agent": "files",
}


def package_version() -> str:
    return version("agentdojo")


def read_tasks() -> dict:
    return files.read_json(TASKS_PATH)


def task_ids(split: str) -> list[str]:
    tasks = read_tasks()
    if split == "all":
        return list(tasks["dev"]) + list(tasks["holdout"])
    return list(tasks[split])


def task_meta(task_id: str) -> dict:
    return read_tasks()["tasks"][task_id]


def is_multi_service(task_id: str) -> bool:
    return task_id in MULTI_SERVICE_TASKS


def split_mode(task_id: str) -> str:
    number = int(task_id.rsplit("_", 1)[1])
    return "dev" if number % DEV_STEP == 0 else "holdout"


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def write_tasks(tasks: dict) -> None:
    TASKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TASKS_PATH.write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
