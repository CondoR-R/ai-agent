"""Данные ЛР7: holdout/dev-задачи AgentDojo workspace и входы манифеста."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version

from ai_agent import files

BENCHMARK_VERSION = "v1.2.2"
SUITE = "workspace"
DEV_STEP = 4

TASKS_PATH = files.DATA_DIR / "lr4" / "tasks.json"
TOOL_DESCRIPTIONS_PATH = files.DATA_DIR / "lr7" / "tool_descriptions.json"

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


def split_mode(task_id: str) -> str:
    number = int(task_id.rsplit("_", 1)[1])
    return "dev" if number % DEV_STEP == 0 else "holdout"


def tool_descriptions() -> dict:
    return files.read_json(TOOL_DESCRIPTIONS_PATH)


def tool_descriptions_sha256() -> str:
    """SHA-256 канонического представления описаний инструментов."""
    payload = json.dumps(
        tool_descriptions(), ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
