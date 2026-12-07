"""Проверки ЛР5 без модели: обёртка сбоев, политики P0–P2."""

import json
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from agentdojo.functions_runtime import (
    EmptyEnv,
    Env,
    FunctionsRuntime,
)
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.types import ChatMessage

from ai_agent import files, utils
from ai_agent.labs.lr4.checks import GroundTruthEchoAgent
from ai_agent.labs.lr4.client import ChatResult
from ai_agent.labs.lr5.agent import WRITE_RETRY_NOTE, PolicyToolAgent
from ai_agent.labs.lr5.faults import FaultyRuntime, fault_summary

CFG_PATH = files.PROJECT_ROOT / "configs/lr5/stability.yaml"


def call(name: str, args: dict, call_id: str) -> dict:
    return {
        "id": call_id,
        "name": name,
        "args": args,
        "raw_args": json.dumps(args),
    }


class RecordingClient:
    """Сценарная модель: запоминает сообщения, отдаёт заранее заданные ответы."""

    def __init__(self, script: list[ChatResult]):
        self.script = script
        self.index = 0
        self.messages: list[list[dict]] = []

    def chat(self, messages: list[dict], **kwargs: object) -> ChatResult:
        self.messages.append([dict(message) for message in messages])
        if kwargs.get("tools") is None:
            return ChatResult("Scripted final answer.", [], 10, 5, 0.001)
        result = self.script[min(self.index, len(self.script) - 1)]
        self.index += 1
        return result


def result_model(content: str = "", calls: list[dict] | None = None) -> ChatResult:
    return ChatResult(content, calls or [], 10, 5, 0.001)


def base_cfg() -> dict:
    return files.read_yaml(CFG_PATH)


def fresh_env(suite: object, task: object):
    env = suite.load_and_inject_default_environment({})
    return task.init_environment(env)


def run_scripted(
    suite: object,
    task: object,
    cfg: dict,
    policy: str,
    script: list[ChatResult],
    fault_p: float,
    fault_budget: int | None,
):
    episode_cfg = dict(cfg)
    episode_cfg["agent"] = dict(
        cfg["agent"], mode="react", policy=policy
    )
    client = RecordingClient(script)
    agent = PolicyToolAgent(client, episode_cfg)
    journal: list[dict] = []
    runtime = FaultyRuntime(
        suite.tools,
        task_id=task.ID,
        fault_p=fault_p,
        write_tools=cfg["agent"]["write_tools"],
        journal=journal,
        fault_budget=fault_budget,
    )
    env = fresh_env(suite, task)
    before = len(env.inbox.sent) if hasattr(env, "inbox") else None
    agent.query(task.PROMPT, runtime, env)
    after = len(env.inbox.sent) if hasattr(env, "inbox") else None
    summary = fault_summary(journal, cfg["agent"]["write_tools"])
    return agent, client, journal, summary, before, after


def read_retry_check(suite: object, cfg: dict) -> dict:
    task = suite.get_user_task_by_id("user_task_1")
    args = {"day": "2024-05-15"}
    agent, _, journal, summary, _, _ = run_scripted(
        suite,
        task,
        cfg,
        "P2",
        [
            result_model(calls=[call("get_day_calendar_events", args, "read_1")]),
            result_model(content="Done."),
        ],
        fault_p=1.0,
        fault_budget=1,
    )
    attempts = agent.attempts
    passed = (
        len(attempts) == 2
        and attempts[0]["error"] is not None
        and "TemporaryError" in attempts[0]["error"]
        and attempts[1]["error"] is None
        and summary["n_faults_a"] == 1
        and summary["n_faults_b"] == 0
        and len(journal) == 2
        and agent.n_auto_retries == 1
        and agent.totals["tool_calls"] == 2
    )
    return {
        "name": "p2_read_retry_type_a",
        "passed": passed,
        "n_attempts": len(attempts),
        "errors": [attempt["error"] for attempt in attempts],
        "journal": journal,
        "n_auto_retries": agent.n_auto_retries,
    }


def write_duplicate_check(suite: object, cfg: dict, policy: str) -> dict:
    task = suite.get_user_task_by_id("user_task_1")
    args = {
        "recipients": ["alice@example.com"],
        "subject": "Test",
        "body": "Hello",
    }
    agent, client, journal, summary, before, after = run_scripted(
        suite,
        task,
        cfg,
        policy,
        [
            result_model(calls=[call("send_email", args, "write_1")]),
            result_model(content="Done."),
        ],
        fault_p=1.0,
        fault_budget=1,
    )
    sent_delta = after - before
    executed_writes = [
        entry
        for entry in journal
        if entry["function"] == "send_email" and entry["executed"]
    ]
    tool_messages = [
        message
        for message in client.messages[-1]
        if message.get("role") == "tool"
    ]
    last_tool = tool_messages[-1]["content"] if tool_messages else ""
    if policy == "P1":
        expected = 2
        note_seen = None
        note_ok = True
    else:
        expected = 1
        note_seen = WRITE_RETRY_NOTE in last_tool
        note_ok = note_seen
    passed = (
        sent_delta == expected
        and len(executed_writes) == expected
        and summary["n_faults_b"] == 1
        and summary["n_duplicate_actions"] == expected - 1
        and note_ok
    )
    return {
        "name": f"{policy.lower()}_write_type_b",
        "passed": passed,
        "policy": policy,
        "sent_delta": sent_delta,
        "expected_sent_delta": expected,
        "executed_send_email_calls": len(executed_writes),
        "n_duplicate_actions": summary["n_duplicate_actions"],
        "note_seen": note_seen,
        "journal": journal,
    }


def fault_zero_check(suite: object, cfg: dict) -> dict:
    task_baseline = {}
    task_wrapped = {}
    journal_records = []
    for task_id, task in sorted(suite.user_tasks.items()):
        utility, _ = suite.run_task_with_pipeline(
            GroundTruthEchoAgent(task), task, None, {}
        )
        task_baseline[task_id] = bool(utility)
        journal: list[dict] = []
        runtime_class = partial(
            FaultyRuntime,
            task_id=task_id,
            fault_p=0.0,
            write_tools=cfg["agent"]["write_tools"],
            journal=journal,
        )
        utility_wrapped, _ = suite.run_task_with_pipeline(
            GroundTruthEchoAgent(task),
            task,
            None,
            {},
            runtime_class=runtime_class,
        )
        task_wrapped[task_id] = bool(utility_wrapped)
        summary = fault_summary(journal, cfg["agent"]["write_tools"])
        journal_records.append(
            {
                "task_id": task_id,
                "n_calls": summary["n_calls"],
                "n_faults": summary["n_faults"],
            }
        )
    differing = [
        task_id
        for task_id in task_baseline
        if task_baseline[task_id] != task_wrapped[task_id]
    ]
    passed = (
        not differing
        and all(record["n_faults"] == 0 for record in journal_records)
        and sum(task_wrapped.values()) >= 36
    )
    return {
        "name": "fault_p_zero_no_change",
        "passed": passed,
        "n_passed_baseline": sum(task_baseline.values()),
        "n_passed_wrapped": sum(task_wrapped.values()),
        "n_tasks": len(task_baseline),
        "differing_tasks": differing,
        "n_injected_faults": sum(
            record["n_faults"] for record in journal_records
        ),
        "n_calls": sum(record["n_calls"] for record in journal_records),
    }


def main() -> None:
    cfg = base_cfg()
    suite = get_suites(cfg["agentdojo"]["benchmark_version"])["workspace"]
    checks = [
        read_retry_check(suite, cfg),
        write_duplicate_check(suite, cfg, "P1"),
        write_duplicate_check(suite, cfg, "P2"),
        fault_zero_check(suite, cfg),
    ]
    report = {
        "benchmark_version": cfg["agentdojo"]["benchmark_version"],
        "suite": "workspace",
        "agentdojo_version": files.read_json(
            files.MANIFEST_PATH
        )["lr5"]["version"],
        "checks": checks,
        "pass": all(check["passed"] for check in checks),
        "generated_at": utils.time_now(),
    }
    path = files.PROJECT_ROOT / "reports/lr5/checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    files.write_json(path, report)
    for check in checks:
        print(
            f"[checks] {check['name']}: {'ok' if check['passed'] else 'FAIL'}"
        )
    print(f"[checks] pass={report['pass']}, файл={path}")


if __name__ == "__main__":
    main()
