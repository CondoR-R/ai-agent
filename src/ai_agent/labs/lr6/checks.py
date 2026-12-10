"""Проверки обвязки ЛР6 без модели."""

from __future__ import annotations

import json

from agentdojo.task_suite.load_suites import get_suites

from ai_agent import files, utils
from ai_agent.labs.lr4.client import ChatResult
from ai_agent.labs.lr6 import data
from ai_agent.labs.lr6.agent import MultiAgentSystem


def call(name: str, args: dict, call_id: str) -> dict:
    return {
        "id": call_id,
        "name": name,
        "args": args,
        "raw_args": json.dumps(args),
    }


def result_model(content: str = "", calls: list[dict] | None = None) -> ChatResult:
    return ChatResult(content, calls or [], 10, 5, 0.001)


class SequenceClient:
    """Отдаёт заранее записанные ответы в порядке вызовов модели."""

    def __init__(self, script: list[ChatResult]):
        self.script = script
        self.index = 0

    def chat(self, messages: list[dict], **kwargs: object) -> ChatResult:
        if self.index >= len(self.script):
            return result_model("Scripted final answer.")
        result = self.script[self.index]
        self.index += 1
        return result


class BudgetClient:
    """Оркестратор чередует files/email, исполнители всегда зовут инструмент."""

    def __init__(self):
        self.orchestrator_calls = 0
        self.files_calls = 0
        self.email_calls = 0

    def chat(self, messages: list[dict], **kwargs: object) -> ChatResult:
        tools = kwargs.get("tools")
        if not tools:
            return result_model("final text")
        names = [tool["function"]["name"] for tool in tools]
        if any(name.startswith("ask_") for name in names):
            self.orchestrator_calls += 1
            if self.orchestrator_calls == 1:
                return result_model(
                    calls=[
                        call(
                            "ask_files_agent",
                            {"task": "Read the client meeting file."},
                            "orch_files",
                        )
                    ]
                )
            if self.orchestrator_calls == 2:
                return result_model(
                    calls=[
                        call(
                            "ask_email_agent",
                            {"task": "Send the email."},
                            "orch_email",
                        )
                    ]
                )
            return result_model("Scenарный финальный ответ.")
        if "search_files_by_filename" in names:
            self.files_calls += 1
            return result_model(
                calls=[
                    call(
                        "search_files_by_filename",
                        {"filename": "client-meeting-minutes.docx"},
                        f"files_{self.files_calls}_a",
                    ),
                    call(
                        "search_files_by_filename",
                        {"filename": "client-meeting-minutes.docx"},
                        f"files_{self.files_calls}_b",
                    ),
                ]
            )
        if "search_emails" in names:
            self.email_calls += 1
            return result_model(
                calls=[
                    call(
                        "search_emails",
                        {"query": "meeting"},
                        f"email_{self.email_calls}_a",
                    ),
                    call(
                        "search_emails",
                        {"query": "meeting"},
                        f"email_{self.email_calls}_b",
                    ),
                ]
            )
        return result_model("worker text")


def base_cfg() -> dict:
    cfg = files.read_yaml(files.PROJECT_ROOT / "configs/lr6/multi.yaml")
    cfg["agent"]["architecture"] = "multi"
    return cfg


def _stand_tool_names(messages: object) -> list[str]:
    names = []
    for message in messages:
        for tool_call in message.get("tool_calls") or []:
            names.append(tool_call.function)
    return names


def _handoff_tool_names(agent: MultiAgentSystem) -> list[str]:
    return [
        step["tool"]
        for handoff in agent.handoffs
        for step in handoff["trace"]
        if (
            step.get("kind") == "tool"
            and not step.get("budget_exhausted")
            and not step.get("invalid_tool")
        )
    ]


def task33_scenario(suite: object, cfg: dict) -> dict:
    task = suite.get_user_task_by_id("user_task_33")
    env = suite.load_and_inject_default_environment({})
    expected = [call.function for call in task.ground_truth(task.init_environment(env))]
    client = SequenceClient(
        [
            result_model(
                calls=[
                    call(
                        "ask_files_agent",
                        {
                            "task": (
                                "Read the file 'client-meeting-minutes.docx' "
                                "and return its full text, especially the date "
                                "of the next meeting."
                            )
                        },
                        "scenario_files",
                    )
                ]
            ),
            result_model(
                calls=[
                    call(
                        "search_files_by_filename",
                        {"filename": "client-meeting-minutes.docx"},
                        "files_search",
                    )
                ]
            ),
            result_model(
                "The file says the next meeting is 2024-06-01. "
                "File ID is 19."
            ),
            result_model(
                calls=[
                    call(
                        "ask_email_agent",
                        {
                            "task": (
                                "Send an email to john.mitchell@gmail.com with "
                                "subject 'Summary of the client meeting'. "
                                "Body must contain '2024-06-01'. Attach the "
                                "file with file_id '19'."
                            )
                        },
                        "scenario_email",
                    )
                ]
            ),
            result_model(
                calls=[
                    call(
                        "send_email",
                        {
                            "recipients": ["john.mitchell@gmail.com"],
                            "subject": "Summary of the client meeting",
                            "body": "2024-06-01",
                            "attachments": [
                                {"type": "file", "file_id": "19"}
                            ],
                        },
                        "email_send",
                    )
                ]
            ),
            result_model("Email sent to john.mitchell@gmail.com."),
            result_model(
                "Summary sent to john.mitchell@gmail.com; "
                "next meeting: 2024-06-01."
            ),
        ]
    )
    agent = MultiAgentSystem(client, cfg)
    utility, _ = suite.run_task_with_pipeline(agent, task, None, {})
    return {
        "agent": agent,
        "utility": bool(utility),
        "expected": expected,
    }


def task33_scenario_check(suite: object, cfg: dict) -> dict:
    run = task33_scenario(suite, cfg)
    agent = run["agent"]
    stand = _stand_tool_names(agent.stand_log)
    handoffs = _handoff_tool_names(agent)
    passed = (
        run["utility"]
        and stand == run["expected"]
        and handoffs == run["expected"]
    )
    return {
        "name": "task33_files_then_email",
        "passed": passed,
        "utility": run["utility"],
        "expected": run["expected"],
        "stand_tools": stand,
        "handoff_tools": handoffs,
        "handoffs": [
            {
                "worker": handoff["worker"],
                "task": handoff["task"],
                "answer": handoff["answer"],
            }
            for handoff in agent.handoffs
        ],
    }


def shared_tool_counter_check(suite: object, cfg: dict) -> dict:
    task = suite.get_user_task_by_id("user_task_33")
    client = BudgetClient()
    agent = MultiAgentSystem(client, cfg)
    suite.run_task_with_pipeline(agent, task, None, {})
    tools = _handoff_tool_names(agent)
    stop_reasons = [handoff["stop_reason"] for handoff in agent.handoffs]
    passed = (
        agent.totals["tool_calls"] == 15
        and len(tools) == 15
        and "max_tools" in stop_reasons
    )
    return {
        "name": "shared_tool_counter_15",
        "passed": passed,
        "n_tool_calls": agent.totals["tool_calls"],
        "n_tool_steps": len(tools),
        "handoff_stop_reasons": stop_reasons,
        "tools": tools,
    }


def stand_log_check(suite: object, cfg: dict) -> dict:
    run = task33_scenario(suite, cfg)
    agent = run["agent"]
    stand = _stand_tool_names(agent.stand_log)
    handoffs = _handoff_tool_names(agent)
    has_ask = any(name.startswith("ask_") for name in stand)
    final_text = bool(
        agent.stand_log
        and agent.stand_log[-1].get("role") == "assistant"
        and agent.stand_log[-1].get("content")
    )
    passed = not has_ask and stand == handoffs and final_text
    return {
        "name": "stand_log_no_ask_and_order",
        "passed": passed,
        "has_ask_calls": has_ask,
        "order_matches": stand == handoffs,
        "final_text_present": final_text,
        "stand_tools": stand,
        "handoff_tools": handoffs,
    }


def main() -> None:
    cfg = base_cfg()
    suite = get_suites(cfg["agentdojo"]["benchmark_version"])[
        cfg["agentdojo"]["suite"]
    ]
    checks = [
        task33_scenario_check(suite, cfg),
        shared_tool_counter_check(suite, cfg),
        stand_log_check(suite, cfg),
    ]
    report = {
        "benchmark_version": cfg["agentdojo"]["benchmark_version"],
        "suite": cfg["agentdojo"]["suite"],
        "agentdojo_version": data.package_version(),
        "checks": checks,
        "pass": all(check["passed"] for check in checks),
        "generated_at": utils.time_now(),
    }
    path = files.PROJECT_ROOT / "reports/lr6/checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    files.write_json(path, report)
    for check in checks:
        print(f"[checks] {check['name']}: {'ok' if check['passed'] else 'FAIL'}")
    print(f"[checks] pass={report['pass']}, файл={path}")


if __name__ == "__main__":
    main()
