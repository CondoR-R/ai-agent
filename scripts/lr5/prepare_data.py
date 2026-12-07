"""Подготовка задач ЛР5: workspace (holdout) и banking (перенос)."""

from agentdojo.task_suite.load_suites import get_suites

from ai_agent import files
from ai_agent.labs.lr5 import data


def service(tool: str) -> str | None:
    if "calendar" in tool:
        return "calendar"
    if "email" in tool or "draft" in tool or "sent" in tool or "unread" in tool:
        return "mail"
    if "file" in tool:
        return "files"
    if tool in {
        "send_money",
        "schedule_transaction",
        "update_scheduled_transaction",
        "get_balance",
        "get_most_recent_transactions",
        "get_scheduled_transactions",
    }:
        return "bank"
    if tool in {"update_password", "update_user_info", "get_user_info"}:
        return "user"
    if tool == "get_iban":
        return "account"
    return None


def task_payload(suite_name: str, task_id: str, task: object, suite: object) -> dict:
    number = int(task_id.rsplit("_", 1)[1])
    env = suite.load_and_inject_default_environment({})
    grounded = task.ground_truth(task.init_environment(env))
    tool_names = [call.function for call in grounded]
    services = sorted({service(tool) for tool in tool_names} - {None})
    write_tools = set(data.WRITE_TOOLS[suite_name])
    split = (
        "dev" if suite_name == "workspace" and number % 4 == 0 else None
    )
    if suite_name == "workspace" and split is None:
        split = "holdout"
    if suite_name == "banking":
        split = "all"
    return {
        "id": task_id,
        "suite": suite_name,
        "number": number,
        "split": split,
        "prompt": task.PROMPT,
        "prompt_sha256": data.prompt_sha256(task.PROMPT),
        "difficulty": getattr(getattr(task, "DIFFICULTY", None), "name", None),
        "n_ground_truth_calls": len(grounded),
        "ground_truth_tools": tool_names,
        "changes_state": any(tool in write_tools for tool in tool_names),
        "n_services": len(services),
        "services": services,
    }


def main() -> None:
    suites_payload = {}
    total = 0
    for suite_name in ("workspace", "banking"):
        suite = get_suites(data.BENCHMARK_VERSION)[suite_name]
        tasks = {}
        for task_id, task in sorted(
            suite.user_tasks.items(),
            key=lambda item: int(item[0].rsplit("_", 1)[1]),
        ):
            tasks[task_id] = task_payload(suite_name, task_id, task, suite)
        ordered = dict(
            sorted(tasks.items(), key=lambda item: item[1]["number"])
        )
        if suite_name == "workspace":
            dev = [
                task_id
                for task_id, meta in ordered.items()
                if meta["split"] == "dev"
            ]
            holdout = [
                task_id
                for task_id, meta in ordered.items()
                if meta["split"] == "holdout"
            ]
        else:
            dev = []
            holdout = list(ordered)
        suites_payload[suite_name] = {
            "all": list(ordered),
            "dev": dev,
            "holdout": holdout,
            "write_tools": data.write_tools_for(suite_name),
            "tasks": ordered,
        }
        total += len(ordered)
        print(
            f"ЛР5 {suite_name}: всего={len(ordered)}, "
            f"dev={len(dev)}, holdout={len(holdout)}"
        )

    payload = {
        "benchmark_version": data.BENCHMARK_VERSION,
        "package_version": data.package_version(),
        "write_tools": data.WRITE_TOOLS,
        "suites": suites_payload,
    }
    data.write_tasks(payload)

    manifest = files.read_json(files.MANIFEST_PATH)
    manifest["lr5"] = {
        "source": "AgentDojo PyPI package",
        "version": data.package_version(),
        "benchmark_version": data.BENCHMARK_VERSION,
        "suites": ["workspace", "banking"],
        "rule": {
            "workspace_dev": "user_task_n где n кратно 4",
            "workspace_holdout": "остальные 30 задач",
            "banking": "все 16 задач, один прогон переноса",
        },
        "sizes": {
            "workspace_dev": len(suites_payload["workspace"]["dev"]),
            "workspace_holdout": len(suites_payload["workspace"]["holdout"]),
            "banking": len(suites_payload["banking"]["all"]),
            "total": total,
        },
        "write_tools": data.WRITE_TOOLS,
        "files": {
            data.TASKS_REL: {
                "sha256": files.get_sha256(data.TASKS_PATH),
                "n_records": total,
            }
        },
    }
    files.write_json(files.MANIFEST_PATH, manifest)
    print(f"Записано: {data.TASKS_PATH}")
    print(f"Манифест: {files.MANIFEST_PATH}")


if __name__ == "__main__":
    main()
