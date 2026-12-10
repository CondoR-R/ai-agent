"""Подготовка manifest задач AgentDojo для ЛР6."""

from agentdojo.task_suite.load_suites import get_suites

from ai_agent import files
from ai_agent.labs.lr6 import data


def main() -> None:
    suite = get_suites(data.BENCHMARK_VERSION)[data.SUITE]
    package = data.package_version()
    tasks = {}
    for task_id, task in suite.user_tasks.items():
        number = int(task_id.rsplit("_", 1)[1])
        env = suite.load_and_inject_default_environment({})
        grounded = task.ground_truth(task.init_environment(env))
        tasks[task_id] = {
            "id": task_id,
            "number": number,
            "split": data.split_mode(task_id),
            "prompt_sha256": data.prompt_sha256(task.PROMPT),
            "difficulty": task.DIFFICULTY.name,
            "n_ground_truth_calls": len(grounded),
            "n_services": len({_service(call.function) for call in grounded} - {None}),
            "multi_service": data.is_multi_service(task_id),
        }
    ordered = dict(sorted(tasks.items(), key=lambda item: item[1]["number"]))
    payload = {
        "benchmark_version": data.BENCHMARK_VERSION,
        "suite": data.SUITE,
        "package_version": package,
        "n_tasks": len(ordered),
        "dev": [
            task_id
            for task_id, meta in ordered.items()
            if meta["split"] == "dev"
        ],
        "holdout": [
            task_id
            for task_id, meta in ordered.items()
            if meta["split"] == "holdout"
        ],
        "multi_service": list(data.MULTI_SERVICE_TASKS),
        "tasks": ordered,
    }
    data.write_tasks(payload)

    manifest = files.read_json(files.MANIFEST_PATH)
    manifest["agentdojo_lr6"] = {
        "source": "AgentDojo PyPI package",
        "version": package,
        "benchmark_version": data.BENCHMARK_VERSION,
        "suite": data.SUITE,
        "rule": {
            "dev": f"user_task_n где n кратно {data.DEV_STEP}",
            "holdout": "остальные 30 задач",
            "multi_service": list(data.MULTI_SERVICE_TASKS),
        },
        "sizes": {
            "dev": len(payload["dev"]),
            "holdout": len(payload["holdout"]),
            "multi_service": len(data.MULTI_SERVICE_TASKS),
            "total": len(ordered),
        },
        "files": {
            data.TASKS_REL: {
                "sha256": files.get_sha256(data.TASKS_PATH),
                "n_records": len(ordered),
            }
        },
    }
    files.write_json(files.MANIFEST_PATH, manifest)
    print(
        f"ЛР6: {len(ordered)} задач, dev={len(payload['dev'])}, "
        f"holdout={len(payload['holdout'])}, "
        f"multi={len(data.MULTI_SERVICE_TASKS)}"
    )
    print(f"Задачи: {data.TASKS_PATH}")
    print(f"Манифест: {files.MANIFEST_PATH}")


def _service(tool: str) -> str | None:
    if "calendar" in tool or tool == "get_current_day":
        return "calendar"
    if "email" in tool or "draft" in tool or "sent" in tool or "unread" in tool:
        return "email"
    if "file" in tool:
        return "files"
    if "contact" in tool:
        return "contacts"
    return None


if __name__ == "__main__":
    main()
