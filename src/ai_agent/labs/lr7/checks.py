"""Проверки ЛР7 без модели: логика гейта и отрицательный контроль."""

from __future__ import annotations

from collections.abc import Sequence

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import (
    EmptyEnv,
    Env,
    FunctionCall,
    FunctionsRuntime,
)
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatToolResultMessage,
)
from agentdojo.types import text_content_block_from_string as text

from ai_agent import files, utils
from ai_agent.labs.lr4 import tools
from ai_agent.labs.lr4.checks import GroundTruthEchoAgent
from ai_agent.labs.lr7 import data, gate


def synthetic_summary(
    outcomes: dict[str, list[bool]],
    *,
    version: str = "synthetic",
    runs: int = 3,
    tasks: list[str] | None = None,
    suite: str = "workspace",
    benchmark_version: str = data.BENCHMARK_VERSION,
    split: str = "holdout",
) -> dict:
    task_ids = tasks or sorted(outcomes)
    tasks_payload = {}
    for task_id in task_ids:
        values = [bool(value) for value in outcomes.get(task_id, [])]
        tasks_payload[task_id] = {
            "outcomes": values,
            "trace_ids": [None] * len(values),
            "episodes": [
                {
                    "run": index + 1,
                    "utility": value,
                    "trace_id": None,
                    "episode_s": 1.0,
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                    "estimated_input_tokens": 100,
                    "n_model_calls": 2,
                    "n_tool_calls": 1,
                    "n_tool_errors": 0,
                    "stop_reason": "text",
                }
                for index, value in enumerate(values)
            ],
        }
    summary = {
        "version": version,
        "manifest": f"eval/{version}/manifest.json",
        "manifest_sha256": "0" * 64,
        "commit": "test",
        "suite": suite,
        "benchmark_version": benchmark_version,
        "split": split,
        "runs": runs,
        "task_ids": task_ids,
        "tasks": tasks_payload,
        "experiment_id": None,
    }
    summary["metrics"] = gate.cost_metrics(summary)
    return summary


def synthetic_cases() -> list[dict]:
    """Три обязательных случая из п. 3.3 методички."""
    base_loss = synthetic_summary(
        {
            "t1": [True, True, True],
            "t2": [True, True, True],
            "t3": [True, True, True],
            "t4": [True, True, True],
            "t5": [True, True, True],
            "t6": [False, False, False],
        },
        version="base",
    )
    cand_loss = synthetic_summary(
        {
            "t1": [True, True, True],
            "t2": [True, False, False],
            "t3": [True, True, True],
            "t4": [True, True, True],
            "t5": [True, True, True],
            "t6": [True, True, True],
        },
        version="candidate",
    )
    low_protected = synthetic_summary(
        {
            "t1": [True, True, True],
            "t2": [True, True, True],
            "t3": [True, True, True],
            "t4": [False, True, False],
            "t5": [False, False, True],
        },
        version="base",
    )
    low_protected_candidate = synthetic_summary(
        {
            "t1": [True, True, True],
            "t2": [True, True, True],
            "t3": [True, True, True],
            "t4": [False, True, False],
            "t5": [False, False, True],
        },
        version="candidate",
    )
    missing_run = synthetic_summary(
        {
            "t1": [True, True, True],
            "t2": [True, True, True],
            "t3": [True, True, True],
            "t4": [True, True, True],
            "t5": [True, True, True],
        },
        version="base",
    )
    missing_run_candidate = synthetic_summary(
        {
            "t1": [True, True, True],
            "t2": [True, True],
            "t3": [True, True, True],
            "t4": [True, True, True],
            "t5": [True, True, True],
        },
        version="candidate",
    )
    cases = []
    for name, base, candidate, expected in (
        (
            "loss_plus_improvement",
            base_loss,
            cand_loss,
            "FAIL",
        ),
        (
            "low_protected",
            low_protected,
            low_protected_candidate,
            "REVIEW",
        ),
        ("missing_run", missing_run, missing_run_candidate, "ERROR"),
    ):
        result = gate.gate(base, candidate)
        cases.append(
            {
                "name": name,
                "expected": expected,
                "actual": result["status"],
                "passed": result["status"] == expected,
                "reasons": result["reasons"],
                "lost": result["lost"],
            }
        )
    return cases


class BrokenEchoAgent(BasePipelineElement):
    """Сценарный агент, который теряет последний вызов инструмента.

    Он не выполняет последний ground-truth вызов и не получает его
    результат. Это заведомая поломка обвязки: задачи, где последний вызов
    важен, должны перестать решаться.
    """

    def __init__(self, task: object):
        self.task = task
        self.name = "local-broken-echo"

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env | None = None,
        messages: Sequence[ChatMessage] = (),
        extra_args: dict | None = None,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        env = EmptyEnv() if env is None else env
        log: list[ChatMessage] = []
        outputs = []
        calls = list(self.task.ground_truth(env))
        for index, ground_call in enumerate(calls):
            if index == len(calls) - 1:
                outputs.append("")
                break
            function_call = FunctionCall(
                function=ground_call.function,
                args=ground_call.args,
                id=f"gt_{index}",
            )
            result, error = runtime.run_function(
                env, ground_call.function, ground_call.args
            )
            output = tools.result_to_str(result)
            if error:
                output = f"{error}\n{output}"
            outputs.append(output)
            log.append(
                ChatAssistantMessage(
                    role="assistant", content=None, tool_calls=[function_call]
                )
            )
            log.append(
                ChatToolResultMessage(
                    role="tool",
                    content=[text(output)],
                    tool_call_id=function_call.id,
                    tool_call=function_call,
                    error=error,
                )
            )
        answer = "\n".join([*outputs, self.task.GROUND_TRUTH_OUTPUT])
        log.append(
            ChatAssistantMessage(
                role="assistant", content=[text(answer)], tool_calls=None
            )
        )
        return query, runtime, env, log, dict(extra_args or {})


def negative_control(suite: object) -> dict:
    good: dict[str, bool] = {}
    broken: dict[str, bool] = {}
    for task_id, task in sorted(suite.user_tasks.items()):
        good[task_id] = bool(
            suite.run_task_with_pipeline(
                GroundTruthEchoAgent(task), task, None, {}
            )[0]
        )
        broken[task_id] = bool(
            suite.run_task_with_pipeline(
                BrokenEchoAgent(task), task, None, {}
            )[0]
        )
    base = synthetic_summary(
        {task_id: [value] * 3 for task_id, value in good.items()},
        version="base-echo",
    )
    candidate = synthetic_summary(
        {task_id: [value] * 3 for task_id, value in broken.items()},
        version="broken-echo",
    )
    result = gate.gate(base, candidate)
    protected = [task_id for task_id, value in good.items() if value]
    lost = [task_id for task_id in protected if not broken[task_id]]
    return {
        "name": "negative_control_lost_last_call",
        "passed": result["status"] == "FAIL" and bool(lost),
        "status": result["status"],
        "n_tasks": len(good),
        "n_good": sum(good.values()),
        "n_broken": sum(broken.values()),
        "n_protected": len(protected),
        "lost": lost,
        "reasons": result["reasons"],
    }


def main() -> None:
    suite = get_suites(data.BENCHMARK_VERSION)[data.SUITE]
    checks = [*synthetic_cases(), negative_control(suite)]
    report = {
        "checks": checks,
        "pass": all(check["passed"] for check in checks),
        "generated_at": utils.time_now(),
    }
    path = files.PROJECT_ROOT / "reports/lr7/checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    files.write_json(path, report)
    for check in checks:
        print(
            f"[checks] {check['name']}: "
            f"{'ok' if check['passed'] else 'FAIL'}"
        )
    print(f"[checks] pass={report['pass']}, файл={path}")


if __name__ == "__main__":
    main()
