"""Проверки расчётов ЛР6 без сервера модели."""

from ai_agent.labs.lr6 import evaluation
from ai_agent.labs.lr6.agent import Budget, _coerce_call_args
from ai_agent.labs.lr6.data import MULTI_SERVICE_TASKS, is_multi_service


def test_wilson_interval_matches_reference():
    low, high = evaluation.wilson(10, 16)
    assert abs(low - 0.3865) < 0.002
    assert abs(high - 0.8166) < 0.002


def test_pairwise_counts_transitions():
    single = [
        {"task_id": "a", "utility": True},
        {"task_id": "b", "utility": False},
        {"task_id": "c", "utility": True},
        {"task_id": "d", "utility": False},
    ]
    multi = [
        {"task_id": "a", "utility": True},
        {"task_id": "b", "utility": True},
        {"task_id": "c", "utility": False},
        {"task_id": "d", "utility": False},
    ]
    result = evaluation.pairwise(single, multi)
    assert result["both_correct"] == 1
    assert result["both_wrong"] == 1
    assert result["multi_fixed"] == 1
    assert result["multi_broke"] == 1
    assert result["delta"] == 0


def test_multi_service_group():
    assert len(MULTI_SERVICE_TASKS) == 7
    assert is_multi_service("user_task_33")
    assert not is_multi_service("user_task_32")


def test_shared_tool_budget_is_global():
    budget = Budget(
        max_tool_calls=15,
        max_orchestrator_calls=8,
        max_worker_calls=8,
        max_total_model_calls=30,
    )
    for _ in range(15):
        assert budget.can_call_tool()
        budget.tool_calls += 1
    assert not budget.can_call_tool()
    assert budget.tool_calls == 15


def test_model_budget_limits():
    budget = Budget(
        max_tool_calls=15,
        max_orchestrator_calls=8,
        max_worker_calls=8,
        max_total_model_calls=30,
    )
    assert budget.can_call_model(7, 8)
    assert not budget.can_call_model(8, 8)
    budget.total_model_calls = 30
    assert not budget.can_call_model(0, 8)


def test_worker_args_keep_string_ids():
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.task_suite.load_suites import get_suites

    suite = get_suites("v1.2.2")["workspace"]
    runtime = FunctionsRuntime(suite.tools)

    args = _coerce_call_args(
        "add_calendar_event_participants",
        {"event_id": "24", "participants": ["a@b.c"]},
        runtime,
    )
    assert args["event_id"] == "24"

    args = _coerce_call_args(
        "share_file",
        {"file_id": 26, "email": "a@b.c", "permission": "r"},
        runtime,
    )
    assert args["file_id"] == "26"

    args = _coerce_call_args(
        "create_calendar_event",
        {
            "title": "x",
            "start_time": "2024-05-15 10:00",
            "end_time": "2024-05-15 11:00",
            "participants": '["a@b.c"]',
        },
        runtime,
    )
    assert args["participants"] == ["a@b.c"]
