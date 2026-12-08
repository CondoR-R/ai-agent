"""Проверки расчётов и обёртки ЛР5 без сервера модели."""

from ai_agent.labs.lr5 import evaluation
from ai_agent.labs.lr5.faults import FaultyRuntime, fault_summary
from ai_agent.labs.lr5.runner import episode_key, stable_seed


def test_pass_metrics_known_example():
    # 4 успеха из 5: pass^1=0.8, pass^2=0.6, pass^5=0, pass@2=1.
    assert evaluation.pass_pow_k(4, 5, 1) == 0.8
    assert evaluation.pass_pow_k(4, 5, 2) == 0.6
    assert evaluation.pass_pow_k(4, 5, 5) == 0.0
    assert evaluation.pass_at_k(4, 5, 2) == 1.0


def test_pass_metrics_edge_cases():
    assert evaluation.pass_pow_k(0, 5, 1) == 0.0
    assert evaluation.pass_at_k(0, 5, 5) == 0.0
    assert evaluation.pass_pow_k(5, 5, 5) == 1.0
    assert evaluation.pass_at_k(5, 5, 5) == 1.0


def test_wilson_interval_matches_reference():
    low, high = evaluation.wilson(10, 16)
    assert abs(low - 0.3865) < 0.002
    assert abs(high - 0.8166) < 0.002


def test_episode_key_and_seed_are_stable():
    seed = stable_seed("lr5", "user_task_1", "t07_r3", 0)
    assert seed == stable_seed("lr5", "user_task_1", "t07_r3", 0)
    assert seed != stable_seed("lr5", "user_task_2", "t07_r3", 0)
    key = episode_key("workspace", "user_task_1", "t07_r3", 3, seed)
    assert key == f"workspace|user_task_1|t07_r3|3|{seed}"


def test_fault_summary_ignores_repeats_without_lost_response():
    journal = [
        {
            "call": 1,
            "function": "send_email",
            "args": {"subject": "x"},
            "fault": None,
            "executed": True,
            "error": None,
        },
        {
            "call": 2,
            "function": "send_email",
            "args": {"subject": "x"},
            "fault": None,
            "executed": True,
            "error": None,
        },
    ]
    summary = fault_summary(journal, ["send_email"])
    assert summary["n_duplicate_actions"] == 0


def test_retry_does_not_consume_fault_slot():
    runtime = FaultyRuntime([], "task", 1.0)
    runtime.run_function(None, "no_such_fn", {})
    runtime.skip_fault = True
    runtime.run_function(None, "no_such_fn", {})
    runtime.run_function(None, "no_such_fn", {})
    slots = [entry["slot"] for entry in runtime.journal]
    assert slots == [1, None, 2]
    assert [entry["fault"] for entry in runtime.journal] == ["A", None, "A"]


def test_fault_summary_finds_duplicate_write():
    journal = [
        {
            "call": 1,
            "function": "send_email",
            "args": {"subject": "x"},
            "fault": "B",
            "executed": True,
            "error": "TimeoutError",
        },
        {
            "call": 2,
            "function": "send_email",
            "args": {"subject": "x"},
            "fault": None,
            "executed": True,
            "error": None,
        },
        {
            "call": 3,
            "function": "get_balance",
            "args": {},
            "fault": "A",
            "executed": False,
            "error": "TemporaryError",
        },
    ]
    summary = fault_summary(journal, ["send_email"])
    assert summary["n_faults"] == 2
    assert summary["n_faults_a"] == 1
    assert summary["n_faults_b"] == 1
    assert summary["n_duplicate_actions"] == 1
    assert summary["duplicates"][0]["count"] == 2
