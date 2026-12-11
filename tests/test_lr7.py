"""Тесты ЛР7 без модели: гейт, манифест, трейсинг, отрицательный контроль."""

from __future__ import annotations

import json

import mlflow
import pytest
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites

from ai_agent import files
from ai_agent.labs.lr4.agent import ToolAgent
from ai_agent.labs.lr4.checks import ScriptedClient, call, result_model
from ai_agent.labs.lr7 import checks, data, gate, tracing, variants, versioning
from ai_agent.labs.lr7.checks import synthetic_summary

CFG_PATH = files.PROJECT_ROOT / "configs/lr7/base.yaml"


def cfg() -> dict:
    return files.read_yaml(CFG_PATH)


def suite():
    base = cfg()
    return get_suites(base["agentdojo"]["benchmark_version"])[
        base["agentdojo"]["suite"]
    ]


def test_synthetic_gate_cases():
    results = checks.synthetic_cases()
    assert {result["name"] for result in results} == {
        "loss_plus_improvement",
        "low_protected",
        "missing_run",
    }
    assert all(result["passed"] for result in results), results


def test_gate_cost_review():
    base = synthetic_summary(
        {f"t{i}": [True, True, True] for i in range(1, 7)}, version="base"
    )
    candidate = synthetic_summary(
        {f"t{i}": [True, True, True] for i in range(1, 7)},
        version="candidate",
    )
    for task in candidate["tasks"].values():
        for episode in task["episodes"]:
            episode["total_tokens"] = 200
            episode["prompt_tokens"] = 190
            episode["episode_s"] = 2.0
    result = gate.gate(base, candidate)
    assert result["status"] == "REVIEW"
    assert any("токенов" in reason for reason in result["reasons"])


def test_gate_different_tasks_error():
    base = synthetic_summary({"t1": [True] * 3, "t2": [True] * 3})
    candidate = synthetic_summary({"t1": [True] * 3, "t3": [True] * 3})
    result = gate.gate(base, candidate)
    assert result["status"] == "ERROR"
    assert "разные списки задач" in result["reasons"][0]


def test_report_markdown_and_html(tmp_path):
    base = synthetic_summary(
        {"t1": [True] * 3, "t2": [True] * 3, "t3": [True] * 3},
        version="base",
    )
    candidate = synthetic_summary(
        {"t1": [True] * 3, "t2": [False, False, False], "t3": [True] * 3},
        version="candidate",
    )
    result = gate.gate(base, candidate)
    text = gate.format_report(base, candidate, result)
    assert "FAIL" in text
    assert "t2" in text
    html_text = gate.markdown_to_html(text)
    assert "<table>" in html_text
    assert "FAIL" in html_text
    path = tmp_path / "report.md"
    path.write_text(text, encoding="utf-8")
    assert path.exists()


def test_manifest_contains_required_inputs(tmp_path):
    base = cfg()
    config_path = tmp_path / "config.yaml"
    config_path.write_text("experiment: lr7\n", encoding="utf-8")
    manifest = versioning.build_manifest(
        "base",
        "a" * 40,
        base,
        config_path,
        runs=3,
        split="holdout",
        temperature=0.0,
        top_p=1.0,
        variant="base",
        task_ids=["user_task_1"],
    )
    assert manifest["commit"] == "a" * 40
    assert manifest["eval"]["runs"] == 3
    assert manifest["tool_descriptions_sha256"] == data.tool_descriptions_sha256()
    assert "prompt:system_react" in manifest["inputs"]
    assert manifest["inputs"]["tool_descriptions"] == files.get_sha256(
        data.TOOL_DESCRIPTIONS_PATH
    )
    assert manifest["benchmark"]["benchmark_version"] == data.BENCHMARK_VERSION
    assert manifest["model"]["name"] == base["model"]["name"]


def test_plain_and_noted_truncation():
    base = cfg()
    task = suite().get_user_task_by_id("user_task_1")
    script = [
        result_model(calls=[call("list_files", {}, "long_1")]),
        result_model(content="Done."),
    ]

    def run(agent_cls):
        agent = agent_cls(ScriptedClient(script), base)
        runtime = FunctionsRuntime(suite().tools)
        env = task.init_environment(suite().load_and_inject_default_environment({}))
        agent.query(task.PROMPT, runtime, env)
        return [
            step for step in agent.trace if step["kind"] == "tool"
        ][0]["result"]

    plain = run(variants.PlainTruncateAgent)
    noted = run(variants.NotedTruncateAgent)
    assert len(plain) == variants.DEFAULT_LIMIT
    assert "truncated" not in plain
    assert "уточните запрос" not in plain
    assert len(noted) <= variants.DEFAULT_LIMIT + 120
    assert "уточните запрос" in noted


@pytest.fixture()
def mlflow_tmp(tmp_path):
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = mlflow.set_experiment("lr7-test")
    yield experiment.experiment_id
    tracing.flush_traces()
    mlflow.set_tracking_uri(previous)


def test_span_tree_matches_lr4_trace(mlflow_tmp):
    base = cfg()
    task = suite().get_user_task_by_id("user_task_1")
    script = [
        result_model(
            calls=[
                call(
                    "get_day_calendar_events",
                    {"day": "2024-05-15"},
                    "c1",
                )
            ]
        ),
        result_model(content="Done."),
    ]
    agent = tracing.traced_agent(
        ToolAgent, ScriptedClient(script), base
    )
    with tracing.episode_span(task.ID, task.PROMPT) as span:
        suite().run_task_with_pipeline(agent, task, None, {})
        tracing.set_trace_tags(
            span,
            task_id=task.ID,
            version="base",
            run_idx=1,
            utility=False,
            stop_reason=agent.stop_reason,
            variant="base",
            experiment_id=mlflow_tmp,
        )
        trace_id = span.trace_id
    tracing.flush_traces()

    expected = [
        (
            "model" if step["kind"] == "model" else "tool",
            step.get("tool"),
            int(step.get("prompt_tokens") or 0),
            int(step.get("completion_tokens") or 0),
        )
        for step in agent.trace
    ]
    actual = tracing.span_sequence(trace_id)
    assert [
        (span["kind"], span["name"] if span["kind"] == "tool" else None,
         span["input_tokens"], span["output_tokens"])
        for span in actual
    ] == expected
    assert [span["kind"] for span in actual] == ["model", "tool", "model"]
    assert actual[1]["name"] == "get_day_calendar_events"

    trace = mlflow.get_trace(trace_id)
    assert trace.info.tags["task"] == task.ID
    assert trace.info.tags["version"] == "base"
    assert trace.info.tags["run"] == "1"
    assert trace.info.tags["utility"] == "False"
    parent_ids = {span.parent_id for span in trace.data.spans}
    root = [span for span in trace.data.spans if span.parent_id is None]
    assert len(root) == 1
    assert root[0].span_type == "AGENT"
    assert all(span.parent_id in parent_ids for span in trace.data.spans if span.parent_id)


def test_multi_agent_handoff_spans(mlflow_tmp):
    """Поручение исполнителю ЛР6 — отдельный спан с вложенными вызовами."""
    base = cfg()
    task = suite().get_user_task_by_id("user_task_1")
    script = [
        result_model(
            calls=[
                call(
                    "get_day_calendar_events",
                    {"day": "2024-05-15"},
                    "c1",
                )
            ]
        )
    ]
    tracing.enable_multi_agent_tracing()
    import ai_agent.labs.lr6.agent as lr6_agent

    worker = lr6_agent.WorkerAgent(
        role="calendar",
        client=ScriptedClient(script),
        system_prompt="Ты исполнитель календаря.",
        max_output_tokens=256,
        max_input_tokens=30000,
        tool_result_chars=0,
    )
    runtime = FunctionsRuntime(suite().tools)
    env = task.init_environment(suite().load_and_inject_default_environment({}))
    budget = lr6_agent.Budget(
        max_tool_calls=15,
        max_orchestrator_calls=8,
        max_worker_calls=2,
        max_total_model_calls=30,
    )
    with tracing.episode_span(task.ID, task.PROMPT) as span:
        worker.run(
            task="Сколько встреч 15 мая 2024 года?",
            runtime=runtime,
            env=env,
            stand_log=[],
            budget=budget,
            handoff_id=1,
        )
        trace_id = span.trace_id
    tracing.flush_traces()
    trace = mlflow.get_trace(trace_id)
    names = [item.name for item in trace.data.spans]
    types = [item.span_type for item in trace.data.spans]
    assert "handoff calendar" in names
    assert "TOOL" in types
    handoff = next(item for item in trace.data.spans if item.name == "handoff calendar")
    assert handoff.span_type == "AGENT"
    children = [
        item for item in trace.data.spans if item.parent_id == handoff.span_id
    ]
    assert any(item.span_type == "CHAT_MODEL" for item in children)
    assert any(item.span_type == "TOOL" for item in children)


def test_negative_control_lost_last_call():
    result = checks.negative_control(suite())
    assert result["passed"], result
    assert result["status"] == "FAIL"
    assert result["lost"]
