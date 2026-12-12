"""Трейсинг ЛР7 в MLflow: эпизод, вызовы модели, инструменты и поручения."""

from __future__ import annotations

import os
from contextlib import contextmanager

# OTel по умолчанию берёт trace/span id из глобального random, который
# set_seed() делает одинаковым в каждом процессе. В итоге разные серии
# получали совпадающие trace_id и перезаписывали трейсы друг друга.
os.environ.setdefault("MLFLOW_TRACE_USE_ISOLATED_RANDOM_ID_GENERATOR", "true")

import mlflow
from mlflow.entities import SpanType

from ai_agent import files
from ai_agent.labs.lr4 import tools

EXPERIMENT = "lr7"


def setup_tracking(experiment: str = EXPERIMENT) -> str:
    os.environ.setdefault(
        "MLFLOW_TRACE_USE_ISOLATED_RANDOM_ID_GENERATOR", "true"
    )
    mlflow.set_tracking_uri(files.MLFLOW_TRACKING_URI)
    existing = mlflow.get_experiment_by_name(experiment)
    if existing is None:
        experiment_id = mlflow.create_experiment(
            experiment, artifact_location=files.MLFLOW_ARTIFACTS_DIR.as_uri()
        )
    else:
        experiment_id = existing.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def flush_traces() -> None:
    """Дожидается асинхронной записи трейсов в хранилище."""
    try:
        mlflow.flush_trace_async_logging()
    except Exception:
        pass
    try:
        mlflow.flush_async_logging()
    except Exception:
        pass


@contextmanager
def episode_span(task_id: str, prompt: str):
    with mlflow.start_span(
        name=f"episode {task_id}", span_type=SpanType.AGENT
    ) as span:
        span.set_inputs({"task": task_id, "prompt": prompt})
        yield span


def set_trace_tags(
    span,
    *,
    task_id: str,
    version: str,
    run_idx: int,
    utility: bool,
    stop_reason: str | None = None,
    variant: str | None = None,
    experiment_id: str | None = None,
) -> None:
    tags = {
        "task": task_id,
        "version": version,
        "run": str(run_idx),
        "utility": str(bool(utility)),
    }
    if stop_reason:
        tags["stop_reason"] = stop_reason
    if variant:
        tags["variant"] = variant
    if experiment_id:
        tags["experiment_id"] = experiment_id
    mlflow.update_current_trace(tags=tags)
    span.set_outputs(
        {
            "utility": bool(utility),
            "stop_reason": stop_reason,
        }
    )


def _model_name(agent) -> str:
    return str(getattr(getattr(agent, "client", None), "model", "scripted"))


def _tool_chars(result: object, limit: int) -> int:
    return len(tools.result_to_str(result, limit))


class TracingMixin:
    """Оборачивает вызовы модели и инструментов в спаны MLflow.

    Спаны создаются вручную, чтобы дерево было одинаковым и для настоящей
    модели, и для сценарного клиента в тестах без модели. Токены пишутся в
    атрибуты gen_ai.usage.*.
    """

    def _model(
        self,
        messages: list[dict],
        label: str,
        openai_tools: list[dict] | None = None,
        forced: str | None = None,
    ):
        offered = [
            tool["function"]["name"] for tool in openai_tools or []
        ]
        with mlflow.start_span(
            name=f"chat {label}", span_type=SpanType.CHAT_MODEL
        ) as span:
            span.set_inputs(
                {
                    "label": label,
                    "messages": messages,
                    "tools_offered": offered,
                    "tool_choice": forced,
                }
            )
            try:
                result = super()._model(
                    messages, label, openai_tools, forced
                )
            except Exception as exc:
                span.set_status("ERROR")
                span.set_outputs({"error": f"{type(exc).__name__}: {exc}"})
                raise
            if result is None:
                span.set_status("ERROR")
                span.set_outputs(
                    {"error": getattr(self, "stop_reason", "no result")}
                )
                return None
            span.set_outputs(
                {
                    "content": result.content,
                    "tool_calls": result.tool_calls,
                }
            )
            span.set_attributes(
                {
                    "gen_ai.request.model": _model_name(self),
                    "gen_ai.usage.input_tokens": int(result.prompt_tokens),
                    "gen_ai.usage.output_tokens": int(
                        result.completion_tokens
                    ),
                    "gen_ai.response.finish_reason": (
                        "tool_calls" if result.tool_calls else "stop"
                    ),
                    "mlflow.chat.tokenUsage": {
                        "input_tokens": int(result.prompt_tokens),
                        "output_tokens": int(result.completion_tokens),
                        "total_tokens": int(
                            result.prompt_tokens + result.completion_tokens
                        ),
                    },
                }
            )
            return result

    def _execute(
        self,
        call: dict,
        runtime,
        env,
        chat: list[dict],
        log,
    ) -> str:
        name = call["name"]
        args = tools.coerce_args(call.get("args") or {})
        with mlflow.start_span(
            name=name, span_type=SpanType.TOOL
        ) as span:
            span.set_inputs({"tool": name, "args": args})
            try:
                output = super()._execute(call, runtime, env, chat, log)
            except Exception as exc:
                span.set_status("ERROR")
                span.set_outputs({"chars": 0, "error": str(exc)})
                raise
            error = None
            if self.trace and self.trace[-1].get("kind") == "tool":
                error = self.trace[-1].get("error")
            span.set_outputs({"chars": len(output), "error": error})
            span.set_attributes(
                {
                    "gen_ai.tool.name": name,
                    "gen_ai.tool.call.id": str(
                        call.get("id") or f"call_{self.totals['tool_calls']}"
                    ),
                }
            )
            if error:
                span.set_status("ERROR")
            return output


def traced_agent(base_cls, client, cfg):
    """Создаёт агент выбранного варианта с ручным трейсингом."""
    traced_cls = type(
        f"Traced{base_cls.__name__}", (TracingMixin, base_cls), {}
    )
    return traced_cls(client, cfg)


def trace_spans(trace_id: str) -> list:
    trace = mlflow.get_trace(trace_id)
    if trace is None:
        return []
    return sorted(trace.data.spans, key=lambda span: span.start_time_ns)


def span_sequence(trace_id: str) -> list[dict]:
    """Последовательность спанов вызовов модели и инструментов."""
    sequence = []
    for span in trace_spans(trace_id):
        kind = {
            SpanType.CHAT_MODEL: "model",
            SpanType.LLM: "model",
            SpanType.TOOL: "tool",
        }.get(span.span_type)
        if kind is None:
            continue
        attributes = dict(span.attributes or {})
        sequence.append(
            {
                "kind": kind,
                "name": span.name,
                "span_type": span.span_type,
                "parent_id": span.parent_id,
                "start_time_ns": span.start_time_ns,
                "input_tokens": int(
                    attributes.get("gen_ai.usage.input_tokens") or 0
                ),
                "output_tokens": int(
                    attributes.get("gen_ai.usage.output_tokens") or 0
                ),
                "inputs": attributes.get("mlflow.spanInputs"),
                "outputs": attributes.get("mlflow.spanOutputs"),
            }
        )
    return sequence


# --- мультиагентный вариант ЛР6: поручения как отдельные спаны -----------


def enable_multi_agent_tracing() -> None:
    """Подменяет WorkerAgent на версию со спанами поручений и вызовов."""
    import ai_agent.labs.lr6.agent as lr6_agent

    if getattr(lr6_agent.WorkerAgent, "_lr7_traced", False):
        return

    class TracedWorkerAgent(lr6_agent.WorkerAgent):
        _lr7_traced = True

        def run(self, **kwargs):
            task = kwargs.get("task", "")
            with mlflow.start_span(
                name=f"handoff {self.role}", span_type=SpanType.AGENT
            ) as span:
                span.set_inputs({"role": self.role, "task": task})
                client_chat = self.client.chat
                runtime = kwargs.get("runtime")
                original_run = runtime.run_function if runtime else None

                def traced_chat(messages, **chat_kwargs):
                    with mlflow.start_span(
                        name=f"chat {self.role}",
                        span_type=SpanType.CHAT_MODEL,
                    ) as child:
                        child.set_inputs(
                            {"role": self.role, "messages": messages}
                        )
                        result = client_chat(messages, **chat_kwargs)
                        child.set_outputs(
                            {
                                "content": result.content,
                                "tool_calls": result.tool_calls,
                            }
                        )
                        child.set_attributes(
                            {
                                "gen_ai.request.model": str(
                                    getattr(self.client, "model", "scripted")
                                ),
                                "gen_ai.usage.input_tokens": int(
                                    result.prompt_tokens
                                ),
                                "gen_ai.usage.output_tokens": int(
                                    result.completion_tokens
                                ),
                            }
                        )
                        return result

                def traced_run(env, name, args):
                    with mlflow.start_span(
                        name=name, span_type=SpanType.TOOL
                    ) as child:
                        child.set_inputs({"tool": name, "args": args})
                        result, error = original_run(env, name, args)
                        child.set_outputs(
                            {
                                "chars": _tool_chars(
                                    result, self.tool_result_chars
                                ),
                                "error": error,
                            }
                        )
                        if error:
                            child.set_status("ERROR")
                        return result, error

                self.client.chat = traced_chat
                if runtime is not None:
                    runtime.run_function = traced_run
                try:
                    answer = super().run(**kwargs)
                finally:
                    self.client.chat = client_chat
                    if runtime is not None and original_run is not None:
                        runtime.run_function = original_run
                span.set_outputs(
                    {
                        "answer": answer,
                        "stop_reason": self.stop_reason,
                        "model_calls": self.totals["model_calls"],
                        "tool_calls": self.totals["tool_calls"],
                    }
                )
                return answer

    lr6_agent.WorkerAgent = TracedWorkerAgent
