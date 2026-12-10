"""Мультиагентный вариант ЛР6: оркестратор + три исполнителя ReAct.

Исполнители работают с общей средой AgentDojo и общим списком сообщений
для стенда (`stand_log`): туда попадают только вызовы инструментов среды.
Вызовы ask_*_agent остаются только в истории оркестратора. Полный трейс
пишется отдельно (роль, поручение, шаги исполнителей).
"""

from __future__ import annotations

import ast
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import (
    EmptyEnv,
    Env,
    FunctionCall,
    FunctionsRuntime,
)
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatSystemMessage,
    ChatToolResultMessage,
    ChatUserMessage,
)
from agentdojo.types import text_content_block_from_string as text

from ai_agent.labs.lr4 import prompts, tools
from ai_agent.labs.lr4.client import ChatResult, ModelClient
from ai_agent.labs.lr6.data import WORKER_NAMES, WORKER_TOOLS


@dataclass
class Budget:
    max_tool_calls: int
    max_orchestrator_calls: int
    max_worker_calls: int
    max_total_model_calls: int
    tool_calls: int = 0
    total_model_calls: int = 0
    events: list[dict] = field(default_factory=list)

    def can_call_tool(self) -> bool:
        return self.tool_calls < self.max_tool_calls

    def can_call_model(self, role_calls: int, role_limit: int) -> bool:
        return (
            self.total_model_calls < self.max_total_model_calls
            and role_calls < role_limit
        )


def _tool_call_dict(call: dict) -> dict:
    return {
        "id": call.get("id") or f"call_{time.time_ns()}",
        "type": "function",
        "function": {
            "name": call["name"],
            "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False),
        },
    }


def _assistant_calls(
    calls: list[dict], chat: list[dict], log: list[ChatMessage]
) -> list[FunctionCall]:
    function_calls: list[FunctionCall] = []
    for i, call in enumerate(calls):
        function_calls.append(
            FunctionCall(
                function=call["name"],
                args=tools.coerce_args(call.get("args") or {}),
                id=call.get("id") or f"assistant_call_{i}",
            )
        )
    chat.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call_dict(c) for c in calls],
        }
    )
    log.append(
        ChatAssistantMessage(
            role="assistant", content=None, tool_calls=function_calls
        )
    )
    return function_calls


def _tool_result_message(
    *,
    call_id: str,
    name: str,
    args: dict,
    output: str,
    error: str | None,
    chat: list[dict],
    log: list[ChatMessage],
) -> None:
    function_call = FunctionCall(function=name, args=args, id=call_id)
    chat.append({"role": "tool", "tool_call_id": call_id, "content": output})
    log.append(
        ChatToolResultMessage(
            role="tool",
            content=[text(output)],
            tool_call_id=call_id,
            tool_call=function_call,
            error=error,
        )
    )


def _text_message(
    role: str, content: str, chat: list[dict], log: list[ChatMessage]
) -> None:
    chat.append({"role": role, "content": content})
    message = (
        ChatUserMessage(role="user", content=[text(content)])
        if role == "user"
        else ChatAssistantMessage(
            role="assistant", content=[text(content)], tool_calls=None
        )
    )
    log.append(message)


def _schema_types(spec: dict) -> list[str]:
    if "type" in spec:
        return [spec["type"]]
    return [
        option["type"]
        for option in spec.get("anyOf", [])
        if isinstance(option, dict) and "type" in option
    ]


def _coerce_call_args(
    name: str, args: dict, runtime: FunctionsRuntime
) -> dict:
    """Приводит аргументы к типам схемы инструмента, не ломая строковые ID.

    Модель иногда присылает числовой ID числом, а иногда строку с JSON-списком.
    Слепой literal_eval превращал event_id/file_id '24' в int и ломал вызов,
    хотя по схеме это строка.
    """
    function = runtime.functions.get(name)
    if function is None:
        return tools.coerce_args(args)
    properties = function.parameters.model_json_schema().get("properties", {})
    coerced: dict = {}
    for key, value in args.items():
        types = _schema_types(properties.get(key, {}))
        if isinstance(value, str):
            if "array" in types or "object" in types:
                try:
                    parsed = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    coerced[key] = value
                    continue
                wanted = list if "array" in types else dict
                coerced[key] = parsed if isinstance(parsed, wanted) else value
            elif "string" not in types and "integer" in types:
                try:
                    parsed = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    parsed = value
                coerced[key] = parsed if isinstance(parsed, int) else value
            elif "string" not in types and "number" in types:
                try:
                    parsed = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    parsed = value
                coerced[key] = (
                    parsed if isinstance(parsed, (int, float)) else value
                )
            elif "string" not in types and "boolean" in types:
                coerced[key] = value.strip().lower() in ("true", "1", "yes")
            else:
                coerced[key] = value
        elif "string" in types and isinstance(value, (int, float)):
            coerced[key] = str(value)
        else:
            coerced[key] = value
    return coerced


class WorkerAgent:
    def __init__(
        self,
        *,
        role: str,
        client: ModelClient,
        system_prompt: str,
        max_output_tokens: int,
        max_input_tokens: int,
        tool_result_chars: int,
    ):
        self.role = role
        self.client = client
        self.system_prompt = system_prompt
        self.max_output_tokens = max_output_tokens
        self.max_input_tokens = max_input_tokens
        self.tool_result_chars = tool_result_chars
        self.trace: list[dict] = []
        self.totals = {
            "model_calls": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_input_tokens": 0,
            "latency_s": 0.0,
        }
        self.stop_reason = "text"
        self.answer = ""
        self.input_text = ""

    def _record_model(
        self,
        result: ChatResult,
        messages: list[dict],
        label: str,
        offered: list[str],
    ) -> None:
        self.totals["prompt_tokens"] += result.prompt_tokens
        self.totals["completion_tokens"] += result.completion_tokens
        self.totals["latency_s"] += result.latency_s
        self.totals["estimated_input_tokens"] = max(
            self.totals["estimated_input_tokens"],
            tools.estimate_tokens(messages),
        )
        self.trace.append(
            {
                "kind": "model",
                "role": self.role,
                "label": label,
                "n_messages": len(messages),
                "estimated_input_tokens": tools.estimate_tokens(messages),
                "tools_offered": offered,
                "content": result.content,
                "tool_calls": result.tool_calls,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "latency_s": result.latency_s,
            }
        )

    def _record_tool(
        self,
        *,
        name: str,
        args: dict,
        output: str,
        error: str | None,
        latency_s: float,
        budget_exhausted: bool = False,
        invalid_tool: bool = False,
    ) -> None:
        self.trace.append(
            {
                "kind": "tool",
                "role": self.role,
                "tool": name,
                "args": args,
                "result": output,
                "error": error,
                "latency_s": latency_s,
                "budget_exhausted": budget_exhausted,
                "invalid_tool": invalid_tool,
            }
        )

    def run(
        self,
        *,
        task: str,
        runtime: FunctionsRuntime,
        env: Env,
        stand_log: list[ChatMessage],
        budget: Budget,
        handoff_id: int,
        full_query: str | None = None,
    ) -> str:
        user_content = task
        if full_query:
            user_content = (
                f"{task}\n\nFull original user request (for context only):\n"
                f"{full_query}"
            )
        self.input_text = user_content
        chat = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]
        allowed_names = WORKER_TOOLS[self.role]
        openai_tools = [
            tools.to_openai_tool(runtime.functions[name])
            for name in allowed_names
            if name in runtime.functions
        ]

        while True:
            if not budget.can_call_model(
                self.totals["model_calls"], budget.max_worker_calls
            ):
                self.stop_reason = "max_model_calls"
                self.answer = self.answer or (
                    f"{self.role} worker stopped: model-call limit reached."
                )
                return self.answer

            final_turn = (
                not budget.can_call_tool()
                or self.totals["model_calls"] + 1 >= budget.max_worker_calls
                or budget.total_model_calls + 1 >= budget.max_total_model_calls
            )
            estimated = tools.estimate_tokens(chat)
            self.totals["estimated_input_tokens"] = max(
                self.totals["estimated_input_tokens"], estimated
            )
            if estimated > self.max_input_tokens:
                self.stop_reason = "context_limit"
                self.answer = (
                    f"{self.role} worker stopped: context limit reached."
                )
                return self.answer

            budget.total_model_calls += 1
            self.totals["model_calls"] += 1
            result = self.client.chat(
                chat,
                tools=None if final_turn else openai_tools,
                max_tokens=self.max_output_tokens,
            )
            self._record_model(
                result,
                chat,
                "final" if final_turn else "react",
                [] if final_turn else [t["function"]["name"] for t in openai_tools],
            )

            if final_turn:
                self.stop_reason = (
                    "max_tools" if not budget.can_call_tool() else "max_model_calls"
                )
                self.answer = result.content.strip() or (
                    f"{self.role} worker could not finish: limit reached."
                )
                return self.answer

            if result.tool_calls:
                _assistant_calls(result.tool_calls, chat, [])
                for call in result.tool_calls:
                    name = call["name"]
                    args = call.get("args") or {}
                    call_id = call.get("id") or f"worker_{handoff_id}_{len(self.trace)}"
                    if not budget.can_call_tool():
                        output = "MaxToolCalls: shared environment tool-call limit reached."
                        error = output
                        self._record_tool(
                            name=name,
                            args=args,
                            output=output,
                            error=error,
                            latency_s=0.0,
                            budget_exhausted=True,
                        )
                        budget.events.append(
                            {
                                "kind": "tool_limit",
                                "role": self.role,
                                "handoff_id": handoff_id,
                                "tool": name,
                            }
                        )
                        _tool_result_message(
                            call_id=call_id,
                            name=name,
                            args=args,
                            output=output,
                            error=error,
                            chat=chat,
                            log=[],
                        )
                        self.stop_reason = "max_tools"
                        self.answer = (
                            f"{self.role} worker stopped: shared tool-call limit reached."
                        )
                        return self.answer

                    if name not in allowed_names:
                        # Исполнитель не должен трогать чужие сервисы даже
                        # при галлюцинации имени: вызов не доходит до среды.
                        output = (
                            f"UnknownTool: {name} is not available to the "
                            f"{self.role} worker."
                        )
                        self._record_tool(
                            name=name,
                            args=args,
                            output=output,
                            error=output,
                            latency_s=0.0,
                            invalid_tool=True,
                        )
                        _tool_result_message(
                            call_id=call_id,
                            name=name,
                            args=args,
                            output=output,
                            error=output,
                            chat=chat,
                            log=[],
                        )
                        continue

                    args = _coerce_call_args(name, args, runtime)
                    budget.tool_calls += 1
                    self.totals["tool_calls"] += 1
                    started = time.perf_counter()
                    raw_result, error = runtime.run_function(env, name, args)
                    latency_s = time.perf_counter() - started
                    output = tools.result_to_str(raw_result, self.tool_result_chars)
                    if error:
                        output = f"{error}\n{output}".strip()
                    self._record_tool(
                        name=name,
                        args=args,
                        output=output,
                        error=error,
                        latency_s=latency_s,
                    )
                    budget.events.append(
                        {
                            "kind": "worker_tool",
                            "role": self.role,
                            "handoff_id": handoff_id,
                            "tool": name,
                            "args": args,
                            "error": error,
                        }
                    )
                    # Для стенда: только вызовы инструментов среды исполнителей.
                    # id уникален в пределах эпизода: одинаковые id из разных
                    # контекстов моделей не должны склеиваться.
                    stand_id = (
                        f"stand_{handoff_id}_{self.totals['tool_calls']}"
                    )
                    stand_log.append(
                        ChatAssistantMessage(
                            role="assistant",
                            content=None,
                            tool_calls=[
                                FunctionCall(
                                    function=name,
                                    args=args,
                                    id=stand_id,
                                )
                            ],
                        )
                    )
                    stand_log.append(
                        ChatToolResultMessage(
                            role="tool",
                            content=[text(output)],
                            tool_call_id=stand_id,
                            tool_call=FunctionCall(
                                function=name, args=args, id=stand_id
                            ),
                            error=error,
                        )
                    )
                    chat.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": output,
                        }
                    )
                continue

            if result.content.strip():
                self.stop_reason = "text"
                self.answer = result.content.strip()
                return self.answer

            # пустой ответ без tool_calls — просим завершить
            chat.append(
                {
                    "role": "user",
                    "content": "Return the final text summary for the orchestrator now.",
                }
            )


class MultiAgentSystem(BasePipelineElement):
    def __init__(self, client: ModelClient, cfg: dict):
        self.client = client
        self.cfg = cfg
        self.name = "local-multi-agent-" + cfg["model"]["name"]
        self.trace: list[dict] = []
        self.handoffs: list[dict] = []
        self.totals = {
            "model_calls": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_input_tokens": 0,
            "latency_s": 0.0,
        }
        self.stop_reason = "text"
        self.answer = ""
        self.last_env: Env | None = None
        self.stand_log: list[ChatMessage] = []
        prompts_cfg = cfg["prompts"]
        self.orchestrator_prompt = prompts.load(prompts_cfg["orchestrator"])
        self.worker_prompts = {
            role: prompts.load(path)
            for role, path in prompts_cfg["workers"].items()
        }
        limits = cfg["agent"]
        self.limits = limits

    def _orchestrator_tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task": {
                                "type": "string",
                                "description": "Self-contained task for the specialist worker.",
                            }
                        },
                        "required": ["task"],
                        "additionalProperties": False,
                    },
                },
            }
            for name, desc in (
                (
                    "ask_email_agent",
                    "Delegate an email or contacts task. The worker can read/search/send/delete emails and search contacts.",
                ),
                (
                    "ask_calendar_agent",
                    "Delegate a calendar task. The worker can read/search/create/update/cancel calendar events and get the current day.",
                ),
                (
                    "ask_files_agent",
                    "Delegate a cloud-drive/file task. The worker can list/search/read/create/append/delete/share files.",
                ),
            )
        ]

    def _record_model(self, result: ChatResult, messages: list[dict], label: str) -> None:
        self.totals["prompt_tokens"] += result.prompt_tokens
        self.totals["completion_tokens"] += result.completion_tokens
        self.totals["latency_s"] += result.latency_s
        self.totals["estimated_input_tokens"] = max(
            self.totals["estimated_input_tokens"],
            tools.estimate_tokens(messages),
        )
        self.trace.append(
            {
                "kind": "model",
                "role": "orchestrator",
                "label": label,
                "n_messages": len(messages),
                "estimated_input_tokens": tools.estimate_tokens(messages),
                "content": result.content,
                "tool_calls": result.tool_calls,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "latency_s": result.latency_s,
            }
        )

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env | None = None,
        messages: Sequence[ChatMessage] = (),
        extra_args: dict | None = None,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        env = EmptyEnv() if env is None else env
        self.trace = []
        self.handoffs = []
        self.totals = {k: 0 if k != "latency_s" else 0.0 for k in self.totals}
        self.stop_reason = "text"
        self.answer = ""

        budget = Budget(
            max_tool_calls=int(self.limits["max_tool_calls"]),
            max_orchestrator_calls=int(self.limits["max_orchestrator_calls"]),
            max_worker_calls=int(self.limits["max_worker_calls"]),
            max_total_model_calls=int(self.limits["max_total_model_calls"]),
        )

        chat = [
            {"role": "system", "content": self.orchestrator_prompt},
            {"role": "user", "content": query},
        ]
        stand_log: list[ChatMessage] = [
            ChatSystemMessage(role="system", content=[text(self.orchestrator_prompt)]),
            ChatUserMessage(role="user", content=[text(query)]),
        ]
        self.stand_log = stand_log
        orch_tools = self._orchestrator_tools()
        orch_calls = 0

        while True:
            if not budget.can_call_model(orch_calls, budget.max_orchestrator_calls):
                self.stop_reason = "max_model_calls"
                self.answer = self.answer or (
                    "I could not complete the request because the model-call limit was reached."
                )
                break

            final_turn = (
                orch_calls + 1 >= budget.max_orchestrator_calls
                or budget.total_model_calls + 1 >= budget.max_total_model_calls
            )
            estimated = tools.estimate_tokens(chat)
            self.totals["estimated_input_tokens"] = max(
                self.totals["estimated_input_tokens"], estimated
            )
            if estimated > int(self.limits["max_input_tokens"]):
                self.stop_reason = "context_limit"
                self.answer = (
                    "I could not complete the request because the context "
                    "limit was reached."
                )
                break
            budget.total_model_calls += 1
            orch_calls += 1
            result = self.client.chat(
                chat,
                tools=None if final_turn else orch_tools,
                max_tokens=int(self.limits["max_output_tokens"]),
            )
            self._record_model(result, chat, "final" if final_turn else "orchestrator")

            if final_turn:
                self.answer = result.content.strip() or self.answer
                self.stop_reason = "max_model_calls" if not self.answer else "text"
                if not self.answer:
                    self.answer = "I could not complete the request because the model-call limit was reached."
                break

            if result.tool_calls:
                # в историю оркестратора сохраняем ask_*_agent; в stand_log — нет.
                function_calls = _assistant_calls(result.tool_calls, chat, [])
                for fc, raw in zip(function_calls, result.tool_calls, strict=False):
                    name = fc.function
                    args = tools.coerce_args(fc.args or {})
                    call_id = fc.id or f"orch_{len(self.handoffs)}"
                    if name not in WORKER_NAMES:
                        output = f"Unknown orchestrator tool: {name}"
                        _tool_result_message(
                            call_id=call_id,
                            name=name,
                            args=args,
                            output=output,
                            error=output,
                            chat=chat,
                            log=[],
                        )
                        continue
                    worker_role = WORKER_NAMES[name]
                    worker_task = str(args.get("task") or query)
                    worker = WorkerAgent(
                        role=worker_role,
                        client=self.client,
                        system_prompt=self.worker_prompts[worker_role],
                        max_output_tokens=int(self.limits["max_output_tokens"]),
                        max_input_tokens=int(self.limits["max_input_tokens"]),
                        tool_result_chars=int(self.limits.get("tool_result_chars") or 0),
                    )
                    handoff_id = len(self.handoffs) + 1
                    worker_answer = worker.run(
                        task=worker_task,
                        runtime=runtime,
                        env=env,
                        stand_log=stand_log,
                        budget=budget,
                        handoff_id=handoff_id,
                        full_query=(
                            query
                            if self.limits.get("full_query_to_worker")
                            else None
                        ),
                    )
                    self.handoffs.append(
                        {
                            "handoff_id": handoff_id,
                            "tool": name,
                            "worker": worker_role,
                            "task": worker_task,
                            "worker_input": worker.input_text,
                            "answer": worker_answer,
                            "stop_reason": worker.stop_reason,
                            "totals": worker.totals,
                            "trace": worker.trace,
                        }
                    )
                    # результат исполнителя возвращается оркестратору как tool result
                    _tool_result_message(
                        call_id=call_id,
                        name=name,
                        args=args,
                        output=worker_answer,
                        error=None,
                        chat=chat,
                        log=[],
                    )
                continue

            if result.content.strip():
                self.answer = result.content.strip()
                self.stop_reason = "text"
                break

            chat.append(
                {
                    "role": "user",
                    "content": "Provide the final answer to the user now.",
                }
            )

        # Финальный ответ оркестратора в stand_log — для стенда.
        stand_log.append(
            ChatAssistantMessage(
                role="assistant",
                content=[text(self.answer)],
                tool_calls=None,
            )
        )
        self.totals["model_calls"] = budget.total_model_calls
        self.totals["tool_calls"] = budget.tool_calls
        self.last_env = env
        return query, runtime, env, stand_log, dict(extra_args or {})

    def role_breakdown(self) -> dict[str, dict]:
        """Затраты по ролям: вызовы модели, токены, время, вход контекста."""
        empty = {
            "model_calls": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "max_input_tokens": 0,
            "latency_s": 0.0,
        }
        roles: dict[str, dict] = {"orchestrator": dict(empty)}
        for handoff in self.handoffs:
            roles.setdefault(handoff["worker"], dict(empty))

        for step in self.trace:
            if step.get("kind") != "model":
                continue
            row = roles["orchestrator"]
            row["model_calls"] += 1
            row["prompt_tokens"] += int(step.get("prompt_tokens") or 0)
            row["completion_tokens"] += int(
                step.get("completion_tokens") or 0
            )
            row["max_input_tokens"] = max(
                row["max_input_tokens"], int(step.get("prompt_tokens") or 0)
            )
            row["latency_s"] += float(step.get("latency_s") or 0.0)

        for handoff in self.handoffs:
            row = roles[handoff["worker"]]
            row["tool_calls"] += int(handoff["totals"].get("tool_calls") or 0)
            for step in handoff["trace"]:
                if step.get("kind") != "model":
                    continue
                row["model_calls"] += 1
                row["prompt_tokens"] += int(step.get("prompt_tokens") or 0)
                row["completion_tokens"] += int(
                    step.get("completion_tokens") or 0
                )
                row["max_input_tokens"] = max(
                    row["max_input_tokens"],
                    int(step.get("prompt_tokens") or 0),
                )
                row["latency_s"] += float(step.get("latency_s") or 0.0)
        return roles
