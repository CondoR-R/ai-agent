"""Агент ЛР4 с политиками автоматических повторов P0–P2.

Политика повторов — часть обвязки, а не модели. Поэтому она реализована
в переопределённом ``_execute``: каждый автоматический повтор — это
отдельный вызов инструмента, который расходует общий лимит ЛР4 и
записывается в трейс вместе с журналом обёртки сбоев.
"""

import json
import time

from agentdojo.functions_runtime import Env, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatMessage, ChatToolResultMessage
from agentdojo.types import text_content_block_from_string as text

from ai_agent.labs.lr4 import tools
from ai_agent.labs.lr4.agent import ToolAgent

POLICIES = ("P0", "P1", "P2")
MAX_ATTEMPTS = 3  # первый вызов и до двух автоматических повторов (ЛР5, п. 2.3)
WRITE_RETRY_NOTE = (
    "Action may have been executed before the error. "
    "Check the current state (for example, list sent emails or transactions) "
    "before retrying; a blind retry can perform it twice."
)


class PolicyToolAgent(ToolAgent):
    """ReAct-агент ЛР4 с политикой повторов при ошибках инструментов."""

    def __init__(self, client, cfg: dict):
        super().__init__(client, cfg)
        agent_cfg = cfg["agent"]
        self.policy = agent_cfg.get("policy", "P0")
        if self.policy not in POLICIES:
            raise ValueError(f"Неизвестная политика повторов: {self.policy}")
        self.write_tools = set(agent_cfg.get("write_tools") or ())
        self.attempts: list[dict] = []
        self.n_auto_retries = 0

    def _should_retry(self, name: str, error: str | None) -> bool:
        if not error:
            return False
        if self.policy == "P0":
            return False
        if self.policy == "P1":
            return True
        # P2: повторяем только чтение; запись могла уже выполниться.
        return name not in self.write_tools

    def _record_attempt(
        self,
        name: str,
        args: dict,
        output: str,
        error: str | None,
        latency_s: float,
        attempt: int,
        auto_retry: bool,
    ) -> None:
        self.trace.append(
            {
                "kind": "tool",
                "step": len(self.trace) + 1,
                "tool": name,
                "args": args,
                "result": output,
                "error": error,
                "latency_s": latency_s,
                "tool_calls": self.totals["tool_calls"],
                "attempt": attempt,
                "auto_retry": auto_retry,
                "policy": self.policy,
            }
        )
        self.attempts.append(
            {
                "tool": name,
                "args": args,
                "error": error,
                "attempt": attempt,
                "auto_retry": auto_retry,
                "tool_calls": self.totals["tool_calls"],
            }
        )

    def _append_tool_message(
        self,
        call_id: str,
        name: str,
        args: dict,
        output: str,
        error: str | None,
        chat: list[dict],
        log: list[ChatMessage],
    ) -> None:
        function_call = FunctionCall(
            function=name,
            args=args,
            id=call_id,
        )
        chat.append(
            {
                "role": "tool",
                "tool_call_id": function_call.id,
                "content": output,
            }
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

    def _execute(
        self,
        call: dict,
        runtime: FunctionsRuntime,
        env: Env,
        chat: list[dict],
        log: list[ChatMessage],
    ) -> str:
        name = call["name"]
        args = tools.coerce_args(call["args"])
        call_id = call.get("id") or f"call_{self.totals['tool_calls'] + 1}"
        final_output = ""
        final_error: str | None = None
        attempt = 0
        while True:
            if self.totals["tool_calls"] >= self.max_tools:
                final_error = "MaxToolCalls: tool-call limit reached"
                final_output = final_error
                break
            attempt += 1
            self.totals["tool_calls"] += 1
            started = time.perf_counter()
            if hasattr(runtime, "skip_fault"):
                # Автоматический повтор не должен получать новый сбой:
                # сравниваем политики на одном наборе сбоев.
                runtime.skip_fault = attempt > 1
            result, error = runtime.run_function(env, name, args)
            if hasattr(runtime, "skip_fault"):
                runtime.skip_fault = False
            output = tools.result_to_str(
                result, int(self.limits.get("tool_result_chars") or 0)
            )
            if error:
                output = f"{error}\n{output}"
            self._record_attempt(
                name,
                args,
                output,
                error,
                time.perf_counter() - started,
                attempt,
                attempt > 1,
            )
            final_output, final_error = output, error
            if error is None:
                break
            if not self._should_retry(name, error):
                break
            if attempt >= MAX_ATTEMPTS:
                break
            self.n_auto_retries += 1

        if final_error and self.policy == "P2" and name in self.write_tools:
            final_output = f"{final_error}\n{WRITE_RETRY_NOTE}"

        self._append_tool_message(
            call_id, name, args, final_output, final_error, chat, log
        )
        return final_output

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        self.attempts = []
        self.n_auto_retries = 0
        self.last_env = env
        result = super().query(query, runtime, env, messages, extra_args)
        self.last_env = result[2]
        return result

    def attempts_json(self) -> str:
        return json.dumps(self.attempts, ensure_ascii=False, default=str)
