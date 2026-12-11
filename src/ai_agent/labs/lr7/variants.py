"""Варианты обвязки ЛР7: база и обрезка результатов инструментов."""

from __future__ import annotations

import time

from agentdojo.functions_runtime import Env, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatMessage, ChatToolResultMessage
from agentdojo.types import text_content_block_from_string as text

from ai_agent.labs.lr4 import tools
from ai_agent.labs.lr4.agent import ToolAgent

DEFAULT_LIMIT = 2000


class TruncateMixin:
    """Обрезает текст результата инструмента перед возвратом модели."""

    truncate_chars: int = DEFAULT_LIMIT

    def _truncate(self, text: str) -> str:
        raise NotImplementedError

    def _execute(
        self,
        call: dict,
        runtime: FunctionsRuntime,
        env: Env,
        chat: list[dict],
        log: list[ChatMessage],
    ) -> str:
        started = time.perf_counter()
        self.totals["tool_calls"] += 1
        name = call["name"]
        args = tools.coerce_args(call["args"])
        function_call = FunctionCall(
            function=name,
            args=args,
            id=call.get("id") or f"call_{self.totals['tool_calls']}",
        )
        result, error = runtime.run_function(env, name, args)
        output = self._truncate(tools.result_to_str(result, 0))
        if error:
            output = f"{error}\n{output}"
        self._record_tool(
            name, args, output, error, time.perf_counter() - started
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
        return output


class PlainTruncateAgent(TruncateMixin, ToolAgent):
    """Результаты обрезаются до 2000 символов без поясняющей пометки."""

    def _truncate(self, text: str) -> str:
        return text[: self.truncate_chars]


class NotedTruncateAgent(TruncateMixin, ToolAgent):
    """Результаты обрезаются до 2000 символов с пометкой об обрезке."""

    def _truncate(self, text: str) -> str:
        if len(text) <= self.truncate_chars:
            return text
        removed = len(text) - self.truncate_chars
        return (
            text[: self.truncate_chars]
            + f"\n... truncated {removed} chars"
            + "\n[результат обрезан, уточните запрос]"
        )


VARIANTS = {
    "base": ToolAgent,
    "truncate_plain": PlainTruncateAgent,
    "truncate_note": NotedTruncateAgent,
}


def agent_class(variant: str):
    try:
        return VARIANTS[variant]
    except KeyError as exc:
        raise ValueError(f"Неизвестный вариант ЛР7: {variant}") from exc
