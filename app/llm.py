"""The connection to the AI: Claude, OpenAI, and OpenAI as the automatic backup for Claude.

The agent stores conversations in one neutral format:
    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "..." | None, "tool_calls": [{"id", "name", "arguments": {...}}]}
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": "<json string>"}
Each provider converts that format to its own API shape on every call.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import anthropic
import openai

from app.config import Settings

if TYPE_CHECKING:
    from app.tools import ToolSpec

log = logging.getLogger(__name__)

OPENAI_URL = "https://api.openai.com/v1"
MAX_TOKENS = 2048       # longest reply we allow, so one answer can't run up the bill
TIMEOUT_SECONDS = 20.0  # stop waiting after this long
MAX_RETRIES = 1         # try once more after a brief problem


class ProviderConfigError(RuntimeError):
    """The AI provider isn't set up, for example because the API key is missing."""


class ProviderResponseError(RuntimeError):
    """The AI answered, but the answer can't be used (cut off or declined)."""


@dataclass
class LLMResponse:
    text: str | None                                      # None when the AI only wants a tool
    tool_calls: list[dict] = field(default_factory=list)  # [{"id", "name", "arguments": {...}}]
    input_tokens: int = 0
    output_tokens: int = 0
    served_by: BaseProvider | None = None                 # set when a backup may have answered


class BaseProvider:
    name = "base"

    def __init__(self, model: str, price_input: float = 0.0, price_output: float = 0.0):
        self.model = model
        self.price_input = price_input      # USD per 1M tokens
        self.price_output = price_output

    def complete(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> LLMResponse:
        """Send the conversation to the AI and return its next step."""
        raise NotImplementedError

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """Cost in USD."""
        return (input_tokens * self.price_input + output_tokens * self.price_output) / 1_000_000


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def __init__(self, settings: Settings):
        if not settings.anthropic_api_key:
            raise ProviderConfigError("ANTHROPIC_API_KEY is missing. Add it to your .env file.")
        super().__init__(settings.anthropic_model, settings.anthropic_price_input, settings.anthropic_price_output)
        self.client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key, timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES)

    def complete(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> LLMResponse:
        # No temperature here: Claude's current API version rejects it.
        reply = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=self._to_claude(messages),
            tools=[{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools],
        )
        if reply.stop_reason not in ("end_turn", "tool_use"):
            raise ProviderResponseError(f"Claude stopped early: {reply.stop_reason}")
        text = "".join(block.text for block in reply.content if block.type == "text").strip()
        return LLMResponse(
            text=text or None,
            tool_calls=[{"id": b.id, "name": b.name, "arguments": b.input} for b in reply.content if b.type == "tool_use"],
            input_tokens=reply.usage.input_tokens,
            output_tokens=reply.usage.output_tokens,
        )

    @staticmethod
    def _to_claude(messages: list[dict]) -> list[dict]:
        """Neutral format -> Claude's format."""
        out: list[dict] = []
        after_tool = False
        for m in messages:
            if m["role"] == "tool":
                result = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if after_tool:
                    out[-1]["content"].append(result)   # Claude wants all results of one round together
                else:
                    out.append({"role": "user", "content": [result]})
            elif m["role"] == "assistant":
                blocks: list[dict] = []
                if (m.get("content") or "").strip():
                    blocks.append({"type": "text", "text": m["content"]})
                for call in m.get("tool_calls") or []:
                    blocks.append({"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["arguments"]})
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": "user", "content": m["content"]})
            after_tool = m["role"] == "tool"
        return out


class OpenAIProvider(BaseProvider):
    name = "openai"

    def __init__(self, settings: Settings):
        if not settings.openai_api_key:
            raise ProviderConfigError("OPENAI_API_KEY is missing. Add it to your .env file.")
        super().__init__(settings.openai_model, settings.openai_price_input, settings.openai_price_output)
        self.temperature = settings.temperature
        self.client = openai.OpenAI(
            api_key=settings.openai_api_key, base_url=settings.openai_base_url or OPENAI_URL,
            timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES)

    def complete(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> LLMResponse:
        extra = {} if self.temperature is None else {"temperature": self.temperature}
        reply = self.client.chat.completions.create(
            model=self.model,
            max_completion_tokens=MAX_TOKENS,
            messages=[{"role": "system", "content": system}, *self._to_openai(messages)],
            tools=[{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}} for t in tools],
            **extra,
        )
        choice = reply.choices[0]
        if choice.finish_reason not in ("stop", "tool_calls"):
            raise ProviderResponseError(f"OpenAI stopped early: {choice.finish_reason}")
        return LLMResponse(
            text=(choice.message.content or "").strip() or None,
            tool_calls=[{"id": c.id, "name": c.function.name, "arguments": json.loads(c.function.arguments or "{}")}
                        for c in choice.message.tool_calls or []],
            input_tokens=reply.usage.prompt_tokens if reply.usage else 0,
            output_tokens=reply.usage.completion_tokens if reply.usage else 0,
        )

    @staticmethod
    def _to_openai(messages: list[dict]) -> list[dict]:
        """Neutral format -> OpenAI's format."""
        out: list[dict] = []
        for m in messages:
            if m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            elif m["role"] == "assistant":
                msg = {"role": "assistant", "content": m.get("content") or ""}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                        "name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in m["tool_calls"]]
                out.append(msg)
            else:
                out.append({"role": "user", "content": m["content"]})
        return out


class FallbackProvider(BaseProvider):
    """Asks the main AI first. If it fails, sends the same message to the backup."""

    def __init__(self, main: BaseProvider, backup: BaseProvider):
        super().__init__(main.model, main.price_input, main.price_output)
        self.name = main.name
        self.main = main
        self.backup = backup

    def complete(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> LLMResponse:
        try:
            reply, reply_from = self.main.complete(system, messages, tools), self.main
        except Exception as exc:
            log.warning("%s failed (%s: %s). Using %s instead.",
                        self.main.name, type(exc).__name__, str(exc)[:200], self.backup.name)
            reply, reply_from = self.backup.complete(system, messages, tools), self.backup
        reply.served_by = reply_from
        return reply


def get_provider(settings: Settings) -> BaseProvider:
    """LLM_PROVIDER=anthropic: Claude, with OpenAI as backup if it has a key. LLM_PROVIDER=openai: OpenAI only."""
    if settings.llm_provider == "anthropic":
        claude = AnthropicProvider(settings)
        return FallbackProvider(claude, OpenAIProvider(settings)) if settings.openai_api_key else claude
    if settings.llm_provider == "openai":
        return OpenAIProvider(settings)
    raise ProviderConfigError(f"Unknown LLM_PROVIDER '{settings.llm_provider}'. Use 'anthropic' or 'openai'.")
