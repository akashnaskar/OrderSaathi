"""KICKOFF STUB: the shape of an AI reply, without a real AI behind it.

Person B replaces this file on Day 1 with the Claude and OpenAI connections. Keep these names:
LLMResponse, BaseProvider, ProviderConfigError, get_provider.

The agent stores conversations in one neutral format:
    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "..." | None, "tool_calls": [{"id", "name", "arguments": {...}}]}
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": "<json string>"}
Each provider converts that format to its own API shape on every call.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.config import Settings

if TYPE_CHECKING:
    from app.tools import ToolSpec


class ProviderConfigError(RuntimeError):
    """The AI provider isn't set up, for example because the API key is missing."""


@dataclass
class LLMResponse:
    text: str | None                                      # None when the AI only wants a tool
    tool_calls: list[dict] = field(default_factory=list)  # [{"id", "name", "arguments": {...}}]
    input_tokens: int = 0
    output_tokens: int = 0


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


def get_provider(settings: Settings) -> BaseProvider:
    raise ProviderConfigError("The AI connection isn't built yet (app/llm.py is still the kickoff stub).")
