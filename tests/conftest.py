"""Shared test helpers. No test needs an API key or touches data/shop.db."""
from __future__ import annotations

import pytest

from app.config import Settings
from app.llm import BaseProvider, LLMResponse
from app.seed import build_database


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings that point at a fresh store, built just for this test.

    The rules and keys are fixed here so that your own .env can't change a test result.
    """
    db_path = tmp_path / "shop.db"
    build_database(db_path)
    return Settings(
        db_path=db_path,
        outputs_dir=tmp_path / "outputs",
        anthropic_api_key="",
        openai_api_key="",
        auto_refund_limit=200.0,
        return_window_days=30,
        max_tool_rounds=6,
        history_limit=40,
    )


class ScriptedProvider(BaseProvider):
    """A fake AI that plays back prepared replies in order, like an actor reading a script.

    Use it in a test with:  from tests.conftest import ScriptedProvider
    """
    name = "scripted"

    def __init__(self, responses: list[LLMResponse]):
        super().__init__(model="scripted-model", price_input=1.0, price_output=5.0)
        self.responses = list(responses)
        self.calls: list[dict] = []     # what the agent sent each time, so tests can check it

    def complete(self, system, messages, tools) -> LLMResponse:
        self.calls.append({"system": system, "messages": list(messages), "tools": list(tools)})
        if not self.responses:
            raise AssertionError("ScriptedProvider ran out of replies: the agent called the AI more often than expected.")
        return self.responses.pop(0)
