"""Tests for the agent loop. They use a fake AI, so they are free and need no API key."""
from app.agent import FALLBACK_REPLY, SupportAgent
from app.db import connect, load_messages
from app.llm import LLMResponse
from tests.conftest import ScriptedProvider


def call(name, **arguments):
    """A fake AI reply that asks for one tool."""
    return LLMResponse(text=None, input_tokens=100, output_tokens=10,
                       tool_calls=[{"id": f"call_{name}", "name": name, "arguments": arguments}])


def say(text):
    """A fake AI reply in plain words."""
    return LLMResponse(text=text, input_tokens=100, output_tokens=10)


def test_tool_runs_and_turn_is_logged(settings):
    ai = ScriptedProvider([call("lookup_order", order_id="ORD-1006", email="arjun.mehta@example.com"),
                           say("It's on its way.")])
    res = SupportAgent(ai, settings).handle_message("conv-1", "Where is ORD-1006? arjun.mehta@example.com")
    assert res.reply == "It's on its way." and res.outcome == "handled_by_ai" and res.error is None
    assert [c["name"] for c in res.tool_calls] == ["lookup_order"] and res.llm_calls == 2
    assert ai.calls[1]["messages"][-1]["role"] == "tool"     # the AI saw the tool's answer
    row = connect(settings.db_path).execute("SELECT * FROM turn_logs").fetchone()
    assert row["input_tokens"] == 200 and row["cost_usd"] > 0 and row["provider"] == "scripted"


def test_history_is_remembered(settings):
    ai = ScriptedProvider([say("Hello!"), say("You said hi.")])
    agent = SupportAgent(ai, settings)
    agent.handle_message("conv-2", "hi")
    agent.handle_message("conv-2", "What did I say?")
    assert [m["content"] for m in ai.calls[1]["messages"]] == ["hi", "Hello!", "What did I say?"]
    assert len(load_messages(connect(settings.db_path), "conv-2")) == 4


def test_refund_is_written_to_database(settings):
    # Needs Person A's real issue_refund tool, so this fails until Day 2.
    ai = ScriptedProvider([call("issue_refund", order_id="ORD-1001", email="priya.sharma@example.com",
                                reason="arrived cracked"), say("Your refund of $89 is on its way.")])
    SupportAgent(ai, settings).handle_message("conv-3", "The blender from ORD-1001 arrived cracked.")
    row = connect(settings.db_path).execute("SELECT order_id, amount FROM refunds").fetchone()
    assert row is not None and (row["order_id"], row["amount"]) == ("ORD-1001", 89.0)


def test_provider_failure_falls_back_and_escalates(settings):
    class Broken(ScriptedProvider):
        def complete(self, *a, **k):
            raise TimeoutError("upstream timeout")
    res = SupportAgent(Broken([]), settings).handle_message("conv-4", "hello")
    assert res.reply == FALLBACK_REPLY and res.outcome == "escalated" and "TimeoutError" in res.error
