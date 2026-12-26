"""KICKOFF STUB: two fake tools so the agent can be built before the real ones exist.

Person A replaces this file on Day 2 with the 7 real tools. Keep these names, because
the agent, the AI providers and the tests import them:
ToolContext, ToolSpec, TOOLS, execute_tool.

What every tool returns:
    {"ok": True, ...details}
    {"ok": False, "code": "final_sale", "message": "..."}
"code" is for programs and tests. "message" is for the AI to explain to the customer.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from app.config import Settings
from app.db import set_outcome


@dataclass
class ToolContext:
    """What a tool needs to do its job. The agent creates one for each customer message."""
    conn: sqlite3.Connection
    settings: Settings
    conversation_id: str
    today: date = field(default_factory=date.today)


@dataclass
class ToolSpec:
    """One tool, as described to the AI."""
    name: str
    description: str                                     # the AI reads this to decide when to use the tool
    parameters: dict                                     # JSON Schema for the arguments
    handler: Callable[[ToolContext, dict], dict]
    guardrails: list[str] = field(default_factory=list)  # rules shown in the flowcharts


def lookup_order(ctx: ToolContext, args: dict) -> dict:
    # Fake: every order is "shipped", even one that doesn't exist.
    return {"ok": True, "order_id": args.get("order_id"), "status": "shipped"}


def escalate_to_human(ctx: ToolContext, args: dict) -> dict:
    # Real: the agent tests check this outcome. The ticket is fake, and no row is saved.
    set_outcome(ctx.conn, ctx.conversation_id, "escalated")
    return {"ok": True, "ticket_id": "TCK-FAKE"}


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="lookup_order",
        description="Look up an order. Needs the order number and the email used at checkout.",
        parameters={
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order number, e.g. ORD-1001"},
                "email": {"type": "string", "description": "Email used at checkout"},
            },
            "required": ["order_id", "email"],
        },
        handler=lookup_order,
    ),
    ToolSpec(
        name="escalate_to_human",
        description="Hand the conversation to a human specialist.",
        parameters={
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "Why a person is needed"},
                "priority": {"type": "string", "enum": ["low", "normal", "high", "urgent"]},
                "summary": {"type": "string", "description": "Short summary for the specialist"},
                "order_id": {"type": "string", "description": "Order number, if there is one"},
            },
            "required": ["reason", "priority", "summary"],
        },
        handler=escalate_to_human,
    ),
]


def execute_tool(ctx: ToolContext, name: str, args: dict) -> dict:
    """Every tool call goes through here."""
    for tool in TOOLS:
        if tool.name == name:
            return tool.handler(ctx, args or {})
    return {"ok": False, "code": "unknown_tool", "message": f"Unknown tool '{name}'."}
