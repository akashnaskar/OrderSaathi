"""KICKOFF STUB: Person A replaces this on Day 3 with real diagrams. Keep the function names,
because app/main.py calls them."""
from __future__ import annotations

import sqlite3

PLACEHOLDER = 'flowchart TD\n    A["Diagram coming on Day 3"]'     # Mermaid diagram text


def system_flowchart() -> str:
    """How the whole app fits together."""
    return PLACEHOLDER


def tools_flowchart() -> str:
    """Each tool and the rules it enforces."""
    return PLACEHOLDER


def conversation_flowchart(conn: sqlite3.Connection, conversation_id: str) -> str | None:
    """What happened in one conversation, or None if it doesn't exist."""
    return None


def latest_conversation_id(conn: sqlite3.Connection) -> str | None:
    """The most recent conversation, or None if there are none yet."""
    return None
