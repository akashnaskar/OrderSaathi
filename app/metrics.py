"""KICKOFF STUB: Person A replaces dashboard_payload() on Day 3. percentile() is finished."""
from __future__ import annotations

import math
import sqlite3

from app.config import Settings


def percentile(values: list[float], p: float) -> float:
    """The value that p% of the numbers are at or below (nearest-rank). Returns 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return float(ordered[min(max(rank, 1), len(ordered)) - 1])


def dashboard_payload(conn: sqlite3.Connection, settings: Settings) -> dict:
    """Everything the dashboard page shows, as one dictionary."""
    return {}
