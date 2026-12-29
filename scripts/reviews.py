"""Keep the payments waiting for a person, and what the person decided.

This is a small database file, not Redis, so nothing is lost when Redis stops.
"""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from payments import FILE

REVIEWS_FILE = FILE.parent / "reviews.db"


def connect() -> sqlite3.Connection:
    # isolation_level=None saves every change straight away.
    database = sqlite3.connect(REVIEWS_FILE, isolation_level=None)
    database.execute(
        """CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY, money_at_risk REAL, payment TEXT, decision TEXT, decided_at TEXT
        )"""
    )
    return database


def add(payment: dict) -> None:
    """Put a payment in the queue. Sending the same one twice changes nothing."""
    with closing(connect()) as database:
        database.execute(
            "INSERT OR IGNORE INTO reviews (id, money_at_risk, payment) VALUES (?, ?, ?)",
            (payment["id"], payment["risk"] * payment["amount"], json.dumps(payment)),
        )


def waiting(most: int = 50) -> tuple[int, list[dict]]:
    """How many are waiting, and the ones with the most money at risk."""
    with closing(connect()) as database:
        (count,) = database.execute("SELECT count(*) FROM reviews WHERE decision IS NULL").fetchone()
        rows = database.execute(
            "SELECT payment FROM reviews WHERE decision IS NULL ORDER BY money_at_risk DESC, id LIMIT ?", (most,)
        ).fetchall()
    return count, [json.loads(payment) for (payment,) in rows]


def decide(id: int, decision: str) -> bool:
    """Save a decision. Returns False if there is no such payment waiting."""
    with closing(connect()) as database:
        # "decision IS NULL" means the first answer counts, even if two people click at once.
        changed = database.execute(
            "UPDATE reviews SET decision = ?, decided_at = ? WHERE id = ? AND decision IS NULL",
            (decision, datetime.now(timezone.utc).isoformat(timespec="seconds"), id),
        )
        return changed.rowcount == 1
