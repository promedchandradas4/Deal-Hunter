"""SQLite memory of every deal the system has seen: de-duplication, the human review
queue, decisions and alert history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS opportunities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT, url TEXT UNIQUE, description TEXT, price REAL, estimate REAL, discount REAL,
    confidence REAL, members TEXT, critic_genuine INTEGER, critic_confidence REAL, red_flags TEXT,
    critic_reason TEXT, score REAL,
    status TEXT,  -- below_threshold | flagged | pending_review | alerted | rejected
    decided_at TEXT, decision_note TEXT, alert_text TEXT
);
CREATE INDEX IF NOT EXISTS idx_opportunities_status ON opportunities (status);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, scanned INTEGER, queued INTEGER, flagged INTEGER,
    alerted INTEGER, best_discount REAL, error TEXT
);
"""

COLUMNS = frozenset({
    "created_at", "url", "description", "price", "estimate", "discount", "confidence", "members",
    "critic_genuine", "critic_confidence", "red_flags", "critic_reason", "score", "status",
    "decided_at", "decision_note", "alert_text",
})

REVIEW_STATUSES = ("pending_review", "flagged")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DealMemory:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        """Commit on success, roll back on error, and always close the connection."""
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _row(row) -> dict:
        data = dict(row)
        data["members"] = json.loads(data.get("members") or "{}")
        data["red_flags"] = json.loads(data.get("red_flags") or "[]")
        return data

    def seen_urls(self) -> list[str]:
        with self._connect() as conn:
            return [r["url"] for r in conn.execute("SELECT url FROM opportunities")]

    def add(self, **fields) -> int | None:
        """Store a deal. Returns its id, or None if the URL was already known."""
        unknown = set(fields) - COLUMNS
        if unknown:
            raise ValueError(f"Unknown column(s): {', '.join(sorted(unknown))}")
        fields.setdefault("created_at", now())
        fields["members"] = json.dumps(fields.get("members") or {})
        fields["red_flags"] = json.dumps(fields.get("red_flags") or [])
        columns = ", ".join(fields)
        placeholders = ", ".join("?" for _ in fields)
        with self._connect() as conn:
            cursor = conn.execute(
                f"INSERT OR IGNORE INTO opportunities ({columns}) VALUES ({placeholders})", tuple(fields.values())
            )
            return cursor.lastrowid if cursor.rowcount else None

    def get(self, opportunity_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM opportunities WHERE id = ?", (opportunity_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, statuses: tuple[str, ...] | None = None, limit: int = 200) -> list[dict]:
        sql, args = "SELECT * FROM opportunities", []
        if statuses:
            sql += f" WHERE status IN ({', '.join('?' for _ in statuses)})"
            args += statuses
            # Review queue: clean deals first, flagged ones last, best score first within each group
            sql += " ORDER BY status = 'flagged', score DESC, id DESC LIMIT ?"
        else:
            sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._connect() as conn:
            return [self._row(r) for r in conn.execute(sql, args)]

    def decide(self, opportunity_id: int, status: str, note: str = "", alert_text: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE opportunities SET status = ?, decided_at = ?, decision_note = ?, "
                "alert_text = COALESCE(NULLIF(?, ''), alert_text) WHERE id = ?",
                (status, now(), note, alert_text, opportunity_id),
            )

    def log_run(self, scanned: int, queued: int, flagged: int, alerted: int, best: float | None, error: str = ""):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs (ts, scanned, queued, flagged, alerted, best_discount, error) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (now(), scanned, queued, flagged, alerted, best, error),
            )

    def runs(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))]
