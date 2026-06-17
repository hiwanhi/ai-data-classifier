"""SQLite storage layer: idempotent writes + dead-letter table + stats + export.

The key to production-grade automation isn't "running once" but "running safely,
repeatedly":
- Idempotency: a content hash as the primary key means rerunning the same batch
  produces no duplicate rows and skips already-processed items.
- Dead-letter table: a single failure never breaks the whole batch; failed items
  land in dead_letters for manual inspection and retry.
"""
from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def content_hash(source: str, text: str) -> str:
    return hashlib.sha256(f"{source}::{text}".encode("utf-8")).hexdigest()


class Store:
    def __init__(self, db_path: str) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS classified (
                    id TEXT PRIMARY KEY,            -- content_hash, guarantees idempotency
                    source TEXT,
                    raw_text TEXT,
                    category TEXT,
                    priority TEXT,
                    sentiment TEXT,
                    needs_human INTEGER,
                    summary TEXT,
                    suggested_action TEXT,
                    created_at TEXT DEFAULT (datetime('now'))
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dead_letters (
                    id TEXT PRIMARY KEY,
                    source TEXT,
                    raw_text TEXT,
                    error TEXT,
                    created_at TEXT DEFAULT (datetime('now'))
                )
                """
            )

    def already_processed(self, record_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM classified WHERE id = ?", (record_id,)
            ).fetchone()
            return row is not None

    def save(self, record_id: str, source: str, raw_text: str, result: dict) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO classified
                (id, source, raw_text, category, priority, sentiment,
                 needs_human, summary, suggested_action)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id, source, raw_text,
                    result["category"], result["priority"], result["sentiment"],
                    int(result["needs_human"]), result["summary"],
                    result["suggested_action"],
                ),
            )

    def save_dead_letter(self, record_id: str, source: str, raw_text: str, error: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO dead_letters (id, source, raw_text, error)
                VALUES (?, ?, ?, ?)
                """,
                (record_id, source, raw_text, error),
            )

    def stats(self) -> dict:
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) c FROM classified").fetchone()["c"]
            failed = conn.execute("SELECT COUNT(*) c FROM dead_letters").fetchone()["c"]
            by_cat = {
                r["category"]: r["c"]
                for r in conn.execute(
                    "SELECT category, COUNT(*) c FROM classified GROUP BY category"
                ).fetchall()
            }
            needs_human = conn.execute(
                "SELECT COUNT(*) c FROM classified WHERE needs_human = 1"
            ).fetchone()["c"]
        return {
            "total_classified": total,
            "failed": failed,
            "needs_human": needs_human,
            "by_category": by_cat,
        }

    def export_rows(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM classified ORDER BY created_at"
            ).fetchall()
            return [dict(r) for r in rows]
