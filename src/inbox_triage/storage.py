"""SQLite state. One file at $TRIAGE_DB_PATH, schema migrated on connect."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from .schemas import ClassificationResult, LLMCallLog, Triage

SCHEMA = """
CREATE TABLE IF NOT EXISTS triage (
    thread_id        TEXT PRIMARY KEY,
    last_message_id  TEXT NOT NULL,
    subject          TEXT NOT NULL,
    sender           TEXT NOT NULL,
    classification   TEXT NOT NULL,
    confidence       REAL NOT NULL,
    reasoning        TEXT NOT NULL,
    suggested_action TEXT NOT NULL,
    draft_reply      TEXT,
    triaged_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_triage_triaged_at ON triage(triaged_at);
CREATE INDEX IF NOT EXISTS idx_triage_classification ON triage(classification);

CREATE TABLE IF NOT EXISTS llm_calls (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                  TEXT NOT NULL,
    tier                TEXT NOT NULL,
    model               TEXT NOT NULL,
    stage               TEXT NOT NULL,
    input_tokens        INTEGER NOT NULL,
    output_tokens       INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd            REAL NOT NULL,
    latency_ms          INTEGER NOT NULL,
    success             INTEGER NOT NULL,
    error               TEXT
);

CREATE INDEX IF NOT EXISTS idx_llm_calls_ts ON llm_calls(ts);

CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    since       TEXT,
    threads_seen INTEGER DEFAULT 0,
    threads_classified INTEGER DEFAULT 0,
    drafts_created INTEGER DEFAULT 0,
    total_cost_usd REAL DEFAULT 0.0,
    error TEXT
);
"""


def _db_path() -> Path:
    p = Path(os.environ.get("TRIAGE_DB_PATH", "./data/triage.db"))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(_db_path())
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_triage(t: Triage) -> None:
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO triage (thread_id, last_message_id, subject, sender,
                                classification, confidence, reasoning,
                                suggested_action, draft_reply, triaged_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                last_message_id = excluded.last_message_id,
                subject = excluded.subject,
                sender = excluded.sender,
                classification = excluded.classification,
                confidence = excluded.confidence,
                reasoning = excluded.reasoning,
                suggested_action = excluded.suggested_action,
                draft_reply = COALESCE(excluded.draft_reply, triage.draft_reply),
                triaged_at = excluded.triaged_at
            """,
            (
                t.thread_id,
                t.last_message_id or "",
                t.subject,
                t.sender,
                t.classification,
                t.confidence,
                t.reasoning,
                t.suggested_action,
                t.draft_reply,
                t.triaged_at.isoformat(),
            ),
        )


def get_cached_classification(
    thread_id: str, last_message_id: str
) -> ClassificationResult | None:
    """Skip re-classification when nothing on the thread has changed."""
    with connect() as conn:
        row = conn.execute(
            "SELECT classification, confidence, reasoning, suggested_action "
            "FROM triage WHERE thread_id = ? AND last_message_id = ?",
            (thread_id, last_message_id),
        ).fetchone()
    if row is None:
        return None
    return ClassificationResult(
        classification=row["classification"],
        confidence=row["confidence"],
        reasoning=row["reasoning"],
        suggested_action=row["suggested_action"],
    )


def log_llm_call(call: LLMCallLog) -> None:
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_calls (ts, tier, model, stage, input_tokens,
                                   output_tokens, cached_input_tokens,
                                   cost_usd, latency_ms, success, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.utcnow().isoformat(),
                call.tier,
                call.model,
                call.stage,
                call.input_tokens,
                call.output_tokens,
                call.cached_input_tokens,
                call.cost_usd,
                call.latency_ms,
                1 if call.success else 0,
                call.error,
            ),
        )


def daily_cost_usd(since_iso: str) -> float:
    with connect() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM llm_calls WHERE ts >= ?",
            (since_iso,),
        ).fetchone()
    return float(row["total"])


def start_run(since: str | None) -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO runs (started_at, since) VALUES (?, ?)",
            (datetime.utcnow().isoformat(), since),
        )
        return int(cur.lastrowid)


def finish_run(
    run_id: int,
    *,
    threads_seen: int,
    threads_classified: int,
    drafts_created: int,
    total_cost_usd: float,
    error: str | None = None,
) -> None:
    with connect() as conn:
        conn.execute(
            """
            UPDATE runs SET finished_at = ?, threads_seen = ?, threads_classified = ?,
                            drafts_created = ?, total_cost_usd = ?, error = ?
            WHERE id = ?
            """,
            (
                datetime.utcnow().isoformat(),
                threads_seen,
                threads_classified,
                drafts_created,
                total_cost_usd,
                error,
                run_id,
            ),
        )


def last_successful_run_iso() -> str | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT finished_at FROM runs WHERE error IS NULL AND finished_at IS NOT NULL "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return row["finished_at"] if row else None


def recent_triage_for_digest(since_iso: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM triage WHERE triaged_at >= ? ORDER BY triaged_at DESC",
            (since_iso,),
        ).fetchall()
    return [dict(r) for r in rows]


def dump_recent_calls(since_iso: str) -> str:
    """Debug helper — JSON of recent llm_calls."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM llm_calls WHERE ts >= ? ORDER BY id DESC", (since_iso,)
        ).fetchall()
    return json.dumps([dict(r) for r in rows], indent=2)
