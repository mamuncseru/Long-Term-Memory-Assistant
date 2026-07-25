"""The record of why the assistant believes what it believes.

Provenance answers "where did this come from" (the conversation turns a fact was
drawn from). The audit log answers "what has happened to it since" — every
creation, reinforcement, refinement, contradiction and retirement, with the
state either side of the change. Both live in Postgres next to the events they
reference; the facts themselves live in Chroma.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from memassist.db import Database
from memassist.models import AUDIT_ACTIONS, AuditEntry, ConsolidationRun, ProvenanceEntry

_RUN_COLUMNS = "id, session_id, started_at, finished_at, status, stats, error"
_PROVENANCE_COLUMNS = "id, fact_id, event_id, session_id, snippet, created_at"
_AUDIT_COLUMNS = "id, fact_id, action, reason, before, after, session_id, run_id, created_at"

#: Provenance snippets are for display, not storage of the whole turn.
SNIPPET_LIMIT = 400


def _snippet(text: str, limit: int = SNIPPET_LIMIT) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


class MemoryLedger:
    """Provenance, audit trail and consolidation-run bookkeeping."""

    def __init__(self, db: Database) -> None:
        self._db = db

    # -- consolidation runs ----------------------------------------------

    def start_run(self, session_id: UUID | None) -> UUID:
        run_id = uuid4()
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO consolidation_runs (id, session_id) VALUES (%s, %s)",
                (run_id, session_id),
            )
        return run_id

    def finish_run(
        self,
        run_id: UUID,
        stats: dict[str, Any] | None = None,
        status: str = "ok",
        error: str | None = None,
    ) -> ConsolidationRun:
        with self._db.connect() as conn:
            row = conn.execute(
                f"""
                UPDATE consolidation_runs
                SET finished_at = now(), status = %s, stats = %s, error = %s
                WHERE id = %s
                RETURNING {_RUN_COLUMNS}
                """,
                (status, Jsonb(stats or {}), error, run_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"no such consolidation run: {run_id}")
        return ConsolidationRun.from_row(row)

    def get_run(self, run_id: UUID) -> ConsolidationRun | None:
        with self._db.connect() as conn:
            row = conn.execute(
                f"SELECT {_RUN_COLUMNS} FROM consolidation_runs WHERE id = %s", (run_id,)
            ).fetchone()
        return ConsolidationRun.from_row(row) if row else None

    def recent_runs(self, limit: int = 20) -> list[ConsolidationRun]:
        with self._db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_RUN_COLUMNS} FROM consolidation_runs
                ORDER BY started_at DESC LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [ConsolidationRun.from_row(row) for row in rows]

    # -- provenance -------------------------------------------------------

    def record_provenance(
        self,
        fact_id: str,
        event_id: int | None,
        session_id: UUID | None,
        snippet: str,
    ) -> None:
        """Attach one piece of evidence to a fact. Re-recording the same pair is a no-op."""
        with self._db.connect() as conn:
            conn.execute(
                """
                INSERT INTO fact_provenance (fact_id, event_id, session_id, snippet)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (fact_id, event_id) DO NOTHING
                """,
                (fact_id, event_id, session_id, _snippet(snippet)),
            )

    def provenance_for(self, fact_id: str) -> list[ProvenanceEntry]:
        with self._db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_PROVENANCE_COLUMNS} FROM fact_provenance
                WHERE fact_id = %s ORDER BY created_at, id
                """,
                (fact_id,),
            ).fetchall()
        return [ProvenanceEntry.from_row(row) for row in rows]

    # -- audit ------------------------------------------------------------

    def record_audit(
        self,
        fact_id: str,
        action: str,
        reason: str | None = None,
        before: dict[str, Any] | None = None,
        after: dict[str, Any] | None = None,
        session_id: UUID | None = None,
        run_id: UUID | None = None,
    ) -> AuditEntry:
        if action not in AUDIT_ACTIONS:
            raise ValueError(f"action must be one of {AUDIT_ACTIONS}, got {action!r}")
        with self._db.connect() as conn:
            row = conn.execute(
                f"""
                INSERT INTO fact_audit
                    (fact_id, action, reason, before, after, session_id, run_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING {_AUDIT_COLUMNS}
                """,
                (
                    fact_id,
                    action,
                    reason,
                    Jsonb(before) if before is not None else None,
                    Jsonb(after) if after is not None else None,
                    session_id,
                    run_id,
                ),
            ).fetchone()
        return AuditEntry.from_row(row)

    def audit_for(self, fact_id: str) -> list[AuditEntry]:
        """The fact's timeline, oldest first."""
        with self._db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_AUDIT_COLUMNS} FROM fact_audit
                WHERE fact_id = %s ORDER BY created_at, id
                """,
                (fact_id,),
            ).fetchall()
        return [AuditEntry.from_row(row) for row in rows]

    def audit_for_run(self, run_id: UUID) -> list[AuditEntry]:
        with self._db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_AUDIT_COLUMNS} FROM fact_audit
                WHERE run_id = %s ORDER BY created_at, id
                """,
                (run_id,),
            ).fetchall()
        return [AuditEntry.from_row(row) for row in rows]

    # -- retrieval log ----------------------------------------------------

    def log_retrieval(
        self,
        session_id: UUID | None,
        fact_id: str,
        query: str | None,
        score: float,
        rank: int,
    ) -> None:
        """Record that a memory was pulled into a conversation, and how it ranked."""
        with self._db.connect() as conn:
            conn.execute(
                """
                INSERT INTO retrieval_log (session_id, fact_id, query, score, rank)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (session_id, fact_id, query, float(score), rank),
            )

    def retrievals_for(self, fact_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._db.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, fact_id, query, score, rank, created_at
                FROM retrieval_log WHERE fact_id = %s
                ORDER BY created_at DESC LIMIT %s
                """,
                (fact_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def retrievals_for_session(self, session_id: UUID) -> list[dict[str, Any]]:
        with self._db.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, fact_id, query, score, rank, created_at
                FROM retrieval_log WHERE session_id = %s ORDER BY rank
                """,
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def facts_touched_in_session(self, session_id: UUID) -> list[str]:
        with self._db.connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT fact_id FROM fact_audit
                WHERE session_id = %s ORDER BY fact_id
                """,
                (session_id,),
            ).fetchall()
        return [row["fact_id"] for row in rows]
