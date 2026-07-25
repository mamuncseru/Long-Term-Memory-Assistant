"""Episodic memory: the raw, unedited record of conversations.

Nothing here interprets or summarises. Every write is append-only, so whatever
the semantic tier later claims to know can always be traced back to the exact
turns it came from.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from memassist.db import Database
from memassist.models import ROLES, Event, Session

_SESSION_COLUMNS = "id, user_id, title, started_at, ended_at, consolidated_at, meta"
_EVENT_COLUMNS = "id, session_id, seq, role, content, created_at, meta"


class EpisodicStore:
    """Session and event storage on PostgreSQL."""

    def __init__(self, db: Database) -> None:
        self._db = db

    # -- sessions ---------------------------------------------------------

    def start_session(
        self,
        user_id: str = "default",
        title: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Session:
        session_id = uuid4()
        with self._db.connect() as conn:
            row = conn.execute(
                f"""
                INSERT INTO sessions (id, user_id, title, meta)
                VALUES (%s, %s, %s, %s)
                RETURNING {_SESSION_COLUMNS}
                """,
                (session_id, user_id, title, Jsonb(meta or {})),
            ).fetchone()
        return Session.from_row(row)

    def end_session(self, session_id: UUID) -> Session:
        """Close a session. Ending an already-closed session keeps the original time."""
        with self._db.connect() as conn:
            row = conn.execute(
                f"""
                UPDATE sessions SET ended_at = COALESCE(ended_at, now())
                WHERE id = %s
                RETURNING {_SESSION_COLUMNS}
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"no such session: {session_id}")
        return Session.from_row(row)

    def mark_consolidated(self, session_id: UUID) -> Session:
        with self._db.connect() as conn:
            row = conn.execute(
                f"""
                UPDATE sessions SET consolidated_at = now()
                WHERE id = %s
                RETURNING {_SESSION_COLUMNS}
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"no such session: {session_id}")
        return Session.from_row(row)

    def get_session(self, session_id: UUID) -> Session | None:
        with self._db.connect() as conn:
            row = conn.execute(
                f"SELECT {_SESSION_COLUMNS} FROM sessions WHERE id = %s", (session_id,)
            ).fetchone()
        return Session.from_row(row) if row else None

    def recent_sessions(self, limit: int = 20, user_id: str | None = None) -> list[Session]:
        clause = "WHERE user_id = %s" if user_id else ""
        params: tuple[Any, ...] = (user_id, limit) if user_id else (limit,)
        with self._db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_SESSION_COLUMNS} FROM sessions {clause}
                ORDER BY started_at DESC LIMIT %s
                """,
                params,
            ).fetchall()
        return [Session.from_row(row) for row in rows]

    def pending_consolidation(self, user_id: str | None = None) -> list[Session]:
        """Sessions that have ended but have not been consolidated yet."""
        clause = "AND user_id = %s" if user_id else ""
        params: tuple[Any, ...] = (user_id,) if user_id else ()
        with self._db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_SESSION_COLUMNS} FROM sessions
                WHERE ended_at IS NOT NULL AND consolidated_at IS NULL {clause}
                ORDER BY ended_at
                """,
                params,
            ).fetchall()
        return [Session.from_row(row) for row in rows]

    # -- events -----------------------------------------------------------

    def append_event(
        self,
        session_id: UUID,
        role: str,
        content: str,
        meta: dict[str, Any] | None = None,
    ) -> Event:
        """Append a turn. `seq` is assigned from the session's current maximum.

        The unique constraint on `(session_id, seq)` means two concurrent writers
        on the same session collide rather than silently interleave; the assistant
        is a single writer per conversation.
        """
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")

        with self._db.connect() as conn:
            row = conn.execute(
                f"""
                INSERT INTO events (session_id, seq, role, content, meta)
                SELECT %s, COALESCE(MAX(seq), 0) + 1, %s, %s, %s
                FROM events WHERE session_id = %s
                RETURNING {_EVENT_COLUMNS}
                """,
                (session_id, role, content, Jsonb(meta or {}), session_id),
            ).fetchone()
        return Event.from_row(row)

    def transcript(self, session_id: UUID) -> list[Event]:
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT {_EVENT_COLUMNS} FROM events WHERE session_id = %s ORDER BY seq",
                (session_id,),
            ).fetchall()
        return [Event.from_row(row) for row in rows]

    def get_events(self, event_ids: list[int]) -> list[Event]:
        """Fetch specific events by id — used to render provenance snippets."""
        if not event_ids:
            return []
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT {_EVENT_COLUMNS} FROM events WHERE id = ANY(%s) ORDER BY session_id, seq",
                (list(event_ids),),
            ).fetchall()
        return [Event.from_row(row) for row in rows]

    def render_transcript(self, session_id: UUID) -> str:
        """The transcript as plain text, the form the extractor reads.

        Each line is prefixed with the event id so extracted facts can cite the
        exact turn they came from.
        """
        lines = [
            f"[{event.id}] {event.role}: {event.content}"
            for event in self.transcript(session_id)
        ]
        return "\n".join(lines)

    def event_count(self, session_id: UUID) -> int:
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM events WHERE session_id = %s", (session_id,)
            ).fetchone()
        return int(row["n"])
