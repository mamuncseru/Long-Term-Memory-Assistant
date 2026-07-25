"""Data models shared by both memory tiers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

#: Roles a conversation event may carry.
ROLES = ("user", "assistant", "system", "tool")


@dataclass(frozen=True)
class Session:
    """One conversation."""

    id: UUID
    user_id: str
    title: str | None
    started_at: datetime
    ended_at: datetime | None
    consolidated_at: datetime | None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.ended_at is None

    @property
    def needs_consolidation(self) -> bool:
        return self.ended_at is not None and self.consolidated_at is None

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> Session:
        return cls(
            id=row["id"],
            user_id=row["user_id"],
            title=row["title"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            consolidated_at=row["consolidated_at"],
            meta=row["meta"] or {},
        )


@dataclass(frozen=True)
class Event:
    """One turn within a conversation, exactly as it happened."""

    id: int
    session_id: UUID
    seq: int
    role: str
    content: str
    created_at: datetime
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> Event:
        return cls(
            id=row["id"],
            session_id=row["session_id"],
            seq=row["seq"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
            meta=row["meta"] or {},
        )
