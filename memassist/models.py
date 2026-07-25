"""Data models shared by both memory tiers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

#: Roles a conversation event may carry.
ROLES = ("user", "assistant", "system", "tool")

#: What a remembered fact is about. Kinds drive retrieval weighting and let the
#: inspector group beliefs by type.
FACT_KINDS = (
    "identity",  # stable attributes of the user
    "preference",  # likes, dislikes, working style
    "project",  # ongoing work
    "relationship",  # other people in the user's life
    "routine",  # recurring habits and schedules
    "constraint",  # hard limits: allergies, budgets, deadlines
    "event",  # something that happened at a point in time
    "other",
)

#: Facts are never deleted. They move between these states instead.
FACT_STATUSES = ("active", "superseded", "retired")

#: Everything that can happen to a fact. Mirrors the CHECK on `fact_audit`.
AUDIT_ACTIONS = (
    "create",
    "reinforce",
    "update",
    "contradict",
    "supersede",
    "decay",
    "retire",
    "pin",
    "access",
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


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


def _to_epoch(value: datetime) -> float:
    return value.timestamp()


def _from_epoch(value: float) -> datetime:
    return datetime.fromtimestamp(float(value), tz=timezone.utc)


@dataclass(frozen=True)
class Fact:
    """One thing the assistant believes about the user.

    Lives in Chroma: `text` is the embedded document, everything else is
    metadata. Timestamps are stored as epoch floats so Chroma can filter on
    ranges of them.
    """

    id: str
    text: str
    kind: str
    subject: str
    importance: float
    confidence: float
    status: str
    created_at: datetime
    updated_at: datetime
    last_seen_at: datetime
    access_count: int = 0
    reinforcement_count: int = 0
    pinned: bool = False
    decay_score: float = 1.0
    superseded_by: str | None = None
    source_session_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in FACT_KINDS:
            raise ValueError(f"kind must be one of {FACT_KINDS}, got {self.kind!r}")
        if self.status not in FACT_STATUSES:
            raise ValueError(f"status must be one of {FACT_STATUSES}, got {self.status!r}")
        if not 0.0 <= self.importance <= 1.0:
            raise ValueError(f"importance must be in [0, 1], got {self.importance}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if not self.text.strip():
            raise ValueError("fact text must not be empty")

    @property
    def is_active(self) -> bool:
        return self.status == "active"

    @classmethod
    def new(
        cls,
        text: str,
        kind: str = "other",
        subject: str = "user",
        importance: float = 0.5,
        confidence: float = 0.8,
        *,
        source_session_id: str | None = None,
        pinned: bool = False,
        now: datetime | None = None,
        fact_id: str | None = None,
    ) -> Fact:
        moment = now or utcnow()
        return cls(
            id=fact_id or uuid4().hex,
            text=text.strip(),
            kind=kind,
            subject=subject,
            importance=importance,
            confidence=confidence,
            status="active",
            created_at=moment,
            updated_at=moment,
            last_seen_at=moment,
            decay_score=importance,
            pinned=pinned,
            source_session_id=source_session_id,
        )

    def to_metadata(self) -> dict[str, Any]:
        """Chroma metadata only accepts scalars, so optionals become empty strings."""
        return {
            "kind": self.kind,
            "subject": self.subject,
            "importance": float(self.importance),
            "confidence": float(self.confidence),
            "status": self.status,
            "created_ts": _to_epoch(self.created_at),
            "updated_ts": _to_epoch(self.updated_at),
            "last_seen_ts": _to_epoch(self.last_seen_at),
            "access_count": int(self.access_count),
            "reinforcement_count": int(self.reinforcement_count),
            "pinned": bool(self.pinned),
            "decay_score": float(self.decay_score),
            "superseded_by": self.superseded_by or "",
            "source_session_id": self.source_session_id or "",
        }

    @classmethod
    def from_record(cls, fact_id: str, document: str, metadata: dict[str, Any]) -> Fact:
        return cls(
            id=fact_id,
            text=document,
            kind=metadata["kind"],
            subject=metadata["subject"],
            importance=float(metadata["importance"]),
            confidence=float(metadata["confidence"]),
            status=metadata["status"],
            created_at=_from_epoch(metadata["created_ts"]),
            updated_at=_from_epoch(metadata["updated_ts"]),
            last_seen_at=_from_epoch(metadata["last_seen_ts"]),
            access_count=int(metadata.get("access_count", 0)),
            reinforcement_count=int(metadata.get("reinforcement_count", 0)),
            pinned=bool(metadata.get("pinned", False)),
            decay_score=float(metadata.get("decay_score", 1.0)),
            superseded_by=metadata.get("superseded_by") or None,
            source_session_id=metadata.get("source_session_id") or None,
        )


@dataclass(frozen=True)
class SearchHit:
    """A fact returned by similarity search, with how well it matched."""

    fact: Fact
    similarity: float
    distance: float


@dataclass(frozen=True)
class ProvenanceEntry:
    """The evidence behind a fact: one conversation turn it was drawn from."""

    id: int
    fact_id: str
    event_id: int | None
    session_id: UUID | None
    snippet: str
    created_at: datetime

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> ProvenanceEntry:
        return cls(
            id=row["id"],
            fact_id=row["fact_id"],
            event_id=row["event_id"],
            session_id=row["session_id"],
            snippet=row["snippet"],
            created_at=row["created_at"],
        )


@dataclass(frozen=True)
class AuditEntry:
    """One change to a fact, with the state either side of it."""

    id: int
    fact_id: str
    action: str
    reason: str | None
    before: dict[str, Any] | None
    after: dict[str, Any] | None
    session_id: UUID | None
    run_id: UUID | None
    created_at: datetime

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> AuditEntry:
        return cls(
            id=row["id"],
            fact_id=row["fact_id"],
            action=row["action"],
            reason=row["reason"],
            before=row["before"],
            after=row["after"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            created_at=row["created_at"],
        )


@dataclass(frozen=True)
class ConsolidationRun:
    """One pass of the consolidation job over one session."""

    id: UUID
    session_id: UUID | None
    started_at: datetime
    finished_at: datetime | None
    status: str
    stats: dict[str, Any]
    error: str | None

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> ConsolidationRun:
        return cls(
            id=row["id"],
            session_id=row["session_id"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            status=row["status"],
            stats=row["stats"] or {},
            error=row["error"],
        )
