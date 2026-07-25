"""Forgetting.

A memory that only accumulates becomes useless: retrieval fills with things the
user mentioned once, months ago. So each fact carries a decay score that falls
as time passes since it was last seen, and facts that fall far enough are
retired.

What slows decay is importance, repetition and use — a fact the user keeps
bringing up, or one the assistant keeps needing, sticks around. What is never
forgotten: pinned facts, and anything important enough to clear `pin_above`.
Retirement is a status change with an audit row, never a delete, so "why did you
forget that?" has an answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from memassist.models import Fact, utcnow

if TYPE_CHECKING:
    from memassist.config import Settings
    from memassist.ledger import MemoryLedger
    from memassist.semantic import SemanticStore

#: How much each signal stretches a fact's half-life.
IMPORTANCE_FLOOR = 0.5  # even a trivial fact gets half the base half-life
REINFORCEMENT_BOOST = 0.5  # per repeat mention
ACCESS_BOOST = 0.25  # per time the fact was retrieved into a conversation


def effective_half_life(fact: Fact, base_half_life_days: float) -> float:
    """Days for this fact's strength to halve.

    Scaled by importance, then stretched by how often it has been repeated and
    used. A trivial one-off fades in weeks; a repeated, frequently-used one
    survives for years.
    """
    usage = 1.0 + REINFORCEMENT_BOOST * fact.reinforcement_count + ACCESS_BOOST * fact.access_count
    return base_half_life_days * (IMPORTANCE_FLOOR + fact.importance) * usage


def retention(fact: Fact, settings: Settings, now: datetime | None = None) -> float:
    """How much of a fact's strength survives, in 0..1, ignoring its importance.

    Doubles as the recency signal for retrieval ranking.
    """
    moment = now or utcnow()
    age_days = max(0.0, (moment - fact.last_seen_at).total_seconds() / 86_400)
    return 0.5 ** (age_days / effective_half_life(fact, settings.half_life_days))


def decay_score(fact: Fact, settings: Settings, now: datetime | None = None) -> float:
    """Current strength: importance eroded by time since the fact was last seen."""
    return fact.importance * retention(fact, settings, now)


def is_protected(fact: Fact, settings: Settings) -> bool:
    """Pinned facts and anything above the importance ceiling are never retired."""
    return fact.pinned or fact.importance >= settings.pin_above


def days_until_forgotten(
    fact: Fact, settings: Settings, now: datetime | None = None
) -> float | None:
    """How long until this fact would be retired, or None if it never will be."""
    if is_protected(fact, settings):
        return None
    if fact.importance <= settings.retire_below:
        return 0.0  # already too weak to survive a sweep

    moment = now or utcnow()
    age_days = max(0.0, (moment - fact.last_seen_at).total_seconds() / 86_400)
    half_life = effective_half_life(fact, settings.half_life_days)
    # Solve importance * 0.5 ** (age / half_life) = retire_below for age.
    lifetime = half_life * math.log2(fact.importance / settings.retire_below)
    return max(0.0, lifetime - age_days)


@dataclass(frozen=True)
class ForgetPreview:
    """What the next sweeps would remove, and when."""

    fact: Fact
    decay_score: float
    days_remaining: float


@dataclass(frozen=True)
class DecayReport:
    run_id: UUID | None
    scanned: int
    retired: list[str]
    protected: int

    def as_stats(self) -> dict[str, Any]:
        return {
            "decay_scanned": self.scanned,
            "decay_retired": len(self.retired),
            "decay_protected": self.protected,
        }


class DecayEngine:
    """Rescores active facts and retires the ones that have faded."""

    def __init__(
        self, semantic: SemanticStore, ledger: MemoryLedger, settings: Settings
    ) -> None:
        self._semantic = semantic
        self._ledger = ledger
        self._settings = settings

    def sweep(
        self,
        now: datetime | None = None,
        run_id: UUID | None = None,
        session_id: UUID | None = None,
        dry_run: bool = False,
    ) -> DecayReport:
        """Rescore every active fact and retire those below the floor."""
        moment = now or utcnow()
        retired: list[str] = []
        protected = 0
        facts = self._semantic.list_facts(statuses=["active"])

        for fact in facts:
            score = decay_score(fact, self._settings, moment)
            should_retire = score < self._settings.retire_below

            if should_retire and is_protected(fact, self._settings):
                protected += 1
                should_retire = False

            if dry_run:
                continue

            rescored = replace(fact, decay_score=score)
            if should_retire:
                # Status and score change together so the audit row explains itself.
                rescored = replace(rescored, status="retired", updated_at=moment)
                self._semantic.update(rescored, reembed=False)
                self._ledger.record_audit(
                    fact.id,
                    "retire",
                    reason=(
                        f"Decayed to {score:.3f}, below the {self._settings.retire_below} "
                        f"floor, after {(moment - fact.last_seen_at).days} days unused."
                    ),
                    before={"decay_score": round(fact.decay_score, 4), "status": fact.status},
                    after={"decay_score": round(score, 4), "status": "retired"},
                    session_id=session_id,
                    run_id=run_id,
                )
                retired.append(fact.id)
            else:
                self._semantic.update(rescored, reembed=False)

        return DecayReport(run_id, len(facts), retired, protected)

    def preview(
        self, now: datetime | None = None, horizon_days: float | None = None, limit: int = 20
    ) -> list[ForgetPreview]:
        """Active facts ordered by how close they are to being forgotten."""
        moment = now or utcnow()
        previews: list[ForgetPreview] = []

        for fact in self._semantic.list_facts(statuses=["active"]):
            remaining = days_until_forgotten(fact, self._settings, moment)
            if remaining is None:
                continue  # protected: never forgotten
            if horizon_days is not None and remaining > horizon_days:
                continue
            previews.append(
                ForgetPreview(fact, decay_score(fact, self._settings, moment), remaining)
            )

        previews.sort(key=lambda preview: preview.days_remaining)
        return previews[:limit]

    def pin(self, fact_id: str, pinned: bool = True, session_id: UUID | None = None) -> Fact:
        """Protect a fact from ever being retired (or release it)."""
        fact = self._semantic.require(fact_id)
        updated = self._semantic.update(
            replace(fact, pinned=pinned, updated_at=utcnow()), reembed=False
        )
        self._ledger.record_audit(
            fact_id,
            "pin",
            reason="Pinned by hand." if pinned else "Unpinned by hand.",
            before={"pinned": fact.pinned},
            after={"pinned": pinned},
            session_id=session_id,
        )
        return updated
