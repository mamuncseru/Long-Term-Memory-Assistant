"""The consolidation job that runs after a session.

Extract candidate facts from the transcript, then reconcile each one against
what is already known. A candidate can be genuinely new, a repeat of something
already believed, a sharper version of it, or a direct contradiction — and the
four cases must be handled differently, because a memory system that only ever
appends will happily hold "the user lives in Lisbon" and "the user lives in
Porto" at the same time.

Every outcome writes provenance (the turns it came from) and an audit row (what
changed), which is what makes the inspector's "why" view possible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Sequence
from uuid import UUID

from memassist.decay import DecayEngine
from memassist.extract import CandidateFact, extract_facts
from memassist.ledger import MemoryLedger
from memassist.models import Fact, SearchHit, utcnow

if TYPE_CHECKING:
    from memassist.config import Settings
    from memassist.episodic import EpisodicStore
    from memassist.modelclient import ModelClient
    from memassist.semantic import SemanticStore

TASK_ADJUDICATE = "adjudicate_fact"

ACTIONS = ("new", "reinforce", "update", "contradict")

#: Kinds where only one value can hold at a time, so a differing statement about
#: the same thing is a correction rather than an addition. Someone can like two
#: drinks and be allergic to two foods, but they live in one place.
SINGLE_VALUED_KINDS = ("identity",)

#: How much of the remaining headroom a repeat mention adds to importance.
REINFORCE_GAIN = 0.25

ADJUDICATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "target_fact_id": {
            "type": "string",
            "description": "The existing memory being acted on; empty string when action is 'new'",
        },
        "merged_text": {
            "type": "string",
            "description": "The single best statement; only for 'update', empty otherwise",
        },
        "reason": {"type": "string", "description": "One sentence, recorded in the audit log"},
    },
    "required": ["action", "target_fact_id", "merged_text", "reason"],
    "additionalProperties": False,
}

ADJUDICATION_SYSTEM = """\
You maintain the long-term memory of a personal assistant. You are given a newly \
extracted candidate fact and the existing memories most similar to it, as JSON. \
Decide what should happen to memory.

- "new": no existing memory covers this. Use it whenever the candidate is about a \
different thing, even if the wording is similar.
- "reinforce": an existing memory already says this and the conversation confirmed it \
again. Set target_fact_id.
- "update": an existing memory is about the same thing, and the candidate is more \
precise or adds detail. Set target_fact_id and return the single best combined \
statement as merged_text.
- "contradict": an existing memory is about the same thing and both cannot be true — \
the user moved, changed jobs, or changed their mind. The candidate replaces it. Set \
target_fact_id.

Choose "contradict" only for a genuine conflict. Two facts that can both be true at \
once ("likes tea", "likes coffee") are "new", not a contradiction. When in doubt \
between "update" and "contradict", prefer "update" if the old statement is still \
partly true, and "contradict" if believing it would now mislead.

Give a one-sentence reason. It goes in the audit log a human will read."""


@dataclass(frozen=True)
class Decision:
    """What consolidation did with one candidate fact."""

    action: str
    candidate: CandidateFact
    fact_id: str
    target_fact_id: str | None
    reason: str


@dataclass(frozen=True)
class ConsolidationResult:
    run_id: UUID
    session_id: UUID
    decisions: list[Decision]
    stats: dict[str, Any]


def _snapshot(fact: Fact) -> dict[str, Any]:
    """The parts of a fact worth keeping in an audit row."""
    return {
        "text": fact.text,
        "kind": fact.kind,
        "importance": round(fact.importance, 4),
        "confidence": round(fact.confidence, 4),
        "status": fact.status,
        "decay_score": round(fact.decay_score, 4),
        "reinforcement_count": fact.reinforcement_count,
    }


def build_adjudication_prompt(candidate: CandidateFact, neighbours: Sequence[SearchHit]) -> str:
    """The prompt is a JSON document so the offline adjudicator can read it too."""
    return json.dumps(
        {
            "candidate": {
                "text": candidate.text,
                "kind": candidate.kind,
                "subject": candidate.subject,
                "importance": candidate.importance,
            },
            "existing": [
                {
                    "fact_id": hit.fact.id,
                    "text": hit.fact.text,
                    "kind": hit.fact.kind,
                    "subject": hit.fact.subject,
                    "importance": round(hit.fact.importance, 3),
                    "similarity": round(hit.similarity, 3),
                }
                for hit in neighbours
            ],
        },
        indent=2,
    )


def _normalize(text: str) -> list[str]:
    return " ".join(text.lower().split()).rstrip(".").split()


def _common_prefix_length(left: Sequence[str], right: Sequence[str]) -> int:
    length = 0
    for a, b in zip(left, right):
        if a != b:
            break
        length += 1
    return length


def heuristic_adjudicate(prompt: str) -> dict[str, Any]:
    """Rule-based stand-in for the adjudicating model.

    Same-wording is reinforcement; one statement extending another is a
    refinement; a differing tail on a shared frame is a contradiction, but only
    for kinds that can hold one value at a time.
    """
    payload = json.loads(prompt)
    candidate = payload["candidate"]
    candidate_words = _normalize(candidate["text"])

    for existing in payload.get("existing", []):
        existing_words = _normalize(existing["text"])

        if candidate_words == existing_words:
            return {
                "action": "reinforce",
                "target_fact_id": existing["fact_id"],
                "merged_text": "",
                "reason": "The conversation repeated a memory already held.",
            }

        shared = _common_prefix_length(candidate_words, existing_words)
        if shared == min(len(candidate_words), len(existing_words)):
            longer = max(candidate["text"], existing["text"], key=len)
            return {
                "action": "update",
                "target_fact_id": existing["fact_id"],
                "merged_text": longer,
                "reason": "One statement is a more detailed version of the other.",
            }

        same_kind = candidate["kind"] == existing["kind"]
        if shared >= 3 and same_kind and candidate["kind"] in SINGLE_VALUED_KINDS:
            return {
                "action": "contradict",
                "target_fact_id": existing["fact_id"],
                "merged_text": "",
                "reason": "Both describe the same single-valued attribute with different values.",
            }

    return {
        "action": "new",
        "target_fact_id": "",
        "merged_text": "",
        "reason": "No existing memory covers this.",
    }


class Consolidator:
    """Runs the post-session consolidation job."""

    def __init__(
        self,
        episodic: EpisodicStore,
        semantic: SemanticStore,
        ledger: MemoryLedger,
        client: ModelClient,
        settings: Settings,
        decay_engine: DecayEngine | None = None,
    ) -> None:
        self._episodic = episodic
        self._semantic = semantic
        self._ledger = ledger
        self._client = client
        self._settings = settings
        self._decay = decay_engine or DecayEngine(semantic, ledger, settings)

    # -- adjudication -----------------------------------------------------

    def adjudicate(
        self, candidate: CandidateFact, neighbours: Sequence[SearchHit]
    ) -> dict[str, Any]:
        """Decide what to do with a candidate, defaulting to 'new' when unsure."""
        if not neighbours:
            return {
                "action": "new",
                "target_fact_id": "",
                "merged_text": "",
                "reason": "Memory holds nothing similar.",
            }

        answer = self._client.structured(
            task=TASK_ADJUDICATE,
            system=ADJUDICATION_SYSTEM,
            prompt=build_adjudication_prompt(candidate, neighbours),
            schema=ADJUDICATION_SCHEMA,
        )

        action = answer.get("action")
        target = str(answer.get("target_fact_id") or "")
        known_ids = {hit.fact.id for hit in neighbours}

        # The model may name a fact that was not offered, or ask for an action
        # that needs a target without giving one. Treating that as 'new' is the
        # safe failure: it adds a memory rather than overwriting the wrong one.
        if action not in ACTIONS or (action != "new" and target not in known_ids):
            return {
                "action": "new",
                "target_fact_id": "",
                "merged_text": "",
                "reason": "Adjudication was unusable; stored as a new memory instead.",
            }

        return {
            "action": action,
            "target_fact_id": target,
            "merged_text": str(answer.get("merged_text") or ""),
            "reason": str(answer.get("reason") or ""),
        }

    # -- applying a decision ---------------------------------------------

    def _attach_provenance(
        self, fact_id: str, candidate: CandidateFact, session_id: UUID
    ) -> None:
        events = self._episodic.get_events(candidate.source_event_ids)
        for event in events:
            self._ledger.record_provenance(fact_id, event.id, session_id, event.content)

    def _apply_new(
        self, candidate: CandidateFact, session_id: UUID, run_id: UUID, reason: str
    ) -> Decision:
        fact = Fact.new(
            text=candidate.text,
            kind=candidate.kind,
            subject=candidate.subject,
            importance=candidate.importance,
            confidence=candidate.confidence,
            source_session_id=str(session_id),
        )
        self._semantic.add(fact)
        self._attach_provenance(fact.id, candidate, session_id)
        self._ledger.record_audit(
            fact.id,
            "create",
            reason=reason,
            after=_snapshot(fact),
            session_id=session_id,
            run_id=run_id,
        )
        return Decision("new", candidate, fact.id, None, reason)

    def _apply_reinforce(
        self,
        candidate: CandidateFact,
        target: Fact,
        session_id: UUID,
        run_id: UUID,
        reason: str,
    ) -> Decision:
        # Repetition raises importance towards, but never to, certainty.
        importance = target.importance + (1.0 - target.importance) * REINFORCE_GAIN
        now = utcnow()
        updated = replace(
            target,
            importance=min(1.0, importance),
            confidence=max(target.confidence, candidate.confidence),
            reinforcement_count=target.reinforcement_count + 1,
            last_seen_at=now,
            updated_at=now,
            decay_score=min(1.0, importance),
            status="active",  # mentioning a forgotten fact brings it back
        )
        self._semantic.update(updated, reembed=False)
        self._attach_provenance(target.id, candidate, session_id)
        if target.status == "retired":
            reason = f"{reason} Revived a memory that had decayed."
        self._ledger.record_audit(
            target.id,
            "reinforce",
            reason=reason,
            before=_snapshot(target),
            after=_snapshot(updated),
            session_id=session_id,
            run_id=run_id,
        )
        return Decision("reinforce", candidate, target.id, target.id, reason)

    def _apply_update(
        self,
        candidate: CandidateFact,
        target: Fact,
        merged_text: str,
        session_id: UUID,
        run_id: UUID,
        reason: str,
    ) -> Decision:
        text = merged_text.strip() or candidate.text
        now = utcnow()
        updated = replace(
            target,
            text=text,
            kind=candidate.kind if candidate.kind != "other" else target.kind,
            importance=max(target.importance, candidate.importance),
            confidence=max(target.confidence, candidate.confidence),
            last_seen_at=now,
            updated_at=now,
            status="active",  # refining a forgotten fact brings it back too
        )
        self._semantic.update(updated, reembed=text != target.text)
        self._attach_provenance(target.id, candidate, session_id)
        self._ledger.record_audit(
            target.id,
            "update",
            reason=reason,
            before=_snapshot(target),
            after=_snapshot(updated),
            session_id=session_id,
            run_id=run_id,
        )
        return Decision("update", candidate, target.id, target.id, reason)

    def _apply_contradict(
        self,
        candidate: CandidateFact,
        target: Fact,
        session_id: UUID,
        run_id: UUID,
        reason: str,
    ) -> Decision:
        # A correction inherits the standing of what it replaces: if the old
        # belief mattered, being wrong about it matters just as much.
        fact = Fact.new(
            text=candidate.text,
            kind=candidate.kind if candidate.kind != "other" else target.kind,
            subject=candidate.subject,
            importance=max(candidate.importance, target.importance),
            confidence=candidate.confidence,
            source_session_id=str(session_id),
        )
        self._semantic.add(fact)
        superseded = self._semantic.set_status(target.id, "superseded", superseded_by=fact.id)
        self._attach_provenance(fact.id, candidate, session_id)

        self._ledger.record_audit(
            fact.id,
            "contradict",
            reason=reason,
            before=_snapshot(target),
            after=_snapshot(fact),
            session_id=session_id,
            run_id=run_id,
        )
        self._ledger.record_audit(
            target.id,
            "supersede",
            reason=f"Replaced by {fact.id}: {reason}",
            before=_snapshot(target),
            after=_snapshot(superseded),
            session_id=session_id,
            run_id=run_id,
        )
        return Decision("contradict", candidate, fact.id, target.id, reason)

    # -- the job ----------------------------------------------------------

    def consolidate_candidate(
        self, candidate: CandidateFact, session_id: UUID, run_id: UUID, neighbour_k: int = 5
    ) -> Decision:
        # Retired facts are considered too: bringing something up again should
        # revive the old memory rather than store a second copy of it. Superseded
        # facts are excluded — those were corrected, and stay corrected.
        neighbours = self._semantic.search(
            candidate.text, k=neighbour_k, statuses=["active", "retired"]
        )
        answer = self.adjudicate(candidate, neighbours)
        action, reason = answer["action"], answer["reason"]

        if action == "new":
            return self._apply_new(candidate, session_id, run_id, reason)

        target = self._semantic.get(answer["target_fact_id"])
        if target is None:  # vanished between search and write
            return self._apply_new(candidate, session_id, run_id, reason)

        if action == "reinforce":
            return self._apply_reinforce(candidate, target, session_id, run_id, reason)
        if action == "update":
            return self._apply_update(
                candidate, target, answer["merged_text"], session_id, run_id, reason
            )
        return self._apply_contradict(candidate, target, session_id, run_id, reason)

    def consolidate_session(
        self,
        session_id: UUID,
        max_facts: int = 12,
        neighbour_k: int = 5,
        decay: bool = True,
    ) -> ConsolidationResult:
        """Extract, reconcile, decay and record.

        Decay runs last, so a fact mentioned in this very session is fresh when
        the sweep looks at it. Marks the session consolidated when done.
        """
        session = self._episodic.get_session(session_id)
        if session is None:
            raise KeyError(f"no such session: {session_id}")

        run_id = self._ledger.start_run(session_id)
        try:
            transcript = self._episodic.render_transcript(session_id)
            event_ids = [event.id for event in self._episodic.transcript(session_id)]
            candidates = extract_facts(
                self._client, transcript, valid_event_ids=event_ids, max_facts=max_facts
            )

            decisions = [
                self.consolidate_candidate(candidate, session_id, run_id, neighbour_k)
                for candidate in candidates
            ]
            report = (
                self._decay.sweep(run_id=run_id, session_id=session_id) if decay else None
            )
        except Exception as exc:
            self._ledger.finish_run(run_id, status="failed", error=str(exc))
            raise

        stats = {
            "candidates": len(candidates),
            "new": sum(1 for d in decisions if d.action == "new"),
            "reinforced": sum(1 for d in decisions if d.action == "reinforce"),
            "updated": sum(1 for d in decisions if d.action == "update"),
            "contradicted": sum(1 for d in decisions if d.action == "contradict"),
            "active_facts": self._semantic.count("active"),
        }
        if report is not None:
            stats.update(report.as_stats())
        self._ledger.finish_run(run_id, stats=stats)
        self._episodic.mark_consolidated(session_id)

        return ConsolidationResult(run_id, session_id, decisions, stats)

    def consolidate_pending(self, user_id: str | None = None) -> list[ConsolidationResult]:
        """Drain the queue of sessions that ended without being consolidated."""
        return [
            self.consolidate_session(session.id)
            for session in self._episodic.pending_consolidation(user_id)
        ]
