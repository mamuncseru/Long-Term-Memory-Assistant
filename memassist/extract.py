"""Turning a conversation into candidate facts.

The model is asked for durable, self-contained statements about the user, each
citing the transcript turns it came from — those citations become the provenance
rows that let the inspector answer "why do you think that?".

Whatever the model returns is treated as untrusted: kinds are checked, scores
clamped, duplicates collapsed and hallucinated event ids dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from memassist.models import FACT_KINDS

if TYPE_CHECKING:
    from memassist.modelclient import ModelClient

TASK_EXTRACT = "extract_facts"

#: Structured outputs reject numeric bounds, so ranges are enforced in code.
EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "A single self-contained statement in the third person",
                    },
                    "kind": {"type": "string", "enum": list(FACT_KINDS)},
                    "subject": {
                        "type": "string",
                        "description": "Who or what the fact is about, e.g. 'user' or 'user.daughter'",
                    },
                    "importance": {"type": "number"},
                    "confidence": {"type": "number"},
                    "source_event_ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": [
                    "text",
                    "kind",
                    "subject",
                    "importance",
                    "confidence",
                    "source_event_ids",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["facts"],
    "additionalProperties": False,
}

EXTRACTION_SYSTEM = """\
You maintain the long-term memory of a personal assistant. Given a transcript of \
one conversation, extract the facts about the user that are worth remembering in \
future conversations.

What to extract:
- Things that stay true after this conversation ends: who the user is, their \
preferences, constraints, relationships, routines, and the projects they are working on.
- Write each fact as one self-contained statement in the third person, understandable \
with no other context. "The user's daughter is called Mira", not "her name is Mira".
- Prefer specific over vague. Split compound statements into separate facts.

What to skip:
- Small talk, questions the user asked, and anything only the assistant said or suggested.
- Anything true only inside this conversation ("the user wants a summary of this document").
- Facts you would be unable to act on later.

Scoring:
- importance: 0.9-1.0 for identity and safety-critical facts such as allergies; \
0.7-0.9 for stable preferences, close relationships and active projects; 0.4-0.7 for \
useful but replaceable detail; 0.1-0.4 for minor or short-lived facts.
- confidence: how plainly the transcript states it. Something the user said outright \
is high; something you inferred is low.

Cite the bracketed id of every turn that supports the fact in source_event_ids.
If the conversation contains nothing durable, return an empty list."""

_TRANSCRIPT_LINE = re.compile(r"^\[(\d+)\]\s+(\w+):\s*(.*)$")


@dataclass(frozen=True)
class CandidateFact:
    """A fact proposed by extraction, before it is reconciled with what is known."""

    text: str
    kind: str = "other"
    subject: str = "user"
    importance: float = 0.5
    confidence: float = 0.8
    source_event_ids: list[int] = field(default_factory=list)


def _clamp(value: Any, default: float = 0.5) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return min(1.0, max(0.0, number))


def build_extraction_prompt(transcript: str, max_facts: int) -> str:
    return (
        f"Conversation transcript:\n\n{transcript}\n\n"
        f"Extract at most {max_facts} durable facts about the user."
    )


def parse_transcript(transcript: str) -> list[tuple[int, str, str]]:
    """Split a rendered transcript back into `(event_id, role, content)` triples."""
    parsed: list[tuple[int, str, str]] = []
    for line in transcript.splitlines():
        match = _TRANSCRIPT_LINE.match(line.strip())
        if match:
            parsed.append((int(match.group(1)), match.group(2), match.group(3)))
    return parsed


def normalize_candidates(
    payload: dict[str, Any],
    valid_event_ids: Iterable[int] | None = None,
    max_facts: int = 12,
) -> list[CandidateFact]:
    """Validate and clean whatever the model produced."""
    allowed = set(valid_event_ids) if valid_event_ids is not None else None
    seen: set[str] = set()
    candidates: list[CandidateFact] = []

    for raw in payload.get("facts") or []:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text") or "").strip()
        if not text:
            continue
        key = " ".join(text.lower().split()).rstrip(".")
        if key in seen:
            continue
        seen.add(key)

        kind = raw.get("kind")
        subject = str(raw.get("subject") or "user").strip() or "user"

        event_ids: list[int] = []
        for value in raw.get("source_event_ids") or []:
            try:
                event_id = int(value)
            except (TypeError, ValueError):
                continue
            if allowed is not None and event_id not in allowed:
                continue  # the model cited a turn that is not in this transcript
            if event_id not in event_ids:
                event_ids.append(event_id)

        candidates.append(
            CandidateFact(
                text=text,
                kind=kind if kind in FACT_KINDS else "other",
                subject=subject,
                importance=_clamp(raw.get("importance")),
                confidence=_clamp(raw.get("confidence"), default=0.8),
                source_event_ids=event_ids,
            )
        )
        if len(candidates) >= max_facts:
            break

    return candidates


def extract_facts(
    client: ModelClient,
    transcript: str,
    valid_event_ids: Sequence[int] | None = None,
    max_facts: int = 12,
) -> list[CandidateFact]:
    """Extract candidate facts from a rendered transcript."""
    if not transcript.strip():
        return []

    if valid_event_ids is None:
        valid_event_ids = [event_id for event_id, _role, _text in parse_transcript(transcript)]

    payload = client.structured(
        task=TASK_EXTRACT,
        system=EXTRACTION_SYSTEM,
        prompt=build_extraction_prompt(transcript, max_facts),
        schema=EXTRACTION_SCHEMA,
    )
    return normalize_candidates(payload, valid_event_ids, max_facts)


# -- offline extraction ---------------------------------------------------


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    template: str
    kind: str
    importance: float
    subject: str = "user"


def _rule(regex: str, template: str, kind: str, importance: float, subject: str = "user") -> _Rule:
    return _Rule(re.compile(regex, re.IGNORECASE), template, kind, importance, subject)


#: "My name is Ada and I live in Lisbon" must not capture the second clause.
#: Only break on a conjunction that starts a new statement, so compound objects
#: like "strong coffee and long walks" survive intact.
_CLAUSE_BREAK = re.compile(r"\s+(?:and|but|so|because|then)\s+(?=(?:i|my|we)\b)", re.IGNORECASE)

#: Trailing time expressions add nothing to a durable fact.
_TRAILING_TIME = re.compile(
    r"\s+(?:(?:last|next|this)\s+\w+|yesterday|today|tonight|recently|just now|now)$",
    re.IGNORECASE,
)

#: The transcript is first person; remembered facts are third person.
_FIRST_PERSON = ((re.compile(r"\bmy\b", re.IGNORECASE), "their"),
                 (re.compile(r"\bmine\b", re.IGNORECASE), "theirs"))


def _clean_capture(value: str) -> str:
    """Tidy a captured phrase into something worth storing as a memory."""
    break_match = _CLAUSE_BREAK.search(value)
    if break_match:
        value = value[: break_match.start()]
    value = _TRAILING_TIME.sub("", value.strip())
    for pattern, replacement in _FIRST_PERSON:
        value = pattern.sub(replacement, value)
    return value.strip().rstrip(".!?,;")


#: Ordered most specific first. Every match becomes a candidate; duplicates are
#: collapsed later, so overlapping rules are harmless.
HEURISTIC_RULES: tuple[_Rule, ...] = (
    _rule(r"\bmy name is ([^.,;!?]+)", "The user's name is {0}", "identity", 0.95),
    _rule(r"\bcall me ([^.,;!?]+)", "The user prefers to be called {0}", "identity", 0.9),
    _rule(
        r"\bI(?:'m| am) allergic to ([^.,;!?]+)",
        "The user is allergic to {0}",
        "constraint",
        0.95,
    ),
    _rule(
        r"\bI(?:'m| am) (?:a )?(vegetarian|vegan|pescatarian|teetotal)",
        "The user is {0}",
        "constraint",
        0.85,
    ),
    _rule(r"\bI (?:just )?moved to ([^.,;!?]+)", "The user lives in {0}", "identity", 0.9),
    _rule(r"\bI live in ([^.,;!?]+)", "The user lives in {0}", "identity", 0.9),
    _rule(r"\bI work (?:at|for) ([^.,;!?]+)", "The user works at {0}", "identity", 0.85),
    _rule(
        r"\bmy (wife|husband|partner|son|daughter|brother|sister|dog|cat|manager)"
        r" is(?: called| named)? ([^.,;!?]+)",
        "The user's {0} is {1}",
        "relationship",
        0.8,
        subject="user.{0}",
    ),
    _rule(
        r"\bI(?:'m| am) (?:working on|building) ([^.,;!?]+)",
        "The user is working on {0}",
        "project",
        0.75,
    ),
    _rule(
        r"\bI(?:'m| am) learning ([^.,;!?]+)", "The user is learning {0}", "project", 0.6
    ),
    _rule(
        r"\bI (?:hate|dislike|can't stand|cannot stand|don't like) ([^.,;!?]+)",
        "The user dislikes {0}",
        "preference",
        0.6,
    ),
    _rule(
        r"\bI (?:like|love|enjoy|prefer) ([^.,;!?]+)",
        "The user likes {0}",
        "preference",
        0.6,
    ),
    _rule(
        r"\bI (?:usually|always|normally) ([^.,;!?]+)",
        "The user usually {0}",
        "routine",
        0.5,
    ),
)


def heuristic_extract(prompt: str) -> dict[str, Any]:
    """Rule-based stand-in for model extraction.

    Reads the transcript back out of the prompt and applies surface patterns to
    the user's turns. Deterministic, keyless, and good enough to drive the demo
    and the tests on conversations it has not seen before.
    """
    facts: list[dict[str, Any]] = []
    for event_id, role, content in parse_transcript(prompt):
        if role != "user":
            continue
        for rule in HEURISTIC_RULES:
            for match in rule.pattern.finditer(content):
                groups = [_clean_capture(group) for group in match.groups() if group]
                if not groups or not all(groups):
                    continue
                facts.append(
                    {
                        "text": rule.template.format(*groups),
                        "kind": rule.kind,
                        "subject": rule.subject.format(*groups),
                        "importance": rule.importance,
                        "confidence": 0.8,
                        "source_event_ids": [event_id],
                    }
                )
    return {"facts": facts}
