from __future__ import annotations

import json

import pytest

from memassist.consolidate import (
    TASK_ADJUDICATE,
    build_adjudication_prompt,
    heuristic_adjudicate,
)
from memassist.extract import TASK_EXTRACT, CandidateFact
from memassist.models import Fact, SearchHit


def hit(text: str, fact_id: str = "f1", kind: str = "identity", similarity: float = 0.9):
    return SearchHit(
        fact=Fact.new(text, kind=kind, fact_id=fact_id), similarity=similarity, distance=0.1
    )


def candidate(text: str, kind: str = "identity", **kwargs) -> CandidateFact:
    return CandidateFact(text=text, kind=kind, **kwargs)


def converse(memory, turns: list[tuple[str, str]], title: str | None = None):
    """Record a whole conversation and consolidate it."""
    session = memory.episodic.start_session(title=title)
    for role, content in turns:
        memory.episodic.append_event(session.id, role, content)
    memory.episodic.end_session(session.id)
    return session, memory.consolidator.consolidate_session(session.id)


# -- prompt construction --------------------------------------------------


def test_adjudication_prompt_is_json_with_candidate_and_neighbours():
    payload = json.loads(
        build_adjudication_prompt(candidate("The user lives in Porto"), [hit("The user lives in Lisbon")])
    )

    assert payload["candidate"]["text"] == "The user lives in Porto"
    assert payload["existing"][0]["fact_id"] == "f1"
    assert payload["existing"][0]["similarity"] == 0.9


# -- heuristic adjudication ----------------------------------------------


def adjudicate(cand: CandidateFact, neighbours) -> dict:
    return heuristic_adjudicate(build_adjudication_prompt(cand, neighbours))


def test_identical_wording_is_reinforcement():
    answer = adjudicate(candidate("The user lives in Lisbon"), [hit("The user lives in Lisbon")])

    assert answer["action"] == "reinforce"
    assert answer["target_fact_id"] == "f1"


def test_wording_differences_still_count_as_repetition():
    answer = adjudicate(candidate("the user lives in lisbon."), [hit("The user lives in Lisbon")])

    assert answer["action"] == "reinforce"


def test_a_conflicting_single_valued_fact_is_a_contradiction():
    answer = adjudicate(candidate("The user lives in Porto"), [hit("The user lives in Lisbon")])

    assert answer["action"] == "contradict"
    assert answer["target_fact_id"] == "f1"


def test_two_preferences_can_both_be_true():
    answer = adjudicate(
        candidate("The user likes coffee", kind="preference"),
        [hit("The user likes tea", kind="preference")],
    )

    assert answer["action"] == "new", "liking two things is not a contradiction"


def test_an_extended_statement_is_a_refinement():
    answer = adjudicate(
        candidate("The user works at Anthropic in London"), [hit("The user works at Anthropic")]
    )

    assert answer["action"] == "update"
    assert answer["merged_text"] == "The user works at Anthropic in London"


def test_unrelated_facts_are_new():
    answer = adjudicate(
        candidate("The user has a dog named Rex", kind="relationship"),
        [hit("The user works at Anthropic")],
    )

    assert answer["action"] == "new"
    assert answer["target_fact_id"] == ""


def test_no_neighbours_means_new(memory):
    answer = memory.consolidator.adjudicate(candidate("anything"), [])

    assert answer["action"] == "new"
    assert memory.client.usage.calls == 0, "no model call when memory is empty"


# -- adjudication guardrails ---------------------------------------------


def test_unknown_target_falls_back_to_new(memory):
    memory.client.structured_handlers[TASK_ADJUDICATE] = lambda prompt: {
        "action": "contradict",
        "target_fact_id": "does-not-exist",
        "merged_text": "",
        "reason": "hallucinated",
    }

    answer = memory.consolidator.adjudicate(candidate("x"), [hit("y")])

    assert answer["action"] == "new"
    assert "unusable" in answer["reason"]


def test_unknown_action_falls_back_to_new(memory):
    memory.client.structured_handlers[TASK_ADJUDICATE] = lambda prompt: {
        "action": "obliterate",
        "target_fact_id": "f1",
        "merged_text": "",
        "reason": "nope",
    }

    assert memory.consolidator.adjudicate(candidate("x"), [hit("y")])["action"] == "new"


# -- applying decisions ---------------------------------------------------


def test_new_fact_is_stored_with_provenance_and_audit(memory):
    session, result = converse(memory, [("user", "I live in Lisbon.")])

    assert result.stats["new"] == 1
    fact = memory.semantic.list_facts()[0]
    assert fact.text == "The user lives in Lisbon"
    assert fact.source_session_id == str(session.id)

    provenance = memory.ledger.provenance_for(fact.id)
    assert provenance[0].snippet == "I live in Lisbon."

    audit = memory.ledger.audit_for(fact.id)
    assert [entry.action for entry in audit] == ["create"]
    assert audit[0].after["text"] == "The user lives in Lisbon"
    assert audit[0].run_id == result.run_id


def test_repeating_a_fact_reinforces_rather_than_duplicates(memory):
    converse(memory, [("user", "I live in Lisbon.")])
    before = memory.semantic.list_facts()[0]

    _session, result = converse(memory, [("user", "As I said, I live in Lisbon.")])

    assert result.stats["reinforced"] == 1
    assert len(memory.semantic.list_facts()) == 1, "no duplicate memory"

    after = memory.semantic.require(before.id)
    assert after.reinforcement_count == 1
    assert after.importance > before.importance
    assert after.last_seen_at > before.last_seen_at
    assert [e.action for e in memory.ledger.audit_for(before.id)] == ["create", "reinforce"]


def test_reinforcement_approaches_but_never_reaches_certainty(memory):
    converse(memory, [("user", "I live in Lisbon.")])
    fact_id = memory.semantic.list_facts()[0].id

    for _ in range(12):
        converse(memory, [("user", "I live in Lisbon.")])

    fact = memory.semantic.require(fact_id)
    assert fact.importance < 1.0
    assert fact.reinforcement_count == 12


def test_gathering_evidence_accumulates_provenance(memory):
    converse(memory, [("user", "I live in Lisbon.")])
    fact_id = memory.semantic.list_facts()[0].id

    converse(memory, [("user", "I live in Lisbon.")])

    provenance = memory.ledger.provenance_for(fact_id)
    assert len(provenance) == 2, "each mention is separate evidence for the same belief"


def test_a_contradiction_supersedes_the_old_belief(memory):
    converse(memory, [("user", "I live in Lisbon.")], title="first")
    original = memory.semantic.list_facts()[0]

    _session, result = converse(memory, [("user", "I moved to Porto.")], title="second")

    assert result.stats["contradicted"] == 1

    active = memory.semantic.list_facts()
    assert [fact.text for fact in active] == ["The user lives in Porto"]

    replaced = memory.semantic.require(original.id)
    assert replaced.status == "superseded"
    assert replaced.superseded_by == active[0].id

    assert [e.action for e in memory.ledger.audit_for(original.id)] == ["create", "supersede"]
    new_timeline = memory.ledger.audit_for(active[0].id)
    assert [e.action for e in new_timeline] == ["contradict"]
    assert new_timeline[0].before["text"] == "The user lives in Lisbon"


def test_a_correction_inherits_the_standing_of_what_it_replaces(memory):
    """Being wrong about something important matters as much as the original."""
    converse(memory, [("user", "I live in Lisbon.")])
    converse(memory, [("user", "I live in Lisbon.")])  # reinforced above its base importance
    original = memory.semantic.list_facts()[0]
    assert original.importance > 0.9

    converse(memory, [("user", "I moved to Porto.")])

    current = memory.semantic.list_facts()[0]
    assert current.text == "The user lives in Porto"
    assert current.importance == pytest.approx(original.importance), (
        "the correction keeps the standing the old belief had earned"
    )


def test_a_refinement_rewrites_the_existing_memory(memory):
    converse(memory, [("user", "I work at Anthropic.")])
    original = memory.semantic.list_facts()[0]

    _session, result = converse(memory, [("user", "I work at Anthropic in London.")])

    assert result.stats["updated"] == 1
    updated = memory.semantic.require(original.id)
    assert updated.text == "The user works at Anthropic in London"
    assert len(memory.semantic.list_facts()) == 1

    audit = memory.ledger.audit_for(original.id)
    assert [entry.action for entry in audit] == ["create", "update"]
    assert audit[1].before["text"] == "The user works at Anthropic"


def test_updated_text_is_searchable_by_its_new_wording(memory):
    converse(memory, [("user", "I work at Anthropic.")])
    converse(memory, [("user", "I work at Anthropic in London.")])

    hits = memory.semantic.search("London", k=1)

    assert "London" in hits[0].fact.text


# -- the job --------------------------------------------------------------


def test_consolidation_records_a_run_with_statistics(memory):
    _session, result = converse(
        memory, [("user", "I live in Lisbon and I love strong coffee.")]
    )

    run = memory.ledger.get_run(result.run_id)
    assert run is not None
    assert run.status == "ok"
    assert run.finished_at is not None
    assert run.stats["candidates"] >= 2
    assert run.stats["active_facts"] == memory.semantic.count("active")


def test_consolidation_marks_the_session_done(memory):
    session, _result = converse(memory, [("user", "I live in Lisbon.")])

    assert memory.episodic.get_session(session.id).consolidated_at is not None
    assert memory.episodic.pending_consolidation() == []


def test_consolidating_an_empty_session_is_harmless(memory):
    session = memory.episodic.start_session()
    memory.episodic.end_session(session.id)

    result = memory.consolidator.consolidate_session(session.id)

    assert result.stats["candidates"] == 0
    assert memory.ledger.get_run(result.run_id).status == "ok"


def test_assistant_turns_do_not_become_memories(memory):
    _session, result = converse(
        memory,
        [
            ("user", "What should I know about you?"),
            ("assistant", "I live in a datacentre and I love helping."),
        ],
    )

    assert result.stats["candidates"] == 0
    assert memory.semantic.count() == 0


def test_unknown_session_raises(memory):
    from uuid import uuid4

    with pytest.raises(KeyError, match="no such session"):
        memory.consolidator.consolidate_session(uuid4())


def test_a_failing_run_is_recorded_before_the_error_propagates(memory):
    session = memory.episodic.start_session()
    memory.episodic.append_event(session.id, "user", "I live in Lisbon.")
    memory.episodic.end_session(session.id)

    def explode(prompt):
        raise RuntimeError("model unavailable")

    memory.client.structured_handlers[TASK_EXTRACT] = explode

    with pytest.raises(RuntimeError, match="model unavailable"):
        memory.consolidator.consolidate_session(session.id)

    run = memory.ledger.recent_runs(limit=1)[0]
    assert run.status == "failed"
    assert "model unavailable" in run.error
    assert memory.episodic.get_session(session.id).needs_consolidation, "still queued for retry"


def test_consolidate_pending_drains_the_queue(memory):
    for text in ["I live in Lisbon.", "I work at Anthropic."]:
        session = memory.episodic.start_session()
        memory.episodic.append_event(session.id, "user", text)
        memory.episodic.end_session(session.id)

    results = memory.consolidator.consolidate_pending()

    assert len(results) == 2
    assert memory.episodic.pending_consolidation() == []
    assert memory.semantic.count("active") == 2


def test_decisions_report_what_happened_to_each_candidate(memory):
    _session, result = converse(memory, [("user", "I live in Lisbon.")])
    _session, second = converse(memory, [("user", "I moved to Porto.")])

    decision = second.decisions[0]
    assert decision.action == "contradict"
    assert decision.target_fact_id == result.decisions[0].fact_id
    assert decision.fact_id != decision.target_fact_id
    assert decision.reason


def test_a_full_story_leaves_memory_consistent(memory):
    """Learn, reinforce, refine, then correct — one belief at the end."""
    converse(memory, [("user", "Hi, my name is Ada and I live in Lisbon.")])
    converse(memory, [("user", "I live in Lisbon, as I mentioned.")])
    converse(memory, [("user", "I'm allergic to shellfish.")])
    converse(memory, [("user", "I moved to Porto.")])

    active = {fact.text for fact in memory.semantic.list_facts()}

    assert "The user lives in Porto" in active
    assert "The user lives in Lisbon" not in active
    assert "The user's name is Ada" in active
    assert "The user is allergic to shellfish" in active
    assert memory.semantic.count("superseded") == 1
