from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from memassist.config import load_settings
from memassist.models import Fact, utcnow
from memassist.retrieve import (
    W_IMPORTANCE,
    W_RECENCY,
    W_SIMILARITY,
    RetrievedMemory,
    Retriever,
    render_memory_block,
)


def aged(days: float, text: str, **kwargs) -> Fact:
    moment = utcnow() - timedelta(days=days)
    fact = Fact.new(text, **kwargs)
    return replace(fact, created_at=moment, updated_at=moment, last_seen_at=moment)


# -- scoring --------------------------------------------------------------


def test_weights_sum_to_one():
    assert W_SIMILARITY + W_IMPORTANCE + W_RECENCY == pytest.approx(1.0)


def test_score_blends_similarity_importance_and_recency(memory):
    fresh_and_vital = Fact.new("x", importance=1.0)

    assert memory.retriever.score(fresh_and_vital, similarity=1.0) == pytest.approx(1.0)


def test_importance_breaks_a_tie_on_similarity(memory):
    trivial = Fact.new("x", importance=0.2)
    vital = Fact.new("x", importance=0.9)

    assert memory.retriever.score(vital, 0.5) > memory.retriever.score(trivial, 0.5)


def test_a_stale_memory_scores_below_an_identical_fresh_one(memory):
    fresh = aged(0, "the user enjoys sailing", importance=0.5)
    stale = aged(365, "the user enjoys sailing", importance=0.5)

    assert memory.retriever.score(fresh, 0.6) > memory.retriever.score(stale, 0.6)


def test_negative_similarity_does_not_subtract(memory):
    fact = Fact.new("x", importance=0.5)

    assert memory.retriever.score(fact, -0.4) == pytest.approx(
        memory.retriever.score(fact, 0.0)
    )


# -- core memories --------------------------------------------------------


def test_core_memories_are_pinned_or_important(memory):
    memory.semantic.add(Fact.new("the user is allergic to shellfish", importance=0.95))
    memory.semantic.add(replace(Fact.new("call the user Ada", importance=0.2), pinned=True))
    memory.semantic.add(Fact.new("the user enjoys sailing", importance=0.4))

    core = {fact.text for fact in memory.retriever.core_memories()}

    assert core == {"the user is allergic to shellfish", "call the user Ada"}


def test_core_memories_respect_their_slot_limit(memory):
    for index in range(5):
        memory.semantic.add(Fact.new(f"vital fact {index}", importance=0.95))

    assert len(memory.retriever.core_memories(limit=2)) == 2


def test_core_memories_arrive_even_when_nothing_matches(memory):
    memory.semantic.add(Fact.new("the user is allergic to shellfish", importance=0.95))

    memories = memory.retriever.retrieve("what is the capital of Peru")

    assert [m.fact.text for m in memories] == ["the user is allergic to shellfish"]
    assert memories[0].is_core
    assert "always included" in memories[0].why


def test_core_memories_are_not_listed_twice(memory):
    memory.semantic.add(Fact.new("the user is allergic to shellfish", importance=0.95))

    memories = memory.retriever.retrieve("tell me about shellfish allergies")

    assert len(memories) == 1


def test_core_memories_can_be_switched_off(memory):
    """Without the core guarantee a vital fact competes on relevance like any other."""
    memory.semantic.add(Fact.new("the user is allergic to shellfish", importance=0.95))

    assert memory.retriever.retrieve("capital of Peru", include_core=False) == []
    assert memory.retriever.retrieve("shellfish", include_core=False)[0].is_core is False


# -- retrieval ------------------------------------------------------------


def test_retrieve_on_empty_memory_returns_nothing(memory):
    assert memory.retriever.retrieve("anything") == []


def test_retrieve_ranks_the_relevant_memory_first(memory):
    memory.semantic.add(Fact.new("the user has a dog named Rex", importance=0.5))
    memory.semantic.add(Fact.new("the user files taxes every April", importance=0.5))

    memories = memory.retriever.retrieve("tell me about the dog")

    assert memories[0].fact.text == "the user has a dog named Rex"
    assert memories[0].rank == 1
    assert memories[-1].rank == len(memories)


def test_retrieve_honours_the_configured_budget(memory, monkeypatch: pytest.MonkeyPatch):
    for index in range(6):
        memory.semantic.add(Fact.new(f"fact number {index}", importance=0.5))

    assert len(memory.retriever.retrieve("fact", k=2)) == 2

    monkeypatch.setenv("MEMASSIST_RETRIEVAL_K", "3")
    narrow = Retriever(memory.semantic, load_settings(), memory.ledger)
    assert len(narrow.retrieve("fact")) == 3


def test_retrieve_with_no_budget_returns_nothing(memory):
    memory.semantic.add(Fact.new("something", importance=0.9))

    assert memory.retriever.retrieve("something", k=0) == []


def test_retired_and_superseded_memories_are_not_retrieved(memory):
    forgotten = memory.semantic.add(Fact.new("the user used to live in Berlin", importance=0.5))
    memory.semantic.set_status(forgotten.id, "retired")

    assert memory.retriever.retrieve("where does the user live") == []


def test_spare_budget_is_not_padded_with_irrelevant_memories(memory):
    """An unrelated memory presented as relevant is worse than one fewer memory."""
    memory.semantic.add(Fact.new("the user has a dog named Rex", importance=0.5))
    memory.semantic.add(Fact.new("the user files taxes every April", importance=0.5))

    memories = memory.retriever.retrieve("dog named Rex", k=8)

    assert [m.fact.text for m in memories] == ["the user has a dog named Rex"]


def test_an_empty_query_returns_only_core_memories(memory):
    memory.semantic.add(Fact.new("the user is allergic to shellfish", importance=0.95))
    memory.semantic.add(Fact.new("the user enjoys sailing", importance=0.4))

    memories = memory.retriever.retrieve("")

    assert [m.fact.text for m in memories] == ["the user is allergic to shellfish"]


# -- logging --------------------------------------------------------------


def test_for_conversation_logs_what_was_used(memory):
    session = memory.episodic.start_session()
    fact = memory.semantic.add(Fact.new("the user has a dog named Rex", importance=0.6))

    memory.retriever.for_conversation(session.id, "tell me about the dog")

    logged = memory.ledger.retrievals_for_session(session.id)
    assert len(logged) == 1
    assert logged[0]["fact_id"] == fact.id
    assert logged[0]["rank"] == 1
    assert logged[0]["query"] == "tell me about the dog"
    assert 0.0 < logged[0]["score"] <= 1.0


def test_for_conversation_counts_the_access(memory):
    session = memory.episodic.start_session()
    fact = memory.semantic.add(Fact.new("the user has a dog named Rex", importance=0.6))

    memory.retriever.for_conversation(session.id, "the dog")

    used = memory.semantic.require(fact.id)
    assert used.access_count == 1
    assert used.last_seen_at == fact.last_seen_at, "recall is not the same as being told again"


def test_retrievals_for_a_fact_show_where_it_was_used(memory):
    session = memory.episodic.start_session()
    fact = memory.semantic.add(Fact.new("the user has a dog named Rex", importance=0.6))

    memory.retriever.for_conversation(session.id, "the dog")

    history = memory.ledger.retrievals_for(fact.id)
    assert len(history) == 1
    assert history[0]["session_id"] == session.id


def test_retrieval_works_without_a_ledger(memory):
    quiet = Retriever(memory.semantic, memory.settings)
    memory.semantic.add(Fact.new("the user has a dog named Rex", importance=0.6))
    session = memory.episodic.start_session()

    memories = quiet.for_conversation(session.id, "the dog")

    assert len(memories) == 1
    assert memory.ledger.retrievals_for_session(session.id) == []


# -- rendering ------------------------------------------------------------


def test_memory_block_is_empty_when_nothing_was_recalled():
    assert render_memory_block([]) == ""


def test_memory_block_lists_facts_with_context():
    memories = [
        RetrievedMemory(
            fact=Fact.new("the user lives in Porto", kind="identity", importance=0.9),
            score=0.8,
            similarity=0.7,
            recency=1.0,
            is_core=False,
            rank=1,
        )
    ]

    block = render_memory_block(memories)

    assert "- the user lives in Porto (identity, importance 0.90)" in block
    assert "earlier conversations" in block
    assert "believe the person" in block, "the user outranks the memory"
