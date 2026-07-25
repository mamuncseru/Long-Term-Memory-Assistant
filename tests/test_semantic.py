from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from memassist.models import Fact, utcnow
from memassist.semantic import SemanticStore, _build_where


def make_fact(text: str, **kwargs) -> Fact:
    return Fact.new(text, **kwargs)


# -- Fact model -----------------------------------------------------------


def test_new_fact_starts_active_and_unused():
    fact = Fact.new("the user drinks tea", kind="preference", importance=0.6)

    assert fact.is_active
    assert (fact.access_count, fact.reinforcement_count) == (0, 0)
    assert fact.decay_score == 0.6, "a fresh fact is as strong as it is important"
    assert fact.created_at == fact.updated_at == fact.last_seen_at


def test_fact_rejects_invalid_fields():
    with pytest.raises(ValueError, match="kind must be one of"):
        Fact.new("x", kind="rumour")
    with pytest.raises(ValueError, match="importance must be in"):
        Fact.new("x", importance=1.5)
    with pytest.raises(ValueError, match="confidence must be in"):
        Fact.new("x", confidence=-0.1)
    with pytest.raises(ValueError, match="text must not be empty"):
        Fact.new("   ")


def test_fact_metadata_round_trip():
    original = Fact.new(
        "the user's daughter is called Mira",
        kind="relationship",
        subject="user.daughter",
        importance=0.9,
        confidence=0.7,
        source_session_id="abc123",
        pinned=True,
    )

    restored = Fact.from_record(original.id, original.text, original.to_metadata())

    assert restored == original


def test_metadata_values_are_chroma_scalars():
    metadata = Fact.new("x", source_session_id=None).to_metadata()

    assert all(isinstance(value, (str, int, float, bool)) for value in metadata.values())
    assert metadata["superseded_by"] == "", "None becomes an empty string, not null"


# -- where-clause construction -------------------------------------------


def test_build_where_returns_none_without_filters():
    assert _build_where() is None


def test_build_where_single_clause_is_unwrapped():
    assert _build_where(statuses=["active"]) == {"status": {"$in": ["active"]}}


def test_build_where_combines_clauses_with_and():
    where = _build_where(statuses=["active"], subject="user", pinned=True)

    assert where == {
        "$and": [
            {"status": {"$in": ["active"]}},
            {"subject": "user"},
            {"pinned": True},
        ]
    }


# -- store round trips ----------------------------------------------------


def test_add_and_get(semantic: SemanticStore):
    fact = semantic.add(make_fact("the user lives in Lisbon", kind="identity"))

    stored = semantic.get(fact.id)

    assert stored == fact


def test_get_unknown_fact_returns_none_and_require_raises(semantic: SemanticStore):
    assert semantic.get("missing") is None

    with pytest.raises(KeyError, match="no such fact"):
        semantic.require("missing")


def test_add_many_and_get_many(semantic: SemanticStore):
    facts = semantic.add_many(
        [make_fact("fact one"), make_fact("fact two"), make_fact("fact three")]
    )

    fetched = semantic.get_many([facts[0].id, facts[2].id])

    assert {fact.text for fact in fetched} == {"fact one", "fact three"}
    assert semantic.add_many([]) == []
    assert semantic.get_many([]) == []


def test_count_by_status(semantic: SemanticStore):
    keep = semantic.add(make_fact("keep me"))
    drop = semantic.add(make_fact("forget me"))

    semantic.set_status(drop.id, "retired")

    assert semantic.count() == 2, "retired facts are kept, not deleted"
    assert semantic.count("active") == 1
    assert semantic.count("retired") == 1
    assert semantic.get(keep.id) is not None


def test_update_persists_metadata_changes(semantic: SemanticStore):
    fact = semantic.add(make_fact("the user runs on Tuesdays", kind="routine"))

    semantic.update(replace(fact, importance=0.95, reinforcement_count=3))

    stored = semantic.require(fact.id)
    assert stored.importance == 0.95
    assert stored.reinforcement_count == 3
    assert stored.text == fact.text


def test_update_reembeds_when_text_changes(semantic: SemanticStore):
    fact = semantic.add(make_fact("the user commutes by bicycle"))
    before = semantic.search("bicycle commute", k=1)[0].similarity

    semantic.update(replace(fact, text="the user commutes by train"))

    stored = semantic.require(fact.id)
    assert stored.text == "the user commutes by train"
    after = semantic.search("bicycle commute", k=1)[0].similarity
    assert after < before, "the new text should match the old query less well"


def test_set_status_records_supersession(semantic: SemanticStore):
    old = semantic.add(make_fact("the user lives in Lisbon", kind="identity"))
    new = semantic.add(make_fact("the user lives in Porto", kind="identity"))

    updated = semantic.set_status(old.id, "superseded", superseded_by=new.id)

    assert updated.status == "superseded"
    assert updated.superseded_by == new.id
    assert semantic.require(old.id).superseded_by == new.id


def test_set_status_rejects_unknown_status(semantic: SemanticStore):
    fact = semantic.add(make_fact("something"))

    with pytest.raises(ValueError, match="status must be one of"):
        semantic.set_status(fact.id, "forgotten")


def test_record_access_counts_uses_without_resetting_age(semantic: SemanticStore):
    """Recall is weaker evidence than the user saying it again, so age stands."""
    fact = semantic.add(make_fact("the user is vegetarian", kind="constraint"))

    accessed = semantic.record_access(fact.id)

    assert accessed.access_count == 1
    assert accessed.last_seen_at == fact.last_seen_at
    assert semantic.require(fact.id).access_count == 1

    assert semantic.record_access(fact.id).access_count == 2


# -- search ---------------------------------------------------------------


def test_search_on_empty_store_returns_nothing(semantic: SemanticStore):
    assert semantic.search("anything") == []


def test_search_ranks_the_relevant_fact_first(semantic: SemanticStore):
    semantic.add_many(
        [
            make_fact("the user has a dog named Rex", kind="relationship"),
            make_fact("the user is learning to play the cello", kind="project"),
            make_fact("the user dislikes early morning meetings", kind="preference"),
        ]
    )

    hits = semantic.search("tell me about the user's dog", k=3)

    assert hits[0].fact.text == "the user has a dog named Rex"
    assert hits[0].similarity >= hits[-1].similarity
    assert hits[0].similarity == pytest.approx(1.0 - hits[0].distance)


def test_search_respects_k(semantic: SemanticStore):
    semantic.add_many([make_fact(f"fact number {i}") for i in range(5)])

    assert len(semantic.search("fact", k=2)) == 2
    assert semantic.search("fact", k=0) == []


def test_search_asking_for_more_than_exists_is_safe(semantic: SemanticStore):
    semantic.add(make_fact("the only fact"))

    assert len(semantic.search("fact", k=50)) == 1


def test_search_excludes_non_active_facts_by_default(semantic: SemanticStore):
    retired = semantic.add(make_fact("the user lived in Berlin", kind="identity"))
    semantic.set_status(retired.id, "retired")

    assert semantic.search("where did the user live") == []
    assert len(semantic.search("where did the user live", statuses=None)) == 1
    assert len(semantic.search("where did the user live", statuses=["retired"])) == 1


def test_search_can_filter_by_kind_and_subject(semantic: SemanticStore):
    semantic.add(make_fact("the user prefers tea", kind="preference", subject="user"))
    semantic.add(
        make_fact("Mira prefers coffee", kind="relationship", subject="user.daughter")
    )

    by_kind = semantic.search("prefers a hot drink", k=5, kinds=["preference"])
    by_subject = semantic.search("prefers a hot drink", k=5, subject="user.daughter")

    assert [hit.fact.kind for hit in by_kind] == ["preference"]
    assert [hit.fact.subject for hit in by_subject] == ["user.daughter"]


def test_neighbours_excludes_the_fact_itself(semantic: SemanticStore):
    anchor = semantic.add(make_fact("the user has a dog named Rex"))
    semantic.add(make_fact("the user walks the dog every morning"))
    semantic.add(make_fact("the user files taxes in April"))

    neighbours = semantic.neighbours(anchor, k=2)

    assert anchor.id not in {hit.fact.id for hit in neighbours}
    assert len(neighbours) == 2


# -- listing --------------------------------------------------------------


def test_list_facts_defaults_to_active_and_sorts_by_creation(semantic: SemanticStore):
    now = utcnow()
    first = semantic.add(Fact.new("first", now=now - timedelta(hours=2)))
    second = semantic.add(Fact.new("second", now=now - timedelta(hours=1)))
    gone = semantic.add(Fact.new("gone", now=now))
    semantic.set_status(gone.id, "retired")

    listed = semantic.list_facts()

    assert [fact.id for fact in listed] == [first.id, second.id]


def test_list_facts_filters(semantic: SemanticStore):
    semantic.add(make_fact("pinned identity", kind="identity", pinned=True))
    semantic.add(make_fact("loose preference", kind="preference"))

    assert len(semantic.list_facts(kinds=["identity"])) == 1
    assert len(semantic.list_facts(pinned=True)) == 1
    assert len(semantic.list_facts(pinned=False)) == 1
    assert len(semantic.list_facts(limit=1)) == 1
    assert len(semantic.list_facts(statuses=None)) == 2


def test_reset_clears_the_collection(semantic: SemanticStore):
    semantic.add(make_fact("temporary"))

    semantic.reset()

    assert semantic.count() == 0
    assert semantic.add(make_fact("fresh start")) is not None


def test_facts_persist_across_store_instances(settings):
    first = SemanticStore(settings)
    fact = first.add(make_fact("the user was born in Coimbra", kind="identity"))

    reopened = SemanticStore(settings)

    assert reopened.require(fact.id).text == fact.text
