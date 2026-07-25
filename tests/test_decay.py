from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from memassist.config import load_settings
from memassist.decay import (
    DecayEngine,
    days_until_forgotten,
    decay_score,
    effective_half_life,
    is_protected,
)
from memassist.models import Fact, utcnow


@pytest.fixture
def defaults():
    return load_settings()


def aged(days: float, **kwargs) -> Fact:
    """A fact last seen `days` ago."""
    moment = utcnow() - timedelta(days=days)
    fact = Fact.new(kwargs.pop("text", "the user likes sailing"), **kwargs)
    return replace(fact, created_at=moment, updated_at=moment, last_seen_at=moment)


# -- the curve ------------------------------------------------------------


def test_a_fresh_fact_is_as_strong_as_it_is_important(defaults):
    fact = Fact.new("x", importance=0.7)

    assert decay_score(fact, defaults) == pytest.approx(0.7, abs=1e-6)


def test_strength_halves_after_one_half_life(defaults):
    fact = aged(effective_half_life(Fact.new("x", importance=0.6), 30.0), importance=0.6)

    assert decay_score(fact, defaults) == pytest.approx(0.3, rel=1e-3)


def test_important_facts_decay_more_slowly(defaults):
    trivial = aged(60, importance=0.3)
    vital = aged(60, importance=0.8)

    assert decay_score(vital, defaults) / 0.8 > decay_score(trivial, defaults) / 0.3


def test_repetition_and_use_stretch_the_half_life():
    plain = Fact.new("x", importance=0.5)
    repeated = replace(plain, reinforcement_count=3)
    used = replace(plain, access_count=4)

    base = effective_half_life(plain, 30.0)
    assert effective_half_life(repeated, 30.0) > base
    assert effective_half_life(used, 30.0) > base


def test_a_repeated_fact_outlives_a_one_off(defaults):
    one_off = aged(90, importance=0.5)
    repeated = replace(aged(90, importance=0.5), reinforcement_count=4)

    assert decay_score(repeated, defaults) > decay_score(one_off, defaults)


def test_a_future_timestamp_does_not_strengthen_a_fact(defaults):
    fact = aged(-10, importance=0.5)  # clock skew

    assert decay_score(fact, defaults) == pytest.approx(0.5)


# -- protection -----------------------------------------------------------


def test_pinned_and_high_importance_facts_are_protected(defaults):
    assert is_protected(replace(Fact.new("x", importance=0.1), pinned=True), defaults)
    assert is_protected(Fact.new("x", importance=defaults.pin_above), defaults)
    assert not is_protected(Fact.new("x", importance=0.5), defaults)


def test_protected_facts_never_expire(defaults):
    pinned = replace(aged(3650, importance=0.2), pinned=True)

    assert days_until_forgotten(pinned, defaults) is None


def test_days_until_forgotten_counts_down(defaults):
    fresh = aged(0, importance=0.5)
    older = aged(30, importance=0.5)

    assert days_until_forgotten(older, defaults) < days_until_forgotten(fresh, defaults)


def test_a_fact_weaker_than_the_floor_is_already_gone(defaults):
    doomed = Fact.new("x", importance=defaults.retire_below / 2)

    assert days_until_forgotten(doomed, defaults) == 0.0


def test_the_predicted_lifetime_matches_the_curve(defaults):
    fact = aged(0, importance=0.5)

    remaining = days_until_forgotten(fact, defaults)
    at_expiry = replace(fact, last_seen_at=fact.last_seen_at - timedelta(days=remaining))

    assert decay_score(at_expiry, defaults) == pytest.approx(defaults.retire_below, rel=1e-6)


# -- sweeping -------------------------------------------------------------


def test_sweep_rescores_without_retiring_fresh_facts(memory):
    memory.semantic.add(Fact.new("the user likes sailing", importance=0.5))

    report = memory.decay.sweep()

    assert report.scanned == 1
    assert report.retired == []
    assert memory.semantic.require(memory.semantic.list_facts()[0].id).decay_score > 0.4


def test_sweep_retires_a_faded_fact(memory):
    stale = memory.semantic.add(aged(400, importance=0.3, text="the user mentioned a film once"))

    report = memory.decay.sweep()

    assert report.retired == [stale.id]
    assert memory.semantic.require(stale.id).status == "retired"
    assert memory.semantic.count("active") == 0


def test_retirement_is_recorded_with_a_reason(memory):
    stale = memory.semantic.add(aged(400, importance=0.3))

    memory.decay.sweep()

    entry = memory.ledger.audit_for(stale.id)[-1]
    assert entry.action == "retire"
    assert "below" in entry.reason
    assert entry.after["status"] == "retired"


def test_sweep_spares_protected_facts(memory):
    pinned = memory.semantic.add(replace(aged(400, importance=0.2), pinned=True))
    vital = memory.semantic.add(aged(400, importance=0.95, text="the user is allergic to nuts"))

    report = memory.decay.sweep()

    assert report.retired == []
    assert report.protected == 2
    assert memory.semantic.require(pinned.id).status == "active"
    assert memory.semantic.require(vital.id).status == "active"


def test_dry_run_changes_nothing(memory):
    stale = memory.semantic.add(aged(400, importance=0.3))

    report = memory.decay.sweep(dry_run=True)

    assert report.scanned == 1
    assert report.retired == []
    assert memory.semantic.require(stale.id).status == "active"


def test_sweep_ignores_already_retired_and_superseded_facts(memory):
    retired = memory.semantic.add(aged(400, importance=0.3))
    memory.semantic.set_status(retired.id, "retired")
    superseded = memory.semantic.add(aged(400, importance=0.3, text="an old belief"))
    memory.semantic.set_status(superseded.id, "superseded")

    assert memory.decay.sweep().scanned == 0


def test_sweep_report_becomes_run_statistics(memory):
    memory.semantic.add(aged(400, importance=0.3))

    stats = memory.decay.sweep().as_stats()

    assert stats == {"decay_scanned": 1, "decay_retired": 1, "decay_protected": 0}


# -- preview --------------------------------------------------------------


def test_preview_orders_by_how_soon_a_fact_will_be_forgotten(memory):
    memory.semantic.add(aged(0, importance=0.8, text="recent and important"))
    memory.semantic.add(aged(200, importance=0.3, text="old and trivial"))

    preview = memory.decay.preview()

    assert [entry.fact.text for entry in preview] == ["old and trivial", "recent and important"]
    assert preview[0].days_remaining < preview[1].days_remaining


def test_preview_omits_protected_facts(memory):
    memory.semantic.add(replace(aged(300, importance=0.2), pinned=True))
    memory.semantic.add(aged(10, importance=0.5, text="ordinary fact"))

    assert [entry.fact.text for entry in memory.decay.preview()] == ["ordinary fact"]


def test_preview_can_be_limited_to_a_horizon(memory):
    memory.semantic.add(aged(200, importance=0.3, text="nearly gone"))
    memory.semantic.add(aged(0, importance=0.8, text="safe for now"))

    within_a_week = memory.decay.preview(horizon_days=7)

    assert [entry.fact.text for entry in within_a_week] == ["nearly gone"]


def test_preview_respects_its_limit(memory):
    for index in range(5):
        memory.semantic.add(aged(100 + index, importance=0.4, text=f"fact {index}"))

    assert len(memory.decay.preview(limit=2)) == 2


# -- pinning --------------------------------------------------------------


def test_pinning_protects_a_fact_and_is_audited(memory):
    fact = memory.semantic.add(aged(400, importance=0.2))

    memory.decay.pin(fact.id)

    assert memory.semantic.require(fact.id).pinned is True
    assert memory.decay.sweep().retired == []
    entry = memory.ledger.audit_for(fact.id)[-1]
    assert entry.action == "pin"
    assert entry.after == {"pinned": True}


def test_unpinning_exposes_a_fact_to_decay_again(memory):
    fact = memory.semantic.add(replace(aged(400, importance=0.2), pinned=True))

    memory.decay.pin(fact.id, pinned=False)

    assert memory.decay.sweep().retired == [fact.id]


# -- interaction with consolidation --------------------------------------


def test_consolidation_runs_a_sweep_and_reports_it(memory):
    memory.semantic.add(aged(400, importance=0.3, text="a fact from long ago"))
    session = memory.episodic.start_session()
    memory.episodic.append_event(session.id, "user", "I live in Lisbon.")
    memory.episodic.end_session(session.id)

    result = memory.consolidator.consolidate_session(session.id)

    assert result.stats["decay_retired"] == 1
    assert result.stats["decay_scanned"] >= 1


def test_decay_can_be_switched_off_for_a_run(memory):
    memory.semantic.add(aged(400, importance=0.3))
    session = memory.episodic.start_session()
    memory.episodic.append_event(session.id, "user", "I live in Lisbon.")
    memory.episodic.end_session(session.id)

    result = memory.consolidator.consolidate_session(session.id, decay=False)

    assert "decay_retired" not in result.stats
    assert memory.semantic.count("active") == 2


def test_a_fact_learned_this_session_survives_its_own_sweep(memory):
    session = memory.episodic.start_session()
    memory.episodic.append_event(session.id, "user", "I usually swim on Fridays.")
    memory.episodic.end_session(session.id)

    memory.consolidator.consolidate_session(session.id)

    assert memory.semantic.count("active") == 1


def test_mentioning_a_forgotten_fact_revives_it(memory):
    """A retired memory should come back, not be stored a second time."""
    session = memory.episodic.start_session()
    memory.episodic.append_event(session.id, "user", "I live in Lisbon.")
    memory.episodic.end_session(session.id)
    memory.consolidator.consolidate_session(session.id)

    fact = memory.semantic.list_facts()[0]
    memory.semantic.update(replace(fact, status="retired"), reembed=False)

    again = memory.episodic.start_session()
    memory.episodic.append_event(again.id, "user", "I live in Lisbon.")
    memory.episodic.end_session(again.id)
    result = memory.consolidator.consolidate_session(again.id)

    assert result.stats["reinforced"] == 1
    assert memory.semantic.count() == 1, "revived, not duplicated"
    revived = memory.semantic.require(fact.id)
    assert revived.status == "active"
    assert "Revived" in memory.ledger.audit_for(fact.id)[-1].reason


def test_a_superseded_fact_is_not_revived(memory):
    """Corrections stay corrected even if the old wording comes up again."""
    session = memory.episodic.start_session()
    memory.episodic.append_event(session.id, "user", "I live in Lisbon.")
    memory.episodic.end_session(session.id)
    memory.consolidator.consolidate_session(session.id)
    original = memory.semantic.list_facts()[0]

    moved = memory.episodic.start_session()
    memory.episodic.append_event(moved.id, "user", "I moved to Porto.")
    memory.episodic.end_session(moved.id)
    memory.consolidator.consolidate_session(moved.id)

    assert memory.semantic.require(original.id).status == "superseded"
    assert [fact.text for fact in memory.semantic.list_facts()] == ["The user lives in Porto"]


def test_engine_can_be_built_from_settings_alone(memory, defaults):
    engine = DecayEngine(memory.semantic, memory.ledger, defaults)

    assert engine.sweep(dry_run=True).scanned == 0
