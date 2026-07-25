from __future__ import annotations

from uuid import uuid4

import pytest

from memassist.episodic import EpisodicStore
from memassist.ledger import SNIPPET_LIMIT, MemoryLedger


def test_run_lifecycle(ledger: MemoryLedger, episodic: EpisodicStore):
    session = episodic.start_session()

    run_id = ledger.start_run(session.id)
    running = ledger.get_run(run_id)
    assert running is not None
    assert running.status == "running"
    assert running.finished_at is None

    finished = ledger.finish_run(run_id, stats={"new": 2})

    assert finished.status == "ok"
    assert finished.finished_at is not None
    assert finished.stats == {"new": 2}


def test_failed_run_keeps_the_error(ledger: MemoryLedger, episodic: EpisodicStore):
    run_id = ledger.start_run(episodic.start_session().id)

    failed = ledger.finish_run(run_id, status="failed", error="model unavailable")

    assert failed.status == "failed"
    assert failed.error == "model unavailable"


def test_finishing_an_unknown_run_raises(ledger: MemoryLedger):
    with pytest.raises(KeyError):
        ledger.finish_run(uuid4())


def test_recent_runs_are_newest_first(ledger: MemoryLedger, episodic: EpisodicStore):
    session = episodic.start_session()
    first = ledger.start_run(session.id)
    second = ledger.start_run(session.id)

    assert [run.id for run in ledger.recent_runs(limit=2)] == [second, first]


def test_provenance_links_a_fact_to_its_turns(ledger: MemoryLedger, episodic: EpisodicStore):
    session = episodic.start_session()
    event = episodic.append_event(session.id, "user", "I live in Lisbon")

    ledger.record_provenance("fact-1", event.id, session.id, event.content)

    entries = ledger.provenance_for("fact-1")
    assert len(entries) == 1
    assert entries[0].event_id == event.id
    assert entries[0].snippet == "I live in Lisbon"


def test_provenance_is_deduplicated(ledger: MemoryLedger, episodic: EpisodicStore):
    session = episodic.start_session()
    event = episodic.append_event(session.id, "user", "I live in Lisbon")

    ledger.record_provenance("fact-1", event.id, session.id, event.content)
    ledger.record_provenance("fact-1", event.id, session.id, event.content)

    assert len(ledger.provenance_for("fact-1")) == 1


def test_long_snippets_are_truncated(ledger: MemoryLedger, episodic: EpisodicStore):
    session = episodic.start_session()
    event = episodic.append_event(session.id, "user", "word " * 500)

    ledger.record_provenance("fact-1", event.id, session.id, event.content)

    snippet = ledger.provenance_for("fact-1")[0].snippet
    assert len(snippet) == SNIPPET_LIMIT
    assert snippet.endswith("…")


def test_snippets_collapse_whitespace(ledger: MemoryLedger, episodic: EpisodicStore):
    session = episodic.start_session()

    ledger.record_provenance("fact-1", None, session.id, "  spread   over\n  lines ")

    assert ledger.provenance_for("fact-1")[0].snippet == "spread over lines"


def test_audit_records_state_either_side(ledger: MemoryLedger, episodic: EpisodicStore):
    session = episodic.start_session()
    run_id = ledger.start_run(session.id)

    entry = ledger.record_audit(
        "fact-1",
        "update",
        reason="sharper wording",
        before={"text": "old"},
        after={"text": "new"},
        session_id=session.id,
        run_id=run_id,
    )

    assert entry.action == "update"
    assert entry.before == {"text": "old"}
    assert entry.after == {"text": "new"}
    assert entry.run_id == run_id


def test_audit_rejects_unknown_actions(ledger: MemoryLedger):
    with pytest.raises(ValueError, match="action must be one of"):
        ledger.record_audit("fact-1", "obliterate")


def test_audit_for_is_chronological(ledger: MemoryLedger):
    ledger.record_audit("fact-1", "create")
    ledger.record_audit("fact-1", "reinforce")
    ledger.record_audit("fact-2", "create")

    timeline = ledger.audit_for("fact-1")

    assert [entry.action for entry in timeline] == ["create", "reinforce"]


def test_audit_for_run_groups_a_whole_job(ledger: MemoryLedger, episodic: EpisodicStore):
    session = episodic.start_session()
    run_id = ledger.start_run(session.id)
    ledger.record_audit("fact-1", "create", run_id=run_id)
    ledger.record_audit("fact-2", "create", run_id=run_id)
    ledger.record_audit("fact-3", "create")

    assert {entry.fact_id for entry in ledger.audit_for_run(run_id)} == {"fact-1", "fact-2"}


def test_facts_touched_in_session(ledger: MemoryLedger, episodic: EpisodicStore):
    session = episodic.start_session()
    other = episodic.start_session()
    ledger.record_audit("fact-1", "create", session_id=session.id)
    ledger.record_audit("fact-1", "reinforce", session_id=session.id)
    ledger.record_audit("fact-2", "create", session_id=other.id)

    assert ledger.facts_touched_in_session(session.id) == ["fact-1"]


def test_audit_survives_session_deletion(ledger: MemoryLedger, episodic: EpisodicStore, db):
    """Deleting a conversation must not erase the record of what it taught."""
    session = episodic.start_session()
    ledger.record_audit("fact-1", "create", session_id=session.id)

    with db.connect() as conn:
        conn.execute("DELETE FROM sessions WHERE id = %s", (session.id,))

    timeline = ledger.audit_for("fact-1")
    assert len(timeline) == 1
    assert timeline[0].session_id is None
