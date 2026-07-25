from __future__ import annotations

from uuid import uuid4

import pytest

from memassist.episodic import EpisodicStore


def test_start_session_defaults(episodic: EpisodicStore):
    session = episodic.start_session()

    assert session.user_id == "default"
    assert session.is_open
    assert session.needs_consolidation is False
    assert session.meta == {}


def test_start_session_records_title_and_meta(episodic: EpisodicStore):
    session = episodic.start_session(user_id="ada", title="Trip planning", meta={"client": "cli"})

    reloaded = episodic.get_session(session.id)
    assert reloaded is not None
    assert reloaded.user_id == "ada"
    assert reloaded.title == "Trip planning"
    assert reloaded.meta == {"client": "cli"}


def test_get_session_returns_none_for_unknown_id(episodic: EpisodicStore):
    assert episodic.get_session(uuid4()) is None


def test_events_are_sequenced_per_session(episodic: EpisodicStore):
    first = episodic.start_session()
    second = episodic.start_session()

    a1 = episodic.append_event(first.id, "user", "hello")
    b1 = episodic.append_event(second.id, "user", "unrelated")
    a2 = episodic.append_event(first.id, "assistant", "hi there")

    assert (a1.seq, a2.seq) == (1, 2)
    assert b1.seq == 1, "sequence numbering is per session, not global"


def test_transcript_is_ordered(episodic: EpisodicStore):
    session = episodic.start_session()
    episodic.append_event(session.id, "user", "one")
    episodic.append_event(session.id, "assistant", "two")
    episodic.append_event(session.id, "user", "three")

    transcript = episodic.transcript(session.id)

    assert [event.content for event in transcript] == ["one", "two", "three"]
    assert [event.seq for event in transcript] == [1, 2, 3]


def test_append_event_rejects_unknown_role(episodic: EpisodicStore):
    session = episodic.start_session()

    with pytest.raises(ValueError, match="role must be one of"):
        episodic.append_event(session.id, "narrator", "nope")


def test_event_meta_round_trips(episodic: EpisodicStore):
    session = episodic.start_session()

    event = episodic.append_event(
        session.id, "assistant", "answer", meta={"tokens": 42, "cost_usd": 0.001}
    )

    stored = episodic.transcript(session.id)[0]
    assert stored.id == event.id
    assert stored.meta == {"tokens": 42, "cost_usd": 0.001}


def test_render_transcript_prefixes_event_ids(episodic: EpisodicStore):
    session = episodic.start_session()
    first = episodic.append_event(session.id, "user", "I live in Lisbon")
    second = episodic.append_event(session.id, "assistant", "Noted.")

    rendered = episodic.render_transcript(session.id)

    assert rendered == f"[{first.id}] user: I live in Lisbon\n[{second.id}] assistant: Noted."


def test_get_events_fetches_only_requested_ids(episodic: EpisodicStore):
    session = episodic.start_session()
    first = episodic.append_event(session.id, "user", "one")
    episodic.append_event(session.id, "user", "two")
    third = episodic.append_event(session.id, "user", "three")

    fetched = episodic.get_events([first.id, third.id])

    assert [event.content for event in fetched] == ["one", "three"]
    assert episodic.get_events([]) == []


def test_event_count(episodic: EpisodicStore):
    session = episodic.start_session()
    assert episodic.event_count(session.id) == 0

    episodic.append_event(session.id, "user", "hi")
    episodic.append_event(session.id, "assistant", "hello")

    assert episodic.event_count(session.id) == 2


def test_end_session_marks_it_pending_consolidation(episodic: EpisodicStore):
    session = episodic.start_session()

    ended = episodic.end_session(session.id)

    assert ended.is_open is False
    assert ended.needs_consolidation is True
    assert [pending.id for pending in episodic.pending_consolidation()] == [session.id]


def test_end_session_is_idempotent(episodic: EpisodicStore):
    session = episodic.start_session()

    first = episodic.end_session(session.id)
    second = episodic.end_session(session.id)

    assert first.ended_at == second.ended_at


def test_mark_consolidated_clears_the_pending_queue(episodic: EpisodicStore):
    session = episodic.start_session()
    episodic.end_session(session.id)

    consolidated = episodic.mark_consolidated(session.id)

    assert consolidated.consolidated_at is not None
    assert consolidated.needs_consolidation is False
    assert episodic.pending_consolidation() == []


def test_open_sessions_are_not_pending_consolidation(episodic: EpisodicStore):
    episodic.start_session()

    assert episodic.pending_consolidation() == []


def test_pending_consolidation_can_filter_by_user(episodic: EpisodicStore):
    ada = episodic.start_session(user_id="ada")
    grace = episodic.start_session(user_id="grace")
    episodic.end_session(ada.id)
    episodic.end_session(grace.id)

    assert [s.id for s in episodic.pending_consolidation(user_id="ada")] == [ada.id]


def test_ending_unknown_session_raises(episodic: EpisodicStore):
    with pytest.raises(KeyError):
        episodic.end_session(uuid4())

    with pytest.raises(KeyError):
        episodic.mark_consolidated(uuid4())


def test_recent_sessions_are_newest_first_and_limited(episodic: EpisodicStore):
    created = [episodic.start_session(title=f"s{i}") for i in range(3)]

    recent = episodic.recent_sessions(limit=2)

    assert [s.id for s in recent] == [created[2].id, created[1].id]


def test_recent_sessions_can_filter_by_user(episodic: EpisodicStore):
    episodic.start_session(user_id="ada")
    grace = episodic.start_session(user_id="grace")

    assert [s.id for s in episodic.recent_sessions(user_id="grace")] == [grace.id]


def test_deleting_a_session_cascades_to_its_events(episodic: EpisodicStore, db):
    session = episodic.start_session()
    episodic.append_event(session.id, "user", "hi")

    with db.connect() as conn:
        conn.execute("DELETE FROM sessions WHERE id = %s", (session.id,))

    assert episodic.transcript(session.id) == []
