from __future__ import annotations

import pytest

from memassist.config import load_settings
from memassist.extract import (
    EXTRACTION_SCHEMA,
    TASK_EXTRACT,
    extract_facts,
    heuristic_extract,
    normalize_candidates,
    parse_transcript,
)
from memassist.modelclient import ScriptedClient, build_model_client

TRANSCRIPT = """\
[1] user: Hi! My name is Ada and I live in Lisbon.
[2] assistant: Nice to meet you, Ada.
[3] user: I'm allergic to shellfish, and I love strong coffee.
[4] assistant: Noted.
[5] user: My daughter is Mira. I'm working on a memory system for my assistant.
"""


def scripted() -> ScriptedClient:
    return ScriptedClient(structured_handlers={TASK_EXTRACT: heuristic_extract})


# -- transcript parsing ---------------------------------------------------


def test_parse_transcript_extracts_id_role_and_content():
    parsed = parse_transcript(TRANSCRIPT)

    assert parsed[0] == (1, "user", "Hi! My name is Ada and I live in Lisbon.")
    assert len(parsed) == 5


def test_parse_transcript_ignores_unstructured_lines():
    assert parse_transcript("just some prose\n\n[7] user: real line") == [
        (7, "user", "real line")
    ]


# -- schema ---------------------------------------------------------------


def test_extraction_schema_is_strict_and_enumerates_kinds():
    item = EXTRACTION_SCHEMA["properties"]["facts"]["items"]

    assert item["additionalProperties"] is False
    assert EXTRACTION_SCHEMA["additionalProperties"] is False
    assert "identity" in item["properties"]["kind"]["enum"]
    assert set(item["required"]) == set(item["properties"])


# -- normalisation of model output ---------------------------------------


def test_normalize_clamps_scores_out_of_range():
    payload = {"facts": [{"text": "x", "importance": 4.2, "confidence": -1}]}

    candidate = normalize_candidates(payload)[0]

    assert candidate.importance == 1.0
    assert candidate.confidence == 0.0


def test_normalize_defaults_unparseable_scores():
    payload = {"facts": [{"text": "x", "importance": "very", "confidence": None}]}

    candidate = normalize_candidates(payload)[0]

    assert (candidate.importance, candidate.confidence) == (0.5, 0.8)


def test_normalize_replaces_unknown_kind_with_other():
    payload = {"facts": [{"text": "x", "kind": "gossip"}]}

    assert normalize_candidates(payload)[0].kind == "other"


def test_normalize_drops_blank_and_malformed_entries():
    payload = {"facts": [{"text": "   "}, "not a dict", {"no_text": True}, {"text": "kept"}]}

    candidates = normalize_candidates(payload)

    assert [candidate.text for candidate in candidates] == ["kept"]


def test_normalize_collapses_duplicates_ignoring_case_and_punctuation():
    payload = {
        "facts": [
            {"text": "The user likes tea"},
            {"text": "the  user   likes tea."},
            {"text": "The user likes coffee"},
        ]
    }

    candidates = normalize_candidates(payload)

    assert [candidate.text for candidate in candidates] == [
        "The user likes tea",
        "The user likes coffee",
    ]


def test_normalize_drops_event_ids_not_in_the_transcript():
    payload = {"facts": [{"text": "x", "source_event_ids": [1, 99, "2", None, 1]}]}

    candidate = normalize_candidates(payload, valid_event_ids=[1, 2])[0]

    assert candidate.source_event_ids == [1, 2], "hallucinated ids dropped, duplicates collapsed"


def test_normalize_keeps_all_ids_when_no_allowlist_given():
    payload = {"facts": [{"text": "x", "source_event_ids": [42]}]}

    assert normalize_candidates(payload)[0].source_event_ids == [42]


def test_normalize_respects_max_facts():
    payload = {"facts": [{"text": f"fact {i}"} for i in range(10)]}

    assert len(normalize_candidates(payload, max_facts=3)) == 3


def test_normalize_handles_empty_or_missing_payload():
    assert normalize_candidates({}) == []
    assert normalize_candidates({"facts": None}) == []


# -- heuristic (offline) extraction --------------------------------------


def _texts(payload) -> list[str]:
    return [fact["text"] for fact in payload["facts"]]


def test_heuristic_extracts_identity_and_preferences():
    texts = _texts(heuristic_extract(TRANSCRIPT))

    assert "The user's name is Ada" in texts
    assert "The user lives in Lisbon" in texts
    assert "The user is allergic to shellfish" in texts
    assert "The user likes strong coffee" in texts
    assert "The user is working on a memory system for their assistant" in texts


def test_heuristic_stops_a_capture_at_the_next_clause():
    texts = _texts(heuristic_extract("[1] user: My name is Ada and I live in Lisbon."))

    assert texts == ["The user's name is Ada", "The user lives in Lisbon"]


def test_heuristic_keeps_compound_objects_together():
    texts = _texts(heuristic_extract("[1] user: I love strong coffee and long walks."))

    assert texts == ["The user likes strong coffee and long walks"]


def test_heuristic_rewrites_first_person_possessives():
    texts = _texts(heuristic_extract("[1] user: I'm working on my thesis."))

    assert texts == ["The user is working on their thesis"]


def test_heuristic_ignores_assistant_turns():
    payload = heuristic_extract("[1] assistant: I live in the cloud and I love helping.")

    assert payload["facts"] == []


def test_heuristic_records_the_source_turn():
    payload = heuristic_extract(TRANSCRIPT)
    allergy = next(f for f in payload["facts"] if "allergic" in f["text"])

    assert allergy["source_event_ids"] == [3]
    assert allergy["kind"] == "constraint"
    assert allergy["importance"] >= 0.9, "allergies rank as safety-critical"


def test_heuristic_scopes_relationship_subjects():
    payload = heuristic_extract("[1] user: My daughter is Mira.")

    fact = payload["facts"][0]
    assert fact["text"] == "The user's daughter is Mira"
    assert fact["subject"] == "user.daughter"
    assert fact["kind"] == "relationship"


def test_heuristic_distinguishes_likes_from_dislikes():
    payload = heuristic_extract(
        "[1] user: I love early starts. I don't like open plan offices."
    )

    texts = _texts(payload)
    assert "The user likes early starts" in texts
    assert "The user dislikes open plan offices" in texts


def test_heuristic_treats_moving_as_a_new_home():
    """The phrasing that will later contradict an earlier 'lives in' fact."""
    payload = heuristic_extract("[9] user: I moved to Porto last month.")

    assert _texts(payload) == ["The user lives in Porto"], "trailing time phrase dropped"


def test_heuristic_returns_nothing_for_small_talk():
    assert heuristic_extract("[1] user: what's the weather like?")["facts"] == []


# -- end to end through the client ---------------------------------------


def test_extract_facts_returns_normalised_candidates():
    candidates = extract_facts(scripted(), TRANSCRIPT)

    by_text = {candidate.text: candidate for candidate in candidates}
    assert "The user's name is Ada" in by_text
    allergy = by_text["The user is allergic to shellfish"]
    assert allergy.kind == "constraint"
    assert 0.0 <= allergy.importance <= 1.0
    assert allergy.source_event_ids == [3]


def test_extract_facts_caps_the_number_returned():
    assert len(extract_facts(scripted(), TRANSCRIPT, max_facts=2)) == 2


def test_extract_facts_skips_the_model_for_an_empty_transcript():
    client = scripted()

    assert extract_facts(client, "   ") == []
    assert client.calls == [], "no point paying for a call with nothing to read"


def test_extract_facts_sends_the_transcript_and_task_label():
    client = scripted()

    extract_facts(client, TRANSCRIPT)

    task, prompt = client.calls[0]
    assert task == TASK_EXTRACT
    assert TRANSCRIPT in prompt


def test_extract_facts_ignores_event_ids_outside_the_transcript():
    client = ScriptedClient(
        structured_handlers={
            TASK_EXTRACT: lambda prompt: {
                "facts": [{"text": "invented", "source_event_ids": [999]}]
            }
        }
    )

    candidates = extract_facts(client, TRANSCRIPT)

    assert candidates[0].source_event_ids == []


def test_default_client_is_wired_for_extraction():
    """`MEMASSIST_LIVE=0` must give a client that can already do the job."""
    client = build_model_client(load_settings())

    candidates = extract_facts(client, TRANSCRIPT)

    assert any("Lisbon" in candidate.text for candidate in candidates)


@pytest.mark.parametrize(
    "utterance,expected",
    [
        ("[1] user: I work at Anthropic.", "The user works at Anthropic"),
        ("[1] user: I'm learning Portuguese.", "The user is learning Portuguese"),
        ("[1] user: I'm vegetarian.", "The user is vegetarian"),
        ("[1] user: I usually run before work.", "The user usually run before work"),
        ("[1] user: Call me Ada.", "The user prefers to be called Ada"),
    ],
)
def test_heuristic_rule_coverage(utterance: str, expected: str):
    assert expected in _texts(heuristic_extract(utterance))
