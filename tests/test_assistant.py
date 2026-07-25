from __future__ import annotations

import pytest

from memassist.assistant import BASE_SYSTEM, TASK_CHAT, Assistant
from memassist.models import Fact
from memassist.offline import scripted_chat


# -- the scripted reply ---------------------------------------------------


def test_scripted_reply_uses_the_retrieved_memory():
    system = (
        f"{BASE_SYSTEM}\n\n"
        "What you remember about this person from earlier conversations:\n\n"
        "- The user has a dog named Rex (relationship, importance 0.80)\n"
        "- The user works at Anthropic (identity, importance 0.85)\n"
    )

    reply = scripted_chat(system, "what is my dog called again?")

    assert "Rex" in reply


def test_scripted_reply_matches_across_word_endings():
    """"Where do I live" has to find "the user lives in ..."."""
    system = (
        "What you remember about this person from earlier conversations:\n\n"
        "- The user lives in Porto (identity, importance 0.90)\n"
    )

    assert "Porto" in scripted_chat(system, "where do I live?")


def test_scripted_reply_falls_back_when_nothing_is_relevant():
    system = (
        "What you remember about this person from earlier conversations:\n\n"
        "- The user works at Anthropic (identity, importance 0.85)\n"
    )

    assert scripted_chat(system, "what is the capital of Peru?") == "Noted."


def test_scripted_reply_without_memories():
    assert scripted_chat(BASE_SYSTEM, "hello") == "Noted."


# -- conversation lifecycle ----------------------------------------------


def test_begin_opens_a_session_and_loads_core_memories(assistant: Assistant):
    assistant.semantic.add(Fact.new("the user is allergic to shellfish", importance=0.95))

    conversation = assistant.begin(title="dinner plans")

    assert conversation.session.is_open
    assert conversation.session.title == "dinner plans"
    assert [m.fact.text for m in conversation.memories] == [
        "the user is allergic to shellfish"
    ]
    assert "allergic to shellfish" in conversation.memory_block


def test_begin_with_an_opening_message_targets_retrieval(assistant: Assistant):
    assistant.semantic.add(Fact.new("the user has a dog named Rex", importance=0.5))
    assistant.semantic.add(Fact.new("the user files taxes every April", importance=0.5))

    conversation = assistant.begin(opening="how is the dog?")

    assert conversation.memories[0].fact.text == "the user has a dog named Rex"
    assert conversation.retrieved_for_query


def test_system_prompt_carries_memory_and_base_instructions(assistant: Assistant):
    assistant.semantic.add(Fact.new("the user is allergic to shellfish", importance=0.95))

    conversation = assistant.begin()

    assert conversation.system_prompt.startswith(BASE_SYSTEM)
    assert "allergic to shellfish" in conversation.system_prompt


def test_system_prompt_is_just_the_base_when_memory_is_empty(assistant: Assistant):
    assert assistant.begin().system_prompt == BASE_SYSTEM


def test_the_first_turn_refines_what_was_recalled(assistant: Assistant):
    assistant.semantic.add(Fact.new("the user has a dog named Rex", importance=0.4))
    assistant.semantic.add(Fact.new("the user files taxes every April", importance=0.4))
    conversation = assistant.begin()
    assert conversation.memories == [], "nothing said yet, nothing core to load"

    assistant.say(conversation, "remind me about the dog")

    assert conversation.memories[0].fact.text == "the user has a dog named Rex"
    assert conversation.retrieved_for_query


def test_a_targeted_opening_is_not_re_retrieved(assistant: Assistant):
    assistant.semantic.add(Fact.new("the user has a dog named Rex", importance=0.4))
    conversation = assistant.begin(opening="how is the dog?")
    before = len(assistant.ledger.retrievals_for_session(conversation.session.id))

    assistant.say(conversation, "how is the dog?")

    after = len(assistant.ledger.retrievals_for_session(conversation.session.id))
    assert after == before, "retrieval already targeted the opening line"


def test_say_records_both_sides_of_the_turn(assistant: Assistant):
    conversation = assistant.begin()

    reply = assistant.say(conversation, "hello there")

    transcript = assistant.episodic.transcript(conversation.session.id)
    assert [(event.role, event.content) for event in transcript] == [
        ("user", "hello there"),
        ("assistant", reply),
    ]
    assert conversation.turns == 1


def test_say_passes_history_and_memory_to_the_model(assistant: Assistant):
    assistant.semantic.add(Fact.new("the user has a dog named Rex", importance=0.9))
    conversation = assistant.begin(opening="hi")
    assistant.say(conversation, "hi")

    assistant.say(conversation, "and what else?")

    task, prompt = assistant.client.calls[-1]
    assert task == TASK_CHAT
    assert prompt == "and what else?"


def test_end_consolidates_the_conversation(assistant: Assistant):
    conversation = assistant.begin()
    assistant.say(conversation, "I live in Lisbon.")

    result = assistant.end(conversation)

    assert result is not None
    assert result.stats["new"] == 1
    assert [f.text for f in assistant.semantic.list_facts()] == ["The user lives in Lisbon"]
    assert assistant.episodic.get_session(conversation.session.id).consolidated_at is not None


def test_end_can_skip_consolidation(assistant: Assistant):
    conversation = assistant.begin()
    assistant.say(conversation, "I live in Lisbon.")

    assert assistant.end(conversation, consolidate=False) is None
    assert assistant.semantic.count() == 0
    assert len(assistant.episodic.pending_consolidation()) == 1


def test_converse_runs_a_whole_conversation(assistant: Assistant):
    conversation, replies, result = assistant.converse(
        ["I live in Lisbon.", "I'm allergic to shellfish."], title="intro"
    )

    assert len(replies) == 2
    assert result.stats["candidates"] == 2
    assert conversation.session.title == "intro"


# -- memory across conversations -----------------------------------------


def test_the_assistant_recalls_a_fact_from_an_earlier_conversation(assistant: Assistant):
    """The whole point: learn in one conversation, use it in the next."""
    assistant.converse(["My dog is Rex."], title="first")

    conversation = assistant.begin(title="second")
    reply = assistant.say(conversation, "what is my dog called?")

    assert "Rex" in reply
    assert any("Rex" in memory.fact.text for memory in conversation.memories)


def test_a_correction_in_one_conversation_changes_the_next(assistant: Assistant):
    assistant.converse(["I live in Lisbon."])
    assistant.converse(["I moved to Porto."])

    conversation = assistant.begin(opening="where do I live?")

    recalled = [memory.fact.text for memory in conversation.memories]
    assert "The user lives in Porto" in recalled
    assert "The user lives in Lisbon" not in recalled


def test_repeated_conversations_reinforce_rather_than_accumulate(assistant: Assistant):
    for _ in range(3):
        assistant.converse(["I live in Lisbon."])

    facts = assistant.semantic.list_facts()
    assert len(facts) == 1
    assert facts[0].reinforcement_count == 2


def test_retrieval_is_logged_against_the_conversation(assistant: Assistant):
    assistant.converse(["My dog is Rex."])

    conversation = assistant.begin(opening="the dog")

    logged = assistant.ledger.retrievals_for_session(conversation.session.id)
    assert [entry["rank"] for entry in logged] == [1]


# -- wiring ---------------------------------------------------------------


def test_build_wires_everything_from_settings(memory):
    """`Assistant.build` must produce a working assistant with no other setup."""
    built = Assistant.build(memory.settings)

    conversation, _replies, result = built.converse(["I live in Lisbon."])

    assert result.stats["new"] == 1
    assert built.episodic.get_session(conversation.session.id) is not None


def test_build_accepts_an_injected_client(memory):
    built = Assistant.build(memory.settings, client=memory.client)

    assert built.client is memory.client


def test_unknown_chat_task_is_an_error(assistant: Assistant):
    from memassist.modelclient import ModelError

    del assistant.client.text_handlers[TASK_CHAT]
    conversation = assistant.begin()

    with pytest.raises(ModelError, match="no scripted handler"):
        assistant.say(conversation, "hello")
