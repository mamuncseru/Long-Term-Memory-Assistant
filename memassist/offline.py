"""Wiring for the keyless path.

Assembles the scripted model client from the rule-based handlers each stage of
the pipeline provides, so `MEMASSIST_LIVE=0` runs the same code paths as the
live client with deterministic answers.
"""

from __future__ import annotations

import re

from memassist.assistant import TASK_CHAT
from memassist.consolidate import TASK_ADJUDICATE, heuristic_adjudicate
from memassist.embeddings import content_tokens
from memassist.extract import TASK_EXTRACT, heuristic_extract
from memassist.modelclient import ScriptedClient

#: Matches the lines `render_memory_block` writes into the system prompt.
_MEMORY_LINE = re.compile(r"^- (.+?) \(\w+, importance [\d.]+\)$", re.MULTILINE)

#: "user" appears in every remembered fact, so it distinguishes nothing.
_UNINFORMATIVE = frozenset({"user", "user's"})


def _stem(token: str) -> str:
    """Crude suffix stripping so "where do I live" matches "the user lives in…".

    Not linguistics: both the question and the memory are folded the same way,
    so consistency matters more than correctness. That is why a trailing "e"
    goes too — it makes "lives" and "live" agree on "liv".
    """
    token = token.removesuffix("'s")
    for suffix, minimum in (("ies", 5), ("ing", 6), ("ed", 5), ("s", 4)):
        if token.endswith(suffix):
            if len(token) >= minimum:
                token = token[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if token.endswith("e") and len(token) >= 4:
        token = token[:-1]
    return token


def _content_words(text: str) -> set[str]:
    return {_stem(token) for token in content_tokens(text)} - _UNINFORMATIVE


def scripted_chat(system: str, prompt: str) -> str:
    """A reply that demonstrably depends on what was retrieved into context.

    Picks the memory sharing the most content words with the question. It is a
    stand-in for a model, not an imitation of one — but it does prove the memory
    block reached the assistant.
    """
    memories = _MEMORY_LINE.findall(system)
    if not memories:
        return "Noted."

    asked = _content_words(prompt)
    best, overlap = None, 0
    for memory in memories:
        shared = len(asked & _content_words(memory))
        if shared > overlap:
            best, overlap = memory, shared

    if best is None:
        return "Noted."
    return f"From what I remember, {best[0].lower() + best[1:]}."


def build_scripted_client() -> ScriptedClient:
    return ScriptedClient(
        structured_handlers={
            TASK_EXTRACT: heuristic_extract,
            TASK_ADJUDICATE: heuristic_adjudicate,
        },
        text_handlers={TASK_CHAT: scripted_chat},
    )
