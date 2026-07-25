"""Wiring for the keyless path.

Assembles the scripted model client from the rule-based handlers each stage of
the pipeline provides, so `MEMASSIST_LIVE=0` runs the same code paths as the
live client with deterministic answers.
"""

from __future__ import annotations

from memassist.consolidate import TASK_ADJUDICATE, heuristic_adjudicate
from memassist.extract import TASK_EXTRACT, heuristic_extract
from memassist.modelclient import ScriptedClient


def build_scripted_client() -> ScriptedClient:
    return ScriptedClient(
        structured_handlers={
            TASK_EXTRACT: heuristic_extract,
            TASK_ADJUDICATE: heuristic_adjudicate,
        },
        text_handlers={},
    )
