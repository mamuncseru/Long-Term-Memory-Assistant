"""The assistant itself: the loop that ties both memory tiers together.

A conversation opens by retrieving relevant memories into the system prompt,
runs as an ordinary chat with every turn recorded episodically, and ends by
consolidating what was said into semantic memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from memassist.consolidate import ConsolidationResult, Consolidator
from memassist.db import Database
from memassist.decay import DecayEngine
from memassist.episodic import EpisodicStore
from memassist.ledger import MemoryLedger
from memassist.models import Session
from memassist.retrieve import RetrievedMemory, Retriever, render_memory_block
from memassist.semantic import SemanticStore

if TYPE_CHECKING:
    from memassist.config import Settings
    from memassist.modelclient import ModelClient

TASK_CHAT = "chat"

BASE_SYSTEM = """\
You are a personal assistant with long-term memory of this person across many \
conversations. Be direct and concrete. When you use something you remember, use it \
naturally rather than announcing that you remembered it. If you are not sure whether \
a memory still holds, ask instead of assuming."""


@dataclass
class Conversation:
    """One open conversation and the memories it was opened with."""

    session: Session
    memories: list[RetrievedMemory] = field(default_factory=list)
    memory_block: str = ""
    turns: int = 0
    retrieved_for_query: bool = False

    @property
    def system_prompt(self) -> str:
        if not self.memory_block:
            return BASE_SYSTEM
        return f"{BASE_SYSTEM}\n\n{self.memory_block}"


class Assistant:
    """Retrieve, converse, record, consolidate."""

    def __init__(
        self,
        settings: Settings,
        episodic: EpisodicStore,
        semantic: SemanticStore,
        ledger: MemoryLedger,
        retriever: Retriever,
        consolidator: Consolidator,
        client: ModelClient,
    ) -> None:
        self.settings = settings
        self.episodic = episodic
        self.semantic = semantic
        self.ledger = ledger
        self.retriever = retriever
        self.consolidator = consolidator
        self.client = client

    @classmethod
    def build(cls, settings: Settings, client: ModelClient | None = None) -> Assistant:
        """Wire every component from settings alone, migrating the database."""
        from memassist.modelclient import build_model_client

        database = Database(settings)
        database.migrate()

        episodic = EpisodicStore(database)
        semantic = SemanticStore(settings)
        ledger = MemoryLedger(database)
        model = client or build_model_client(settings)
        decay = DecayEngine(semantic, ledger, settings)

        return cls(
            settings=settings,
            episodic=episodic,
            semantic=semantic,
            ledger=ledger,
            retriever=Retriever(semantic, settings, ledger),
            consolidator=Consolidator(episodic, semantic, ledger, model, settings, decay),
            client=model,
        )

    # -- conversation lifecycle ------------------------------------------

    def begin(
        self,
        user_id: str = "default",
        title: str | None = None,
        opening: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Conversation:
        """Open a conversation, pulling memories into context before the first turn.

        With an `opening` message the retrieval is targeted at it; without one,
        only core memories are loaded and the first turn sharpens the selection.
        """
        session = self.episodic.start_session(user_id=user_id, title=title, meta=meta)
        memories = self.retriever.for_conversation(session.id, opening or "")
        return Conversation(
            session=session,
            memories=list(memories),
            memory_block=render_memory_block(memories),
            retrieved_for_query=bool(opening and opening.strip()),
        )

    def _history(self, conversation: Conversation) -> list[dict[str, str]]:
        """Prior turns, in the shape the model wants."""
        return [
            {"role": event.role, "content": event.content}
            for event in self.episodic.transcript(conversation.session.id)
            if event.role in ("user", "assistant")
        ]

    def say(self, conversation: Conversation, message: str) -> str:
        """Take one user turn and answer it."""
        history = self._history(conversation)
        self.episodic.append_event(conversation.session.id, "user", message)

        if conversation.turns == 0 and not conversation.retrieved_for_query:
            # The opening line tells us far more about what to recall than
            # nothing did, so redo the retrieval before answering.
            self.refresh_memories(conversation, message)

        reply = self.client.text(
            task=TASK_CHAT,
            system=conversation.system_prompt,
            prompt=message,
            history=history,
        )

        self.episodic.append_event(conversation.session.id, "assistant", reply)
        conversation.turns += 1
        return reply

    def refresh_memories(self, conversation: Conversation, query: str) -> list[RetrievedMemory]:
        memories = self.retriever.for_conversation(conversation.session.id, query)
        conversation.memories = list(memories)
        conversation.memory_block = render_memory_block(memories)
        conversation.retrieved_for_query = True
        return conversation.memories

    def end(
        self, conversation: Conversation, consolidate: bool = True
    ) -> ConsolidationResult | None:
        """Close the conversation and fold what was said into semantic memory."""
        self.episodic.end_session(conversation.session.id)
        if not consolidate:
            return None
        return self.consolidator.consolidate_session(conversation.session.id)

    # -- convenience ------------------------------------------------------

    def converse(
        self, messages: list[str], user_id: str = "default", title: str | None = None
    ) -> tuple[Conversation, list[str], ConsolidationResult | None]:
        """Run a whole conversation start to finish. Used by the demo and tests."""
        conversation = self.begin(user_id=user_id, title=title)
        replies = [self.say(conversation, message) for message in messages]
        result = self.end(conversation)
        return conversation, replies, result
