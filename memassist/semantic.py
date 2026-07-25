"""Semantic memory: the assistant's current beliefs, stored in Chroma.

Each fact is one Chroma document — the fact text is what gets embedded, and
importance, status and decay live in its metadata. Embeddings are always passed
in explicitly so the store never depends on Chroma's implicit embedding
function, and so tests can pin the vectors.

Facts are never deleted here. `set_status` moves them to `superseded` or
`retired`, which keeps the audit trail in Postgres meaningful.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from memassist.embeddings import Embedder, build_embedder
from memassist.models import FACT_STATUSES, Fact, SearchHit, utcnow

if TYPE_CHECKING:
    from memassist.config import Settings

COLLECTION_NAME = "semantic_memory"


def _build_where(
    statuses: Sequence[str] | None = None,
    kinds: Sequence[str] | None = None,
    subject: str | None = None,
    pinned: bool | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compose a Chroma `where` filter, which needs `$and` for multiple clauses."""
    clauses: list[dict[str, Any]] = []
    if statuses:
        clauses.append({"status": {"$in": list(statuses)}})
    if kinds:
        clauses.append({"kind": {"$in": list(kinds)}})
    if subject is not None:
        clauses.append({"subject": subject})
    if pinned is not None:
        clauses.append({"pinned": pinned})
    if extra:
        clauses.append(extra)

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class SemanticStore:
    """Fact storage and similarity search on a persistent Chroma collection."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        client: Any | None = None,
    ) -> None:
        import chromadb

        settings.ensure_dirs()
        self._settings = settings
        self.embedder = embedder or build_embedder(settings)
        self._client = client or chromadb.PersistentClient(path=str(settings.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    # -- writes -----------------------------------------------------------

    def add(self, fact: Fact) -> Fact:
        """Insert a new fact. Re-adding an existing id overwrites it."""
        self._collection.upsert(
            ids=[fact.id],
            documents=[fact.text],
            embeddings=self.embedder.embed([fact.text]),
            metadatas=[fact.to_metadata()],
        )
        return fact

    def add_many(self, facts: Iterable[Fact]) -> list[Fact]:
        batch = list(facts)
        if not batch:
            return []
        self._collection.upsert(
            ids=[fact.id for fact in batch],
            documents=[fact.text for fact in batch],
            embeddings=self.embedder.embed([fact.text for fact in batch]),
            metadatas=[fact.to_metadata() for fact in batch],
        )
        return batch

    def update(self, fact: Fact, *, reembed: bool | None = None) -> Fact:
        """Persist a modified fact, re-embedding when its text changed."""
        if reembed is None:
            current = self.get(fact.id)
            reembed = current is None or current.text != fact.text

        if reembed:
            self._collection.upsert(
                ids=[fact.id],
                documents=[fact.text],
                embeddings=self.embedder.embed([fact.text]),
                metadatas=[fact.to_metadata()],
            )
        else:
            self._collection.update(ids=[fact.id], metadatas=[fact.to_metadata()])
        return fact

    def set_status(
        self, fact_id: str, status: str, superseded_by: str | None = None
    ) -> Fact:
        """Move a fact between `active`, `superseded` and `retired`."""
        if status not in FACT_STATUSES:
            raise ValueError(f"status must be one of {FACT_STATUSES}, got {status!r}")
        fact = self.require(fact_id)
        updated = replace(
            fact,
            status=status,
            superseded_by=superseded_by or fact.superseded_by,
            updated_at=utcnow(),
        )
        return self.update(updated, reembed=False)

    def record_access(self, fact_id: str) -> Fact:
        """Note that a fact was retrieved into a conversation.

        Deliberately does not move `last_seen_at`: the assistant recalling
        something is weaker evidence than the user mentioning it again. Access
        stretches the fact's half-life without resetting its age.
        """
        fact = self.require(fact_id)
        updated = replace(fact, access_count=fact.access_count + 1)
        return self.update(updated, reembed=False)

    # -- reads ------------------------------------------------------------

    def get(self, fact_id: str) -> Fact | None:
        record = self._collection.get(ids=[fact_id], include=["documents", "metadatas"])
        if not record["ids"]:
            return None
        return Fact.from_record(
            record["ids"][0], record["documents"][0], record["metadatas"][0]
        )

    def require(self, fact_id: str) -> Fact:
        fact = self.get(fact_id)
        if fact is None:
            raise KeyError(f"no such fact: {fact_id}")
        return fact

    def get_many(self, fact_ids: Sequence[str]) -> list[Fact]:
        if not fact_ids:
            return []
        record = self._collection.get(
            ids=list(fact_ids), include=["documents", "metadatas"]
        )
        return [
            Fact.from_record(fact_id, document, metadata)
            for fact_id, document, metadata in zip(
                record["ids"], record["documents"], record["metadatas"]
            )
        ]

    def list_facts(
        self,
        statuses: Sequence[str] | None = ("active",),
        kinds: Sequence[str] | None = None,
        subject: str | None = None,
        pinned: bool | None = None,
        limit: int | None = None,
    ) -> list[Fact]:
        record = self._collection.get(
            where=_build_where(statuses, kinds, subject, pinned),
            include=["documents", "metadatas"],
            limit=limit,
        )
        facts = [
            Fact.from_record(fact_id, document, metadata)
            for fact_id, document, metadata in zip(
                record["ids"], record["documents"], record["metadatas"]
            )
        ]
        facts.sort(key=lambda fact: fact.created_at)
        return facts

    def search(
        self,
        query: str,
        k: int = 5,
        statuses: Sequence[str] | None = ("active",),
        kinds: Sequence[str] | None = None,
        subject: str | None = None,
    ) -> list[SearchHit]:
        """Nearest facts to `query`, closest first."""
        total = self.count()
        if total == 0 or k <= 0:
            return []

        result = self._collection.query(
            query_embeddings=self.embedder.embed([query]),
            n_results=min(k, total),
            where=_build_where(statuses, kinds, subject),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[SearchHit] = []
        for fact_id, document, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append(
                SearchHit(
                    fact=Fact.from_record(fact_id, document, metadata),
                    similarity=1.0 - float(distance),
                    distance=float(distance),
                )
            )
        return hits

    def neighbours(self, fact: Fact, k: int = 5, **kwargs) -> list[SearchHit]:
        """Facts similar to an existing one, excluding the fact itself."""
        hits = self.search(fact.text, k=k + 1, **kwargs)
        return [hit for hit in hits if hit.fact.id != fact.id][:k]

    def count(self, status: str | None = None) -> int:
        if status is None:
            return int(self._collection.count())
        record = self._collection.get(where={"status": status}, include=[])
        return len(record["ids"])

    def reset(self) -> None:
        """Drop every fact. For tests and demo resets only."""
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
