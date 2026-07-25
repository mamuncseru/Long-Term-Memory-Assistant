"""Shared test fixtures.

Tests never touch the developer's real data directory and never need an API key.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: Environment variables that would otherwise leak host configuration into tests.
_MANAGED_ENV = (
    "MEMASSIST_DATA_DIR",
    "MEMASSIST_PG_DSN",
    "MEMASSIST_CHROMA_DIR",
    "MEMASSIST_EMBEDDER",
    "MEMASSIST_LIVE",
    "MEMASSIST_MODEL",
    "MEMASSIST_EFFORT",
    "MEMASSIST_HALF_LIFE_DAYS",
    "MEMASSIST_RETIRE_BELOW",
    "MEMASSIST_PIN_ABOVE",
    "MEMASSIST_RETRIEVAL_K",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _MANAGED_ENV:
        monkeypatch.delenv(name, raising=False)
    # `load_dotenv` would otherwise read a developer .env into the test process.
    monkeypatch.setattr("memassist.config.load_dotenv", lambda *a, **k: False)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from memassist.config import load_settings

    monkeypatch.setenv("MEMASSIST_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEMASSIST_EMBEDDER", "hash")
    resolved = load_settings()
    resolved.ensure_dirs()
    return resolved


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert os.environ.get("ANTHROPIC_API_KEY") is None


@pytest.fixture(scope="session")
def pg_server(tmp_path_factory: pytest.TempPathFactory):
    """One embedded PostgreSQL cluster shared by the whole test session.

    Starting a cluster costs a couple of seconds, so tests get their own
    *database* on this server rather than their own server.
    """
    import pgserver

    pgdata = tmp_path_factory.mktemp("pg") / "pgdata"
    server = pgserver.get_server(str(pgdata), cleanup_mode=None)
    try:
        yield server
    finally:
        server.cleanup()


@pytest.fixture
def db(pg_server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A migrated `Database` backed by a throwaway database on the shared server."""
    import uuid

    import psycopg

    from memassist.config import load_settings
    from memassist.db import Database

    name = f"t_{uuid.uuid4().hex[:12]}"
    admin_dsn = pg_server.get_uri()
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')

    monkeypatch.setenv("MEMASSIST_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEMASSIST_EMBEDDER", "hash")
    monkeypatch.setenv("MEMASSIST_PG_DSN", pg_server.get_uri(database=name))

    database = Database(load_settings())
    database.migrate()
    try:
        yield database
    finally:
        with psycopg.connect(admin_dsn, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture
def episodic(db):
    from memassist.episodic import EpisodicStore

    return EpisodicStore(db)


@pytest.fixture
def semantic(settings):
    """A Chroma-backed semantic store on a throwaway directory, hash-embedded."""
    from memassist.semantic import SemanticStore

    return SemanticStore(settings)


@pytest.fixture
def ledger(db):
    from memassist.ledger import MemoryLedger

    return MemoryLedger(db)


@pytest.fixture
def model_client():
    """The scripted client, wired with every rule-based handler."""
    from memassist.offline import build_scripted_client

    return build_scripted_client()


@pytest.fixture
def memory(db, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_client):
    """Both tiers plus the ledger, wired into a consolidator.

    The `db` fixture already points settings at a throwaway database; this adds
    a throwaway Chroma directory on the same settings.
    """
    from types import SimpleNamespace

    from memassist.config import load_settings
    from memassist.consolidate import Consolidator
    from memassist.decay import DecayEngine
    from memassist.episodic import EpisodicStore
    from memassist.ledger import MemoryLedger
    from memassist.semantic import SemanticStore

    monkeypatch.setenv("MEMASSIST_CHROMA_DIR", str(tmp_path / "chroma"))
    settings = load_settings()

    from memassist.retrieve import Retriever

    episodic = EpisodicStore(db)
    semantic = SemanticStore(settings)
    memory_ledger = MemoryLedger(db)
    decay_engine = DecayEngine(semantic, memory_ledger, settings)
    return SimpleNamespace(
        settings=settings,
        db=db,
        episodic=episodic,
        semantic=semantic,
        ledger=memory_ledger,
        client=model_client,
        decay=decay_engine,
        retriever=Retriever(semantic, settings, memory_ledger),
        consolidator=Consolidator(
            episodic, semantic, memory_ledger, model_client, settings, decay_engine
        ),
    )


@pytest.fixture
def assistant(memory):
    """A fully wired assistant sharing the `memory` fixture's stores."""
    from memassist.assistant import Assistant

    return Assistant(
        settings=memory.settings,
        episodic=memory.episodic,
        semantic=memory.semantic,
        ledger=memory.ledger,
        retriever=memory.retriever,
        consolidator=memory.consolidator,
        client=memory.client,
    )
