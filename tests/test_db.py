from __future__ import annotations

from pathlib import Path

import pytest

from memassist.config import load_settings
from memassist.db import Database, load_migrations


def _table_names(db: Database) -> set[str]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        ).fetchall()
    return {row["tablename"] for row in rows}


def test_migrations_are_discovered_in_order():
    versions = [version for version, _sql in load_migrations()]

    assert versions == sorted(versions)
    assert "001_initial" in versions


def test_migrate_creates_every_table(db: Database):
    tables = _table_names(db)

    assert {
        "sessions",
        "events",
        "consolidation_runs",
        "fact_provenance",
        "fact_audit",
        "retrieval_log",
        "schema_migrations",
    } <= tables


def test_migrate_is_idempotent(db: Database):
    # The `db` fixture already migrated once.
    assert db.migrate() == []

    with db.connect() as conn:
        rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    assert len(rows) == len(load_migrations())


def test_migrate_reports_versions_it_applied(db: Database):
    db.reset()

    applied = db.migrate()

    assert applied == [version for version, _sql in load_migrations()]


def test_connect_rolls_back_on_error(db: Database):
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO sessions (id, user_id) VALUES (gen_random_uuid(), 'keeper')"
        )

    with pytest.raises(RuntimeError):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, user_id) VALUES (gen_random_uuid(), 'doomed')"
            )
            raise RuntimeError("boom")

    with db.connect() as conn:
        rows = conn.execute("SELECT user_id FROM sessions").fetchall()
    assert [row["user_id"] for row in rows] == ["keeper"]


def test_configured_dsn_is_used_verbatim(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_PG_DSN", "postgresql://someone@example/db")
    database = Database(load_settings())

    assert database.is_embedded is False
    assert database.dsn == "postgresql://someone@example/db"


def test_embedded_server_starts_on_demand_and_is_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The default path — no DSN — boots a real cluster under the data directory."""
    monkeypatch.setenv("MEMASSIST_DATA_DIR", str(tmp_path / "state"))
    calls: list[Path] = []

    import memassist.db as db_module

    original = db_module._embedded_dsn

    def spy(pg_data_dir: Path) -> str:
        calls.append(pg_data_dir)
        return original(pg_data_dir)

    monkeypatch.setattr(db_module, "_embedded_dsn", spy)

    database = Database(load_settings())
    assert database.is_embedded is True

    first = database.dsn
    second = database.dsn

    assert first == second
    assert calls == [tmp_path / "state" / "pgdata"], "server resolved once per Database"
    assert (tmp_path / "state" / "pgdata" / "PG_VERSION").exists()

    database.migrate()
    assert "sessions" in _table_names(database)

    db_module.shutdown_embedded_servers()
