"""PostgreSQL connection management and schema migrations.

When `MEMASSIST_PG_DSN` is set the assistant talks to that server. When it is
not, an embedded PostgreSQL 16 cluster is started under the data directory —
real Postgres, no server install, no root, no Docker. Both paths run the same
SQL, so tests exercise production behaviour rather than a substitute.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import psycopg
from psycopg.rows import dict_row

if TYPE_CHECKING:
    from memassist.config import Settings

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

#: Embedded servers are reference-counted per cluster directory by `pgserver`,
#: but starting one still costs a second, so keep handles for the process.
_servers: dict[Path, object] = {}
_servers_lock = threading.Lock()


def _embedded_dsn(pg_data_dir: Path) -> str:
    """Start (or attach to) the embedded cluster and return its connection URI."""
    import pgserver

    resolved = pg_data_dir.resolve()
    with _servers_lock:
        server = _servers.get(resolved)
        if server is None:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            # cleanup_mode=None keeps the cluster running between processes so
            # the CLI, the tests and the Streamlit UI can share one server.
            server = pgserver.get_server(resolved, cleanup_mode=None)
            _servers[resolved] = server
    return server.get_uri()  # type: ignore[attr-defined]


def shutdown_embedded_servers() -> None:
    """Stop every embedded cluster started by this process."""
    with _servers_lock:
        servers = list(_servers.items())
        _servers.clear()
    for _path, server in servers:
        server.cleanup()  # type: ignore[attr-defined]


def load_migrations() -> list[tuple[str, str]]:
    """Return `(version, sql)` pairs ordered by filename."""
    return [(path.stem, path.read_text()) for path in sorted(MIGRATIONS_DIR.glob("*.sql"))]


class Database:
    """Owns DSN resolution, connections and schema migration."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._dsn: str | None = settings.pg_dsn

    @property
    def dsn(self) -> str:
        if self._dsn is None:
            self._settings.data_dir.mkdir(parents=True, exist_ok=True)
            self._dsn = _embedded_dsn(self._settings.pg_data_dir)
        return self._dsn

    @property
    def is_embedded(self) -> bool:
        return self._settings.pg_dsn is None

    @contextmanager
    def connect(self) -> Iterator[psycopg.Connection]:
        """Yield a connection that commits on success and rolls back on error."""
        conn = psycopg.connect(self.dsn, row_factory=dict_row)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def migrate(self) -> list[str]:
        """Apply pending migrations. Returns the versions applied by this call."""
        applied: list[str] = []
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version    text PRIMARY KEY,
                    applied_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
            done = {row["version"] for row in rows}

            for version, sql in load_migrations():
                if version in done:
                    continue
                conn.execute(sql)
                conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)", (version,)
                )
                applied.append(version)
        return applied

    def reset(self) -> None:
        """Drop every table this project owns. Intended for tests and demos."""
        with self.connect() as conn:
            conn.execute(
                """
                DROP TABLE IF EXISTS
                    retrieval_log, fact_audit, fact_provenance,
                    consolidation_runs, events, sessions, schema_migrations
                CASCADE
                """
            )
