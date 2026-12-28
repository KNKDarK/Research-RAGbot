"""SQLite connection management.

Every connection gets ``foreign_keys=ON``, WAL journal mode (file
databases), ``busy_timeout=5000`` for sensible busy handling under the
concurrent reader/writer the WAL allows, and ``synchronous=NORMAL``
(the standard WAL pairing). Connections use autocommit
(``isolation_level=None``) so transactions are always explicit via
:meth:`Database.transaction` — there is no implicit transaction state
for callers to misunderstand.

File-backed databases open a fresh connection per operation (safe for
the FastAPI threadpool and short-lived CLI use). ``:memory:`` databases
share one connection for the lifetime of the :class:`Database` object,
since separate in-memory connections would see separate databases.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from ragbot.storage.migrations import apply_migrations, current_schema_version

__all__ = ["Database", "fts5_available", "utc_now_iso"]

_BUSY_TIMEOUT_MS = 5000


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string (stored in TEXT columns)."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def fts5_available(conn: sqlite3.Connection) -> bool:
    """Probe FTS5 support without touching the database file.

    Creates and immediately drops a *temporary* virtual table on this
    connection. False when this SQLite build lacks FTS5 — lexical
    retrieval must report that explicitly, never silently degrade to
    scanning all chunks in Python. (Migration v3 also fails loudly at
    startup on such builds.)
    """
    try:
        conn.execute("CREATE VIRTUAL TABLE temp._fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE temp._fts5_probe")
    except sqlite3.OperationalError:
        return False
    return True


class Database:
    """Owns the SQLite file path and connection policy for one database."""

    def __init__(self, path: Path | str) -> None:
        self._path = str(path)
        self._is_memory = self._path == ":memory:"
        self._memory_conn: sqlite3.Connection | None = None
        self._memory_lock = threading.Lock()

    @property
    def path(self) -> str:
        return self._path

    @property
    def is_memory(self) -> bool:
        return self._is_memory

    def _configure(self, conn: sqlite3.Connection) -> sqlite3.Connection:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def _get_memory_conn(self) -> sqlite3.Connection:
        with self._memory_lock:
            if self._memory_conn is None:
                self._memory_conn = self._configure(
                    sqlite3.connect(
                        ":memory:", check_same_thread=False, isolation_level=None
                    )
                )
            return self._memory_conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured connection; file connections are closed after."""
        if self._is_memory:
            yield self._get_memory_conn()
            return
        conn = self._configure(
            sqlite3.connect(self._path, isolation_level=None, timeout=30.0)
        )
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self, conn: sqlite3.Connection) -> Iterator[None]:
        """Run the block in a transaction, rolling back on any exception.

        Nested use becomes a SAVEPOINT, so repositories can compose
        (e.g. a bundle insert calling single-row inserts) safely.
        """
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
            return
        savepoint = f"sp_{uuid.uuid4().hex}"
        conn.execute(f"SAVEPOINT {savepoint}")
        try:
            yield
        except BaseException:
            conn.execute(f"ROLLBACK TO {savepoint}")
            conn.execute(f"RELEASE {savepoint}")
            raise
        conn.execute(f"RELEASE {savepoint}")

    def initialize(
        self,
        *,
        files_dir: Path | None = None,
        runtime_dir: Path | None = None,
    ) -> int:
        """Create directories (if given) and apply migrations. Returns version."""
        if not self._is_memory:
            parent = Path(self._path).parent
            if str(parent):
                parent.mkdir(parents=True, exist_ok=True)
        for directory in (files_dir, runtime_dir):
            if directory is not None:
                Path(directory).mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            return apply_migrations(conn)

    def schema_version(self) -> int:
        with self.connection() as conn:
            return current_schema_version(conn)

    def ping(self) -> bool:
        try:
            with self.connection() as conn:
                conn.execute("SELECT 1").fetchone()
        except sqlite3.Error:
            return False
        return True

    def health(self) -> dict[str, object]:
        """Readiness facts about the *initialized* database (no path leaks)."""
        name = ":memory:" if self._is_memory else Path(self._path).name
        try:
            version = self.schema_version()
        except sqlite3.Error:
            return {
                "status": "unavailable",
                "database_name": name,
                "schema_version": None,
            }
        return {
            "status": "ready" if version >= 1 else "unavailable",
            "database_name": name,
            "schema_version": version,
        }

    def close(self) -> None:
        """Release the shared in-memory connection, if any."""
        with self._memory_lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None
