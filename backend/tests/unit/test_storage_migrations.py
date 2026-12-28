"""Migration and connection-policy tests (temporary file databases)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ragbot.storage.database import Database
from ragbot.storage.migrations import apply_migrations, current_schema_version

EXPECTED_TABLES = {
    "documents",
    "paper_metadata",
    "parent_sections",
    "chunks",
    "chats",
    "messages",
    "message_citations",
    "ingestion_jobs",
    "index_manifests",
    "settings",
    "schema_migrations",
}


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    return Database(tmp_path / "state" / "ragbot.sqlite3")


def test_migrate_empty_database_creates_schema(database: Database) -> None:
    assert database.initialize() == 1
    assert database.schema_version() == 1
    with database.connection() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            if not row[0].startswith("sqlite_")
        }
        applied = conn.execute("SELECT version, name FROM schema_migrations").fetchall()
    assert EXPECTED_TABLES <= tables
    assert [(row["version"], row["name"]) for row in applied] == [(1, "initial_schema")]


def test_repeated_migration_is_idempotent_and_preserves_data(
    database: Database,
) -> None:
    database.initialize()
    with database.connection() as conn, database.transaction(conn):
        conn.execute(
            "INSERT INTO documents (id, collection_id, original_filename, "
            "content_hash, origin) VALUES (?, ?, ?, ?, ?)",
            ("doc-1", "col-1", "paper.pdf", "ab" * 32, "uploaded"),
        )
    assert database.initialize() == 1  # second run: no-op
    with database.connection() as conn:
        assert apply_migrations(conn) == 1  # ...and again at the SQL layer
        assert current_schema_version(conn) == 1
        count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    assert count == 1


def test_connections_enforce_foreign_keys_wal_and_busy_timeout(
    database: Database,
) -> None:
    database.initialize()
    with database.connection() as conn:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] >= 1000


def test_memory_database_persists_across_connections() -> None:
    database = Database(":memory:")
    try:
        assert database.initialize() == 1
        with database.connection() as conn, database.transaction(conn):
            conn.execute(
                "INSERT INTO settings (key, value_json) VALUES (?, ?)",
                ("k", "1"),
            )
        with database.connection() as conn:
            row = conn.execute("SELECT value_json FROM settings").fetchone()
        assert row[0] == "1"
    finally:
        database.close()


def test_chunks_table_has_no_embedding_storage(database: Database) -> None:
    database.initialize()
    with database.connection() as conn:
        columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
        }
    assert "embedding" not in columns
    assert not any("vector" in column for column in columns)


def test_failed_migration_rolls_back(database: Database, tmp_path: Path) -> None:
    from ragbot.storage.migrations import MIGRATIONS, Migration

    bad = Migration(
        version=2,
        name="bad",
        sql="CREATE TABLE t1 (id INTEGER); INSERT INTO missing_table VALUES (1);",
    )
    database.initialize()
    with database.connection() as conn:
        apply_migrations(conn)
        with pytest.raises(Exception, match="migration 2"):
            apply_migrations(conn, (*MIGRATIONS, bad))
        assert current_schema_version(conn) == 1
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    assert "t1" not in tables


def test_raw_sqlite_errors_are_integrity_errors(database: Database) -> None:
    database.initialize()
    with (
        database.connection() as conn,
        pytest.raises(sqlite3.IntegrityError),
        database.transaction(conn),
    ):
        conn.execute(
            "INSERT INTO chunks (id, document_id, collection_id, ordinal, "
            "text, original_filename, content_hash, parser_version, "
            "chunker_version, embedding_model, index_version, origin) "
            "VALUES ('c1', 'missing-doc', 'col', 0, 'x', 'p.pdf', 'h', "
            "'p1', 'c1', 'bge-m3', 'idx1', 'uploaded')"
        )
