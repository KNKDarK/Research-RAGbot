"""Migration and connection-policy tests (temporary file databases)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ragbot.storage.database import Database
from ragbot.storage.migrations import (
    MIGRATIONS,
    apply_migrations,
    current_schema_version,
)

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
    assert database.initialize() == 8
    assert database.schema_version() == 8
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
    assert [(row["version"], row["name"]) for row in applied] == [
        (1, "initial_schema"),
        (2, "awaiting_indexing_and_job_leases"),
        (3, "chunks_fts5_lexical_index"),
        (4, "generation_requests_and_message_status"),
        (5, "multi_paper_generation_requests"),
        (6, "runtime_interactive_leases"),
        (7, "offload_profiles_and_benchmarks"),
        (8, "embedded_runtime_historical_profiles_stale"),
    ]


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
    assert database.initialize() == 8  # second run: no-op
    with database.connection() as conn:
        assert apply_migrations(conn) == 8  # ...and again at the SQL layer
        assert current_schema_version(conn) == 8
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
        assert database.initialize() == 8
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
        version=99,
        name="bad",
        sql="CREATE TABLE t1 (id INTEGER); INSERT INTO missing_table VALUES (1);",
    )
    database.initialize()
    with database.connection() as conn:
        apply_migrations(conn)
        with pytest.raises(Exception, match="migration 99"):
            apply_migrations(conn, (*MIGRATIONS, bad))
        assert current_schema_version(conn) == 8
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


def test_v1_to_v2_migration_preserves_rows_and_relationships(
    tmp_path: Path,
) -> None:
    """Rebuild migrations keep v1 data, FKs, and citations intact."""
    database = Database(tmp_path / "state.sqlite3")
    with database.connection() as conn:
        assert apply_migrations(conn, MIGRATIONS[:1]) == 1
        conn.execute(
            "INSERT INTO documents (id, collection_id, original_filename, "
            "content_hash, origin, status) VALUES ('d1', 'c1', 'p.pdf', ?, "
            "'uploaded', 'chunking')",
            ("ab" * 32,),
        )
        conn.execute(
            "INSERT INTO parent_sections (id, document_id, ordinal, text) "
            "VALUES ('p1', 'd1', 0, 'parent')"
        )
        conn.execute(
            "INSERT INTO chunks (id, document_id, parent_id, collection_id, "
            "ordinal, text, original_filename, content_hash, parser_version, "
            "chunker_version, embedding_model, index_version, origin) VALUES "
            "('ch1', 'd1', 'p1', 'c1', 0, 'chunk', 'p.pdf', ?, 'pv', 'cv', "
            "'bge-m3', 'idx', 'uploaded')",
            ("ab" * 32,),
        )
        conn.execute(
            "INSERT INTO ingestion_jobs (id, document_id, kind, status) "
            "VALUES ('j1', 'd1', 'ingest', 'chunking')"
        )
        conn.execute("INSERT INTO chats (id, title) VALUES ('chat1', 't')")
        conn.execute(
            "INSERT INTO messages (id, chat_id, ordinal, role, content) "
            "VALUES ('m1', 'chat1', 0, 'user', 'hi')"
        )
        conn.execute(
            "INSERT INTO message_citations (message_id, chunk_id, evidence_id) "
            "VALUES ('m1', 'ch1', 'E1')"
        )
    with database.connection() as conn:
        assert apply_migrations(conn) == 8
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("SELECT status FROM documents").fetchone()[0] == "chunking"
        assert (
            conn.execute("SELECT chunk_id FROM message_citations").fetchone()[0]
            == "ch1"
        )
        # New Phase 2 capabilities are available after the rebuild.
        conn.execute(
            "UPDATE documents SET status = 'awaiting_indexing' WHERE id = 'd1'"
        )
        conn.execute(
            "INSERT INTO chunks (id, document_id, collection_id, ordinal, "
            "text, original_filename, content_hash, parser_version, "
            "chunker_version, embedding_model, index_version, origin) VALUES "
            "('ch2', 'd1', 'c1', 1, 'x', 'p.pdf', ?, 'pv', 'cv', NULL, NULL, "
            "'uploaded')",
            ("ab" * 32,),
        )
