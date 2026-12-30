"""Phase 5 adversarial migration tests (temporary databases only).

Independently re-probes the v7 -> v8 embedded-runtime migration:
row preservation across EVERY table, exact settings-key deletion,
embedded-profile immunity, triple idempotence, future-version
refusal with data intact, failed-migration rollback, and FTS/FK
integrity after re-application. All databases live in tmp_path;
no real user data is touched.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ragbot.storage.catalog import SettingsRepository
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.generation import GenerationRequestRepository
from ragbot.storage.migrations import (
    MIGRATIONS,
    Migration,
    MigrationError,
    apply_migrations,
    current_schema_version,
)
from ragbot.storage.offload_profiles import OffloadProfileRepository

OFFLOAD_KEYS = (
    "offload.active_profile_id",
    "offload.active_profile_experimental",
    "offload.desired_profile_id",
    "offload.desired_profile_experimental",
)


@pytest.fixture()
def adv_db(tmp_path: Path) -> Database:
    db = Database(tmp_path / "adv.sqlite3")
    assert db.initialize() == 8
    return db


def _table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    names = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' AND name <> 'schema_migrations' "
            "AND name NOT LIKE 'chunks_fts%' ORDER BY name"
        )
    ]
    return {
        name: conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        for name in names
    }


def _seed(db: Database) -> dict[str, str]:
    """Insert sentinel rows into every content-bearing table."""
    chats = ChatRepository(db)
    chat = chats.create_chat(chat_id="adv-chat", title="Adversarial keep")
    chats.add_message(
        message_id="adv-user",
        chat_id=chat.id,
        role="user",
        content="migration probe text",
    )
    requests = GenerationRequestRepository(db)
    requests.create_request(
        request_id="adv-req",
        chat_id=chat.id,
        client_request_id="adv-client",
        user_message_id="adv-user",
        query="migration probe text",
        document_ids=None,
        origin="chat",
        evidence_limit=6,
        model="historical-model:2b",
    )
    repo = OffloadProfileRepository(db)
    historical = repo.upsert_profile(
        profile_id="adv-historical",
        provider="ollama",
        model="historical-model:2b",
        kind="provider_default",
        options={},
        num_ctx=8192,
        num_predict=1024,
        total_layers=None,
        requested_gpu_layers=None,
        hardware_fingerprint="cpu=8",
        runtime_version="0.0.0",
    )
    repo.update_state(historical.id, "verified")
    embedded = repo.upsert_profile(
        profile_id="adv-embedded",
        provider="embedded_llamacpp",
        model="fake-qwen:2b",
        kind="provider_default",
        options={},
        num_ctx=4096,
        num_predict=768,
        total_layers=None,
        requested_gpu_layers=0,
        hardware_fingerprint="cpu=8",
        runtime_version="0.0.0",
    )
    repo.update_state(embedded.id, "verified")
    repo.record_benchmark(
        profile_id=historical.id,
        outcome="verified",
        failure_reason=None,
        warmup_count=1,
        measured_count=3,
        ttft_ms=10.0,
        total_ms=100.0,
        provider_load_duration_ms=None,
        provider_prompt_eval_count=None,
        provider_prompt_eval_duration_ms=None,
        provider_eval_count=None,
        provider_eval_duration_ms=None,
        provider_tokens_per_second=None,
        memory_before_bytes=None,
        memory_after_bytes=None,
        new_state="verified",
        benchmark_summary={"total_ms_median": 100.0},
    )
    kv = SettingsRepository(db)
    for key in OFFLOAD_KEYS:
        kv.set(key, historical.id)
    kv.set("adv.keep", "survives")
    kv.set("offload.other_key", "also-survives")
    with db.connection() as conn:
        conn.execute(
            "INSERT INTO runtime_interactive_leases (id, request_id, owner, "
            "acquired_at, heartbeat_at, expires_at) VALUES ('adv-lease', "
            "'chat:req', 'api:req', '2026-12-29T00:00:00Z', "
            "'2026-12-29T00:00:00Z', '2099-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO documents (id, collection_id, original_filename, "
            "content_hash, origin, status, embedding_model, index_version) "
            "VALUES ('adv-doc', 'default', 'paper.txt', "
            f"'{'a' * 64}', 'uploaded', 'ready', 'bge-m3', 'idx-historical')"
        )
        conn.execute(
            "INSERT INTO chunks (id, document_id, collection_id, ordinal, "
            '"text", original_filename, content_hash, parser_version, '
            "chunker_version, embedding_model, index_version, origin) "
            "VALUES ('adv-chunk', 'adv-doc', 'default', 0, 'kept text', "
            f"'paper.txt', '{'b' * 64}', 'p1', 'c1', 'bge-m3', "
            "'idx-historical', 'uploaded')"
        )
        conn.execute(
            "INSERT INTO message_citations (message_id, chunk_id, evidence_id) "
            "VALUES ('adv-user', 'adv-chunk', 'E1')"
        )
        conn.execute(
            "INSERT INTO ingestion_jobs (id, document_id, kind, status) "
            "VALUES ('adv-job', 'adv-doc', 'ingest', 'succeeded')"
        )
        # Rewind v8 bookkeeping only: next initialize re-applies v8.
        conn.execute("DELETE FROM schema_migrations WHERE version = 8")
    return {"historical_id": historical.id, "embedded_id": embedded.id}


def _fts_hits(conn: sqlite3.Connection) -> list[str]:
    try:
        rows = conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'kept'"
        ).fetchall()
    except sqlite3.Error:
        return []
    return [str(r[0]) for r in rows]


def test_v8_reapply_preserves_every_table(adv_db: Database) -> None:
    ids = _seed(adv_db)
    with adv_db.connection() as conn:
        before = _table_counts(conn)
        fts_before = _fts_hits(conn)
    assert adv_db.initialize() == 8
    with adv_db.connection() as conn:
        after = _table_counts(conn)
        fts_after = _fts_hits(conn)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        setting_keys = {row[0] for row in conn.execute("SELECT key FROM settings")}
        # Only the four offload selection keys were deleted.
        for key in OFFLOAD_KEYS:
            assert key not in setting_keys
        assert setting_keys == {"adv.keep", "offload.other_key"}
    # Every table preserved except settings (exactly -4 rows).
    for table, count in before.items():
        expected = count - 4 if table == "settings" else count
        assert after[table] == expected, table
    assert fts_after == fts_before
    # Embedded profile untouched; historical profile staled, not deleted.
    repo = OffloadProfileRepository(adv_db)
    embedded = repo.get_profile(ids["embedded_id"])
    historical = repo.get_profile(ids["historical_id"])
    assert embedded is not None and embedded.state == "verified"
    assert historical is not None and historical.state == "stale"


def test_v8_reapply_idempotent_thrice(adv_db: Database) -> None:
    _seed(adv_db)
    # First re-application settles the one-time key deletions;
    # subsequent rounds must be exact no-ops.
    assert adv_db.initialize() == 8
    with adv_db.connection() as conn:
        baseline = _table_counts(conn)
    for _round in range(3):
        with adv_db.connection() as conn:
            conn.execute("DELETE FROM schema_migrations WHERE version = 8")
        assert adv_db.initialize() == 8
        with adv_db.connection() as conn:
            assert _table_counts(conn) == baseline
            v8_rows = conn.execute(
                "SELECT COUNT(*) FROM schema_migrations WHERE version = 8"
            ).fetchone()[0]
            assert v8_rows == 1


def test_future_schema_version_refused_data_intact(adv_db: Database) -> None:
    _seed(adv_db)
    with adv_db.connection() as conn:
        conn.execute(
            "INSERT INTO schema_migrations (version, name) "
            "VALUES (99, 'from_the_future')"
        )
    with pytest.raises(MigrationError, match="newer"):
        adv_db.initialize()
    with adv_db.connection() as conn:
        # Nothing migrated, nothing deleted: sentinel doc and the
        # offload selection keys are exactly as seeded.
        assert (
            conn.execute("SELECT id FROM documents WHERE id = 'adv-doc'").fetchone()
            is not None
        )
        keys = {row[0] for row in conn.execute("SELECT key FROM settings")}
        assert set(OFFLOAD_KEYS) <= keys
        assert current_schema_version(conn) == 99


def test_failed_migration_rolls_back_atomically(adv_db: Database) -> None:
    _seed(adv_db)
    broken = Migration(
        version=9,
        name="adv_broken",
        sql="INSERT INTO table_that_does_not_exist VALUES (1);",
    )
    with adv_db.connection() as conn:
        with pytest.raises(MigrationError, match="migration 9"):
            apply_migrations(conn, MIGRATIONS + (broken,))
        assert current_schema_version(conn) == 8
        assert (
            conn.execute("SELECT id FROM documents WHERE id = 'adv-doc'").fetchone()
            is not None
        )
    # The database still initializes cleanly afterwards.
    assert adv_db.initialize() == 8


def test_empty_database_initializes_twice(tmp_path: Path) -> None:
    db = Database(tmp_path / "empty.sqlite3")
    assert db.initialize() == 8
    assert db.initialize() == 8
    with db.connection() as conn:
        counts = _table_counts(conn)
    assert all(count == 0 for count in counts.values())
