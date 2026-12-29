"""Versioned SQLite migrations.

Approach: an ordered ``MIGRATIONS`` tuple of ``(version, name, sql)``
applied exactly once each, recorded in ``schema_migrations``. Existing
databases keep their data; re-running migration is a no-op for applied
versions. Never edit an applied migration — append a new version.

Schema notes (Phase 1):

* SQLite is authoritative for documents/metadata/chunks/chats/jobs/
  citations/settings/index manifests. **No embeddings or vectors are
  stored here** (later Qdrant phase; rebuildable from chunk text).
* Foreign keys are enforced by connections (``PRAGMA foreign_keys=ON``
  in :mod:`ragbot.storage.database`), WAL + busy timeout included.
* Page ranges are 1-based and all-or-none (CHECK constraints); bbox and
  ordinal uniqueness are likewise enforced in the schema, not just in
  Python.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

__all__ = [
    "MIGRATIONS",
    "Migration",
    "MigrationError",
    "apply_migrations",
    "current_schema_version",
]


class MigrationError(RuntimeError):
    """Raised when migrations cannot be applied safely."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str
    # Table-rebuild migrations need FK enforcement off (set before
    # BEGIN, since the pragma is a no-op inside a transaction) plus
    # legacy_alter_table so child FK definitions keep referencing the
    # table *name* while the parent is renamed aside and recreated.
    requires_foreign_keys_off: bool = False


_PAGE_RANGE_CHECK = (
    "CHECK ("
    "(page_start IS NULL AND page_end IS NULL) "
    "OR (page_start IS NOT NULL AND page_end IS NOT NULL "
    "AND page_start >= 1 AND page_end >= page_start))"
)

_INITIAL_SCHEMA = f"""
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    storage_path TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('preloaded', 'uploaded')),
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN
        ('queued', 'parsing', 'chunking', 'embedding', 'indexing', 'ready', 'failed')),
    parser_version TEXT,
    chunker_version TEXT,
    embedding_model TEXT,
    index_version TEXT,
    page_count INTEGER CHECK (page_count IS NULL OR page_count >= 0),
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE paper_metadata (
    document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    title TEXT,
    authors_json TEXT NOT NULL DEFAULT '[]',
    year INTEGER,
    doi TEXT,
    venue TEXT,
    abstract TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{{}}'
);
CREATE UNIQUE INDEX uq_paper_metadata_doi
    ON paper_metadata(doi) WHERE doi IS NOT NULL;

CREATE TABLE parent_sections (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    section_title TEXT,
    page_start INTEGER,
    page_end INTEGER,
    "text" TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    {_PAGE_RANGE_CHECK},
    UNIQUE (document_id, ordinal)
);

CREATE TABLE chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id TEXT REFERENCES parent_sections(id) ON DELETE CASCADE,
    collection_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    "text" TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    section_title TEXT,
    page_start INTEGER,
    page_end INTEGER,
    parser_version TEXT NOT NULL,
    chunker_version TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    index_version TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('preloaded', 'uploaded')),
    bbox_x0 REAL,
    bbox_y0 REAL,
    bbox_x1 REAL,
    bbox_y1 REAL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    CHECK ((bbox_x0 IS NULL) = (bbox_y0 IS NULL)
        AND (bbox_x0 IS NULL) = (bbox_x1 IS NULL)
        AND (bbox_x0 IS NULL) = (bbox_y1 IS NULL)),
    CHECK (bbox_x0 IS NULL OR (bbox_x0 <= bbox_x1 AND bbox_y0 <= bbox_y1)),
    {_PAGE_RANGE_CHECK},
    UNIQUE (document_id, ordinal)
);

CREATE TABLE chats (
    id TEXT PRIMARY KEY,
    title TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant')),
    content TEXT NOT NULL,
    model TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (chat_id, ordinal)
);

CREATE TABLE message_citations (
    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    evidence_id TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    {_PAGE_RANGE_CHECK},
    PRIMARY KEY (message_id, evidence_id),
    UNIQUE (message_id, chunk_id)
);

CREATE TABLE ingestion_jobs (
    id TEXT PRIMARY KEY,
    document_id TEXT REFERENCES documents(id) ON DELETE SET NULL,
    kind TEXT NOT NULL CHECK (kind IN ('ingest', 'reindex')),
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN
        ('queued', 'parsing', 'chunking', 'embedding', 'indexing',
         'succeeded', 'failed', 'cancelled')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    error_message TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{{}}',
    started_at TEXT,
    finished_at TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE UNIQUE INDEX uq_jobs_one_active_per_document
    ON ingestion_jobs(document_id)
    WHERE document_id IS NOT NULL
      AND status IN ('queued', 'parsing', 'chunking', 'embedding', 'indexing');

CREATE TABLE index_manifests (
    id TEXT PRIMARY KEY,
    index_version TEXT NOT NULL UNIQUE,
    embedding_model TEXT NOT NULL,
    vector_dimension INTEGER CHECK (vector_dimension IS NULL OR vector_dimension > 0),
    collection_name TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'building' CHECK (status IN
        ('building', 'active', 'retired', 'failed')),
    document_count INTEGER NOT NULL DEFAULT 0 CHECK (document_count >= 0),
    vector_count INTEGER NOT NULL DEFAULT 0 CHECK (vector_count >= 0),
    error_message TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{{}}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    activated_at TEXT,
    retired_at TEXT
);
CREATE UNIQUE INDEX uq_index_manifests_one_active
    ON index_manifests(status) WHERE status = 'active';

CREATE TABLE settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX idx_documents_collection_status ON documents(collection_id, status);
CREATE INDEX idx_chunks_document ON chunks(document_id);
CREATE INDEX idx_chunks_parent ON chunks(parent_id);
CREATE INDEX idx_jobs_document_status ON ingestion_jobs(document_id, status);
CREATE INDEX idx_messages_chat ON messages(chat_id, ordinal);
"""

_AWAITING_INDEXING_SCHEMA = f"""
ALTER TABLE documents RENAME TO documents_v1_backup;
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    storage_path TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('preloaded', 'uploaded')),
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN
        ('queued', 'parsing', 'chunking', 'awaiting_indexing',
         'embedding', 'indexing', 'ready', 'failed')),
    parser_version TEXT,
    chunker_version TEXT,
    embedding_model TEXT,
    index_version TEXT,
    page_count INTEGER CHECK (page_count IS NULL OR page_count >= 0),
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
INSERT INTO documents (id, collection_id, original_filename, content_hash,
    storage_path, origin, status, parser_version, chunker_version,
    embedding_model, index_version, page_count, error_message,
    created_at, updated_at)
SELECT id, collection_id, original_filename, content_hash, storage_path,
    origin, status, parser_version, chunker_version, embedding_model,
    index_version, page_count, error_message, created_at, updated_at
FROM documents_v1_backup;
DROP TABLE documents_v1_backup;

ALTER TABLE chunks RENAME TO chunks_v1_backup;
CREATE TABLE chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id TEXT REFERENCES parent_sections(id) ON DELETE CASCADE,
    collection_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    "text" TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    section_title TEXT,
    page_start INTEGER,
    page_end INTEGER,
    parser_version TEXT NOT NULL,
    chunker_version TEXT NOT NULL,
    embedding_model TEXT,
    index_version TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('preloaded', 'uploaded')),
    bbox_x0 REAL,
    bbox_y0 REAL,
    bbox_x1 REAL,
    bbox_y1 REAL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    CHECK ((bbox_x0 IS NULL) = (bbox_y0 IS NULL)
        AND (bbox_x0 IS NULL) = (bbox_x1 IS NULL)
        AND (bbox_x0 IS NULL) = (bbox_y1 IS NULL)),
    CHECK (bbox_x0 IS NULL OR (bbox_x0 <= bbox_x1 AND bbox_y0 <= bbox_y1)),
    {_PAGE_RANGE_CHECK},
    UNIQUE (document_id, ordinal)
);
INSERT INTO chunks (id, document_id, parent_id, collection_id, ordinal,
    "text", original_filename, content_hash, section_title, page_start,
    page_end, parser_version, chunker_version, embedding_model,
    index_version, origin, bbox_x0, bbox_y0, bbox_x1, bbox_y1, created_at)
SELECT id, document_id, parent_id, collection_id, ordinal, "text",
    original_filename, content_hash, section_title, page_start, page_end,
    parser_version, chunker_version, embedding_model, index_version,
    origin, bbox_x0, bbox_y0, bbox_x1, bbox_y1, created_at
FROM chunks_v1_backup;
DROP TABLE chunks_v1_backup;

ALTER TABLE ingestion_jobs RENAME TO ingestion_jobs_v1_backup;
CREATE TABLE ingestion_jobs (
    id TEXT PRIMARY KEY,
    document_id TEXT REFERENCES documents(id) ON DELETE SET NULL,
    kind TEXT NOT NULL CHECK (kind IN ('ingest', 'reindex')),
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN
        ('queued', 'parsing', 'chunking', 'awaiting_indexing', 'embedding',
         'indexing', 'succeeded', 'failed', 'cancelled')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    error_message TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{{}}',
    started_at TEXT,
    finished_at TEXT,
    leased_by TEXT,
    lease_expires_at TEXT,
    heartbeat_at TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
INSERT INTO ingestion_jobs (id, document_id, kind, status, attempts,
    error_message, metadata_json, started_at, finished_at,
    created_at, updated_at)
SELECT id, document_id, kind, status, attempts, error_message,
    metadata_json, started_at, finished_at, created_at, updated_at
FROM ingestion_jobs_v1_backup;
DROP TABLE ingestion_jobs_v1_backup;

CREATE INDEX idx_documents_collection_status ON documents(collection_id, status);
CREATE INDEX idx_chunks_document ON chunks(document_id);
CREATE INDEX idx_chunks_parent ON chunks(parent_id);
CREATE INDEX idx_jobs_document_status ON ingestion_jobs(document_id, status);
CREATE UNIQUE INDEX uq_jobs_one_active_per_document
    ON ingestion_jobs(document_id)
    WHERE document_id IS NOT NULL
      AND status IN ('queued', 'parsing', 'chunking', 'awaiting_indexing',
                     'embedding', 'indexing');
"""

_FTS5_LEXICAL_SCHEMA = """
-- Phase 4A lexical index: FTS5 external-content table over chunks.text.
-- External content means the FTS5 index stores only inverted-index
-- structures; the authoritative text stays solely in `chunks` (never
-- duplicated here, never copied into Qdrant). content_rowid='rowid'
-- joins FTS hits back to chunks.rowid; chunk ids are fetched from the
-- chunks table itself and remain the stable join key for retrieval.
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text,
    content='chunks',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 1'
);
INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild');

CREATE TRIGGER chunks_fts_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;

CREATE TRIGGER chunks_fts_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text)
    VALUES('delete', old.rowid, old.text);
END;

CREATE TRIGGER chunks_fts_au AFTER UPDATE OF text ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text)
    VALUES('delete', old.rowid, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;

CREATE INDEX idx_chunks_index_version ON chunks(index_version);
"""

_GENERATION_REQUESTS_SCHEMA = """
-- Phase 4B: durable generation requests (idempotency + crash
-- reconciliation) and a terminal status on assistant messages.
-- generation_requests is the lifecycle source of truth; the
-- messages.status denormalization mirrors it for assistant rows
-- (NULL for user/system/legacy rows).
ALTER TABLE messages ADD COLUMN status TEXT
    CHECK (status IS NULL OR status IN
        ('completed', 'cancelled', 'failed', 'interrupted'));

CREATE TABLE generation_requests (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    client_request_id TEXT NOT NULL,
    user_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
    assistant_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
    query TEXT NOT NULL,
    document_ids_json TEXT,
    origin TEXT,
    evidence_limit INTEGER,
    status TEXT NOT NULL DEFAULT 'running' CHECK (status IN
        ('running', 'completed', 'cancelled', 'failed', 'interrupted')),
    model TEXT,
    error_message TEXT,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    finished_at TEXT,
    UNIQUE (chat_id, client_request_id)
);

CREATE INDEX idx_generation_requests_chat
    ON generation_requests(chat_id, created_at);
"""

_MULTI_PAPER_GENERATION_SCHEMA = """
-- Phase 6B: multi-paper synthesis requests share the generation
-- lifecycle. mode distinguishes them from single-paper chats;
-- matrix_hash identifies the exact 6A evidence bundle consumed,
-- subquestions_json stores the resolved facets, and rounds_used /
-- coverage_json record deferred-evidence processing and the final
-- per-paper coverage summary. Existing rows default to
-- single_paper with NULL 6B fields.
ALTER TABLE generation_requests ADD COLUMN mode TEXT NOT NULL
    DEFAULT 'single_paper'
    CHECK (mode IN ('single_paper', 'multi_paper'));
ALTER TABLE generation_requests ADD COLUMN matrix_hash TEXT;
ALTER TABLE generation_requests ADD COLUMN subquestions_json TEXT;
ALTER TABLE generation_requests ADD COLUMN rounds_used INTEGER;
ALTER TABLE generation_requests ADD COLUMN coverage_json TEXT;
"""

_RUNTIME_LEASES_SCHEMA = """
-- Phase 7A: transient cross-process interactive-activity leases.
-- Coordination state only (not document/chat authority): foreground
-- generation holds a short-lived lease so background embedding can
-- cooperatively defer; expiry makes crashed owners recoverable.
CREATE TABLE runtime_interactive_leases (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    owner TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    heartbeat_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE INDEX idx_runtime_interactive_leases_expires
    ON runtime_interactive_leases(expires_at);
"""

_OFFLOAD_PROFILES_SCHEMA = """
-- Phase 7B: low-frequency offload profile definitions + benchmark
-- metadata. Stores NO absolute paths, secrets, prompts, or content;
-- benchmark runs are retention-bounded per profile (see repository).
CREATE TABLE offload_profiles (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    kind TEXT NOT NULL,
    options_json TEXT NOT NULL,
    num_ctx INTEGER NOT NULL,
    num_predict INTEGER NOT NULL,
    total_layers INTEGER,
    requested_gpu_layers INTEGER,
    observed_placement_json TEXT,
    state TEXT NOT NULL,
    failure_reason TEXT,
    hardware_fingerprint TEXT NOT NULL,
    runtime_version TEXT,
    benchmark_summary_json TEXT,
    last_benchmark_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX idx_offload_profiles_state ON offload_profiles(state);

CREATE TABLE offload_benchmark_runs (
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL REFERENCES offload_profiles(id) ON DELETE CASCADE,
    recorded_at TEXT NOT NULL,
    outcome TEXT NOT NULL,
    failure_reason TEXT,
    warmup_count INTEGER NOT NULL,
    measured_count INTEGER NOT NULL,
    ttft_ms REAL,
    total_ms REAL,
    provider_load_duration_ms REAL,
    provider_prompt_eval_count INTEGER,
    provider_prompt_eval_duration_ms REAL,
    provider_eval_count INTEGER,
    provider_eval_duration_ms REAL,
    provider_tokens_per_second REAL,
    memory_before_bytes INTEGER,
    memory_after_bytes INTEGER
);

CREATE INDEX idx_offload_benchmark_runs_profile
    ON offload_benchmark_runs(profile_id, recorded_at);
"""


# Phase embedded-runtime migration (schema v8): historical profiles from
# the removed external generation provider are preserved for audit but
# become stale/ineligible for embedded execution; their benchmark runs
# are untouched. Active/desired selections are cleared so startup can
# never restore an obsolete-provider profile. No user content, chunks,
# chats, or citations are modified.
_EMBEDDED_RUNTIME_SCHEMA = """
UPDATE offload_profiles
SET state = 'stale'
WHERE provider <> 'embedded_llamacpp' AND state <> 'stale';

DELETE FROM settings
WHERE key IN (
    'offload.active_profile_id',
    'offload.active_profile_experimental',
    'offload.desired_profile_id',
    'offload.desired_profile_experimental'
);
"""


MIGRATIONS: tuple[Migration, ...] = (
    Migration(version=1, name="initial_schema", sql=_INITIAL_SCHEMA),
    Migration(
        version=2,
        name="awaiting_indexing_and_job_leases",
        sql=_AWAITING_INDEXING_SCHEMA,
        requires_foreign_keys_off=True,
    ),
    Migration(version=3, name="chunks_fts5_lexical_index", sql=_FTS5_LEXICAL_SCHEMA),
    Migration(
        version=4,
        name="generation_requests_and_message_status",
        sql=_GENERATION_REQUESTS_SCHEMA,
    ),
    Migration(
        version=5,
        name="multi_paper_generation_requests",
        sql=_MULTI_PAPER_GENERATION_SCHEMA,
    ),
    Migration(
        version=6,
        name="runtime_interactive_leases",
        sql=_RUNTIME_LEASES_SCHEMA,
    ),
    Migration(
        version=7,
        name="offload_profiles_and_benchmarks",
        sql=_OFFLOAD_PROFILES_SCHEMA,
    ),
    Migration(
        version=8,
        name="embedded_runtime_historical_profiles_stale",
        sql=_EMBEDDED_RUNTIME_SCHEMA,
    ),
)


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        "version INTEGER PRIMARY KEY, "
        "name TEXT NOT NULL, "
        "applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))"
        ")"
    )


def current_schema_version(conn: sqlite3.Connection) -> int:
    """Highest applied migration version, or 0 when none has run (read-only)."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master "
        "WHERE type = 'table' AND name = 'schema_migrations'"
    ).fetchone()
    if exists is None:
        return 0
    row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
    if row is None or row[0] is None:
        return 0
    return int(row[0])


def apply_migrations(
    conn: sqlite3.Connection,
    migrations: tuple[Migration, ...] = MIGRATIONS,
) -> int:
    """Apply pending migrations in order. Returns the resulting version.

    Each migration runs in a single ``BEGIN IMMEDIATE`` transaction
    together with its ``schema_migrations`` row, so a failed migration
    leaves the database at the previous version. The connection must be
    in autocommit mode (``isolation_level=None``, as configured by
    :class:`ragbot.storage.database.Database`) with no open transaction.
    Re-running is idempotent and preserves existing data.
    """
    versions = [migration.version for migration in migrations]
    if len(versions) != len(set(versions)):
        raise MigrationError(f"duplicate migration versions configured: {versions}")
    if conn.in_transaction:
        raise MigrationError(
            "apply_migrations requires no open transaction on the connection"
        )
    _ensure_migrations_table(conn)
    applied = {
        int(row[0])
        for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
    }
    unknown = applied - set(versions)
    if unknown:
        raise MigrationError(
            f"database schema version(s) {sorted(unknown)} are newer than "
            "this code knows; refusing to migrate"
        )
    for migration in sorted(migrations, key=lambda item: item.version):
        if migration.version in applied:
            continue
        script = (
            "BEGIN IMMEDIATE;\n"
            f"{migration.sql}\n"
            "INSERT INTO schema_migrations (version, name) VALUES "
            f"({migration.version}, '{migration.name}');\n"
            "COMMIT;"
        )
        if migration.requires_foreign_keys_off:
            # Must precede BEGIN: foreign_keys is a no-op inside a
            # transaction. Restored in `finally` on both paths.
            conn.execute("PRAGMA foreign_keys = OFF")
            conn.execute("PRAGMA legacy_alter_table = ON")
        try:
            conn.executescript(script)
        except sqlite3.Error as exc:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise MigrationError(
                f"migration {migration.version} ({migration.name}) failed: {exc}"
            ) from exc
        finally:
            if migration.requires_foreign_keys_off:
                conn.execute("PRAGMA legacy_alter_table = OFF")
                conn.execute("PRAGMA foreign_keys = ON")
        if migration.requires_foreign_keys_off:
            violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise MigrationError(
                    f"migration {migration.version} ({migration.name}) left "
                    f"{len(violations)} foreign-key violation(s): {violations[:3]}"
                )
    return current_schema_version(conn)
