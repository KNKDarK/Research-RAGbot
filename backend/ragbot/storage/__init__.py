"""Authoritative SQLite storage (Phase 1 foundation).

SQLite is the authoritative application state; Qdrant (later phase)
will be a rebuildable vector index over chunk text stored here. No
embeddings are stored in SQLite.

This package owns connections, versioned migrations, repository
classes, and record/state contracts. SQL and transaction handling stay
here — future API route functions depend on repositories only.
"""

from ragbot.storage.database import Database
from ragbot.storage.files import (
    ContentAddressedFileStore,
    StagedFile,
    StoredFile,
)
from ragbot.storage.migrations import apply_migrations, current_schema_version
from ragbot.storage.records import (
    ChatRecord,
    ChunkRecord,
    CitationRecord,
    DocumentRecord,
    IndexManifestRecord,
    IngestionJobRecord,
    MessageRecord,
    PaperMetadataRecord,
    ParentSectionRecord,
)
from ragbot.storage.states import (
    DOCUMENT_TRANSITIONS,
    JOB_TRANSITIONS,
    DocumentStatus,
    IngestionJobStatus,
    InvalidStateTransition,
    validate_document_transition,
    validate_job_transition,
)

__all__ = [
    "DOCUMENT_TRANSITIONS",
    "JOB_TRANSITIONS",
    "ChatRecord",
    "ChatRepository",
    "ChunkRecord",
    "CitationRecord",
    "ContentAddressedFileStore",
    "Database",
    "DocumentRecord",
    "DocumentRepository",
    "DocumentStatus",
    "IndexManifestRecord",
    "IndexManifestRepository",
    "IndexManifestStatus",
    "IngestionJobRecord",
    "IngestionJobRepository",
    "IngestionJobStatus",
    "InvalidStateTransition",
    "MessageRecord",
    "PaperMetadataRecord",
    "ParentSectionRecord",
    "SettingsRepository",
    "StagedFile",
    "StoredFile",
    "apply_migrations",
    "current_schema_version",
    "validate_document_transition",
    "validate_job_transition",
]
