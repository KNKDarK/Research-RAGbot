"""Durable document import: stage → hash → dedupe → document+job.

Import is deliberately *file-first, row-second in one transaction*:
the original is content-addressed on disk, then the document row and
its ingestion job are inserted atomically (``create_document_and_job``).
An exact duplicate (same SHA-256) returns the existing document and
its latest job with ``created=False`` and creates neither a new
document, a new job, nor a second stored copy. Staged temp files are
cleaned up on every outcome, including validation failures.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from ragbot.documents import DocumentOrigin
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import (
    ContentAddressedFileStore,
    StagedFile,
    validate_original_filename,
    validate_supported_extension,
)
from ragbot.storage.jobs import IngestionJobRepository
from ragbot.storage.records import DocumentRecord, IngestionJobRecord

__all__ = ["DocumentImportService", "ImportResult"]


@dataclass(frozen=True)
class ImportResult:
    document: DocumentRecord
    job: IngestionJobRecord | None
    created: bool


class DocumentImportService:
    def __init__(
        self, database: Database, file_store: ContentAddressedFileStore
    ) -> None:
        self._database = database
        self._file_store = file_store
        self._documents = DocumentRepository(database)
        self._jobs = IngestionJobRepository(database)

    # -- public entry points -----------------------------------------------------

    def import_path(
        self,
        source_path: Path,
        *,
        original_filename: str | None = None,
        origin: DocumentOrigin | str = DocumentOrigin.UPLOADED,
        collection_id: str = "default",
    ) -> ImportResult:
        """Import a local file (scripts/tests); origin records where it came from."""
        name = validate_original_filename(original_filename or Path(source_path).name)
        validate_supported_extension(name)
        staged = self._file_store.stage_path(Path(source_path), name)
        return self._finish_import(
            staged, original_filename=name, origin=origin, collection_id=collection_id
        )

    def import_stream(
        self,
        stream: BinaryIO,
        *,
        original_filename: str,
        origin: DocumentOrigin | str = DocumentOrigin.UPLOADED,
        collection_id: str = "default",
    ) -> ImportResult:
        """Import an uploaded byte stream (API path), hashing incrementally."""
        name = validate_original_filename(original_filename)
        validate_supported_extension(name)
        staged = self._file_store.stage_stream(stream, name)
        return self._finish_import(
            staged, original_filename=name, origin=origin, collection_id=collection_id
        )

    # -- internals -----------------------------------------------------------------

    def _finish_import(
        self,
        staged: StagedFile,
        *,
        original_filename: str,
        origin: DocumentOrigin | str,
        collection_id: str,
    ) -> ImportResult:
        origin_value = DocumentOrigin(origin)
        existing = self._documents.get_by_content_hash(staged.content_hash)
        if existing is not None:
            self._file_store.discard(staged)
            return ImportResult(
                document=existing,
                job=self._jobs.get_latest_job_for_document(existing.id),
                created=False,
            )
        stored = self._file_store.finalize(staged, original_filename)
        document_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())
        try:
            document, job = self._documents.create_document_and_job(
                document_id=document_id,
                collection_id=collection_id,
                original_filename=original_filename,
                content_hash=stored.content_hash,
                origin=origin_value,
                job_id=job_id,
                job_kind="ingest",
                job_metadata={"stage": "imported"},
                storage_path=stored.relative_path,
            )
        except sqlite3.IntegrityError:
            # Lost a concurrent duplicate race: the winner's row (same
            # content hash) is the canonical document now.
            winner = self._documents.get_by_content_hash(stored.content_hash)
            if winner is None:
                raise
            return ImportResult(
                document=winner,
                job=self._jobs.get_latest_job_for_document(winner.id),
                created=False,
            )
        return ImportResult(document=document, job=job, created=True)
