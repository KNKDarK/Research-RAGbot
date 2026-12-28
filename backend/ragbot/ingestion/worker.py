"""Bounded durable ingestion worker (parsing/chunking stages).

The worker is a separate process from FastAPI: work exists only as
SQLite job rows (never an in-memory queue), claimed transactionally
under a lease with heartbeats. Each job walks
``queued → parsing → chunking → awaiting_indexing`` for both the job
and its document, where it parks (lease released) until the Phase 3
indexing worker (:mod:`ragbot.ingestion.indexing_worker`) claims the
same job and walks it to ``succeeded``/``ready``. This worker never
reports a document ready or searchable.

Failure handling: parser/chunking/file errors fail only that
job+document (validated transitions with the real error message) and
the worker continues with the next job. Stale leases from a crashed
worker are recovered at startup and on every pass
(:meth:`IngestionJobRepository.recover_stale_jobs`): requeued while
attempts remain, left ``failed`` once exhausted. A job requeued after
a crash during *indexing* lands back here; its document is reset
(``embedding``/``indexing`` → ``failed``(reason) → ``queued``) and
re-parsed — chunk replacement is idempotent, so the retry converges.
Chunk IDs are deterministic per document ordinal.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
import uuid

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.chunking import CHUNKER_VERSION, chunk_blocks
from ragbot.ingestion.indexing import LeaseLostError
from ragbot.ingestion.parser import (
    DocumentParser,
    parse_document_file,
)
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.jobs import IngestionJobRepository
from ragbot.storage.records import DocumentRecord, IngestionJobRecord
from ragbot.storage.states import (
    DocumentStatus,
    IngestionJobStatus,
    InvalidStateTransition,
)

__all__ = ["IngestionWorker", "LeaseLostError", "ProcessingError"]

logger = logging.getLogger("ragbot.ingestion.worker")


class ProcessingError(RuntimeError):
    """The job cannot be processed in this phase (fails job+document)."""


class IngestionWorker:
    def __init__(
        self,
        database: Database,
        settings: Settings,
        *,
        file_store: ContentAddressedFileStore | None = None,
        parsers: dict[str, DocumentParser] | None = None,
        worker_id: str | None = None,
    ) -> None:
        self._database = database
        self._settings = settings
        self._documents = DocumentRepository(database)
        self._jobs = IngestionJobRepository(database)
        self._file_store = file_store or ContentAddressedFileStore(
            settings.resolved_files_dir
        )
        self._parsers = parsers
        self.worker_id = worker_id or (f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}")

    @property
    def database(self) -> Database:
        """The database this worker was composed with (shared composition)."""
        return self._database

    # -- public loops ------------------------------------------------------------

    def recover_stale_jobs(self) -> list[IngestionJobRecord]:
        recovered = self._jobs.recover_stale_jobs(
            max_attempts=self._settings.ingestion_max_attempts
        )
        for record in recovered:
            logger.warning(
                "recovered stale job %s -> %s (attempts=%s)",
                record.id,
                record.status.value,
                record.attempts,
            )
        return recovered

    def process_one(self) -> bool:
        """Claim and process at most one job. False when no work is claimable."""
        self.recover_stale_jobs()
        job = self._jobs.claim_next_job(
            worker_id=self.worker_id,
            lease_seconds=self._settings.ingestion_lease_seconds,
        )
        if job is None:
            return False
        try:
            self._process_claimed(job)
        except LeaseLostError:
            logger.warning("lease lost for job %s; another worker owns it now", job.id)
        except Exception as exc:  # isolate: one bad document must not kill the worker
            logger.exception("ingestion failed for job %s", job.id)
            self._fail(job, f"{type(exc).__name__}: {exc}")
        return True

    def run_until_idle(self, *, max_jobs: int | None = None) -> int:
        """Process jobs until none are claimable (bounded; used by tests/CLI --once)."""
        processed = 0
        while max_jobs is None or processed < max_jobs:
            if not self.process_one():
                break
            processed += 1
        return processed

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        """Poll/process loop for the standalone worker process."""
        logger.info("ingestion worker %s starting", self.worker_id)
        while stop_event is None or not stop_event.is_set():
            if self.process_one():
                continue
            if stop_event is not None:
                stop_event.wait(self._settings.ingestion_poll_interval_seconds)
            else:
                time.sleep(self._settings.ingestion_poll_interval_seconds)
        logger.info("ingestion worker %s stopped", self.worker_id)

    # -- internals -----------------------------------------------------------------

    def _process_claimed(self, job: IngestionJobRecord) -> None:
        if job.kind != "ingest":
            raise ProcessingError(
                f"job kind {job.kind!r} is not supported by the parsing "
                "worker; it only processes 'ingest' jobs "
                "(parsing/chunking, then the indexing worker resumes)"
            )
        if job.document_id is None:
            raise ProcessingError("ingest job has no document_id")
        document = self._documents.get_document(job.document_id)
        if document is None:
            raise ProcessingError(
                f"document {job.document_id!r} referenced by job {job.id!r} "
                "does not exist"
            )
        if document.storage_path is None:
            raise ProcessingError(
                f"document {document.id!r} has no stored original file "
                "(storage_path is null); re-import the file"
            )
        source_path = self._file_store.path_for(document.storage_path)
        if not source_path.is_file():
            raise ProcessingError(
                f"stored original file for document {document.id!r} is "
                f"missing at {document.storage_path!r}; re-import the file"
            )

        document = self._reset_document_for_attempt(document)
        self._require_lease(job.id)
        self._advance(job, document, IngestionJobStatus.PARSING, DocumentStatus.PARSING)

        blocks, parser_version = parse_document_file(
            source_path, registry=self._parsers
        )
        self._require_lease(job.id)
        self._advance(
            job, document, IngestionJobStatus.CHUNKING, DocumentStatus.CHUNKING
        )

        parents, chunks = chunk_blocks(
            blocks,
            document_id=document.id,
            collection_id=document.collection_id,
            original_filename=document.original_filename,
            content_hash=document.content_hash,
            origin=DocumentOrigin(document.origin),
            settings=self._settings,
            parser_version=parser_version,
        )
        self._require_lease(job.id)
        page_count = max(
            (block.page_end for block in blocks if block.page_end is not None),
            default=None,
        )
        parent_count, chunk_count = self._documents.replace_document_content(
            document.id,
            parents=parents,
            chunks=chunks,
            chunker_version=CHUNKER_VERSION,
            parser_version=parser_version,
            page_count=page_count,
        )
        self._require_lease(job.id)
        self._advance(
            job,
            document,
            IngestionJobStatus.AWAITING_INDEXING,
            DocumentStatus.AWAITING_INDEXING,
        )
        logger.info(
            "job %s complete: document %s awaiting indexing "
            "(parents=%s chunks=%s parser=%s)",
            job.id,
            document.id,
            parent_count,
            chunk_count,
            parser_version,
        )

    def _advance(
        self,
        job: IngestionJobRecord,
        document: DocumentRecord,
        job_target: IngestionJobStatus,
        document_target: DocumentStatus,
    ) -> None:
        self._documents.transition_status(document.id, document_target)
        self._jobs.transition_job(job.id, job_target)

    def _reset_document_for_attempt(self, document: DocumentRecord) -> DocumentRecord:
        """Bring a document back to ``queued`` for a (re)attempt.

        ``failed`` retries via the state machine; a document left
        mid-pipeline by a crashed attempt (``parsing``/``chunking``,
        or ``embedding``/``indexing`` when an interrupted indexing job
        was requeued by stale-lease recovery, or parked at
        ``awaiting_indexing`` with a requeued job) is first failed
        (with that reason recorded) and then requeued. Re-parsing is
        idempotent (replace-in-one-transaction), so the retry — and
        the subsequent re-indexing — converge on identical chunks.
        A ``ready`` document is never reset by this worker.
        """
        status = DocumentStatus(document.status)
        if status is DocumentStatus.QUEUED:
            return document
        if status in (
            DocumentStatus.FAILED,
            DocumentStatus.PARSING,
            DocumentStatus.CHUNKING,
            DocumentStatus.AWAITING_INDEXING,
            DocumentStatus.EMBEDDING,
            DocumentStatus.INDEXING,
        ):
            if status is not DocumentStatus.FAILED:
                self._documents.transition_status(
                    document.id,
                    DocumentStatus.FAILED,
                    error_message="previous ingestion attempt was interrupted",
                )
            return self._documents.transition_status(document.id, DocumentStatus.QUEUED)
        raise ProcessingError(
            f"document {document.id!r} is {status.value!r}; a queued ingest "
            "job cannot (re)process it (ready documents are re-ingested "
            "only via an explicit reindex)"
        )

    def _require_lease(self, job_id: str) -> None:
        renewed = self._jobs.heartbeat_job(
            job_id,
            worker_id=self.worker_id,
            lease_seconds=self._settings.ingestion_lease_seconds,
        )
        if not renewed:
            raise LeaseLostError(
                f"worker {self.worker_id!r} no longer owns job {job_id!r}"
            )

    def _fail(self, job: IngestionJobRecord, message: str) -> None:
        """Best-effort validated failure of job (and its document)."""
        text = message.strip()[:1000] or "ingestion failed"
        try:
            current = self._jobs.get_job(job.id)
            if current is not None and current.status not in (
                IngestionJobStatus.SUCCEEDED,
                IngestionJobStatus.FAILED,
                IngestionJobStatus.CANCELLED,
            ):
                self._jobs.transition_job(
                    job.id, IngestionJobStatus.FAILED, error_message=text
                )
        except (InvalidStateTransition, LookupError, ValueError) as exc:
            logger.warning("could not fail job %s cleanly: %s", job.id, exc)
        if job.document_id is not None:
            try:
                document = self._documents.get_document(job.document_id)
                if document is not None and DocumentStatus(document.status) not in (
                    DocumentStatus.READY,
                    DocumentStatus.FAILED,
                ):
                    self._documents.transition_status(
                        document.id,
                        DocumentStatus.FAILED,
                        error_message=text,
                    )
            except (InvalidStateTransition, LookupError, ValueError) as exc:
                logger.warning(
                    "could not fail document %s cleanly: %s", job.document_id, exc
                )


def build_worker(settings: Settings) -> IngestionWorker:
    """Composition helper for the standalone worker process."""
    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    return IngestionWorker(database, settings)
