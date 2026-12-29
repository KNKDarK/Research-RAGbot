"""Bounded durable indexing worker (Phase 3).

Consumes the *same* durable ingest jobs the Phase 2 parsing worker
parked at ``awaiting_indexing`` — claimed transactionally under a
lease, never polled without one, never concurrently for the same
document. Each claimed job walks ``awaiting_indexing -> embedding ->
indexing -> succeeded`` while its document walks to ``ready`` — and
only via :class:`IndexingService`, which verifies Qdrant point counts
before any ``ready`` write.

Availability behaviour (explicit, by design):

* Ollama/Qdrant unreachable *before* a job's first transition: the
  pass defers — the lease is released, job+document stay
  ``awaiting_indexing``, a warning is logged, and the next pass
  retries. Imports/parsing are unaffected; the API keeps working.
* Failures *during* indexing (bad vectors, dimension change, upsert
  or verification failure, configuration mismatch): that job and
  document fail with the actionable message and the worker moves on.
  Retry = reset ``failed -> queued``; re-parsing is idempotent and
  re-indexing converges on the same deterministic points.
* No active index yet: the worker performs safe initial activation
  once (when providers are reachable) instead of failing documents.
* Maintenance mode (rebuild in progress): claims are refused.

Stale leases from a crashed indexing attempt are recovered like
parsing ones (requeue while attempts remain); the parsing worker's
reset then re-parks the document before it is indexed again.
"""

from __future__ import annotations

import logging
import socket
import sqlite3
import threading
import time
import uuid

from ragbot.config import Settings
from ragbot.ingestion.indexing import (
    IndexingError,
    IndexingService,
    IndexUnavailableError,
    LeaseLostError,
)
from ragbot.providers.base import EmbeddingProvider
from ragbot.providers.ollama import OllamaClient
from ragbot.providers.qdrant import QdrantVectorIndex, VectorIndexProvider
from ragbot.runtime.leases import BackgroundGate, LeaseBackgroundGate
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.jobs import IngestionJobRepository
from ragbot.storage.records import IngestionJobRecord
from ragbot.storage.runtime_leases import RuntimeLeaseRepository
from ragbot.storage.states import (
    DocumentStatus,
    IngestionJobStatus,
    InvalidStateTransition,
)

__all__ = ["IndexingWorker", "build_indexing_worker"]

logger = logging.getLogger("ragbot.ingestion.indexing_worker")


class IndexingWorker:
    def __init__(
        self,
        database: Database,
        settings: Settings,
        *,
        embedder: EmbeddingProvider | None = None,
        vector_index: VectorIndexProvider | None = None,
        file_store: ContentAddressedFileStore | None = None,
        worker_id: str | None = None,
        background_gate: BackgroundGate | None = None,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        self._database = database
        self._settings = settings
        self._documents = DocumentRepository(database)
        self._jobs = IngestionJobRepository(database)
        self._embedder = embedder or OllamaClient(
            settings, timeout=settings.embedding_timeout_seconds
        )
        self._vector_index = vector_index or QdrantVectorIndex(
            settings, timeout=settings.qdrant_timeout_seconds
        )
        self._service = IndexingService(
            database,
            settings,
            self._embedder,
            self._vector_index,
            file_store=file_store,
            background_gate=background_gate,
            metrics=metrics,
        )
        self.worker_id = worker_id or (f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}")

    @property
    def service(self) -> IndexingService:
        return self._service

    # -- public loops ---------------------------------------------------------------

    def recover_stale_jobs(self) -> list[IngestionJobRecord]:
        recovered = self._jobs.recover_stale_jobs(
            max_attempts=self._settings.indexing_max_attempts
        )
        for record in recovered:
            logger.warning(
                "recovered stale indexing job %s -> %s (attempts=%s)",
                record.id,
                record.status.value,
                record.attempts,
            )
        return recovered

    def reconcile(self) -> dict[str, object]:
        """Complete any interrupted alias/SQLite activation (idempotent)."""
        result = self._service.reconcile_pending_activation()
        for action in result.get("actions", []):
            logger.warning("index reconciliation: %s", action)
        return result

    def process_one(self) -> bool:
        """Claim and index at most one parked job.

        Returns True when a job was claimed and handled (success,
        failure, or lost lease). Returns False when no indexing
        progress is currently possible (nothing claimable, providers
        unavailable, maintenance mode, or a permanent index problem
        an operator must fix) — the job queue is left untouched in
        the deferral cases.
        """
        self.recover_stale_jobs()
        if self._service.maintenance_enabled():
            logger.debug("indexing paused: maintenance mode (rebuild in progress)")
            return False
        try:
            self._service.ensure_active_index()
        except IndexUnavailableError as exc:
            logger.warning("indexing deferred: %s", exc)
            return False
        except IndexingError as exc:
            logger.error("indexing cannot proceed until this is resolved: %s", exc)
            return False
        except sqlite3.Error as exc:
            # Storage-layer race (e.g. concurrent first activation):
            # never let it kill the loop; the next pass re-checks.
            logger.warning("indexing deferred by a storage race: %s", exc)
            return False
        job = self._jobs.claim_next_indexing_job(
            worker_id=self.worker_id,
            lease_seconds=self._settings.indexing_lease_seconds,
        )
        if job is None:
            return False
        try:
            self._service.index_document(
                job_id=job.id,
                document_id=job.document_id or "",
                worker_id=self.worker_id,
            )
        except LeaseLostError:
            logger.warning(
                "lease lost for job %s during indexing; another worker owns it",
                job.id,
            )
        except IndexUnavailableError as exc:
            # Deferred before any transition: release and stop this pass.
            logger.warning("indexing job %s deferred: %s", job.id, exc)
            self._jobs.release_job(job.id, worker_id=self.worker_id)
            return False
        except Exception as exc:  # isolate: one bad document must not kill the worker
            logger.exception("indexing failed for job %s", job.id)
            self._fail(job, f"{type(exc).__name__}: {exc}")
        return True

    def run_until_idle(self, *, max_jobs: int | None = None) -> int:
        """Index jobs until none are claimable/progressable (bounded)."""
        processed = 0
        while max_jobs is None or processed < max_jobs:
            if not self.process_one():
                break
            processed += 1
        return processed

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        """Poll/index loop; used standalone or alongside the parsing loop."""
        logger.info("indexing worker %s starting", self.worker_id)
        self.reconcile()
        while stop_event is None or not stop_event.is_set():
            if self.process_one():
                continue
            if stop_event is not None:
                stop_event.wait(self._settings.indexing_poll_interval_seconds)
            else:
                time.sleep(self._settings.indexing_poll_interval_seconds)
        logger.info("indexing worker %s stopped", self.worker_id)

    # -- internals ---------------------------------------------------------------------

    def _fail(self, job: IngestionJobRecord, message: str) -> None:
        """Best-effort validated failure of job (and its document)."""
        text = message.strip()[:1000] or "indexing failed"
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


def build_indexing_worker(settings: Settings) -> IndexingWorker:
    """Composition helper for the standalone worker process."""
    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    metrics = RuntimeMetrics()
    gate = LeaseBackgroundGate(RuntimeLeaseRepository(database), metrics)
    return IndexingWorker(database, settings, background_gate=gate, metrics=metrics)
