"""Import service + durable worker tests (temp DBs/files, no externals)."""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.parser import (
    ParsedBlock,
    ParserError,
    TextDocumentParser,
)
from ragbot.ingestion.worker import IngestionWorker
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.jobs import IngestionJobRepository
from ragbot.storage.states import DocumentStatus, IngestionJobStatus


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "appdata")})


@pytest.fixture()
def database(settings: Settings) -> Database:
    db = Database(settings.resolved_database_path)
    db.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    return db


@pytest.fixture()
def service(database: Database, settings: Settings) -> DocumentImportService:
    return DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    )


def _write(tmp_path: Path, name: str, content: bytes) -> Path:
    incoming = tmp_path / "incoming"
    incoming.mkdir(exist_ok=True)
    path = incoming / name
    path.write_bytes(content)
    return path


def _worker(
    database: Database, settings: Settings, **kwargs: object
) -> IngestionWorker:
    return IngestionWorker(database, settings, **kwargs)  # type: ignore[arg-type]


def test_import_creates_queued_document_and_job_with_cas_file(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
    settings: Settings,
) -> None:
    source = _write(tmp_path, "paper.txt", b"# Title\nbody text\n")
    result = service.import_path(source, origin=DocumentOrigin.PRELOADED)
    assert result.created is True
    assert result.document.status is DocumentStatus.QUEUED
    assert result.job is not None and result.job.status is IngestionJobStatus.QUEUED
    digest = hashlib.sha256(b"# Title\nbody text\n").hexdigest()
    assert result.document.content_hash == digest
    assert result.document.storage_path == f"{digest[:2]}/{digest[2:4]}/{digest}.txt"
    stored = settings.resolved_files_dir / result.document.storage_path
    assert stored.read_bytes() == b"# Title\nbody text\n"
    assert list(settings.resolved_files_dir.rglob("*.part")) == []
    assert DocumentRepository(database).content_counts(result.document.id) == (0, 0)


def test_duplicate_import_is_idempotent_by_content_hash(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
) -> None:
    first = service.import_path(_write(tmp_path, "one.txt", b"duplicate me"))
    again = service.import_path(_write(tmp_path, "two.txt", b"duplicate me"))
    assert again.created is False
    assert again.document.id == first.document.id
    assert again.job is not None and first.job is not None
    assert again.job.id == first.job.id
    documents = DocumentRepository(database)
    jobs = IngestionJobRepository(database)
    assert len(documents.list_documents()) == 1
    assert len(jobs.list_jobs(document_id=first.document.id)) == 1


def test_import_stream_duplicate_and_unsafe_names(
    tmp_path: Path, service: DocumentImportService, database: Database
) -> None:
    result = service.import_stream(
        io.BytesIO(b"streamed"), original_filename="s.txt", origin="uploaded"
    )
    assert result.created is True
    duplicate = service.import_stream(
        io.BytesIO(b"streamed"), original_filename="other.txt", origin="uploaded"
    )
    assert duplicate.created is False
    assert duplicate.document.id == result.document.id
    with pytest.raises(ValueError):
        service.import_stream(
            io.BytesIO(b"x"), original_filename="../evil.txt", origin="uploaded"
        )
    with pytest.raises(ValueError, match="unsupported"):
        service.import_stream(
            io.BytesIO(b"x"), original_filename="evil.exe", origin="uploaded"
        )
    assert len(DocumentRepository(database).list_documents()) == 1


def test_worker_moves_markdown_to_awaiting_indexing_not_ready(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
    settings: Settings,
) -> None:
    content = (
        b"# Introduction\n"
        + b"alpha beta gamma " * 30
        + b"\n## Methods\n"
        + b"delta " * 30
    )
    imported = service.import_path(_write(tmp_path, "paper.md", content))
    worker = _worker(database, settings)
    assert worker.run_until_idle() == 1

    documents = DocumentRepository(database)
    jobs = IngestionJobRepository(database)
    document = documents.get_document(imported.document.id)
    job = jobs.get_job(imported.job.id)  # type: ignore[union-attr]
    assert document is not None and job is not None
    assert document.status is DocumentStatus.AWAITING_INDEXING
    assert document.status is not DocumentStatus.READY
    assert job.status is IngestionJobStatus.AWAITING_INDEXING
    assert job.leased_by is None and job.lease_expires_at is None
    parents, chunks = documents.content_counts(document.id)
    assert parents >= 2 and chunks >= 2
    chunk_records = documents.list_chunks(document.id)
    assert {c.section_title for c in chunk_records} <= {"Introduction", "Methods"}
    assert all(c.embedding_model is None for c in chunk_records)
    parent_ids = {p.id for p in documents.list_parent_sections(document.id)}
    assert {c.parent_id for c in chunk_records} <= parent_ids


def test_worker_processes_multipage_pdf_with_page_counts(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
    settings: Settings,
) -> None:
    import pymupdf

    pdf_path = tmp_path / "incoming" / "multi.pdf"
    pdf_path.parent.mkdir(exist_ok=True)
    doc = pymupdf.open()
    for marker in ("First page Alpha", "Second page Beta", "Third page Gamma"):
        page = doc.new_page()
        page.insert_text((72, 72), marker)
    doc.save(pdf_path)
    doc.close()

    imported = service.import_path(pdf_path)
    assert _worker(database, settings).run_until_idle() == 1
    documents = DocumentRepository(database)
    record = documents.get_document(imported.document.id)
    assert record is not None
    assert record.status is DocumentStatus.AWAITING_INDEXING
    assert record.page_count == 3
    assert record.parser_version == "pymupdf-v1"
    assert {c.page_start for c in documents.list_chunks(record.id)} == {1, 2, 3}


def test_worker_fails_empty_and_malformed_documents_without_ready(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
    settings: Settings,
) -> None:
    empty = service.import_path(_write(tmp_path, "empty.txt", b"\n\n"))
    broken = service.import_path(_write(tmp_path, "broken.pdf", b"not a pdf"))
    assert _worker(database, settings).run_until_idle() == 2

    documents = DocumentRepository(database)
    jobs = IngestionJobRepository(database)
    for imported, fragment in ((empty, "no text"), (broken, "could not open PDF")):
        document = documents.get_document(imported.document.id)
        job = jobs.get_job(imported.job.id)  # type: ignore[union-attr]
        assert document is not None and job is not None
        assert document.status is DocumentStatus.FAILED
        assert document.status is not DocumentStatus.READY
        assert job.status is IngestionJobStatus.FAILED
        assert job.error_message is not None and fragment in job.error_message
        assert documents.content_counts(document.id) == (0, 0)


def test_worker_isolates_failures_and_continues(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
    settings: Settings,
) -> None:
    service.import_path(_write(tmp_path, "bad.pdf", b"junk"))
    good = service.import_path(_write(tmp_path, "good.txt", b"good content here"))
    assert _worker(database, settings).run_until_idle() == 2
    documents = DocumentRepository(database)
    good_record = documents.get_document(good.document.id)
    assert good_record is not None
    assert good_record.status is DocumentStatus.AWAITING_INDEXING


class _FlakyTextParser:
    """Fails its first parse, then delegates to the real TXT parser."""

    name = "txt"
    version = "txt-v1"
    extensions = frozenset({".txt"})

    def __init__(self) -> None:
        self._delegate = TextDocumentParser()
        self.calls = 0

    def parse(self, path: Path) -> list[ParsedBlock]:
        self.calls += 1
        if self.calls == 1:
            raise ParserError("simulated first-attempt parser failure")
        return self._delegate.parse(path)


def test_worker_retry_is_idempotent_and_resets_failed_document(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
    settings: Settings,
) -> None:
    flaky = _FlakyTextParser()
    worker = _worker(database, settings, parsers={".txt": flaky})
    imported = service.import_path(_write(tmp_path, "retry.txt", b"retry body " * 20))
    documents = DocumentRepository(database)
    jobs = IngestionJobRepository(database)

    assert worker.run_until_idle() == 1
    failed_doc = documents.get_document(imported.document.id)
    assert failed_doc is not None
    assert failed_doc.status is DocumentStatus.FAILED

    # Operator retry requeues the JOB only; the worker resets the document.
    jobs.transition_job(imported.job.id, IngestionJobStatus.QUEUED)  # type: ignore[union-attr]
    assert worker.run_until_idle() == 1
    done = documents.get_document(imported.document.id)
    assert done is not None and done.status is DocumentStatus.AWAITING_INDEXING
    first_chunks = [(c.id, c.text, c.parent_id) for c in documents.list_chunks(done.id)]
    assert first_chunks

    # Forced reprocess (both sides failed→queued) converges to identical rows.
    documents.transition_status(done.id, DocumentStatus.FAILED, error_message="rerun")
    documents.transition_status(done.id, DocumentStatus.QUEUED)
    jobs.transition_job(
        imported.job.id, IngestionJobStatus.FAILED, error_message="rerun"
    )  # type: ignore[union-attr]
    jobs.transition_job(imported.job.id, IngestionJobStatus.QUEUED)  # type: ignore[union-attr]
    assert worker.run_until_idle() == 1
    again = documents.get_document(imported.document.id)
    assert again is not None and again.status is DocumentStatus.AWAITING_INDEXING
    assert [
        (c.id, c.text, c.parent_id) for c in documents.list_chunks(again.id)
    ] == first_chunks


def test_job_lease_is_exclusive_and_heartbeat_owner_only(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
) -> None:
    imported = service.import_path(_write(tmp_path, "leased.txt", b"leased body"))
    jobs = IngestionJobRepository(database)
    claimed = jobs.claim_next_job(worker_id="worker-a", lease_seconds=600)
    assert claimed is not None and claimed.id == imported.job.id  # type: ignore[union-attr]
    assert jobs.claim_next_job(worker_id="worker-b", lease_seconds=600) is None
    assert (
        jobs.heartbeat_job(claimed.id, worker_id="worker-b", lease_seconds=600) is False
    )
    assert (
        jobs.heartbeat_job(claimed.id, worker_id="worker-a", lease_seconds=600) is True
    )
    assert jobs.release_job(claimed.id, worker_id="worker-b") is False
    assert jobs.release_job(claimed.id, worker_id="worker-a") is True
    reclaimed = jobs.claim_next_job(worker_id="worker-b", lease_seconds=600)
    assert reclaimed is not None and reclaimed.leased_by == "worker-b"


def test_stale_lease_recovery_requeues_then_worker_completes(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
    settings: Settings,
) -> None:
    imported = service.import_path(_write(tmp_path, "crash.txt", b"crash body text"))
    jobs = IngestionJobRepository(database)
    past = datetime.now(UTC) - timedelta(hours=2)
    claimed = jobs.claim_next_job(
        worker_id="crashed-worker", lease_seconds=60, now=past
    )
    assert claimed is not None  # lease already expired relative to real 'now'

    worker = _worker(database, settings)
    assert worker.run_until_idle() == 1

    documents = DocumentRepository(database)
    document = documents.get_document(imported.document.id)
    job = jobs.get_job(imported.job.id)  # type: ignore[union-attr]
    assert document is not None and job is not None
    assert document.status is DocumentStatus.AWAITING_INDEXING
    assert job.attempts == 1
    assert "crashed-worker" in str(job.metadata.get("last_recovery_error", ""))
    assert job.leased_by is None


def test_stale_lease_exhaustion_leaves_job_failed_not_ready(
    tmp_path: Path,
    service: DocumentImportService,
    database: Database,
    settings: Settings,
) -> None:
    imported = service.import_path(_write(tmp_path, "doomed.txt", b"doomed body"))
    jobs = IngestionJobRepository(database)
    past = datetime.now(UTC) - timedelta(hours=2)
    claimed = jobs.claim_next_job(
        worker_id="crashed-worker", lease_seconds=60, now=past
    )
    assert claimed is not None
    with database.connection() as conn:
        conn.execute(
            "UPDATE ingestion_jobs SET attempts = 2 WHERE id = ?", (claimed.id,)
        )

    worker = _worker(database, settings)
    recovered = worker.recover_stale_jobs()
    assert len(recovered) == 1
    assert recovered[0].status is IngestionJobStatus.FAILED
    assert recovered[0].attempts == 3
    assert worker.run_until_idle() == 0  # nothing claimable left

    documents = DocumentRepository(database)
    document = documents.get_document(imported.document.id)
    assert document is not None
    assert document.status is DocumentStatus.QUEUED  # never falsely ready
    assert documents.content_counts(document.id) == (0, 0)
