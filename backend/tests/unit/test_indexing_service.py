"""IndexingService + IndexingWorker tests (fake providers, temp DBs)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.chunking import CHUNKER_VERSION
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing import (
    IndexingError,
    IndexingService,
    IndexMismatchError,
    IndexUnavailableError,
    build_components,
    build_point_payload,
    collection_name_for,
    index_version_for,
    point_id_for,
)
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.providers.qdrant import QdrantError
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.jobs import IngestionJobRepository
from ragbot.storage.states import DocumentStatus, IngestionJobStatus
from tests.unit.fakes import FakeEmbedder, FakeVectorIndex


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_EMBED_MODEL": "fake-embed",
        }
    )


@pytest.fixture()
def database(settings: Settings) -> Database:
    db = Database(settings.resolved_database_path)
    db.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    return db


@pytest.fixture()
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimension=4)


@pytest.fixture()
def vector_index() -> FakeVectorIndex:
    return FakeVectorIndex()


@pytest.fixture()
def service(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> IndexingService:
    return IndexingService(database, settings, embedder, vector_index)


def _write(tmp_path: Path, name: str, content: bytes) -> Path:
    incoming = tmp_path / "incoming"
    incoming.mkdir(exist_ok=True)
    path = incoming / name
    path.write_bytes(content)
    return path


def _parked(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    content: bytes = b"# Intro\n" + b"alpha beta gamma " * 40,
    name: str = "paper.txt",
) -> tuple[str, str]:
    """Import + parse one document; return (document_id, job_id)."""
    importer = DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    )
    result = importer.import_path(
        _write(tmp_path, name, content), origin=DocumentOrigin.UPLOADED
    )
    assert IngestionWorker(database, settings).run_until_idle() == 1
    document = DocumentRepository(database).get_document(result.document.id)
    assert document is not None
    assert document.status is DocumentStatus.AWAITING_INDEXING
    assert result.job is not None
    return result.document.id, result.job.id


def _index_worker(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> IndexingWorker:
    return IndexingWorker(
        database, settings, embedder=embedder, vector_index=vector_index
    )


def _worker_for(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> tuple[IngestionWorker, IndexingWorker]:
    return (
        IngestionWorker(database, settings),
        _index_worker(database, settings, embedder, vector_index),
    )


def _retry_failed(database: Database, document_id: str, job_id: str) -> None:
    """Operator retry: failed -> queued on both sides (existing policy)."""
    DocumentRepository(database).transition_status(document_id, DocumentStatus.QUEUED)
    IngestionJobRepository(database).transition_job(job_id, IngestionJobStatus.QUEUED)


# -- fingerprint / points -------------------------------------------------------


def test_fingerprint_stability_and_sensitivity(settings: Settings) -> None:
    base = build_components(settings, dimension=4)
    assert index_version_for(base) == index_version_for(
        build_components(settings, dimension=4)
    )
    assert index_version_for(base) != index_version_for(
        build_components(settings, dimension=8)
    )
    other_model = Settings.from_env(
        {"RAG_EMBED_MODEL": "other-model", "RAG_APP_DATA_DIR": "/tmp/x"}
    )
    assert index_version_for(base) != index_version_for(
        build_components(other_model, dimension=4)
    )
    other_chunks = Settings.from_env(
        {"RAG_CHILD_CHUNK_SIZE": "200", "RAG_APP_DATA_DIR": "/tmp/x"}
    )
    assert index_version_for(base) != index_version_for(
        build_components(other_chunks, dimension=4)
    )
    # Components are explicit about the tokenizer approximation.
    assert base.tokenizer == "word-token-v1"
    assert base.chunker_version == CHUNKER_VERSION
    assert "txt-v1" in base.parser_versions
    assert collection_name_for(index_version_for(base)).startswith("ragbot-idx-")


def test_point_ids_are_deterministic_valid_uuids() -> None:
    first = point_id_for("chunk-1", "idx-abc")
    assert first == point_id_for("chunk-1", "idx-abc")
    assert first != point_id_for("chunk-1", "idx-xyz")
    uuid.UUID(first)  # must parse (Qdrant accepts UUID point ids)


def test_payload_contains_metadata_only_never_text(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    service: IndexingService,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    document_id, _job_id = _parked(tmp_path, database, settings)
    documents = DocumentRepository(database)
    chunk = documents.list_chunks(document_id)[0]
    payload = build_point_payload(
        chunk, embedding_model="fake-embed", index_version="idx-test"
    )
    assert set(payload) == {
        "chunk_id",
        "document_id",
        "collection_id",
        "origin",
        "embedding_model",
        "index_version",
        "parent_id",
    } | ({"page_start", "page_end"} if chunk.page_start is not None else set())
    assert "text" not in payload
    assert chunk.text not in payload.values()


# -- happy path --------------------------------------------------------------------


def test_document_becomes_ready_only_after_verified_indexing(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    document_id, job_id = _parked(tmp_path, database, settings)
    _parse_worker, index_worker = _worker_for(
        database, settings, embedder, vector_index
    )
    assert index_worker.run_until_idle() == 1

    documents = DocumentRepository(database)
    jobs = IngestionJobRepository(database)
    document = documents.get_document(document_id)
    job = jobs.get_job(job_id)
    assert document is not None and job is not None
    assert document.status is DocumentStatus.READY
    assert job.status is IngestionJobStatus.SUCCEEDED
    assert job.leased_by is None

    active = IndexManifestRepository(database).get_active()
    assert active is not None
    assert document.embedding_model == active.embedding_model == "fake-embed"
    assert document.index_version == active.index_version
    assert active.collection_name == collection_name_for(active.index_version)
    assert active.vector_dimension == 4
    assert vector_index.alias_target(settings.qdrant_collection_alias) == (
        active.collection_name
    )
    assert set(active.metadata["components"]["parser_versions"]) >= {"txt-v1"}

    chunks = documents.list_chunks(document_id)
    assert all(c.embedding_model == "fake-embed" for c in chunks)
    assert all(c.index_version == active.index_version for c in chunks)
    points = vector_index.points_in(active.collection_name)
    assert len(points) == len(chunks)
    assert {p.payload["chunk_id"] for p in points.values()} == {c.id for c in chunks}
    assert all(
        p.payload["index_version"] == active.index_version for p in points.values()
    )
    assert all("text" not in p.payload for p in points.values())
    assert all(len(p.vector) == 4 for p in points.values())
    # Payload indexes were created for filtering.
    info = vector_index.collection_info(active.collection_name)
    assert info is not None
    assert "document_id" in info.payload_indexed_fields


def test_initial_activation_is_idempotent(
    database: Database,
    settings: Settings,
    service: IndexingService,
    vector_index: FakeVectorIndex,
) -> None:
    first = service.ensure_active_index()
    second = service.ensure_active_index()
    assert first.id == second.id
    assert len(vector_index.collections) == 1
    assert vector_index.alias_target(settings.qdrant_collection_alias) == (
        first.collection_name
    )


# -- failure modes: never ready -----------------------------------------------------


def test_embedding_failure_mid_batches_fails_without_ready_then_retry_converges(
    tmp_path: Path,
    database: Database,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    # Batch size 1 so the failure lands mid-operation, after batch one.
    settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_EMBEDDING_BATCH_SIZE": "1",
        }
    )
    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    content = b" ".join(f"w{i}".encode() for i in range(1200))  # many chunks
    document_id, job_id = _parked(tmp_path, database, settings, content=content)
    documents = DocumentRepository(database)
    chunk_count = documents.content_counts(document_id)[1]
    assert chunk_count > 2

    # Probe (activation) is call 1, first chunk call 2; fail call 3.
    embedder.fail_on_calls[3] = embedder.unavailable()
    parse_worker, index_worker = _worker_for(database, settings, embedder, vector_index)
    assert index_worker.run_until_idle() == 1
    document = documents.get_document(document_id)
    job = IngestionJobRepository(database).get_job(job_id)
    assert document is not None and job is not None
    assert document.status is DocumentStatus.FAILED
    assert job.status is IngestionJobStatus.FAILED
    assert "embedding failed" in (job.error_message or "")
    active = IndexManifestRepository(database).get_active()
    assert active is not None
    assert vector_index.points_in(active.collection_name) == {}

    # Retry with a healthy embedder: re-parse (idempotent) + re-index.
    embedder.fail_on_calls.clear()
    _retry_failed(database, document_id, job_id)
    assert parse_worker.run_until_idle() == 1
    assert index_worker.run_until_idle() == 1
    document = documents.get_document(document_id)
    assert document is not None and document.status is DocumentStatus.READY
    assert len(vector_index.points_in(active.collection_name)) == chunk_count


def test_partial_upsert_failure_then_retry_without_duplicates(
    tmp_path: Path,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    # Upsert batch size 1 so the failure lands after a partial write.
    settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_QDRANT_UPSERT_BATCH_SIZE": "1",
        }
    )
    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    content = b" ".join(f"tok{i}".encode() for i in range(900))
    document_id, job_id = _parked(tmp_path, database, settings, content=content)
    documents = DocumentRepository(database)
    chunk_count = documents.content_counts(document_id)[1]
    assert chunk_count > 1

    vector_index.fail_upsert_calls[2] = QdrantError("boom", status=500)
    parse_worker, index_worker = _worker_for(database, settings, embedder, vector_index)
    assert index_worker.run_until_idle() == 1
    document = documents.get_document(document_id)
    assert document is not None and document.status is DocumentStatus.FAILED

    vector_index.fail_upsert_calls.clear()
    _retry_failed(database, document_id, job_id)
    assert parse_worker.run_until_idle() == 1
    assert index_worker.run_until_idle() == 1
    document = documents.get_document(document_id)
    assert document is not None and document.status is DocumentStatus.READY
    active = IndexManifestRepository(database).get_active()
    assert active is not None
    # Retries reuse deterministic ids: exactly one point per chunk.
    assert len(vector_index.points_in(active.collection_name)) == chunk_count


def test_verification_count_mismatch_never_ready(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    document_id, job_id = _parked(tmp_path, database, settings)
    vector_index.drop_upserts = True  # writes vanish; count must catch it
    index_worker = _index_worker(database, settings, embedder, vector_index)
    assert index_worker.run_until_idle() == 1
    document = DocumentRepository(database).get_document(document_id)
    job = IngestionJobRepository(database).get_job(job_id)
    assert document is not None and job is not None
    assert document.status is DocumentStatus.FAILED
    assert "verification failed" in (job.error_message or "")


def test_dimension_change_aborts_before_upsert(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    service: IndexingService,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    service.ensure_active_index()  # probe fixes dimension=4 in the manifest
    document_id, job_id = _parked(tmp_path, database, settings)
    embedder.dimension = 8  # model swapped behind the same tag
    index_worker = _index_worker(database, settings, embedder, vector_index)
    assert index_worker.run_until_idle() == 1
    document = DocumentRepository(database).get_document(document_id)
    job = IngestionJobRepository(database).get_job(job_id)
    assert document is not None and job is not None
    assert document.status is DocumentStatus.FAILED
    assert "dimensions" in (job.error_message or "")
    active = IndexManifestRepository(database).get_active()
    assert active is not None
    assert vector_index.points_in(active.collection_name) == {}


def test_non_finite_vectors_abort_indexing(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    embedder.nan_marker = "alpha"
    document_id, _job_id = _parked(tmp_path, database, settings)
    index_worker = _index_worker(database, settings, embedder, vector_index)
    assert index_worker.run_until_idle() == 1
    document = DocumentRepository(database).get_document(document_id)
    assert document is not None and document.status is DocumentStatus.FAILED


def test_sqlite_failure_after_qdrant_success_recovers_on_retry(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qdrant has the points; SQLite 'ready' write fails once. Retry converges."""
    document_id, job_id = _parked(tmp_path, database, settings)
    documents = DocumentRepository(database)
    chunk_count = documents.content_counts(document_id)[1]
    real_complete = DocumentRepository.complete_indexing
    attempts = {"n": 0}

    def flaky_complete(self, doc_id, *, embedding_model, index_version):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("simulated SQLite failure after Qdrant success")
        return real_complete(
            self, doc_id, embedding_model=embedding_model, index_version=index_version
        )

    monkeypatch.setattr(DocumentRepository, "complete_indexing", flaky_complete)

    parse_worker, index_worker = _worker_for(database, settings, embedder, vector_index)
    assert index_worker.run_until_idle() == 1
    document = documents.get_document(document_id)
    assert document is not None and document.status is DocumentStatus.FAILED
    active = IndexManifestRepository(database).get_active()
    assert active is not None
    # Orphaned-but-safe: points exist, nothing claims readiness from them.
    assert len(vector_index.points_in(active.collection_name)) == chunk_count

    _retry_failed(database, document_id, job_id)
    assert parse_worker.run_until_idle() == 1
    assert index_worker.run_until_idle() == 1
    document = documents.get_document(document_id)
    assert document is not None and document.status is DocumentStatus.READY
    assert len(vector_index.points_in(active.collection_name)) == chunk_count


# -- config mismatch / availability ---------------------------------------------------


def test_config_mismatch_fails_with_rebuild_required_and_writes_nothing(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    # Activate under model A.
    IndexingService(database, settings, embedder, vector_index).ensure_active_index()
    active_before = IndexManifestRepository(database).get_active()
    assert active_before is not None

    # Operator changes the configured embedding model.
    changed = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(settings.app_data_dir),
            "RAG_EMBED_MODEL": "some-other-model",
        }
    )
    document_id, _job_id = _parked(tmp_path, database, changed)
    other_embedder = FakeEmbedder(dimension=4, model="some-other-model")
    worker = _index_worker(database, changed, other_embedder, vector_index)
    # ensure_active_index must refuse before claiming; nothing is touched.
    assert worker.run_until_idle() == 0
    document = DocumentRepository(database).get_document(document_id)
    assert document is not None and document.status is DocumentStatus.AWAITING_INDEXING
    assert vector_index.points_in(active_before.collection_name) == {}
    with pytest.raises(IndexMismatchError, match="conflicts with the active index"):
        IndexingService(
            database, changed, other_embedder, vector_index
        ).ensure_active_index()


def test_unavailable_providers_defer_without_touching_states(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    document_id, job_id = _parked(tmp_path, database, settings)
    embedder.available = False
    worker = _index_worker(database, settings, embedder, vector_index)
    with pytest.raises(IndexUnavailableError):
        worker.service.ensure_active_index()
    assert worker.run_until_idle() == 0
    documents = DocumentRepository(database)
    jobs = IngestionJobRepository(database)
    document = documents.get_document(document_id)
    job = jobs.get_job(job_id)
    assert document is not None and job is not None
    assert document.status is DocumentStatus.AWAITING_INDEXING
    assert job.status is IngestionJobStatus.AWAITING_INDEXING
    assert job.leased_by is None and job.lease_expires_at is None
    assert IndexManifestRepository(database).get_active() is None

    # Providers come back: same parked job completes.
    embedder.available = True
    assert worker.run_until_idle() == 1
    document = documents.get_document(document_id)
    assert document is not None and document.status is DocumentStatus.READY


def test_qdrant_unavailable_defers_indexing_but_parsing_continues(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    vector_index.available = False
    document_id, _job_id = _parked(tmp_path, database, settings)
    worker = _index_worker(database, settings, embedder, vector_index)
    assert worker.run_until_idle() == 0
    document = DocumentRepository(database).get_document(document_id)
    assert document is not None and document.status is DocumentStatus.AWAITING_INDEXING
    vector_index.available = True
    assert worker.run_until_idle() == 1
    document = DocumentRepository(database).get_document(document_id)
    assert document is not None and document.status is DocumentStatus.READY


# -- leasing / crash recovery --------------------------------------------------------


def test_indexing_claim_is_exclusive_between_workers(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    _document_id, job_id = _parked(tmp_path, database, settings)
    jobs = IngestionJobRepository(database)
    claimed = jobs.claim_next_indexing_job(worker_id="worker-a", lease_seconds=600)
    assert claimed is not None and claimed.id == job_id
    assert jobs.claim_next_indexing_job(worker_id="worker-b", lease_seconds=600) is None
    worker_b = _index_worker(database, settings, embedder, vector_index)
    worker_b.worker_id = "worker-b"
    assert worker_b.process_one() is False
    # Heartbeat is owner-only, including while parked-but-claimed.
    assert jobs.heartbeat_job(job_id, worker_id="worker-b", lease_seconds=600) is False
    assert jobs.heartbeat_job(job_id, worker_id="worker-a", lease_seconds=600) is True
    assert jobs.release_job(job_id, worker_id="worker-a") is True
    reclaimed = jobs.claim_next_indexing_job(worker_id="worker-b", lease_seconds=600)
    assert reclaimed is not None and reclaimed.leased_by == "worker-b"


def test_crash_during_indexing_recovers_through_reparse(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    """Stale indexing lease -> recovery requeues -> parse resets -> re-index."""
    document_id, job_id = _parked(tmp_path, database, settings)
    IndexingService(database, settings, embedder, vector_index).ensure_active_index()
    jobs = IngestionJobRepository(database)
    documents = DocumentRepository(database)
    past = datetime.now(UTC) - timedelta(hours=2)
    claimed = jobs.claim_next_indexing_job(
        worker_id="crashed-indexer", lease_seconds=60, now=past
    )
    assert claimed is not None
    jobs.transition_job(job_id, IngestionJobStatus.EMBEDDING)
    documents.transition_status(document_id, DocumentStatus.EMBEDDING)

    parse_worker, index_worker = _worker_for(database, settings, embedder, vector_index)
    # Parse worker's startup recovery requeues the stale job; its reset
    # handles the mid-embedding document; indexing completes the chain.
    assert parse_worker.run_until_idle() == 1
    document = documents.get_document(document_id)
    assert document is not None and document.status is DocumentStatus.AWAITING_INDEXING
    assert index_worker.run_until_idle() == 1
    document = documents.get_document(document_id)
    job = jobs.get_job(job_id)
    assert document is not None and document.status is DocumentStatus.READY
    assert job is not None and job.status is IngestionJobStatus.SUCCEEDED


def test_index_document_rejects_incomplete_document(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    service: IndexingService,
) -> None:
    # A queued (unparsed) document has no chunks: indexing must refuse.
    source = _write(tmp_path, "seed.txt", b"unparsed content")
    imported = DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    ).import_path(source, origin=DocumentOrigin.UPLOADED)
    assert imported.job is not None
    with pytest.raises(IndexingError, match="awaiting_indexing"):
        service.index_document(
            job_id=imported.job.id,
            document_id=imported.document.id,
            worker_id="w1",
        )
