"""Rebuild tests: staging build, alias switch, crash-boundary recovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing import (
    IndexingService,
    RebuildRefusedError,
)
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.providers.embedding import EmbeddingRuntimeUnavailable
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.states import DocumentStatus
from tests.unit.fakes import FakeEmbedder, FakeVectorIndex


def _settings(tmp_path: Path, **overrides: str) -> Settings:
    env = {"RAG_APP_DATA_DIR": str(tmp_path / "appdata"), "RAG_EMBED_MODEL": "model-a"}
    env.update(overrides)
    return Settings.from_env(env)


def _database(settings: Settings) -> Database:
    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    return database


def _seed_ready(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    *,
    name: str,
    words: int,
) -> str:
    """Import+parse+index one document to ready under current settings."""
    incoming = tmp_path / "incoming"
    incoming.mkdir(exist_ok=True)
    source = incoming / name
    source.write_bytes(b" ".join(f"w{i}".encode() for i in range(words)))
    importer = DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    )
    result = importer.import_path(source, origin=DocumentOrigin.UPLOADED)
    assert IngestionWorker(database, settings).run_until_idle() == 1
    worker = IndexingWorker(
        database, settings, embedder=embedder, vector_index=vector_index
    )
    assert worker.run_until_idle() == 1
    document = DocumentRepository(database).get_document(result.document.id)
    assert document is not None and document.status is DocumentStatus.READY
    return result.document.id


def _make_service(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> IndexingService:
    return IndexingService(database, settings, embedder, vector_index)


def test_rebuild_happy_path_switches_alias_and_restamps(tmp_path: Path) -> None:
    settings_a = _settings(tmp_path)
    database = _database(settings_a)
    embedder_a = FakeEmbedder(dimension=4, model="model-a")
    vector_index = FakeVectorIndex()
    doc1 = _seed_ready(
        tmp_path,
        database,
        settings_a,
        embedder_a,
        vector_index,
        name="one.txt",
        words=900,
    )
    doc2 = _seed_ready(
        tmp_path,
        database,
        settings_a,
        embedder_a,
        vector_index,
        name="two.txt",
        words=400,
    )
    manifests = IndexManifestRepository(database)
    old_active = manifests.get_active()
    assert old_active is not None
    old_points = len(vector_index.points_in(old_active.collection_name))
    assert old_points > 0

    # Operator changes the embedding model and rebuilds.
    settings_b = _settings(tmp_path, RAG_EMBED_MODEL="model-b")
    embedder_b = FakeEmbedder(dimension=6, model="model-b")
    service_b = _make_service(database, settings_b, embedder_b, vector_index)
    summary = service_b.rebuild_index()

    new_active = manifests.get_active()
    assert new_active is not None
    assert new_active.index_version != old_active.index_version
    assert new_active.embedding_model == "model-b"
    assert new_active.vector_dimension == 6
    assert summary["to_index_version"] == new_active.index_version
    assert summary["vectors"] == old_points
    # Alias now points at the staging-turned-active collection.
    assert vector_index.alias_target(settings_b.qdrant_collection_alias) == (
        new_active.collection_name
    )
    # Old collection retained untouched (no deletes on rebuild paths).
    assert vector_index.points_in(old_active.collection_name)
    assert manifests.get_manifest(old_active.id).status.value == "retired"  # type: ignore[union-attr]
    # SQLite rows restamped to the new version/model; still ready.
    documents = DocumentRepository(database)
    for doc_id in (doc1, doc2):
        document = documents.get_document(doc_id)
        assert document is not None and document.status is DocumentStatus.READY
        assert document.index_version == new_active.index_version
        assert document.embedding_model == "model-b"
        assert all(
            c.index_version == new_active.index_version
            for c in documents.list_chunks(doc_id)
        )
    # New points carry the new dimension + version.
    new_points = vector_index.points_in(new_active.collection_name)
    assert len(new_points) == old_points
    assert all(len(p.vector) == 6 for p in new_points.values())
    assert all(
        p.payload["index_version"] == new_active.index_version
        for p in new_points.values()
    )
    # Validation info persisted on the manifest.
    assert new_active.metadata["validation"]["expected_vectors"] == old_points
    assert "activation_pending" not in new_active.metadata
    assert service_b.maintenance_enabled() is False


def test_rebuild_failure_preserves_previous_active_index(tmp_path: Path) -> None:
    settings_a = _settings(tmp_path)
    database = _database(settings_a)
    embedder_a = FakeEmbedder(dimension=4, model="model-a")
    vector_index = FakeVectorIndex()
    _seed_ready(
        tmp_path,
        database,
        settings_a,
        embedder_a,
        vector_index,
        name="one.txt",
        words=900,
    )
    manifests = IndexManifestRepository(database)
    old_active = manifests.get_active()
    assert old_active is not None
    old_collection = old_active.collection_name

    settings_b = _settings(tmp_path, RAG_EMBED_MODEL="model-b")
    embedder_b = FakeEmbedder(dimension=4, model="model-b")
    # Probe (call 1) succeeds; the first real embed batch fails.
    embedder_b.fail_on_calls[2] = EmbeddingRuntimeUnavailable("embedder died mid-build")
    service_b = _make_service(database, settings_b, embedder_b, vector_index)
    with pytest.raises(Exception, match="embedding failed"):
        service_b.rebuild_index()

    # Previous active index fully intact: alias, manifest, points.
    assert manifests.get_active().id == old_active.id  # type: ignore[union-attr]
    assert (
        vector_index.alias_target(settings_b.qdrant_collection_alias) == old_collection
    )
    assert vector_index.points_in(old_collection)
    assert service_b.maintenance_enabled() is False
    # Staging manifest was marked failed (resumable), never activated.
    failed = manifests.list_manifests(status="failed")
    assert len(failed) == 1
    assert failed[0].embedding_model == "model-b"
    assert failed[0].collection_name != old_collection


def test_failed_build_can_be_resumed_by_rerunning_rebuild(tmp_path: Path) -> None:
    settings_a = _settings(tmp_path)
    database = _database(settings_a)
    vector_index = FakeVectorIndex()
    _seed_ready(
        tmp_path,
        database,
        settings_a,
        FakeEmbedder(4, model="model-a"),
        vector_index,
        name="one.txt",
        words=500,
    )
    settings_b = _settings(tmp_path, RAG_EMBED_MODEL="model-b")
    embedder_b = FakeEmbedder(dimension=4, model="model-b")
    embedder_b.fail_on_calls[2] = EmbeddingRuntimeUnavailable("down")
    service_b = _make_service(database, settings_b, embedder_b, vector_index)
    with pytest.raises(Exception, match="embedding failed"):
        service_b.rebuild_index()

    embedder_b.fail_on_calls.clear()
    embedder_b.calls.clear()
    summary = service_b.rebuild_index()  # resumes the failed staging build
    assert summary["vectors"] > 0
    active = IndexManifestRepository(database).get_active()
    assert active is not None and active.embedding_model == "model-b"
    assert len(vector_index.points_in(active.collection_name)) == summary["vectors"]


def test_rebuild_refused_when_rechunking_would_be_required(tmp_path: Path) -> None:
    settings_a = _settings(tmp_path)
    database = _database(settings_a)
    vector_index = FakeVectorIndex()
    _seed_ready(
        tmp_path,
        database,
        settings_a,
        FakeEmbedder(4, model="model-a"),
        vector_index,
        name="one.txt",
        words=500,
    )
    # Changing chunk size changes chunk *text* boundaries: re-embedding
    # existing chunks could never reproduce the new chunking.
    settings_c = _settings(
        tmp_path, RAG_EMBED_MODEL="model-b", RAG_CHILD_CHUNK_SIZE="200"
    )
    service_c = _make_service(
        database, settings_c, FakeEmbedder(4, model="model-b"), vector_index
    )
    with pytest.raises(RebuildRefusedError, match="requires re-chunking"):
        service_c.rebuild_index()
    # Refusal happened before maintenance mode or any staging write.
    assert service_c.maintenance_enabled() is False
    assert len(vector_index.collections) == 1


def test_rebuild_refused_when_already_current(tmp_path: Path) -> None:
    settings_a = _settings(tmp_path)
    database = _database(settings_a)
    vector_index = FakeVectorIndex()
    _seed_ready(
        tmp_path,
        database,
        settings_a,
        FakeEmbedder(4, model="model-a"),
        vector_index,
        name="one.txt",
        words=300,
    )
    service = _make_service(
        database, settings_a, FakeEmbedder(4, model="model-a"), vector_index
    )
    with pytest.raises(RebuildRefusedError, match="already matches"):
        service.rebuild_index()
    assert service.maintenance_enabled() is False


def test_rebuild_requires_existing_active_index(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    database = _database(settings)
    service = _make_service(database, settings, FakeEmbedder(4), FakeVectorIndex())
    with pytest.raises(RebuildRefusedError, match="initial activation"):
        service.rebuild_index()


def test_crash_after_alias_switch_recovers_via_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Alias switched, SQLite activation crashed: reconcile completes it."""
    settings_a = _settings(tmp_path)
    database = _database(settings_a)
    vector_index = FakeVectorIndex()
    doc_id = _seed_ready(
        tmp_path,
        database,
        settings_a,
        FakeEmbedder(4, model="model-a"),
        vector_index,
        name="one.txt",
        words=500,
    )
    manifests = IndexManifestRepository(database)
    old_active = manifests.get_active()
    assert old_active is not None

    settings_b = _settings(tmp_path, RAG_EMBED_MODEL="model-b")
    service_b = _make_service(
        database, settings_b, FakeEmbedder(4, model="model-b"), vector_index
    )
    real_activate = IndexManifestRepository.activate_manifest
    attempts = {"n": 0}

    def flaky_activate(self, manifest_id):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("simulated crash after alias switch")
        return real_activate(self, manifest_id)

    monkeypatch.setattr(IndexManifestRepository, "activate_manifest", flaky_activate)
    with pytest.raises(RuntimeError, match="simulated crash"):
        service_b.rebuild_index()

    # Boundary state: alias already switched, SQLite still on old index,
    # maintenance still on (activation incomplete).
    assert manifests.get_active().id == old_active.id  # type: ignore[union-attr]
    target = vector_index.alias_target(settings_b.qdrant_collection_alias)
    assert target is not None and target != old_active.collection_name
    assert service_b.maintenance_enabled() is True

    result = service_b.reconcile_pending_activation()
    assert result["reconciled"] is True
    new_active = manifests.get_active()
    assert new_active is not None and new_active.collection_name == target
    assert service_b.maintenance_enabled() is False
    document = DocumentRepository(database).get_document(doc_id)
    assert document is not None and document.status is DocumentStatus.READY
    assert document.index_version == new_active.index_version
    assert document.embedding_model == "model-b"


def test_crash_after_activation_before_restamp_recovers_via_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Manifest activated, chunk restamp crashed: reconcile restamps."""
    settings_a = _settings(tmp_path)
    database = _database(settings_a)
    vector_index = FakeVectorIndex()
    doc_id = _seed_ready(
        tmp_path,
        database,
        settings_a,
        FakeEmbedder(4, model="model-a"),
        vector_index,
        name="one.txt",
        words=500,
    )

    settings_b = _settings(tmp_path, RAG_EMBED_MODEL="model-b")
    service_b = _make_service(
        database, settings_b, FakeEmbedder(4, model="model-b"), vector_index
    )
    real_restamp = DocumentRepository.restamp_index_metadata
    attempts = {"n": 0}

    def flaky_restamp(self, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("simulated crash after activation")
        return real_restamp(self, **kwargs)

    monkeypatch.setattr(DocumentRepository, "restamp_index_metadata", flaky_restamp)
    with pytest.raises(RuntimeError, match="simulated crash"):
        service_b.rebuild_index()

    new_active = IndexManifestRepository(database).get_active()
    assert new_active is not None and new_active.embedding_model == "model-b"
    document = DocumentRepository(database).get_document(doc_id)
    assert document is not None
    assert document.embedding_model == "model-a"  # not yet restamped

    result = service_b.reconcile_pending_activation()
    assert result["reconciled"] is True
    document = DocumentRepository(database).get_document(doc_id)
    assert document is not None and document.embedding_model == "model-b"
    assert document.index_version == new_active.index_version
    assert service_b.maintenance_enabled() is False


def test_maintenance_mode_blocks_indexing_claims(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    database = _database(settings)
    vector_index = FakeVectorIndex()
    embedder = FakeEmbedder(4, model="model-a")
    service = _make_service(database, settings, embedder, vector_index)
    service.ensure_active_index()

    # Park a second document.
    incoming = tmp_path / "incoming"
    incoming.mkdir(exist_ok=True)
    source = incoming / "pending.txt"
    source.write_bytes(b"pending indexing content " * 10)
    importer = DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    )
    imported = importer.import_path(source, origin=DocumentOrigin.UPLOADED)
    assert IngestionWorker(database, settings).run_until_idle() == 1

    worker = IndexingWorker(
        database, settings, embedder=embedder, vector_index=vector_index
    )
    service.set_maintenance(True)
    assert worker.process_one() is False
    document = DocumentRepository(database).get_document(imported.document.id)
    assert document is not None and document.status is DocumentStatus.AWAITING_INDEXING

    service.set_maintenance(False)
    assert worker.process_one() is True
    document = DocumentRepository(database).get_document(imported.document.id)
    assert document is not None and document.status is DocumentStatus.READY


def test_rebuild_with_no_ready_documents_activates_empty_staging(
    tmp_path: Path,
) -> None:
    settings_a = _settings(tmp_path)
    database = _database(settings_a)
    vector_index = FakeVectorIndex()
    IndexingService(
        database, settings_a, FakeEmbedder(4, model="model-a"), vector_index
    ).ensure_active_index()
    settings_b = _settings(tmp_path, RAG_EMBED_MODEL="model-b")
    service_b = _make_service(
        database, settings_b, FakeEmbedder(4, model="model-b"), vector_index
    )
    summary = service_b.rebuild_index()
    assert summary["vectors"] == 0 and summary["documents"] == 0
    active = IndexManifestRepository(database).get_active()
    assert active is not None and active.embedding_model == "model-b"
