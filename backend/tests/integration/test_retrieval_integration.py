"""Live retrieval integration tests (marker: ``integration``).

Run explicitly (``pytest -m integration``) on a machine with local
Ollama and/or Qdrant already running. Every test self-skips when its
dependency is unreachable or the embedding model is not already
installed — nothing is ever pulled or downloaded. Qdrant tests use
only uniquely-named temporary collections/aliases and delete exactly
those in cleanup. A skip here is NOT verification: only a passing run
against the real services counts.
"""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.providers.ollama import OllamaClient
from ragbot.providers.qdrant import QdrantVectorIndex, VectorPoint
from ragbot.retrieval.service import RetrievalService, build_fts_match_query
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.states import DocumentStatus

pytestmark = pytest.mark.integration


def test_real_fts5_lexical_search_over_temp_sqlite(tmp_path: Path) -> None:
    """FTS5 + triggers + ready/version SQL filters on a real database."""
    database = Database(tmp_path / "state.sqlite3")
    assert database.initialize() == 4
    with database.connection() as conn:
        conn.execute(
            "INSERT INTO documents (id, collection_id, original_filename, "
            "content_hash, origin, status) VALUES ('d1', 'c1', 'p.txt', ?, "
            "'uploaded', 'ready')",
            ("ab" * 32,),
        )
        conn.execute(
            "INSERT INTO chunks (id, document_id, collection_id, ordinal, "
            "text, original_filename, content_hash, parser_version, "
            "chunker_version, embedding_model, index_version, origin) VALUES "
            "('ch1', 'd1', 'c1', 0, 'integration zephyrquill body', 'p.txt', ?, "
            "'pv', 'cv', 'bge-m3', 'idx-live', 'uploaded')",
            ("cd" * 32,),
        )
    repo = DocumentRepository(database)
    hits = repo.lexical_search(
        build_fts_match_query("zephyrquill"), index_version="idx-live"
    )
    assert [chunk_id for chunk_id, _score in hits] == ["ch1"]
    # Wrong index version matches nothing (no stale-version leakage).
    assert (
        repo.lexical_search(
            build_fts_match_query("zephyrquill"), index_version="idx-other"
        )
        == []
    )


def test_real_qdrant_search_on_isolated_temporary_collection() -> None:
    settings = Settings.from_env()
    client = QdrantVectorIndex(settings, timeout=5.0)
    if not client.is_available():
        pytest.skip("local Qdrant server is not reachable")
    suffix = uuid.uuid4().hex[:8]
    collection = f"ragbot_retrieval_test_{suffix}"
    try:
        client.create_collection(collection, dimension=4, distance="cosine")
        client.ensure_payload_indexes(
            collection, {"document_id": "keyword", "origin": "keyword"}
        )
        client.upsert_points(
            collection,
            [
                VectorPoint(
                    id=str(uuid.uuid4()),
                    vector=(1.0, 0.0, 0.0, 0.0),
                    payload={
                        "chunk_id": "ch-a",
                        "document_id": "doc-a",
                        "origin": "uploaded",
                    },
                ),
                VectorPoint(
                    id=str(uuid.uuid4()),
                    vector=(0.0, 1.0, 0.0, 0.0),
                    payload={
                        "chunk_id": "ch-b",
                        "document_id": "doc-b",
                        "origin": "preloaded",
                    },
                ),
            ],
        )
        hits = client.search_points(collection, [1.0, 0.0, 0.0, 0.0], limit=10)
        assert hits[0].payload["chunk_id"] == "ch-a"
        filtered = client.search_points(
            collection,
            [0.0, 1.0, 0.0, 0.0],
            limit=10,
            document_ids=["doc-b"],
            origin="preloaded",
        )
        assert [hit.payload["chunk_id"] for hit in filtered] == ["ch-b"]
    finally:
        with contextlib.suppress(Exception):
            client.delete_collection(collection)


def test_real_end_to_end_dense_and_lexical_when_services_available(
    tmp_path: Path,
) -> None:
    # A uniquely-named alias keeps this test off any real index the
    # developer may have activated on the shared local Qdrant server.
    alias = f"ragbot_retrieval_test_alias_{uuid.uuid4().hex[:8]}"
    settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_QDRANT_COLLECTION_ALIAS": alias,
        }
    )
    ollama = OllamaClient(settings, timeout=5.0)
    qdrant = QdrantVectorIndex(settings, timeout=5.0)
    if not ollama.is_available() or not qdrant.is_available():
        pytest.skip("local Ollama and/or Qdrant server is not reachable")
    if not ollama.is_model_available(settings.embed_model):
        pytest.skip(
            f"embedding model {settings.embed_model!r} not installed locally; "
            "not pulling it"
        )
    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    active_collection: str | None = None
    try:
        source = tmp_path / "live-paper.txt"
        source.write_text(
            "# Live Check\nThe zephyrquill turbine calibration results "
            "generalized across three independent test rigs. " * 4,
            encoding="utf-8",
        )
        importer = DocumentImportService(
            database, ContentAddressedFileStore(settings.resolved_files_dir)
        )
        result = importer.import_path(source, origin=DocumentOrigin.UPLOADED)
        IngestionWorker(database, settings).run_until_idle()
        IndexingWorker(
            database, settings, embedder=ollama, vector_index=qdrant
        ).run_until_idle()
        document = DocumentRepository(database).get_document(result.document.id)
        assert document is not None
        assert document.status is DocumentStatus.READY
        manifest = IndexManifestRepository(database).get_active()
        assert manifest is not None
        active_collection = manifest.collection_name

        service = RetrievalService(database, settings, ollama, qdrant)
        outcome = service.search("zephyrquill turbine calibration")
        assert outcome.diagnostics.degraded is False
        assert outcome.count >= 1
        assert outcome.evidence[0].label == "E1"
        assert outcome.evidence[0].document_id == result.document.id
        assert "zephyrquill" in outcome.evidence[0].text.lower()
    finally:
        # Deleting the collection removes its (test-unique) alias too.
        if active_collection is not None:
            with contextlib.suppress(Exception):
                qdrant.delete_collection(active_collection)
