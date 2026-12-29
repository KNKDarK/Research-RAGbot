"""POST /api/v1/search API tests (Phase 4A).

The app's lifespan builds a RetrievalService wired to the real
provider clients; these tests swap in a fake-backed service on the
same database so no network or models are involved. Error cases
follow the standard envelope with machine codes.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.main import create_app
from ragbot.retrieval.service import RetrievalService
from ragbot.storage.database import Database
from ragbot.storage.files import ContentAddressedFileStore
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
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimension=4)


@pytest.fixture()
def vector_index() -> FakeVectorIndex:
    return FakeVectorIndex()


def _service(
    app_settings: Settings,
    database: Database,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> RetrievalService:
    return RetrievalService(database, app_settings, embedder, vector_index)


@pytest.fixture()
def seeded(
    tmp_path: Path,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
):
    """(app, database, document_id) with one ready document indexed."""
    app = create_app(settings)
    with TestClient(app) as client:
        database: Database = app.state.database
        incoming = tmp_path / "incoming"
        incoming.mkdir(exist_ok=True)
        path = incoming / "paper.txt"
        path.write_bytes(b"# Intro\nzephyrquill turbine calibration results body")
        importer = DocumentImportService(
            database, ContentAddressedFileStore(settings.resolved_files_dir)
        )
        result = importer.import_path(path, origin=DocumentOrigin.UPLOADED)
        IngestionWorker(database, settings).run_until_idle()
        IndexingWorker(
            database, settings, embedder=embedder, vector_index=vector_index
        ).run_until_idle()
        app.state.retrieval_service = _service(
            settings, database, embedder, vector_index
        )
        yield app, client, database, result.document.id


def test_search_happy_path_shape(seeded) -> None:  # type: ignore[no-untyped-def]
    _app, client, _database, document_id = seeded
    response = client.post("/api/v1/search", json={"query": "zephyrquill"})
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "zephyrquill"
    assert body["count"] == len(body["evidence"]) >= 1
    assert body["degraded"] is False
    assert body["dense_error"] is None
    assert body["lexical_error"] is None
    assert body["limit_applied"] == 6
    assert body["truncated"] is False
    # Phase 5B: additive rerank timing/diagnostic fields (disabled by
    # default, so False/0/None here); timing always carries "rerank".
    assert set(body["timing_ms"]) == {"dense", "lexical", "rerank", "total"}
    assert body["rerank_applied"] is False
    assert body["rerank_candidates"] == 0
    assert body["rerank_error"] is None
    item = body["evidence"][0]
    assert item["label"] == "E1"
    assert item["document_id"] == document_id
    assert item["filename"] == "paper.txt"
    assert item["origin"] == "uploaded"
    assert item["chunk_id"]
    assert item["rrf_score"] > 0
    assert item["rerank_score"] is None
    assert item["text"]


def test_search_empty_query_is_validation_error(seeded) -> None:  # type: ignore[no-untyped-def]
    _app, client, _database, _doc_id = seeded
    response = client.post("/api/v1/search", json={"query": ""})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_search_whitespace_query_is_validation_error(seeded) -> None:  # type: ignore[no-untyped-def]
    _app, client, _database, _doc_id = seeded
    response = client.post("/api/v1/search", json={"query": "   "})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_search_bad_origin_is_validation_error(seeded) -> None:  # type: ignore[no-untyped-def]
    _app, client, _database, _doc_id = seeded
    response = client.post(
        "/api/v1/search", json={"query": "zephyrquill", "origin": "banana"}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_search_bad_limit_is_validation_error(seeded) -> None:  # type: ignore[no-untyped-def]
    _app, client, _database, _doc_id = seeded
    response = client.post("/api/v1/search", json={"query": "zephyrquill", "limit": 0})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_search_without_active_index_is_index_unavailable(
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        database: Database = app.state.database
        app.state.retrieval_service = _service(
            settings, database, embedder, vector_index
        )
        response = client.post("/api/v1/search", json={"query": "zephyrquill"})
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "index_unavailable"
    assert "index_admin" in error["details"]["hint"]


def test_search_config_conflict_is_rebuild_required(
    seeded, settings: Settings, embedder: FakeEmbedder, vector_index: FakeVectorIndex
) -> None:  # type: ignore[no-untyped-def]
    app, client, database, _doc_id = seeded
    other = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(settings.app_data_dir),
            "RAG_EMBED_MODEL": "different-model",
        }
    )
    app.state.retrieval_service = _service(other, database, embedder, vector_index)
    response = client.post("/api/v1/search", json={"query": "zephyrquill"})
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "rebuild_required"
    assert "rebuild" in error["details"]["hint"]


def test_search_dense_outage_is_explicitly_degraded(
    seeded, vector_index: FakeVectorIndex
) -> None:  # type: ignore[no-untyped-def]
    _app, client, _database, _doc_id = seeded
    vector_index.available = False
    response = client.post("/api/v1/search", json={"query": "zephyrquill"})
    assert response.status_code == 200
    body = response.json()
    assert body["degraded"] is True
    assert body["dense_error"]
    assert body["count"] >= 1  # lexical evidence still served


def test_search_before_lifespan_is_service_not_ready(settings: Settings) -> None:
    app = create_app(settings)
    client = TestClient(app)  # no context manager: lifespan never runs
    response = client.post("/api/v1/search", json={"query": "zephyrquill"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_not_ready"


def test_search_scoped_to_unknown_document_is_empty_success(seeded) -> None:  # type: ignore[no-untyped-def]
    _app, client, _database, _doc_id = seeded
    response = client.post(
        "/api/v1/search",
        json={"query": "zephyrquill", "document_ids": ["missing-doc"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 0
    assert body["evidence"] == []
    assert body["degraded"] is False
