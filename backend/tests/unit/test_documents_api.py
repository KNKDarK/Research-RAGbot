"""Document API tests: import/list/detail/job status, worker stopped vs run."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragbot.config import Settings
from ragbot.ingestion.worker import IngestionWorker
from ragbot.main import create_app


@pytest.fixture()
def api(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "appdata")})
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, settings


def _upload(client: TestClient, name: str, content: bytes):
    return client.post(
        "/api/v1/documents/import",
        files={"file": (name, content, "text/plain")},
        data={"origin": "uploaded"},
    )


def test_import_with_worker_stopped_queues_durably(api) -> None:
    client, _settings = api
    response = _upload(client, "paper.txt", b"# Heading\nbody while worker stopped\n")
    assert response.status_code == 201
    body = response.json()
    assert body["created"] is True
    document = body["document"]
    job = body["job"]
    assert document["status"] == "queued"
    assert document["parent_count"] == 0 and document["chunk_count"] == 0
    assert job["status"] == "queued"
    assert job["attempts"] == 0
    # The durable job (not an in-memory queue) is the record of work.
    job_response = client.get(f"/api/v1/ingestion-jobs/{job['id']}")
    assert job_response.status_code == 200
    assert job_response.json()["status"] == "queued"


def test_duplicate_import_returns_existing_document_and_job(api) -> None:
    client, _settings = api
    first = _upload(client, "a.txt", b"same bytes").json()
    second_response = _upload(client, "b.txt", b"same bytes")
    assert second_response.status_code == 200
    second = second_response.json()
    assert second["created"] is False
    assert second["document"]["id"] == first["document"]["id"]
    assert second["job"]["id"] == first["job"]["id"]


def test_list_detail_and_job_routes(api) -> None:
    client, _settings = api
    created = _upload(client, "paper.txt", b"listing body").json()
    listing = client.get("/api/v1/documents")
    assert listing.status_code == 200
    assert [d["id"] for d in listing.json()] == [created["document"]["id"]]

    detail = client.get(f"/api/v1/documents/{created['document']['id']}")
    assert detail.status_code == 200
    assert detail.json()["original_filename"] == "paper.txt"

    jobs = client.get(f"/api/v1/documents/{created['document']['id']}/jobs")
    assert jobs.status_code == 200
    assert [j["id"] for j in jobs.json()] == [created["job"]["id"]]

    missing_doc = client.get("/api/v1/documents/no-such-id")
    assert missing_doc.status_code == 404
    assert missing_doc.json()["error"]["code"] == "not_found"
    missing_job = client.get("/api/v1/ingestion-jobs/no-such-job")
    assert missing_job.status_code == 404
    assert missing_job.json()["error"]["code"] == "not_found"


def test_traversal_and_unsupported_uploads_rejected(api) -> None:
    client, _settings = api
    traversal = _upload(client, "../evil.txt", b"x")
    assert traversal.status_code == 422
    unsupported = _upload(client, "evil.exe", b"x")
    assert unsupported.status_code == 422
    assert client.get("/api/v1/documents").json() == []


def test_worker_run_moves_document_to_awaiting_indexing(api) -> None:
    client, settings = api
    created = _upload(client, "paper.txt", b"# Intro\n" + b"word " * 50).json()
    document_id = created["document"]["id"]
    job_id = created["job"]["id"]

    # The API app and worker share the same durable SQLite database object.
    app = client.app  # type: ignore[attr-defined]
    worker = IngestionWorker(app.state.database, settings)
    assert worker.run_until_idle() == 1

    detail = client.get(f"/api/v1/documents/{document_id}").json()
    assert detail["status"] == "awaiting_indexing"
    assert detail["status"] != "ready"  # never falsely indexed/searchable
    assert detail["parent_count"] >= 1
    assert detail["chunk_count"] >= 1
    assert detail["chunker_version"]

    job = client.get(f"/api/v1/ingestion-jobs/{job_id}").json()
    assert job["status"] == "awaiting_indexing"
    assert job["chunk_count"] == detail["chunk_count"]


def test_import_without_initialized_database_returns_503(tmp_path: Path) -> None:
    settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "appdata")})
    app = create_app(settings)
    client = TestClient(app)  # lifespan not run
    response = _upload(client, "paper.txt", b"data")
    assert response.status_code == 503
    assert "not initialized" in response.json()["error"]["message"]
