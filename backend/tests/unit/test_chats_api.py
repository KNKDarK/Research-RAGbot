"""Chats + SSE streaming + evidence-inspection API tests (Phase 4B).

The app lifespan wires real provider clients; tests swap in a
fake-backed GenerationService/RetrievalService on the same database
(mirroring the Phase 4A search API tests), so SSE bytes, status
codes, and persistence can be asserted deterministically.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.generation.service import GenerationService
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.main import create_app
from ragbot.providers.base import GenerationChunk
from ragbot.providers.llama_cpp import LlamaCppError
from ragbot.retrieval.service import RetrievalService
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.states import DocumentStatus
from tests.unit.fakes import FakeEmbedder, FakeGenerationProvider, FakeVectorIndex


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_EMBED_MODEL": "fake-embed",
            "RAG_LLM_MODEL": "fake-qwen:2b",
        }
    )


@pytest.fixture()
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimension=4)


@pytest.fixture()
def vector_index() -> FakeVectorIndex:
    return FakeVectorIndex()


@pytest.fixture()
def generator() -> FakeGenerationProvider:
    return FakeGenerationProvider(["Turbine calibrated [E1] — café ☃"])


class _SeededApp:
    def __init__(self, app, client, database, generation, document_id) -> None:  # type: ignore[no-untyped-def]
        self.app = app
        self.client = client
        self.database = database
        self.generation = generation
        self.document_id = document_id


@pytest.fixture()
def seeded(
    tmp_path: Path,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    generator: FakeGenerationProvider,
):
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
        retrieval = RetrievalService(database, settings, embedder, vector_index)
        app.state.retrieval_service = retrieval
        generation = GenerationService(database, settings, retrieval, generator)
        app.state.generation_service = generation
        yield _SeededApp(app, client, database, generation, result.document.id)


def _chat(client: TestClient) -> str:
    response = client.post("/api/v1/chats", json={"title": "Research"})
    assert response.status_code == 201
    return response.json()["id"]


def _parse_sse(lines: list[str]) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    current_name: str | None = None
    for line in lines:
        if line.startswith("event: "):
            current_name = line[len("event: ") :]
        elif line.startswith("data: ") and current_name is not None:
            events.append((current_name, json.loads(line[len("data: ") :])))
            current_name = None
    return events


def _stream(client: TestClient, body: dict) -> tuple[int, list[tuple[str, dict]], dict]:
    with client.stream("POST", "/api/v1/chat/stream", json=body) as response:
        headers = dict(response.headers)
        if response.status_code != 200:
            return response.status_code, [], response.json()
        lines = list(response.iter_lines())
    return 200, _parse_sse(lines), headers


# -- chat CRUD ---------------------------------------------------------------------------------


def test_chat_create_list_detail_and_unknown(seeded: _SeededApp) -> None:
    client = seeded.client
    chat_id = _chat(client)
    listing = client.get("/api/v1/chats")
    assert listing.status_code == 200
    assert [c["id"] for c in listing.json()] == [chat_id]

    detail = client.get(f"/api/v1/chats/{chat_id}")
    assert detail.status_code == 200
    assert detail.json()["chat"]["id"] == chat_id
    assert detail.json()["messages"] == []

    missing = client.get("/api/v1/chats/no-such-chat")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "chat_not_found"

    missing_messages = client.get("/api/v1/chats/no-such-chat/messages")
    assert missing_messages.status_code == 404


def test_create_chat_title_too_long_is_validation_error(seeded: _SeededApp) -> None:
    response = seeded.client.post("/api/v1/chats", json={"title": "x" * 201})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


# -- streaming -------------------------------------------------------------------------------------


def test_stream_happy_path_sse_order_and_done_payload(seeded: _SeededApp) -> None:
    client = seeded.client
    chat_id = _chat(client)
    status, events, headers = _stream(
        client,
        {
            "chat_id": chat_id,
            "query": "zephyrquill turbine",
            "client_request_id": "api-1",
        },
    )
    assert status == 200
    assert headers["content-type"].startswith("text/event-stream")
    assert headers.get("cache-control") == "no-cache"
    names = [name for name, _payload in events]
    assert names[0] == "status"
    assert names[1] == "evidence"
    assert "done" in names
    assert names[-1] == "done"
    assert names.count("done") == 1
    assert "token" in names
    payloads = dict(events)
    assert payloads["evidence"]["mappings"][0]["document_id"] == seeded.document_id
    done = payloads["done"]
    assert done["status"] == "completed"
    assert done["assistant_message_id"]
    assert done["citations"][0]["label"] == "E1"
    assert done["citations"][0]["document_id"] == seeded.document_id
    assert "café ☃" in done["text"]

    detail = client.get(f"/api/v1/chats/{chat_id}").json()
    roles = [(m["role"], m["status"]) for m in detail["messages"]]
    assert roles == [("user", None), ("assistant", "completed")]
    assert detail["messages"][1]["citations"][0]["label"] == "E1"
    assert detail["messages"][1]["model"] == "fake-qwen:2b"


def test_stream_unknown_chat_is_404_envelope(seeded: _SeededApp) -> None:
    response = seeded.client.post(
        "/api/v1/chat/stream",
        json={
            "chat_id": "missing",
            "query": "zephyrquill",
            "client_request_id": "api-404",
        },
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "chat_not_found"


def test_stream_no_evidence_done_without_model_call(
    seeded: _SeededApp, generator: FakeGenerationProvider
) -> None:
    client = seeded.client
    chat_id = _chat(client)
    status, events, _headers = _stream(
        client,
        {
            "chat_id": chat_id,
            "query": "zephyrquill",
            "client_request_id": "api-none",
            "document_ids": ["unknown-doc"],
        },
    )
    assert status == 200
    assert generator.calls == 0
    done = dict(events)["done"]
    assert done["text"] == "Insufficient evidence in the selected papers."
    assert done["citations"] == []


def test_stream_provider_failure_emits_error_never_done(
    seeded: _SeededApp, generator: FakeGenerationProvider
) -> None:
    client = seeded.client
    chat_id = _chat(client)
    generator.script = ["partial ", LlamaCppError("kaput", status=500)]
    status, events, _headers = _stream(
        client,
        {
            "chat_id": chat_id,
            "query": "zephyrquill",
            "client_request_id": "api-fail",
        },
    )
    assert status == 200
    names = [name for name, _payload in events]
    assert "done" not in names
    assert names[-1] == "error"
    error = dict(events)["error"]
    assert error["code"] == "provider_error"
    assert error["retryable"] is True
    detail = client.get(f"/api/v1/chats/{chat_id}").json()
    assert detail["messages"][1]["status"] == "failed"
    assert detail["messages"][1]["content"] == "partial "


def test_stream_retry_replays_done_without_duplicate_messages(
    seeded: _SeededApp, generator: FakeGenerationProvider
) -> None:
    client = seeded.client
    chat_id = _chat(client)
    body = {
        "chat_id": chat_id,
        "query": "zephyrquill",
        "client_request_id": "api-retry",
    }
    _status1, events1, _h1 = _stream(client, body)
    calls = generator.calls
    _status2, events2, _h2 = _stream(client, body)
    assert generator.calls == calls
    assert (
        dict(events1)["done"]["assistant_message_id"]
        == dict(events2)["done"]["assistant_message_id"]
    )
    detail = client.get(f"/api/v1/chats/{chat_id}").json()
    assert len(detail["messages"]) == 2


def test_stream_conflicting_client_request_id_is_409(seeded: _SeededApp) -> None:
    client = seeded.client
    chat_id = _chat(client)
    _stream(
        client,
        {
            "chat_id": chat_id,
            "query": "zephyrquill",
            "client_request_id": "api-conflict",
        },
    )
    response = client.post(
        "/api/v1/chat/stream",
        json={
            "chat_id": chat_id,
            "query": "different question",
            "client_request_id": "api-conflict",
        },
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "client_request_id_conflict"


def test_stream_missing_model_is_409_but_search_still_works(
    tmp_path: Path,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    generator: FakeGenerationProvider,
) -> None:
    settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_EMBED_MODEL": "fake-embed",
        }
    )
    generator.model_id = None  # type: ignore[assignment]
    app = create_app(settings)
    with TestClient(app) as client:
        database: Database = app.state.database
        incoming = tmp_path / "incoming"
        incoming.mkdir(exist_ok=True)
        path = incoming / "paper.txt"
        path.write_bytes(b"zephyrquill searchable body text")
        importer = DocumentImportService(
            database, ContentAddressedFileStore(settings.resolved_files_dir)
        )
        importer.import_path(path, origin=DocumentOrigin.UPLOADED)
        IngestionWorker(database, settings).run_until_idle()
        IndexingWorker(
            database, settings, embedder=embedder, vector_index=vector_index
        ).run_until_idle()
        retrieval = RetrievalService(database, settings, embedder, vector_index)
        app.state.retrieval_service = retrieval
        app.state.generation_service = GenerationService(
            database, settings, retrieval, generator
        )
        chat_id = client.post("/api/v1/chats", json={}).json()["id"]
        response = client.post(
            "/api/v1/chat/stream",
            json={
                "chat_id": chat_id,
                "query": "zephyrquill",
                "client_request_id": "api-nocfg",
            },
        )
        assert response.status_code == 409
        error = response.json()["error"]
        assert error["code"] == "generation_not_configured"
        assert "MODEL_ARTIFACT_BLOCKED" in (error["details"] or {})["hint"]
        # Search unaffected by missing generation configuration.
        search = client.post("/api/v1/search", json={"query": "zephyrquill"})
        assert search.status_code == 200
        assert search.json()["count"] >= 1
        assert generator.calls == 0


def test_stream_index_unavailable_is_pre_stream_503(
    tmp_path: Path,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    generator: FakeGenerationProvider,
) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        database: Database = app.state.database
        retrieval = RetrievalService(database, settings, embedder, vector_index)
        app.state.retrieval_service = retrieval
        app.state.generation_service = GenerationService(
            database, settings, retrieval, generator
        )
        chat_id = client.post("/api/v1/chats", json={}).json()["id"]
        response = client.post(
            "/api/v1/chat/stream",
            json={
                "chat_id": chat_id,
                "query": "zephyrquill",
                "client_request_id": "api-noidx",
            },
        )
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "index_unavailable"
        assert generator.calls == 0


def test_stream_before_lifespan_is_service_not_ready(settings: Settings) -> None:
    app = create_app(settings)
    client = TestClient(app)  # no lifespan
    response = client.post(
        "/api/v1/chat/stream",
        json={"chat_id": "x", "query": "q", "client_request_id": "r1"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_not_ready"


class _BlockingProvider(FakeGenerationProvider):
    def __init__(self) -> None:
        super().__init__([])
        self.gate = threading.Event()

    def generate_stream(self, prompt: str):  # type: ignore[no-untyped-def]
        self.calls += 1
        self.prompts.append(prompt)

        def gen():  # type: ignore[no-untyped-def]
            try:
                yield GenerationChunk(text="held ")
                self.gate.wait(timeout=10)
                yield GenerationChunk(text="", done=True, info={})
            finally:
                self.closed = True

        return gen()


def test_cancel_endpoint_signals_running_generation(seeded: _SeededApp) -> None:
    client = seeded.client
    chat_id = _chat(client)
    blocking = _BlockingProvider()
    seeded.generation._generator = blocking  # swap provider on the live service
    prepared = seeded.generation.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="api-cancel"
    )
    stream = seeded.generation.stream(prepared)  # type: ignore[arg-type]
    from ragbot.generation.service import StreamToken

    next(event for event in stream if isinstance(event, StreamToken))
    response = client.post(
        f"/api/v1/chats/{chat_id}/cancel",
        json={"request_id": prepared.request.id},  # type: ignore[attr-defined]
    )
    assert response.status_code == 200
    assert response.json()["request_id"] == prepared.request.id  # type: ignore[attr-defined]
    blocking.gate.set()
    remaining = list(stream)
    assert remaining[-1].__class__.__name__ == "StreamCancelled"
    detail = client.get(f"/api/v1/chats/{chat_id}").json()
    assert detail["messages"][1]["status"] == "cancelled"


def test_cancel_unknown_request_is_404(seeded: _SeededApp) -> None:
    chat_id = _chat(seeded.client)
    response = seeded.client.post(
        f"/api/v1/chats/{chat_id}/cancel", json={"request_id": "nope"}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "generation_request_not_found"


def test_generation_busy_backpressure_returns_503(seeded: _SeededApp) -> None:
    client = seeded.client
    chat_id = _chat(client)
    blocking = _BlockingProvider()
    seeded.generation._generator = blocking
    prepared = seeded.generation.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="api-busy-1"
    )
    stream = seeded.generation.stream(prepared)  # type: ignore[arg-type]
    from ragbot.generation.service import StreamToken

    next(event for event in stream if isinstance(event, StreamToken))
    response = client.post(
        "/api/v1/chat/stream",
        json={
            "chat_id": chat_id,
            "query": "zephyrquill",
            "client_request_id": "api-busy-2",
        },
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "generation_busy"
    blocking.gate.set()
    list(stream)


# -- evidence inspection ----------------------------------------------------------------------


def test_evidence_detail_returns_authoritative_fields(seeded: _SeededApp) -> None:
    client = seeded.client
    chunks = DocumentRepository(seeded.database).list_chunks(seeded.document_id)
    assert chunks
    chunk = chunks[0]
    response = client.get(f"/api/v1/evidence/{chunk.id}")
    assert response.status_code == 200
    body = response.json()
    assert body["chunk_id"] == chunk.id
    assert body["document_id"] == seeded.document_id
    assert body["filename"] == "paper.txt"
    assert body["origin"] == "uploaded"
    assert body["text"] == chunk.text
    assert body["parser_version"] == chunk.parser_version
    assert body["embedding_model"] == "fake-embed"
    assert body["index_version"] is not None
    assert "storage_path" not in body
    assert "/tmp" not in json.dumps(body)


def test_evidence_detail_unknown_and_non_ready_are_404(
    seeded: _SeededApp, tmp_path: Path
) -> None:
    client = seeded.client
    assert client.get("/api/v1/evidence/nope").status_code == 404

    # A parsed-but-not-indexed document's chunk must not be inspectable.
    incoming = tmp_path / "incoming"
    path = incoming / "pending.txt"
    path.write_bytes(b"zephyrquill pending body")
    importer = DocumentImportService(
        seeded.database,
        ContentAddressedFileStore(seeded.app.state.settings.resolved_files_dir),
    )
    result = importer.import_path(path, origin=DocumentOrigin.UPLOADED)
    IngestionWorker(seeded.database, seeded.app.state.settings).run_until_idle()
    document = DocumentRepository(seeded.database).get_document(result.document.id)
    assert document is not None
    assert document.status is DocumentStatus.AWAITING_INDEXING
    pending_chunks = DocumentRepository(seeded.database).list_chunks(result.document.id)
    assert pending_chunks
    response = client.get(f"/api/v1/evidence/{pending_chunks[0].id}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "evidence_not_found"
