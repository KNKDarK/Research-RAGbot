"""Live generation integration tests (marker: ``integration``).

Run explicitly (``pytest -m integration``) on a machine with local
Ollama (and, for the end-to-end test, Qdrant) already running. The
configured generation model must already be installed — these tests
never pull or download anything — and Qdrant resources are uniquely
named and cleaned up. Skips are NOT verification: only a passing run
against the real services counts.
"""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.generation.service import GenerationService
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.providers.ollama import OllamaClient
from ragbot.providers.qdrant import QdrantVectorIndex
from ragbot.retrieval.service import RetrievalService
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.states import DocumentStatus

pytestmark = pytest.mark.integration


def _require_generation(settings: Settings) -> OllamaClient:
    model = (settings.llm_model or "").strip()
    if not model:
        pytest.skip("RAG_LLM_MODEL is not configured in this environment")
    client = OllamaClient(settings, timeout=settings.generation_timeout_seconds)
    if not client.is_available():
        pytest.skip("local Ollama server is not reachable")
    if not client.is_model_available(model):
        pytest.skip(
            f"generation model {model!r} not installed locally; "
            "not pulling it (run `ollama pull` yourself to enable this test)"
        )
    return client


def test_real_ollama_streaming_with_exact_configured_model() -> None:
    settings = Settings.from_env()
    client = _require_generation(settings)
    pieces: list[str] = []
    saw_done = False
    for chunk in client.generate_stream(
        "Reply with exactly one short sentence stating that the test passed."
    ):
        pieces.append(chunk.text)
        saw_done = saw_done or chunk.done
    assert saw_done
    assert "".join(pieces).strip()


def test_real_end_to_end_generation_isolated(tmp_path: Path) -> None:
    # Unique alias + disposable appdata: never disturbs a real index.
    alias = f"ragbot_generation_test_alias_{uuid.uuid4().hex[:8]}"
    settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_QDRANT_COLLECTION_ALIAS": alias,
        }
    )
    generator_client = _require_generation(settings)
    embedder_client = OllamaClient(settings, timeout=settings.embedding_timeout_seconds)
    if not embedder_client.is_model_available(settings.embed_model):
        pytest.skip(
            f"embedding model {settings.embed_model!r} not installed locally; "
            "not pulling it"
        )
    qdrant = QdrantVectorIndex(settings, timeout=settings.qdrant_timeout_seconds)
    if not qdrant.is_available():
        pytest.skip("local Qdrant server is not reachable")

    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    active_collection: str | None = None
    try:
        source = tmp_path / "live-generation-paper.txt"
        source.write_text(
            "# Live Generation Check\n"
            "The zephyrquill turbine calibration protocol reduced measurement "
            "error by combining three independent sensor rigs. " * 4,
            encoding="utf-8",
        )
        importer = DocumentImportService(
            database, ContentAddressedFileStore(settings.resolved_files_dir)
        )
        result = importer.import_path(source, origin=DocumentOrigin.UPLOADED)
        IngestionWorker(database, settings).run_until_idle()
        IndexingWorker(
            database, settings, embedder=embedder_client, vector_index=qdrant
        ).run_until_idle()
        document = DocumentRepository(database).get_document(result.document.id)
        assert document is not None
        assert document.status is DocumentStatus.READY
        manifest = IndexManifestRepository(database).get_active()
        assert manifest is not None
        active_collection = manifest.collection_name

        chat = ChatRepository(database).create_chat(chat_id="live-chat")
        retrieval = RetrievalService(database, settings, embedder_client, qdrant)
        service = GenerationService(database, settings, retrieval, generator_client)
        prepared = service.prepare(
            chat_id=chat.id,
            query="How did the zephyrquill calibration protocol reduce error?",
            client_request_id="live-e2e-1",
        )
        events = list(service.stream(prepared))
        done = events[-1]
        assert done.__class__.__name__ == "StreamDone", events
        assert done.text.strip()  # type: ignore[attr-defined]
        messages = ChatRepository(database).list_messages(chat.id)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[1].status == "completed"
        assert messages[1].model == (settings.llm_model or "").strip()
    finally:
        if active_collection is not None:
            with contextlib.suppress(Exception):
                qdrant.delete_collection(active_collection)
