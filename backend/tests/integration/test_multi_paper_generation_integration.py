"""Live multi-paper synthesis integration test (marker: ``integration``).

Run explicitly (``pytest -m integration``) on a machine with local
Ollama and Qdrant already running, the exact configured generation
and embedding models already installed (never pulled here), and a
disposable appdata/Qdrant alias created for this test only. Skips
cleanly when any prerequisite is missing — a skip is NOT
verification of live multi-paper behaviour.
"""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.generation.multi_paper import MultiPaperGenerationService
from ragbot.generation.service import GenerationService, StreamDone
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.providers.ollama import OllamaClient
from ragbot.reasoning.evidence import MultiPaperEvidenceService
from ragbot.retrieval.service import RetrievalService
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.states import GenerationRequestStatus

pytestmark = pytest.mark.integration


def _require_model(settings: Settings, model: str | None, *, what: str) -> OllamaClient:
    tag = (model or "").strip()
    if not tag:
        pytest.skip(f"{what} model is not configured in this environment")
    client = OllamaClient(settings, timeout=settings.generation_timeout_seconds)
    if not client.is_available():
        pytest.skip("local Ollama server is not reachable")
    if not client.is_model_available(tag):
        pytest.skip(
            f"{what} model {tag!r} not installed locally; "
            "not pulling it (install it yourself to enable this test)"
        )
    return client


def test_real_multi_paper_synthesis_isolated(tmp_path: Path) -> None:
    # Unique alias + disposable appdata: never touches a real index.
    alias = f"ragbot_mp_test_alias_{uuid.uuid4().hex[:8]}"
    settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_QDRANT_COLLECTION_ALIAS": alias,
        }
    )
    generator_client = _require_model(settings, settings.llm_model, what="generation")
    embedder_client = _require_model(settings, settings.embed_model, what="embedding")

    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    manifests = IndexManifestRepository(database)
    try:
        incoming = tmp_path / "incoming"
        incoming.mkdir()
        importer = DocumentImportService(
            database, ContentAddressedFileStore(settings.resolved_files_dir)
        )
        document_ids: list[str] = []
        for name, topic in (("a.txt", "zephyrquill"), ("b.txt", "quixotically")):
            path = incoming / name
            path.write_text(
                f"# Paper {name}\nThe {topic} calibration study reports "
                "carefully measured synthetic results with stated limits.\n",
                encoding="utf-8",
            )
            result = importer.import_path(path, origin=DocumentOrigin.UPLOADED)
            document_ids.append(result.document.id)
        IngestionWorker(database, settings).run_until_idle()
        IndexingWorker(
            database, settings, embedder=embedder_client, vector_index=_qdrant(settings)
        ).run_until_idle()

        retrieval = RetrievalService(
            database, settings, embedder_client, _qdrant(settings)
        )
        evidence = MultiPaperEvidenceService(database, settings, retrieval)
        chats = ChatRepository(database)
        chat = chats.create_chat(title="mp-integration-test")
        # Single-paper service exists only to share slots/registry in
        # the real wiring; construct the multi-paper service directly.
        _base = GenerationService(database, settings, retrieval, generator_client)
        service = MultiPaperGenerationService(
            database,
            settings,
            retrieval,
            generator_client,
            evidence,
            slots=_base._slots,
            cancel_events=_base._cancel_events,
            cancel_lock=_base._cancel_lock,
        )
        prepared = service.prepare_multi_paper(
            chat_id=chat.id,
            query="What does the calibration study report?",
            document_ids=document_ids,
            subquestions=None,
            client_request_id="mp-integration-1",
        )
        events = list(service.stream_multi_paper(prepared))
        done = next((e for e in events if isinstance(e, StreamDone)), None)
        assert done is not None, events
        assert done.text.strip()
        assert done.status == GenerationRequestStatus.COMPLETED.value
        record = service._requests.get_request(done.request_id)
        assert record is not None
        assert record.mode == "multi_paper"
        assert record.status is GenerationRequestStatus.COMPLETED
    finally:
        active = manifests.get_active()
        if active is not None:
            with contextlib.suppress(Exception):
                _qdrant(settings).delete_collection(active.collection_name)
        database.close()


def _qdrant(settings: Settings):  # type: ignore[no-untyped-def]
    from ragbot.providers.qdrant import QdrantVectorIndex

    return QdrantVectorIndex(settings, timeout=settings.qdrant_timeout_seconds)
