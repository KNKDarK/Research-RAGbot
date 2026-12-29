"""GenerationService orchestration tests (Phase 4B).

Real RetrievalService over seeded temp SQLite + FakeVectorIndex;
FakeGenerationProvider with scripted fragments/failures. Covers the
honest-persistence matrix: completed / no-evidence / degraded /
failed (before & mid-stream) / cancelled / disconnect / idempotent
replay / conflict / busy / in-progress / reconcile.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.generation.service import (
    ChatNotFound,
    ClientRequestConflict,
    GenerationBusy,
    GenerationNotConfigured,
    GenerationService,
    PreparedGeneration,
    ReplayPrepared,
    RequestInProgress,
    StreamCancelled,
    StreamDone,
    StreamError,
    StreamEvidence,
    StreamStatus,
    StreamToken,
)
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.providers.base import GenerationChunk
from ragbot.providers.llama_cpp import LlamaCppError, LlamaCppUnavailable
from ragbot.retrieval.service import (
    RetrievalIndexUnavailable,
    RetrievalService,
)
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.generation import GenerationRequestRepository
from ragbot.storage.records import GenerationRequestRecord
from ragbot.storage.states import GenerationRequestStatus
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
def generator() -> FakeGenerationProvider:
    return FakeGenerationProvider(["The turbine was calibrated [E1]."])


@pytest.fixture()
def retrieval(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> RetrievalService:
    return RetrievalService(database, settings, embedder, vector_index)


@pytest.fixture()
def service(
    database: Database,
    settings: Settings,
    retrieval: RetrievalService,
    generator: FakeGenerationProvider,
) -> GenerationService:
    return GenerationService(database, settings, retrieval, generator)


@pytest.fixture()
def chat_id(database: Database) -> str:
    return ChatRepository(database).create_chat(chat_id="chat-1", title="T").id


def _seed(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    name: str,
    content: bytes,
) -> str:
    incoming = tmp_path / "incoming"
    incoming.mkdir(exist_ok=True)
    path = incoming / name
    path.write_bytes(content)
    importer = DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    )
    result = importer.import_path(path, origin=DocumentOrigin.UPLOADED)
    IngestionWorker(database, settings).run_until_idle()
    IndexingWorker(
        database, settings, embedder=embedder, vector_index=vector_index
    ).run_until_idle()
    return result.document.id


def _seeded_doc(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> str:
    return _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "paper.txt",
        b"# Methods\nzephyrquill turbine calibration results and notes.",
    )


def _events(service: GenerationService, prepared: object) -> list:
    return list(service.stream(prepared))  # type: ignore[arg-type]


def _request_record(database: Database) -> GenerationRequestRecord:
    rows = GenerationRequestRepository(database).list_by_chat("chat-1")
    assert len(rows) == 1
    return rows[0]


# -- happy path ----------------------------------------------------------------------------


def test_completed_answer_persists_messages_and_citations(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    generator: FakeGenerationProvider,
    chat_id: str,
) -> None:
    document_id = _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    prepared = service.prepare(
        chat_id=chat_id,
        query="zephyrquill turbine calibration",
        client_request_id="req-1",
    )
    assert isinstance(prepared, PreparedGeneration)
    events = _events(service, prepared)

    kinds = [type(event).__name__ for event in events]
    assert kinds[0] == "StreamStatus" and events[0].stage == "accepted"
    assert isinstance(events[1], StreamEvidence)
    assert events[1].mappings[0].document_id == document_id
    assert isinstance(events[2], StreamStatus) and events[2].stage == "generating"
    assert isinstance(events[3], StreamToken)
    done: StreamDone = events[-1]  # type: ignore[assignment]
    assert isinstance(done, StreamDone)
    assert done.status == "completed"
    assert done.text == "The turbine was calibrated [E1]."
    assert [c.label for c in done.citations] == ["E1"]
    assert done.citations[0].document_id == document_id
    assert done.invalid_labels == ()
    assert done.provider_info == {"eval_count": 7}
    assert generator.calls == 1
    assert "zephyrquill" in generator.prompts[0]
    assert "[Evidence E1]" in generator.prompts[0]
    assert "<<<" in generator.prompts[0]

    chats = ChatRepository(database)
    messages = chats.list_messages(chat_id)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[1].status == "completed"
    assert messages[1].model == "fake-qwen:2b"
    assert messages[1].content == done.text
    citations = chats.list_citations(messages[1].id)
    assert [(c.evidence_id, c.chunk_id) for c in citations] == [
        ("E1", done.citations[0].chunk_id)
    ]
    record = _request_record(database)
    assert record.status is GenerationRequestStatus.COMPLETED
    assert record.assistant_message_id == messages[1].id
    assert record.model == "fake-qwen:2b"


def test_invalid_citations_warned_never_persisted_as_sources(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    generator: FakeGenerationProvider,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    generator.script = ["Answer [E1] plus invented [E9] and repeat [E1]."]
    prepared = service.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-inv"
    )
    events = _events(service, prepared)
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert [c.label for c in done.citations] == ["E1"]
    assert done.invalid_labels == ("E9",)
    assert any("invalid citation" in w for w in done.warnings)
    # Raw text retains the invalid label (not rewritten), but only E1 persisted.
    assert "[E9]" in done.text
    chats = ChatRepository(database)
    assistant = chats.list_messages(chat_id)[1]
    assert [c.evidence_id for c in chats.list_citations(assistant.id)] == ["E1"]


# -- no evidence / degraded ---------------------------------------------------------------------


def test_no_evidence_never_calls_model_and_completes_deterministically(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    generator: FakeGenerationProvider,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    prepared = service.prepare(
        chat_id=chat_id,
        query="zephyrquill",
        client_request_id="req-none",
        document_ids=["no-such-document"],
    )
    events = _events(service, prepared)
    assert generator.calls == 0
    stages = [e.stage for e in events if isinstance(e, StreamStatus)]
    assert stages == ["accepted", "no_evidence"]
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.text == "Insufficient evidence in the selected papers."
    assert done.citations == ()
    messages = ChatRepository(database).list_messages(chat_id)
    assert messages[1].content == done.text
    assert messages[1].status == "completed"
    assert messages[1].model is None  # deterministic answer: no model used
    assert _request_record(database).status is GenerationRequestStatus.COMPLETED


def test_degraded_retrieval_warns_but_still_generates(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    generator: FakeGenerationProvider,
    retrieval: RetrievalService,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    vector_index.available = False
    svc = GenerationService(database, settings, retrieval, generator)
    prepared = svc.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-deg"
    )
    events = _events(svc, prepared)
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.degraded_retrieval is True
    assert any("retrieval degraded" in w for w in done.warnings)
    assert done.citations  # lexical evidence still cited


# -- provider failures ----------------------------------------------------------------------------


def test_provider_failure_before_tokens_persists_failed_without_assistant(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    generator: FakeGenerationProvider,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    generator.script = [LlamaCppUnavailable("connection refused")]
    prepared = service.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-fail0"
    )
    events = _events(service, prepared)
    error = events[-1]
    assert isinstance(error, StreamError)
    assert error.code == "provider_unavailable"
    assert error.retryable is True
    assert not any(isinstance(e, StreamDone) for e in events)
    messages = ChatRepository(database).list_messages(chat_id)
    assert [m.role for m in messages] == ["user"]  # nothing generated
    record = _request_record(database)
    assert record.status is GenerationRequestStatus.FAILED
    assert "connection refused" in (record.error_message or "")


def test_provider_failure_mid_stream_persists_partial_as_failed(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    generator: FakeGenerationProvider,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    generator.script = ["partial answ", LlamaCppError("boom", status=500)]
    prepared = service.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-fail1"
    )
    events = _events(service, prepared)
    assert isinstance(events[-1], StreamError)
    assert events[-1].code == "provider_error"
    assert events[-1].retryable is True  # HTTP 500
    assert not any(isinstance(e, StreamDone) for e in events)
    messages = ChatRepository(database).list_messages(chat_id)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[1].content == "partial answ"
    assert messages[1].status == "failed"
    assert "boom" in (messages[1].error_message or "")
    assert ChatRepository(database).list_citations(messages[1].id) == []
    assert _request_record(database).status is GenerationRequestStatus.FAILED


def test_empty_completion_is_failed_not_completed(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    generator: FakeGenerationProvider,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    generator.script = ["", "  "]
    prepared = service.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-empty"
    )
    events = _events(service, prepared)
    assert isinstance(events[-1], StreamError)
    assert "empty completion" in events[-1].message
    assert _request_record(database).status is GenerationRequestStatus.FAILED


# -- cancellation / disconnect ----------------------------------------------------------------------


class _GatedProvider(FakeGenerationProvider):
    """Yields fragment 1, blocks on gate, then yields fragment 2."""

    def __init__(self) -> None:
        super().__init__([])
        self.entered = threading.Event()
        self.gate = threading.Event()

    def generate_stream(self, prompt: str):  # type: ignore[no-untyped-def]
        self.calls += 1
        self.prompts.append(prompt)

        def gen():  # type: ignore[no-untyped-def]
            try:
                self.entered.set()
                yield GenerationChunk(text="first part ")
                self.gate.wait(timeout=10)
                yield GenerationChunk(text="second part")
                yield GenerationChunk(text="", done=True, info={})
            finally:
                self.closed = True

        return gen()


def _gated_service(
    database: Database,
    settings: Settings,
    retrieval: RetrievalService,
) -> tuple[GenerationService, _GatedProvider]:
    provider = _GatedProvider()
    return GenerationService(database, settings, retrieval, provider), provider


def test_cancellation_between_fragments_persists_partial_cancelled(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    svc, provider = _gated_service(database, settings, retrieval)
    prepared = svc.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-cancel"
    )
    assert isinstance(prepared, PreparedGeneration)
    collected: list = []
    errors: list[BaseException] = []

    def consume() -> None:
        try:
            collected.extend(svc.stream(prepared))  # type: ignore[arg-type]
        except BaseException as exc:  # noqa: BLE001 - failure surface for asserts
            errors.append(exc)

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    assert provider.entered.wait(timeout=5)
    record = svc.request_cancel(prepared.request.id)
    assert record.status is GenerationRequestStatus.RUNNING  # signal set
    provider.gate.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert errors == []
    assert not any(isinstance(e, StreamDone) for e in collected)
    cancelled = collected[-1]
    assert isinstance(cancelled, StreamCancelled)
    assert cancelled.partial_text == "first part "
    messages = ChatRepository(database).list_messages(chat_id)
    assert messages[1].content == "first part "
    assert messages[1].status == "cancelled"
    assert _request_record(database).status is GenerationRequestStatus.CANCELLED
    assert provider.closed is True


def test_client_disconnect_persists_partial_as_cancelled(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    generator: FakeGenerationProvider,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    generator.script = ["alpha ", "beta ", "gamma"]
    prepared = service.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-disc"
    )
    stream = service.stream(prepared)  # type: ignore[arg-type]
    seen_tokens = []
    for event in stream:
        if isinstance(event, StreamToken):
            seen_tokens.append(event.text)
            break
    stream.close()  # simulate client disconnect
    assert seen_tokens == ["alpha "]
    messages = ChatRepository(database).list_messages(chat_id)
    assert messages[1].content == "alpha "
    assert messages[1].status == "cancelled"
    record = _request_record(database)
    assert record.status is GenerationRequestStatus.CANCELLED
    assert "client disconnected" in (record.error_message or "")
    assert generator.closed is True


# -- idempotency -------------------------------------------------------------------------------------


def test_retry_same_client_request_id_replays_without_duplicates(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    generator: FakeGenerationProvider,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    first = service.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-retry"
    )
    first_events = _events(service, first)
    done = first_events[-1]
    assert isinstance(done, StreamDone)
    calls_after_first = generator.calls

    replay = service.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-retry"
    )
    assert isinstance(replay, ReplayPrepared)
    replay_events = _events(service, replay)
    assert generator.calls == calls_after_first  # model not called again
    replay_done = replay_events[-1]
    assert isinstance(replay_done, StreamDone)
    assert replay_done.assistant_message_id == done.assistant_message_id
    assert replay_done.text == done.text
    messages = ChatRepository(database).list_messages(chat_id)
    assert [m.role for m in messages] == ["user", "assistant"]


def test_client_request_id_reuse_with_different_payload_conflicts(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    prepared = service.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-conflict"
    )
    _events(service, prepared)
    with pytest.raises(ClientRequestConflict):
        service.prepare(
            chat_id=chat_id,
            query="a different question entirely",
            client_request_id="req-conflict",
        )


def test_running_same_client_request_id_is_in_progress_and_slot_busy(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    svc, provider = _gated_service(database, settings, retrieval)
    prepared = svc.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-busy"
    )
    iterator = svc.stream(prepared)  # type: ignore[arg-type]
    # Advance until the provider is blocked on the gate (slot held).
    for event in iterator:
        if isinstance(event, StreamToken):
            break
    assert provider.entered.is_set()
    with pytest.raises(RequestInProgress):
        svc.prepare(chat_id=chat_id, query="zephyrquill", client_request_id="req-busy")
    with pytest.raises(GenerationBusy):
        svc.prepare(chat_id=chat_id, query="zephyrquill", client_request_id="req-other")
    provider.gate.set()
    list(iterator)  # drain to completion, releasing the slot


# -- configuration / preconditions ------------------------------------------------------------------------


def test_missing_model_configuration_blocks_only_generation(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
    generator: FakeGenerationProvider,
    chat_id: str,
) -> None:
    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    unconfigured = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(settings.app_data_dir),
            "RAG_EMBED_MODEL": "fake-embed",
        }
    )
    # No embedded bundle in the temp app-data dir, and the provider
    # reports no model identity: generation is blocked, search is not.
    generator.model_id = None  # type: ignore[assignment]
    svc = GenerationService(database, unconfigured, retrieval, generator)
    with pytest.raises(GenerationNotConfigured):
        svc.prepare(chat_id=chat_id, query="zephyrquill", client_request_id="req-nocfg")
    # Retrieval/search unaffected by missing generation configuration.
    assert retrieval.search("zephyrquill").count >= 1
    assert generator.calls == 0


def test_unknown_chat_rejected_before_retrieval(
    database: Database,
    settings: Settings,
    retrieval: RetrievalService,
    generator: FakeGenerationProvider,
    service: GenerationService,
) -> None:
    with pytest.raises(ChatNotFound):
        service.prepare(
            chat_id="no-such-chat",
            query="zephyrquill",
            client_request_id="req-nochat",
        )
    assert generator.calls == 0


def test_index_unavailable_propagates_without_persisting_messages(
    database: Database,
    settings: Settings,
    service: GenerationService,
    chat_id: str,
) -> None:
    assert IndexManifestRepository(database).get_active() is None
    with pytest.raises(RetrievalIndexUnavailable):
        service.prepare(
            chat_id=chat_id, query="zephyrquill", client_request_id="req-noidx"
        )
    assert ChatRepository(database).list_messages(chat_id) == []
    assert GenerationRequestRepository(database).list_by_chat(chat_id) == []


def test_scope_reaches_retrieval_unchanged(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    service: GenerationService,
    chat_id: str,
) -> None:
    doc_a = _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    doc_b = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "other.txt",
        b"# Other\nzephyrquill in another document entirely.",
    )
    prepared = service.prepare(
        chat_id=chat_id,
        query="zephyrquill",
        client_request_id="req-scope",
        document_ids=[doc_b],
    )
    assert isinstance(prepared, PreparedGeneration)
    assert {item.document_id for item in prepared.evidence} == {doc_b}
    assert doc_a != doc_b
    _events(service, prepared)  # drain; releases slot


def test_startup_reconciliation_marks_running_interrupted(
    database: Database,
    service: GenerationService,
    chat_id: str,
) -> None:
    chats = ChatRepository(database)
    user = chats.add_message(
        message_id="user-1", chat_id=chat_id, role="user", content="hi?"
    )
    requests = GenerationRequestRepository(database)
    record = requests.create_request(
        request_id="req-orphan",
        chat_id=chat_id,
        client_request_id="req-orphan",
        user_message_id=user.id,
        query="hi?",
        document_ids=None,
        origin=None,
        evidence_limit=None,
        model="fake-qwen:2b",
    )
    assert record.status is GenerationRequestStatus.RUNNING
    assert service.reconcile_interrupted() == 1
    reconciled = requests.get_request("req-orphan")
    assert reconciled is not None
    assert reconciled.status is GenerationRequestStatus.INTERRUPTED
    # Reconciliation is idempotent.
    assert service.reconcile_interrupted() == 0


def test_cancel_unknown_request_raises_key_error(service: GenerationService) -> None:
    with pytest.raises(KeyError):
        service.request_cancel("no-such-request")


class _AdmissionWatchingProvider(FakeGenerationProvider):
    """Records coordinator admissions at provider-stream close time.

    Acceptance (c): stream cleanup (provider finally) must finish
    BEFORE the coordinator admission is released, so a profile
    transition cannot pass the idle barrier while generation is
    still closing.
    """

    def __init__(self, coordinator: object) -> None:
        super().__init__(["alpha ", "beta"])
        self._coordinator = coordinator
        self.admissions_at_close: list[int] = []

    def generate_stream(self, prompt: str):  # type: ignore[no-untyped-def]
        self.calls += 1
        self.prompts.append(prompt)

        def gen():  # type: ignore[no-untyped-def]
            try:
                yield GenerationChunk(text="alpha ")
                yield GenerationChunk(text="beta")
                yield GenerationChunk(text="", done=True, info={})
            finally:
                self.closed = True
                self.admissions_at_close.append(
                    self._coordinator.active_admissions  # type: ignore[attr-defined]
                )

        return gen()


def test_stream_cleanup_precedes_admission_release_on_disconnect(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
    chat_id: str,
) -> None:
    from ragbot.runtime.coordinator import RuntimeCoordinator
    from ragbot.runtime.metrics import RuntimeMetrics
    from ragbot.runtime.telemetry import SystemTelemetryCollector, TelemetryService

    _seeded_doc(tmp_path, database, settings, embedder, vector_index)
    coordinator = RuntimeCoordinator(
        settings,
        database,
        metrics=RuntimeMetrics(),
        telemetry=TelemetryService(SystemTelemetryCollector(), enabled=False),
    )
    provider = _AdmissionWatchingProvider(coordinator)
    service = GenerationService(
        database, settings, retrieval, provider, coordinator=coordinator
    )
    prepared = service.prepare(
        chat_id=chat_id, query="zephyrquill", client_request_id="req-ordering"
    )
    assert isinstance(prepared, PreparedGeneration)
    assert coordinator.active_admissions == 1

    events = service.stream(prepared)
    # Consume until the provider stream is open (first token), then
    # simulate client disconnect: close() raises GeneratorExit at
    # the service yield point and runs its finally block.
    saw_token = False
    for event in events:
        if getattr(event, "text", "") == "alpha ":
            saw_token = True
            break
    assert saw_token
    events.close()

    assert provider.closed is True
    # Admission still held while the provider stream finalized...
    assert provider.admissions_at_close == [1]
    # ...and released only afterwards.
    assert coordinator.active_admissions == 0
