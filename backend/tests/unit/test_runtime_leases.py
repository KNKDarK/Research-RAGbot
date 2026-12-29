"""Phase 7A durable interactive-lease tests.

Covers the SQLite lease repository (including visibility across two
independent connections — the cross-process mechanism), manager
heartbeat throttling/failure policy, the conservative background
gate, and lease acquire/release on every generation terminal path
(completed / cancelled / failed / disconnect) for both single-paper
and multi-paper services. Fake providers + temp SQLite only.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.generation.multi_paper import MultiPaperGenerationService
from ragbot.generation.service import GenerationService, StreamToken
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.providers.llama_cpp import LlamaCppError
from ragbot.reasoning.evidence import MultiPaperEvidenceService
from ragbot.retrieval.service import RetrievalService
from ragbot.runtime.leases import (
    InteractiveLeaseManager,
    LeaseBackgroundGate,
)
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.runtime_leases import RuntimeLeaseRepository
from tests.unit.fakes import FakeEmbedder, FakeGenerationProvider, FakeVectorIndex
from tests.unit.test_multi_paper_generation import ScriptedModel, _body

# ---------------------------------------------------------------------------
# Fixtures / world builders
# ---------------------------------------------------------------------------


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


def _chat(database: Database) -> str:
    return ChatRepository(database).create_chat(chat_id="chat-1", title="T").id


def _retrieval(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    metrics: RuntimeMetrics | None = None,
) -> RetrievalService:
    return RetrievalService(database, settings, embedder, vector_index, metrics=metrics)


def _single_service(
    database: Database,
    settings: Settings,
    retrieval: RetrievalService,
    generator: FakeGenerationProvider,
    *,
    metrics: RuntimeMetrics | None = None,
    lease_manager: InteractiveLeaseManager | None = None,
    cancel_events: dict[str, threading.Event] | None = None,
) -> GenerationService:
    return GenerationService(
        database,
        settings,
        retrieval,
        generator,
        metrics=metrics,
        lease_manager=lease_manager,
        cancel_events=cancel_events if cancel_events is not None else {},
        cancel_lock=threading.Lock(),
    )


# ---------------------------------------------------------------------------
# Repository (two independent connections == cross-process visibility)
# ---------------------------------------------------------------------------


def test_repository_across_two_connections(
    database: Database, settings: Settings
) -> None:
    other = Database(settings.resolved_database_path)
    repo_a = RuntimeLeaseRepository(database)
    repo_b = RuntimeLeaseRepository(other)

    record = repo_a.acquire(
        lease_id="lease-1", request_id="chat:req", owner="api:req", ttl_seconds=30
    )
    assert record is not None
    visible = repo_b.list_active()
    assert [row.id for row in visible] == ["lease-1"]
    assert visible[0].request_id == "chat:req"

    assert repo_b.heartbeat("lease-1", ttl_seconds=30) is True
    assert repo_b.release("lease-1") is True
    assert repo_b.list_active() == []
    # Releasing/heartbeating a released lease is a safe no-op.
    assert repo_b.release("lease-1") is False
    assert repo_a.heartbeat("lease-1", ttl_seconds=30) is False


def test_repository_heartbeat_extends_expiry(database: Database) -> None:
    repo = RuntimeLeaseRepository(database)
    repo.acquire(lease_id="l1", request_id="r", owner="o", ttl_seconds=2)
    before = repo.list_active()[0].expires_at
    time.sleep(0.05)
    assert repo.heartbeat("l1", ttl_seconds=30) is True
    after = repo.list_active()[0].expires_at
    assert after > before
    assert repo.list_active()[0].heartbeat_at >= repo.list_active()[0].acquired_at


def test_expired_lease_is_stale_and_reaped_on_acquire(database: Database) -> None:
    repo = RuntimeLeaseRepository(database)
    repo.acquire(lease_id="stale", request_id="r", owner="o", ttl_seconds=1)
    time.sleep(1.05)
    assert repo.list_active() == []  # expired rows never count as active
    assert repo.heartbeat("stale", ttl_seconds=30) is False  # cannot revive
    repo.acquire(lease_id="fresh", request_id="r2", owner="o", ttl_seconds=30)
    with database.connection() as conn:
        rows = conn.execute("SELECT id FROM runtime_interactive_leases").fetchall()
    assert [row[0] for row in rows] == ["fresh"]  # expired row reaped


def test_reap_expired_reports_count(database: Database) -> None:
    repo = RuntimeLeaseRepository(database)
    repo.acquire(lease_id="a", request_id="r", owner="o", ttl_seconds=1)
    repo.acquire(lease_id="b", request_id="r", owner="o", ttl_seconds=600)
    time.sleep(1.05)
    assert repo.reap_expired() == 1
    assert [row.id for row in repo.list_active()] == ["b"]


# ---------------------------------------------------------------------------
# Manager / gate
# ---------------------------------------------------------------------------


def test_manager_handle_heartbeat_throttle_and_release(
    database: Database, settings: Settings
) -> None:
    repo = RuntimeLeaseRepository(database)
    manager = InteractiveLeaseManager(repo, settings)
    handle = manager.acquire("chat:req", owner="api:req")
    assert handle is not None
    # Not yet due: returns True (lease alive) without touching the
    # repository — heartbeat_at does not move.
    assert handle.maybe_heartbeat() is True
    assert handle.maybe_heartbeat() is True
    before = repo.list_active()[0].heartbeat_at
    time.sleep(0.02)
    # Force the beat due by rewinding the handle's due-time.
    handle._next_beat = 0.0
    assert handle.maybe_heartbeat() is True
    assert repo.list_active()[0].heartbeat_at > before
    handle.release()
    assert repo.list_active() == []
    # After release, heartbeats are no-ops (never resurrect the lease).
    assert handle.maybe_heartbeat() is False
    handle.release()  # idempotent


def test_manager_acquire_failure_returns_none_and_records_metric(
    database: Database, settings: Settings
) -> None:
    class _BoomRepo(RuntimeLeaseRepository):
        def acquire(self, **kwargs: object) -> None:  # type: ignore[override]
            raise RuntimeError("synthetic storage failure")

    metrics = RuntimeMetrics()
    manager = InteractiveLeaseManager(_BoomRepo(database), settings, metrics)
    assert manager.acquire("chat:req", owner="api:req") is None
    assert metrics.coordination_failures == 1


def test_gate_defers_across_connections_and_recovers(
    database: Database, settings: Settings
) -> None:
    other = Database(settings.resolved_database_path)
    repo_writer = RuntimeLeaseRepository(database)
    gate = LeaseBackgroundGate(RuntimeLeaseRepository(other))
    assert gate.background_deferred() is False
    assert gate.active_lease_count() == 0

    repo_writer.acquire(
        lease_id="fg-1", request_id="chat:req", owner="api:req", ttl_seconds=30
    )
    assert gate.background_deferred() is True
    assert gate.active_lease_count() == 1

    repo_writer.release("fg-1")
    assert gate.background_deferred() is False


def test_gate_read_failure_defers_conservatively(database: Database) -> None:
    class _BoomRepo(RuntimeLeaseRepository):
        def list_active(self, **kwargs: object) -> list:  # type: ignore[override]
            raise RuntimeError("synthetic read failure")

    metrics = RuntimeMetrics()
    gate = LeaseBackgroundGate(_BoomRepo(database), metrics)
    # Conservative: unknown coordination state defers (never falsely
    # reports "not deferred" — and degraded status is observable via
    # the coordination-failure metric).
    assert gate.background_deferred() is True
    assert gate.active_lease_count() == 0
    assert metrics.coordination_failures >= 2


# ---------------------------------------------------------------------------
# Single-paper generation lease lifecycle
# ---------------------------------------------------------------------------


def test_single_prepare_acquires_and_completion_releases(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "paper.txt",
        b"# Methods\nzephyrquill turbine calibration results.",
    )
    metrics = RuntimeMetrics()
    repo = RuntimeLeaseRepository(database)
    manager = InteractiveLeaseManager(repo, settings, metrics)
    retrieval = _retrieval(database, settings, embedder, vector_index, metrics)
    generator = FakeGenerationProvider(["calibrated [E1].", " more [E1]."])
    service = _single_service(
        database,
        settings,
        retrieval,
        generator,
        metrics=metrics,
        lease_manager=manager,
    )

    prepared = service.prepare(
        chat_id=_chat(database),
        query="zephyrquill turbine calibration",
        client_request_id="req-1",
    )
    assert prepared.lease is not None
    active = repo.list_active()
    assert len(active) == 1
    assert active[0].request_id == "chat-1:req-1"

    events = list(service.stream(prepared))
    assert events[-1].status == "completed"  # type: ignore[attr-defined]
    assert repo.list_active() == []  # released on completion

    snapshot = metrics.snapshot()
    assert snapshot["generation_outcomes"]["completed"] == 1
    total = snapshot["operations"]["generation_total"]
    assert total["count"] == 1
    assert total["fragments_total_estimate"] == 2
    assert total["provider_eval_count_total"] == 7  # fake provider info
    assert snapshot["operations"]["generation_ttft"]["count"] == 1
    assert snapshot["operations"]["retrieval_total"]["count"] >= 1


def test_single_disconnect_releases_lease(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "paper.txt",
        b"# Methods\nzephyrquill turbine calibration results.",
    )
    metrics = RuntimeMetrics()
    repo = RuntimeLeaseRepository(database)
    manager = InteractiveLeaseManager(repo, settings, metrics)
    retrieval = _retrieval(database, settings, embedder, vector_index)
    generator = FakeGenerationProvider(["one [E1].", " two [E1].", " three"])
    service = _single_service(
        database,
        settings,
        retrieval,
        generator,
        metrics=metrics,
        lease_manager=manager,
    )
    prepared = service.prepare(
        chat_id=_chat(database),
        query="zephyrquill turbine calibration",
        client_request_id="req-disc",
    )
    assert repo.list_active() != []
    stream = service.stream(prepared)
    for event in stream:
        if isinstance(event, StreamToken):
            break
    stream.close()  # client disconnect -> GeneratorExit path
    assert repo.list_active() == []
    assert metrics.snapshot()["generation_outcomes"]["cancelled"] == 1


def test_single_cancel_releases_lease(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "paper.txt",
        b"# Methods\nzephyrquill turbine calibration results.",
    )
    metrics = RuntimeMetrics()
    repo = RuntimeLeaseRepository(database)
    manager = InteractiveLeaseManager(repo, settings, metrics)
    retrieval = _retrieval(database, settings, embedder, vector_index)
    generator = FakeGenerationProvider(["answer [E1]."])
    cancel_events: dict[str, threading.Event] = {}
    service = _single_service(
        database,
        settings,
        retrieval,
        generator,
        metrics=metrics,
        lease_manager=manager,
        cancel_events=cancel_events,
    )
    prepared = service.prepare(
        chat_id=_chat(database),
        query="zephyrquill turbine calibration",
        client_request_id="req-cancel",
    )
    # Cooperative cancellation already requested before streaming.
    cancel_events[prepared.request.id].set()
    events = list(service.stream(prepared))
    assert type(events[-1]).__name__ == "StreamCancelled"
    assert repo.list_active() == []
    assert metrics.snapshot()["generation_outcomes"]["cancelled"] == 1


def test_single_provider_failure_releases_lease(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "paper.txt",
        b"# Methods\nzephyrquill turbine calibration results.",
    )
    metrics = RuntimeMetrics()
    repo = RuntimeLeaseRepository(database)
    manager = InteractiveLeaseManager(repo, settings, metrics)
    retrieval = _retrieval(database, settings, embedder, vector_index)
    generator = FakeGenerationProvider([LlamaCppError("provider exploded")])
    service = _single_service(
        database,
        settings,
        retrieval,
        generator,
        metrics=metrics,
        lease_manager=manager,
    )
    prepared = service.prepare(
        chat_id=_chat(database),
        query="zephyrquill turbine calibration",
        client_request_id="req-fail",
    )
    events = list(service.stream(prepared))
    assert type(events[-1]).__name__ == "StreamError"
    assert repo.list_active() == []
    assert metrics.snapshot()["generation_outcomes"]["failed"] == 1


def test_single_coordination_failure_proceeds_without_lease(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "paper.txt",
        b"# Methods\nzephyrquill turbine calibration results.",
    )

    class _BoomRepo(RuntimeLeaseRepository):
        def acquire(self, **kwargs: object) -> None:  # type: ignore[override]
            raise RuntimeError("lease store down")

    metrics = RuntimeMetrics()
    manager = InteractiveLeaseManager(_BoomRepo(database), settings, metrics)
    retrieval = _retrieval(database, settings, embedder, vector_index)
    generator = FakeGenerationProvider(["calibrated [E1]."])
    service = _single_service(
        database,
        settings,
        retrieval,
        generator,
        metrics=metrics,
        lease_manager=manager,
    )
    prepared = service.prepare(
        chat_id=_chat(database),
        query="zephyrquill turbine calibration",
        client_request_id="req-nolease",
    )
    # No half-created state: generation proceeds lease-less, degraded
    # coordination is observable in metrics, nothing is falsely paused.
    assert prepared.lease is None
    assert metrics.coordination_failures >= 1
    events = list(service.stream(prepared))
    assert events[-1].status == "completed"  # type: ignore[attr-defined]
    assert metrics.snapshot()["generation_outcomes"]["completed"] == 1


def test_single_prepare_retrieval_failure_releases_lease(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "paper.txt",
        b"# Methods\nzephyrquill turbine calibration results.",
    )
    repo = RuntimeLeaseRepository(database)
    manager = InteractiveLeaseManager(repo, settings)

    class _ExplodingRetrieval:
        pass

    retrieval = _retrieval(database, settings, embedder, vector_index)
    Exploding = type(
        "ExplodingRetrieval",
        (),
        {
            "search": staticmethod(
                lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
            )
        },
    )
    service = _single_service(
        database,
        settings,
        Exploding(),
        generator=FakeGenerationProvider(),  # type: ignore[arg-type]
        lease_manager=manager,
    )
    assert retrieval is not None and _ExplodingRetrieval is not None
    with pytest.raises(RuntimeError):
        service.prepare(
            chat_id=_chat(database),
            query="zephyrquill turbine calibration",
            client_request_id="req-explode",
        )
    assert repo.list_active() == []  # no leaked lease on prepare failure


# ---------------------------------------------------------------------------
# Multi-paper generation lease lifecycle
# ---------------------------------------------------------------------------


def _mp_world(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    *,
    metrics: RuntimeMetrics,
    lease_manager: InteractiveLeaseManager,
    generator: ScriptedModel,
) -> tuple[MultiPaperGenerationService, str, str, str]:
    doc_a = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "a.txt",
        ("# Alpha\n" + _body("zephyrquill")).encode(),
    )
    doc_b = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "b.txt",
        ("# Beta\n" + _body("moonquartz")).encode(),
    )
    retrieval = _retrieval(database, settings, embedder, vector_index, metrics)
    evidence = MultiPaperEvidenceService(database, settings, retrieval, metrics=metrics)
    service = MultiPaperGenerationService(
        database,
        settings,
        retrieval,
        generator,  # type: ignore[arg-type]
        evidence,
        cancel_events={},
        cancel_lock=threading.Lock(),
        metrics=metrics,
        lease_manager=lease_manager,
    )
    return service, _chat(database), doc_a, doc_b


def test_multi_paper_lease_lifecycle_and_metrics(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    metrics = RuntimeMetrics()
    repo = RuntimeLeaseRepository(database)
    manager = InteractiveLeaseManager(repo, settings, metrics)
    model = ScriptedModel()
    service, chat_id, doc_a, doc_b = _mp_world(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        metrics=metrics,
        lease_manager=manager,
        generator=model,
    )
    prepared = service.prepare_multi_paper(
        chat_id=chat_id,
        query="Compare zephyrquill and moonquartz mechanisms.",
        document_ids=[doc_a, doc_b],
        subquestions=None,
        client_request_id="mp-1",
    )
    assert prepared.lease is not None
    assert len(repo.list_active()) == 1

    events = list(service.stream_multi_paper(prepared))
    assert events[-1].status == "completed"  # type: ignore[attr-defined]
    assert repo.list_active() == []  # released on completion

    snapshot = metrics.snapshot()
    assert snapshot["generation_outcomes"]["completed"] == 1
    # Notes extraction is metered separately from synthesis.
    assert snapshot["operations"]["notes_extraction"]["count"] >= 1
    assert snapshot["operations"]["generation_total"]["count"] == 1
    assert snapshot["operations"]["evidence_collection"]["count"] >= 1


def test_multi_paper_disconnect_releases_lease(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    metrics = RuntimeMetrics()
    repo = RuntimeLeaseRepository(database)
    manager = InteractiveLeaseManager(repo, settings, metrics)
    model = ScriptedModel(synthesis_script=["part one [E1].", " part two [E1]."])
    service, chat_id, doc_a, doc_b = _mp_world(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        metrics=metrics,
        lease_manager=manager,
        generator=model,
    )
    prepared = service.prepare_multi_paper(
        chat_id=chat_id,
        query="Compare zephyrquill and moonquartz mechanisms.",
        document_ids=[doc_a, doc_b],
        subquestions=None,
        client_request_id="mp-disc",
    )
    stream = service.stream_multi_paper(prepared)
    for event in stream:
        if isinstance(event, StreamToken):
            break
    stream.close()
    assert repo.list_active() == []
    assert metrics.snapshot()["generation_outcomes"]["cancelled"] == 1


def test_multi_paper_collection_failure_releases_lease_on_stream(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    metrics = RuntimeMetrics()
    repo = RuntimeLeaseRepository(database)
    manager = InteractiveLeaseManager(repo, settings, metrics)
    model = ScriptedModel()
    service, chat_id, doc_a, _doc_b = _mp_world(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        metrics=metrics,
        lease_manager=manager,
        generator=model,
    )
    prepared = service.prepare_multi_paper(
        chat_id=chat_id,
        query="Compare zephyrquill and moonquartz mechanisms.",
        document_ids=[doc_a, "doc-does-not-exist"],
        subquestions=None,
        client_request_id="mp-fail",
    )
    # Lease held across prepare (request persisted running) ...
    assert prepared.collection_error is not None
    assert len(repo.list_active()) == 1
    events = list(service.stream_multi_paper(prepared))
    assert type(events[-1]).__name__ == "StreamError"
    # ... released once the terminal error is streamed.
    assert repo.list_active() == []
    assert model.synthesis_calls == 0
