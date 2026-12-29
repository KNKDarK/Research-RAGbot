"""Phase 7B idle-transition barrier tests (fake adapter, temp DBs).

Covers: no transition during active generation, atomic admission
vs transition start, entrants bounded-waiting then receiving
``runtime_transitioning``, deterministic concurrent-transition
rejection, previous-profile restoration on apply failure,
unsupported kinds reported honestly, pending-intent application at
idle boundaries, startup restore rules, background lease
coordination during transition, and barrier release on every
generation terminal path (incl. disconnect) for single + MP.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.generation.multi_paper import MultiPaperGenerationService
from ragbot.generation.service import GenerationService, StreamToken
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.reasoning.evidence import MultiPaperEvidenceService
from ragbot.retrieval.service import RetrievalService
from ragbot.runtime.coordinator import (
    ProfileTransitionError,
    RuntimeCoordinator,
    RuntimeTransitioning,
    TransitionInProgress,
)
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.runtime.telemetry import SystemTelemetryCollector, TelemetryService
from ragbot.storage.catalog import SettingsRepository
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.offload_profiles import OffloadProfileRepository
from ragbot.storage.runtime_leases import RuntimeLeaseRepository
from tests.unit.fakes import FakeEmbedder, FakeGenerationProvider, FakeVectorIndex
from tests.unit.test_multi_paper_generation import ScriptedModel, _body
from tests.unit.test_offload_benchmark import FakeAdapter


def _settings(tmp_path: Path, **overrides: str) -> Settings:
    env = {
        "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
        "RAG_LLM_MODEL": "fake-model:1b",
        "RAG_EMBED_MODEL": "fake-embed",
        **overrides,
    }
    return Settings.from_env(env)


def _database(settings: Settings) -> Database:
    db = Database(settings.resolved_database_path)
    db.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    return db


def _coordinator(
    settings: Settings, database: Database, adapter: FakeAdapter
) -> RuntimeCoordinator:
    return RuntimeCoordinator(
        settings,
        database,
        metrics=RuntimeMetrics(),
        telemetry=TelemetryService(
            SystemTelemetryCollector(),
            enabled=False,  # type: ignore[arg-type]
        ),
        adapter=adapter,
    )


def _seed_profile(
    repo: OffloadProfileRepository,
    coordinator: RuntimeCoordinator,
    settings: Settings,
    profile_id: str,
    *,
    state: str = "verified",
    kind: str = "provider_default",
) -> Any:
    profile = repo.upsert_profile(
        profile_id=profile_id,
        provider="fake",
        model="fake-model:1b",
        kind=kind,
        options={},
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict,
        total_layers=None,
        requested_gpu_layers=None,
        hardware_fingerprint=coordinator.current_fingerprint(),
        runtime_version="v1",
    )
    if state != "unverified":
        repo.update_state(profile.id, state)
    return profile


@pytest.fixture()
def world(tmp_path: Path) -> tuple[Settings, Database, FakeAdapter, RuntimeCoordinator]:
    settings = _settings(tmp_path, RAG_PROFILE_TRANSITION_WAIT_SECONDS="0.3")
    database = _database(settings)
    adapter = FakeAdapter(production=True, catalog=["fake-model:1b"])
    coordinator = _coordinator(settings, database, adapter)
    return settings, database, adapter, coordinator


def _applied(coordinator: RuntimeCoordinator) -> str | None:
    diagnostics = coordinator.diagnostics()
    active = diagnostics["offload"]["active_profile"]
    return active["id"] if active else None


# -- basic transitions ---------------------------------------------------------


def test_transition_happy_path_and_idempotent(
    world: tuple[Settings, Database, FakeAdapter, RuntimeCoordinator],
) -> None:
    settings, database, _adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    profile = _seed_profile(repo, coordinator, settings, "profile-a")

    outcome = coordinator.transition_to(profile.id)
    assert outcome.applied is True
    assert outcome.experimental is False
    assert _applied(coordinator) == profile.id
    kv = SettingsRepository(database)
    assert kv.get("offload.active_profile_id") == profile.id

    again = coordinator.transition_to(profile.id)
    assert again.applied is True
    assert _applied(coordinator) == profile.id


def test_transition_rejects_unverified_then_experimental(
    world: tuple[Settings, Database, FakeAdapter, RuntimeCoordinator],
) -> None:
    settings, database, _adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    profile = _seed_profile(
        repo, coordinator, settings, "profile-u", state="unverified"
    )

    with pytest.raises(ProfileTransitionError):
        coordinator.transition_to(profile.id)
    assert _applied(coordinator) is None

    outcome = coordinator.transition_to(profile.id, experimental=True)
    assert outcome.experimental is True
    diagnostics = coordinator.diagnostics()
    assert diagnostics["offload"]["active_profile"]["experimental"] is True


def test_transition_rejects_stale_even_experimental(
    world: tuple[Settings, Database, FakeAdapter, RuntimeCoordinator],
) -> None:
    settings, database, _adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    profile = _seed_profile(repo, coordinator, settings, "profile-s", state="stale")
    with pytest.raises(ProfileTransitionError):
        coordinator.transition_to(profile.id, experimental=True)
    assert _applied(coordinator) is None
    assert coordinator.diagnostics()["offload"]["transition"]["last_error"]


def test_transition_unsupported_kind_reported_honestly(
    world: tuple[Settings, Database, FakeAdapter, RuntimeCoordinator],
) -> None:
    settings, database, adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    good = _seed_profile(repo, coordinator, settings, "profile-good")
    coordinator.transition_to(good.id)

    cpu = _seed_profile(
        repo, coordinator, settings, "profile-cpu", kind="cpu_requested"
    )
    # The fake adapter accepts any kind structurally; make it refuse
    # CPU profiles the way the Ollama adapter does.
    real_apply = adapter.apply_profile

    def refusing(profile: Any) -> dict[str, Any]:
        if profile.kind != "provider_default":
            from ragbot.runtime.capabilities import UnsupportedProfileError

            raise UnsupportedProfileError("explicit layer control unsupported")
        return real_apply(profile)

    adapter.apply_profile = refusing  # type: ignore[method-assign]
    with pytest.raises(ProfileTransitionError):
        coordinator.transition_to(cpu.id)
    assert _applied(coordinator) == good.id  # previous profile preserved
    last_error = coordinator.diagnostics()["offload"]["transition"]["last_error"]
    assert last_error and "unsupported" in last_error


def test_transition_apply_failure_restores_previous(
    world: tuple[Settings, Database, FakeAdapter, RuntimeCoordinator],
) -> None:
    settings, database, adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    first = _seed_profile(repo, coordinator, settings, "profile-first")
    second = _seed_profile(repo, coordinator, settings, "profile-second")
    coordinator.transition_to(first.id)

    adapter.fail_apply_once_for = second.id
    with pytest.raises(ProfileTransitionError):
        coordinator.transition_to(second.id)
    assert _applied(coordinator) == first.id
    assert adapter.applied[-1] == first.id  # rollback re-applied previous


def test_transition_unknown_profile(world: Any) -> None:
    _, _, _, coordinator = world
    with pytest.raises(ProfileTransitionError):
        coordinator.transition_to("profile-missing")


# -- barrier semantics ------------------------------------------------------------


def test_active_generation_blocks_transition(
    world: tuple[Settings, Database, FakeAdapter, RuntimeCoordinator],
) -> None:
    settings, database, _adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    profile = _seed_profile(repo, coordinator, settings, "profile-a")

    token = coordinator.enter_generation()
    with pytest.raises(ProfileTransitionError):
        coordinator.transition_to(profile.id, wait_seconds=0.2)
    assert _applied(coordinator) is None  # generation never interrupted
    token.release()

    coordinator.transition_to(profile.id, wait_seconds=1.0)
    assert _applied(coordinator) == profile.id


def test_entrant_waits_bounded_then_runtime_transitioning(
    world: tuple[Settings, Database, FakeAdapter, RuntimeCoordinator],
) -> None:
    settings, database, adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    profile = _seed_profile(repo, coordinator, settings, "profile-a")
    block = threading.Event()
    adapter._apply_block = block

    errors: list[BaseException] = []

    def run_transition() -> None:
        try:
            coordinator.transition_to(profile.id, wait_seconds=5.0)
        except BaseException as exc:  # noqa: BLE001 - captured for assertion below
            errors.append(exc)

    thread = threading.Thread(target=run_transition)
    thread.start()
    # Background coordination lease is held while applying.
    lease_repo = RuntimeLeaseRepository(database)
    deadline_spins = 0
    while not lease_repo.list_active() and deadline_spins < 200:
        deadline_spins += 1
        threading.Event().wait(0.01)
    active_leases = lease_repo.list_active()
    assert active_leases and active_leases[0].owner == "profile-transition"

    with pytest.raises(RuntimeTransitioning):
        coordinator.enter_generation()
    block.set()
    thread.join(timeout=10)
    assert not errors
    assert _applied(coordinator) == profile.id
    assert lease_repo.list_active() == []
    token = coordinator.enter_generation()
    token.release()


def test_concurrent_transition_rejected_deterministically(
    world: tuple[Settings, Database, FakeAdapter, RuntimeCoordinator],
) -> None:
    settings, database, adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    first = _seed_profile(repo, coordinator, settings, "profile-first")
    second = _seed_profile(repo, coordinator, settings, "profile-second")
    block = threading.Event()
    adapter._apply_block = block

    def run_transition() -> None:
        coordinator.transition_to(first.id, wait_seconds=5.0)

    thread = threading.Thread(target=run_transition)
    thread.start()
    lease_repo = RuntimeLeaseRepository(database)
    spins = 0
    while not lease_repo.list_active() and spins < 200:
        spins += 1
        threading.Event().wait(0.01)
    with pytest.raises(TransitionInProgress):
        coordinator.transition_to(second.id, wait_seconds=0)
    block.set()
    thread.join(timeout=10)
    assert _applied(coordinator) == first.id


# -- pending intent + startup ---------------------------------------------------------


def test_pending_intent_applies_at_idle_admission(
    world: tuple[Settings, Database, FakeAdapter, RuntimeCoordinator],
) -> None:
    settings, database, _adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    target = _seed_profile(repo, coordinator, settings, "profile-target")

    holder = coordinator.enter_generation()
    coordinator.record_activation_intent(target.id, experimental=False)
    # Busy: intent stays pending, nothing applied yet.
    assert _applied(coordinator) is None
    second = coordinator.enter_generation()
    assert _applied(coordinator) is None
    second.release()
    holder.release()

    token = coordinator.enter_generation()
    assert _applied(coordinator) == target.id
    token.release()
    kv = SettingsRepository(database)
    assert kv.get("offload.desired_profile_id") is None  # consumed


def test_startup_restore_verified_only(world: Any, tmp_path: Path) -> None:
    settings, database, _adapter, coordinator = world
    repo = OffloadProfileRepository(database)
    verified = _seed_profile(repo, coordinator, settings, "profile-v")
    kv = SettingsRepository(database)
    kv.set("offload.active_profile_id", verified.id)
    kv.set("offload.active_profile_experimental", False)

    restored = _coordinator(settings, database, FakeAdapter(production=True))
    restored.restore_at_startup()
    assert _applied(restored) == verified.id

    # Experimental selections are never auto-restored.
    experimental = _seed_profile(
        repo, coordinator, settings, "profile-e", state="unverified"
    )
    kv.set("offload.active_profile_id", experimental.id)
    kv.set("offload.active_profile_experimental", True)
    restored_exp = _coordinator(settings, database, FakeAdapter(production=True))
    restored_exp.restore_at_startup()
    assert _applied(restored_exp) is None

    # Incompatible context (different num_ctx) is not restored.
    other_settings = _settings(tmp_path, RAG_NUM_CTX="4096")
    kv.set("offload.active_profile_id", verified.id)
    kv.set("offload.active_profile_experimental", False)
    restored_incompat = _coordinator(
        other_settings, database, FakeAdapter(production=True)
    )
    restored_incompat.restore_at_startup()
    assert _applied(restored_incompat) is None


# -- generation lifecycle integration ---------------------------------------------------


def _seed_doc(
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


def _generation_world(
    tmp_path: Path,
) -> tuple[Settings, Database, FakeAdapter, RuntimeCoordinator, RetrievalService, str]:
    settings = _settings(tmp_path, RAG_PROFILE_TRANSITION_WAIT_SECONDS="0.3")
    database = _database(settings)
    adapter = FakeAdapter(production=True, catalog=["fake-model:1b"])
    coordinator = _coordinator(settings, database, adapter)
    embedder = FakeEmbedder(dimension=4)
    vector_index = FakeVectorIndex()
    doc_id = _seed_doc(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "paper.txt",
        b"# Methods\nzephyrquill turbine calibration results.",
    )
    retrieval = RetrievalService(database, settings, embedder, vector_index)
    ChatRepository(database).create_chat(chat_id="chat-1", title="T")
    return settings, database, adapter, coordinator, retrieval, doc_id


def test_single_generation_holds_barrier_until_terminal(tmp_path: Path) -> None:
    settings, database, _adapter, coordinator, retrieval, _doc = _generation_world(
        tmp_path
    )
    repo = OffloadProfileRepository(database)
    target = _seed_profile(repo, coordinator, settings, "profile-target")
    generator = FakeGenerationProvider(["calibrated [E1]."])
    gate = threading.Event()
    generator.gate = gate
    service = GenerationService(
        database,
        settings,
        retrieval,
        generator,
        lease_manager=coordinator.lease_manager,
        coordinator=coordinator,
        cancel_events={},
        cancel_lock=threading.Lock(),
    )
    prepared = service.prepare(
        chat_id="chat-1",
        query="zephyrquill turbine calibration",
        client_request_id="req-barrier",
    )
    # Mid-preparation/stream counts as active: transition cannot start.
    with pytest.raises(ProfileTransitionError):
        coordinator.transition_to(target.id, wait_seconds=0.2)

    collected: list[Any] = []

    def drain() -> None:
        collected.extend(service.stream(prepared))

    thread = threading.Thread(target=drain)
    thread.start()
    gate.wait(timeout=5)  # stream is parked inside the provider gate
    with pytest.raises(ProfileTransitionError):
        coordinator.transition_to(target.id, wait_seconds=0.2)
    gate.set()
    thread.join(timeout=10)
    assert collected and collected[-1].status == "completed"  # type: ignore[attr-defined]

    coordinator.transition_to(target.id, wait_seconds=1.0)
    assert _applied(coordinator) == target.id


def test_single_disconnect_releases_barrier(tmp_path: Path) -> None:
    settings, database, _adapter, coordinator, retrieval, _doc = _generation_world(
        tmp_path
    )
    repo = OffloadProfileRepository(database)
    target = _seed_profile(repo, coordinator, settings, "profile-target")
    generator = FakeGenerationProvider(["one [E1].", " two [E1]."])
    service = GenerationService(
        database,
        settings,
        retrieval,
        generator,
        lease_manager=coordinator.lease_manager,
        coordinator=coordinator,
        cancel_events={},
        cancel_lock=threading.Lock(),
    )
    prepared = service.prepare(
        chat_id="chat-1",
        query="zephyrquill turbine calibration",
        client_request_id="req-disc",
    )
    stream = service.stream(prepared)
    for event in stream:
        if isinstance(event, StreamToken):
            break
    stream.close()  # disconnect: GeneratorExit must not leak the barrier
    coordinator.transition_to(target.id, wait_seconds=1.0)
    assert _applied(coordinator) == target.id


def test_multi_paper_counts_as_active_work(tmp_path: Path) -> None:
    settings = _settings(tmp_path, RAG_PROFILE_TRANSITION_WAIT_SECONDS="0.3")
    database = _database(settings)
    adapter = FakeAdapter(production=True, catalog=["fake-model:1b"])
    coordinator = _coordinator(settings, database, adapter)
    repo = OffloadProfileRepository(database)
    target = _seed_profile(repo, coordinator, settings, "profile-target")

    embedder = FakeEmbedder(dimension=4)
    vector_index = FakeVectorIndex()
    doc_a = _seed_doc(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "a.txt",
        ("# Alpha\n" + _body("zephyrquill")).encode(),
    )
    doc_b = _seed_doc(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "b.txt",
        ("# Beta\n" + _body("moonquartz")).encode(),
    )
    retrieval = RetrievalService(database, settings, embedder, vector_index)
    evidence = MultiPaperEvidenceService(database, settings, retrieval)
    model = ScriptedModel(synthesis_script=["part one [E1].", " part two [E1]."])
    service = MultiPaperGenerationService(
        database,
        settings,
        retrieval,
        model,
        evidence,  # type: ignore[arg-type]
        cancel_events={},
        cancel_lock=threading.Lock(),
        lease_manager=coordinator.lease_manager,
        coordinator=coordinator,
    )
    chat_id = ChatRepository(database).create_chat(chat_id="chat-1", title="T").id
    prepared = service.prepare_multi_paper(
        chat_id=chat_id,
        query="Compare zephyrquill and moonquartz mechanisms.",
        document_ids=[doc_a, doc_b],
        subquestions=None,
        client_request_id="mp-barrier",
    )
    with pytest.raises(ProfileTransitionError):
        coordinator.transition_to(target.id, wait_seconds=0.2)
    stream = service.stream_multi_paper(prepared)
    for event in stream:
        if isinstance(event, StreamToken):
            break
    stream.close()  # disconnect mid-synthesis releases the barrier
    coordinator.transition_to(target.id, wait_seconds=1.0)
    assert _applied(coordinator) == target.id
