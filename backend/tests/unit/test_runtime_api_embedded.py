"""Runtime diagnostics-API + embedded-supervisor status + migration tests.

Covers the Phase 7A runtime endpoint shape after the embedded-runtime
migration: bounded embedded sidecar diagnostics (no paths, no layer
claims invented), config validation, and the v7 -> v8 migration that
preserves user data while staling historical external-provider
profiles. Fakes/stubs only — no real sidecar is launched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragbot.config import Settings
from ragbot.main import create_app
from ragbot.runtime.coordinator import RuntimeCoordinator
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.runtime.supervisor import LaunchOptions, SidecarSupervisor
from ragbot.runtime.telemetry import SystemTelemetryCollector, TelemetryService
from ragbot.storage.catalog import SettingsRepository
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.generation import GenerationRequestRepository
from ragbot.storage.offload_profiles import OffloadProfileRepository

GPU_STATUSES = {
    "ready",
    "unavailable",
    "unknown",
    "disabled",
    "error",
    "not_configured",
}


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "appdata")})


@pytest.fixture()
def database(settings: Settings) -> Database:
    db = Database(settings.resolved_database_path)
    db.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    return db


def _coordinator(
    settings: Settings,
    database: Database,
    supervisor: SidecarSupervisor | None = None,
) -> RuntimeCoordinator:
    return RuntimeCoordinator(
        settings,
        database,
        metrics=RuntimeMetrics(),
        telemetry=TelemetryService(
            SystemTelemetryCollector(),
            enabled=False,  # type: ignore[arg-type]
        ),
        supervisor=supervisor,
    )


def _blocked_supervisor(settings: Settings) -> SidecarSupervisor:
    return SidecarSupervisor(
        executable=settings.resolved_runtime_bundle_dir / "llama-server",
        model_path=settings.resolved_runtime_bundle_dir / "model.gguf",
        model_id=None,
        launch_options=LaunchOptions(cpu_threads=2),
        artifact_ok=False,
        artifact_reasons=("manifest: cannot read bundle-manifest.json",),
        idle_unload_seconds=settings.llama_idle_unload_seconds,
    )


def test_embedded_runtime_status_unconfigured(
    settings: Settings, database: Database
) -> None:
    coordinator = _coordinator(settings, database, None)
    status = coordinator.embedded_runtime_status()
    assert status["provider"] == "embedded_llamacpp"
    assert status["state"] == "not_configured"
    assert status["model_resident"] is False
    assert status["artifact_status"] == "MODEL_ARTIFACT_BLOCKED"
    assert status["observed_gpu_placement"] == "unknown"
    assert status["autonomous_offload"] == "not_implemented"


def test_embedded_runtime_status_is_path_free(
    settings: Settings, database: Database, tmp_path: Path
) -> None:
    coordinator = _coordinator(settings, database, _blocked_supervisor(settings))
    status = coordinator.embedded_runtime_status()
    assert status["state"] == "stopped"
    assert status["artifact_status"] == "MODEL_ARTIFACT_BLOCKED"
    assert status["model_resident"] is False
    assert status["requested_gpu_layers"] == 0
    assert status["idle_unload_enabled"] is True
    assert status["idle_unload_seconds"] == 120.0
    text = json.dumps(status)
    assert str(tmp_path) not in text
    assert "model.gguf" not in text  # reasons carry no artifact paths here


def test_coordinator_diagnostics_shape_and_offload_status(
    settings: Settings, database: Database
) -> None:
    coordinator = _coordinator(settings, database, _blocked_supervisor(settings))
    diagnostics = coordinator.diagnostics()
    assert diagnostics["execution_mode"] == settings.execution_mode.value
    assert diagnostics["telemetry_enabled"] is False
    assert diagnostics["telemetry"] is None  # disabled -> unknown, not zeros
    assert diagnostics["coordination_status"] in {"ok", "degraded"}
    assert diagnostics["background_deferred"] is False
    assert diagnostics["active_generations"] == 0
    assert diagnostics["generation_slots"] == settings.generation_slots
    runtime = diagnostics["generation_runtime"]
    assert runtime["provider"] == "embedded_llamacpp"
    assert runtime["artifact_status"] == "MODEL_ARTIFACT_BLOCKED"
    assert "ollama" not in diagnostics
    offload = diagnostics["offload"]
    assert offload["autonomous_controller"] == "not_implemented"
    assert offload["autonomous_offload"] == "not_implemented"
    assert offload["control"] == "unmanaged"
    # Adapter not configured in this coordinator: capabilities unknown,
    # requested options empty (never fabricated).
    assert offload["requested_gpu_layers"] == 0
    assert offload["embedded_runtime"]["provider"] == "embedded_llamacpp"
    assert offload["active_profile"] is None
    assert offload["requested_options"] == {}
    assert offload["observed_placement"] is None
    assert offload["compatible_verified_profiles"] == 0
    assert offload["last_benchmark"] is None
    assert offload["transition"]["state"] == "idle"
    assert offload["transition"]["last_error"] is None
    assert isinstance(diagnostics["metrics"]["operations"], dict)


# ---------------------------------------------------------------------------
# Runtime API endpoint
# ---------------------------------------------------------------------------


def test_runtime_endpoint_shape_and_privacy(settings: Settings, tmp_path: Path) -> None:
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/v1/runtime")
        assert response.status_code == 200
        body = response.json()
        for key in (
            "execution_mode",
            "telemetry_enabled",
            "coordination_status",
            "background_deferred",
            "active_interactive_leases",
            "active_generations",
            "generation_slots",
            "metrics",
            "telemetry",
            "generation_runtime",
            "offload",
        ):
            assert key in body, key
        assert "ollama" not in body
        assert body["offload"]["autonomous_controller"] == "not_implemented"
        assert body["offload"]["autonomous_offload"] == "not_implemented"
        assert body["offload"]["control"] == "unmanaged"
        # Lifespan wires the embedded adapter: layer requests are
        # launch-time and honestly supported; observed placement
        # stays unknown; default requested GPU layers are 0.
        assert body["offload"]["explicit_layer_control"] == "supported"
        caps = body["offload"]["provider_capabilities"]
        assert caps["provider"] == "embedded_llamacpp"
        assert caps["placement_management"] == "explicit"
        assert caps["placement_inspection"] is False
        assert body["offload"]["requested_gpu_layers"] == 0
        assert body["offload"]["active_profile"] is None
        assert body["offload"]["observed_placement"] is None
        assert body["execution_mode"] == settings.execution_mode.value
        assert body["generation_slots"] == settings.generation_slots
        runtime = body["generation_runtime"]
        assert runtime["provider"] == "embedded_llamacpp"
        assert runtime["observed_gpu_placement"] == "unknown"
        assert runtime["artifact_status"] == "MODEL_ARTIFACT_BLOCKED"
        telemetry = body["telemetry"]
        if telemetry is not None:
            assert telemetry["gpu"]["status"] in GPU_STATUSES
            assert telemetry["cpu_percent"] is None or isinstance(
                telemetry["cpu_percent"], (int, float)
            )
        text = response.text
        # No filesystem paths, no env dumps, no secrets.
        assert str(tmp_path) not in text
        assert "appdata" not in text
        assert client.get("/api/v1/health").status_code == 200


def test_runtime_endpoint_503_before_lifespan(settings: Settings) -> None:
    client = TestClient(create_app(settings))  # lifespan not entered
    response = client.get("/api/v1/runtime")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "http_error"


def test_runtime_endpoint_reflects_telemetry_toggle(tmp_path: Path) -> None:
    custom = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_RUNTIME_TELEMETRY_ENABLED": "false",
        }
    )
    with TestClient(create_app(custom)) as client:
        body = client.get("/api/v1/runtime").json()
        assert body["telemetry_enabled"] is False
        assert body["telemetry"] is None


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_runtime_config_defaults(settings: Settings) -> None:
    assert settings.runtime_telemetry_enabled is True
    assert settings.runtime_gpu_inspection_enabled is False
    assert settings.runtime_telemetry_history_size == 120
    assert settings.runtime_telemetry_interval_seconds == 5.0
    assert settings.interactive_lease_ttl_seconds == 30
    assert settings.interactive_lease_heartbeat_seconds == 10
    assert settings.background_poll_interval_seconds == 1.0
    assert settings.execution_mode.value == "auto"
    assert settings.llama_idle_unload_seconds == 120.0
    assert settings.num_ctx == 4096
    assert settings.num_predict == 768


@pytest.mark.parametrize(
    "env",
    [
        {"RAG_INTERACTIVE_LEASE_HEARTBEAT_SECONDS": "30"},  # == TTL
        {"RAG_INTERACTIVE_LEASE_HEARTBEAT_SECONDS": "45"},  # > TTL
        {"RAG_INTERACTIVE_LEASE_TTL_SECONDS": "4"},  # below minimum
        {"RAG_RUNTIME_TELEMETRY_HISTORY_SIZE": "0"},
        {"RAG_RUNTIME_TELEMETRY_HISTORY_SIZE": "1001"},
        {"RAG_RUNTIME_TELEMETRY_INTERVAL_SECONDS": "0"},
        {"RAG_BACKGROUND_POLL_INTERVAL_SECONDS": "0"},
        {"RAG_LLAMA_IDLE_UNLOAD_SECONDS": "5"},  # accidentally tiny
        {"RAG_LLAMA_IDLE_UNLOAD_SECONDS": "-120"},
        {"RAG_LLAMA_STARTUP_TIMEOUT_SECONDS": "0"},
        {"RAG_LLAMA_MAX_RESTART_ATTEMPTS": "99"},
        {"RAG_CPU_THREADS": "-1"},
    ],
)
def test_runtime_config_validation_rejects_bad_values(
    env: dict[str, str], tmp_path: Path
) -> None:
    merged = {"RAG_APP_DATA_DIR": str(tmp_path / "appdata"), **env}
    with pytest.raises(ValueError):
        Settings.from_env(merged)


def test_runtime_config_valid_overrides(tmp_path: Path) -> None:
    custom = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_RUNTIME_TELEMETRY_HISTORY_SIZE": "250",
            "RAG_INTERACTIVE_LEASE_TTL_SECONDS": "60",
            "RAG_INTERACTIVE_LEASE_HEARTBEAT_SECONDS": "15",
            "RAG_EXECUTION_MODE": "cpu",
            "RAG_LLAMA_IDLE_UNLOAD_SECONDS": "0",
            "RAG_CPU_THREADS": "6",
        }
    )
    assert custom.runtime_telemetry_history_size == 250
    assert custom.interactive_lease_ttl_seconds == 60
    assert custom.execution_mode.value == "cpu"
    assert custom.llama_idle_unload_seconds == 0.0  # explicit disable
    assert custom.cpu_threads == 6


# ---------------------------------------------------------------------------
# Migration v7 -> v8 preserves data, stales historical profiles
# ---------------------------------------------------------------------------


def test_v7_to_v8_migration_preserves_rows_and_stales_historical(
    database: Database, settings: Settings
) -> None:
    chats = ChatRepository(database)
    chat = chats.create_chat(chat_id="chat-keep", title="Keep me")
    chats.add_message(
        message_id="user-keep",
        chat_id=chat.id,
        role="user",
        content="preservation probe",
    )
    requests = GenerationRequestRepository(database)
    requests.create_request(
        request_id="req-keep",
        chat_id=chat.id,
        client_request_id="client-keep",
        user_message_id="user-keep",
        query="preservation probe",
        document_ids=None,
        origin="chat",
        evidence_limit=6,
        model="historical-model:2b",
    )
    repo = OffloadProfileRepository(database)
    historical = repo.upsert_profile(
        profile_id="profile-historical",
        provider="ollama",
        model="historical-model:2b",
        kind="provider_default",
        options={},
        num_ctx=8192,
        num_predict=1024,
        total_layers=None,
        requested_gpu_layers=None,
        hardware_fingerprint="cpu=8",
        runtime_version="0.0.0",
    )
    repo.update_state(historical.id, "verified")
    repo.record_benchmark(
        profile_id=historical.id,
        outcome="verified",
        failure_reason=None,
        warmup_count=1,
        measured_count=3,
        ttft_ms=10.0,
        total_ms=100.0,
        provider_load_duration_ms=None,
        provider_prompt_eval_count=None,
        provider_prompt_eval_duration_ms=None,
        provider_eval_count=None,
        provider_eval_duration_ms=None,
        provider_tokens_per_second=None,
        memory_before_bytes=None,
        memory_after_bytes=None,
        new_state="verified",
        benchmark_summary={"total_ms_median": 100.0},
    )
    kv = SettingsRepository(database)
    kv.set("offload.active_profile_id", historical.id)
    kv.set("offload.desired_profile_id", historical.id)
    with database.connection() as conn:
        conn.execute(
            "INSERT INTO runtime_interactive_leases (id, request_id, owner, "
            "acquired_at, heartbeat_at, expires_at) VALUES ('lease-keep', "
            "'chat:req', 'api:req', '2026-12-29T00:00:00Z', "
            "'2026-12-29T00:00:00Z', '2099-01-01T00:00:00Z')"
        )
        # Acceptance (e): documents/chunks/citations/jobs also survive.
        conn.execute(
            "INSERT INTO documents (id, collection_id, original_filename, "
            "content_hash, origin, status, embedding_model, index_version) "
            "VALUES ('doc-keep', 'default', 'paper.txt', "
            f"'{'a' * 64}', 'uploaded', 'ready', 'bge-m3', 'idx-historical')"
        )
        conn.execute(
            "INSERT INTO chunks (id, document_id, collection_id, ordinal, "
            '"text", original_filename, content_hash, parser_version, '
            "chunker_version, embedding_model, index_version, origin) "
            "VALUES ('chunk-keep', 'doc-keep', 'default', 0, 'kept text', "
            f"'paper.txt', '{'b' * 64}', 'p1', 'c1', 'bge-m3', "
            "'idx-historical', 'uploaded')"
        )
        conn.execute(
            "INSERT INTO message_citations (message_id, chunk_id, evidence_id) "
            "VALUES ('user-keep', 'chunk-keep', 'E1')"
        )
        conn.execute(
            "INSERT INTO ingestion_jobs (id, document_id, kind, status) "
            "VALUES ('job-keep', 'doc-keep', 'ingest', 'succeeded')"
        )
        # Rewind only the v8 bookkeeping row; re-running initialize
        # must re-apply v8 idempotently over the v7-shaped data.
        conn.execute("DELETE FROM schema_migrations WHERE version = 8")

    assert database.initialize() == 8
    assert database.schema_version() == 8

    kept_chat = chats.get_chat(chat.id)
    assert kept_chat is not None and kept_chat.title == "Keep me"
    kept = requests.get_request("req-keep")
    assert kept is not None and kept.query == "preservation probe"
    with database.connection() as conn:
        assert (
            conn.execute("SELECT id FROM runtime_interactive_leases").fetchone()[0]
            == "lease-keep"
        )
    # Historical profile + benchmark preserved, now stale/ineligible.
    stale = repo.get_profile(historical.id)
    assert stale is not None
    assert stale.state == "stale"
    assert stale.provider == "ollama"
    assert repo.latest_run(historical.id) is not None
    assert kv.get("offload.active_profile_id") is None
    assert kv.get("offload.desired_profile_id") is None
    with database.connection() as conn:
        assert (
            conn.execute(
                "SELECT status FROM documents WHERE id = 'doc-keep'"
            ).fetchone()[0]
            == "ready"
        )
        assert tuple(
            conn.execute(
                "SELECT embedding_model, index_version FROM chunks "
                "WHERE id = 'chunk-keep'"
            ).fetchone()
        ) == ("bge-m3", "idx-historical")
        assert (
            conn.execute(
                "SELECT evidence_id FROM message_citations "
                "WHERE message_id = 'user-keep'"
            ).fetchone()[0]
            == "E1"
        )
        assert (
            conn.execute(
                "SELECT status FROM ingestion_jobs WHERE id = 'job-keep'"
            ).fetchone()[0]
            == "succeeded"
        )
    # Re-running initialize is idempotent.
    assert database.initialize() == 8
