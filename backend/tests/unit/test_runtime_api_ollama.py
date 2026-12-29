"""Phase 7A diagnostics-API + Ollama-inspection + config/migration tests.

Covers: read-only ``GET /api/ps`` response validation (absent fields
are unknown, placement is never derived), coordinator inspection
states, the ``GET /api/v1/runtime`` shape/privacy/readiness contract,
runtime config validation, and the v5 -> v6 migration preserving
existing rows. Fake transports only — no real Ollama is contacted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ragbot.config import Settings
from ragbot.main import create_app
from ragbot.providers.ollama import (
    OllamaClient,
    OllamaError,
    OllamaUnavailable,
)
from ragbot.runtime.coordinator import RuntimeCoordinator
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.runtime.telemetry import (
    GPU_STATUSES,
    SystemTelemetryCollector,
    TelemetryService,
)
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.generation import GenerationRequestRepository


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


# ---------------------------------------------------------------------------
# Ollama /api/ps inspection
# ---------------------------------------------------------------------------


class _FakeTransport:
    def __init__(
        self,
        status: int = 200,
        body: dict[str, Any] | None = None,
        exc: BaseException | None = None,
    ) -> None:
        self._status = status
        self._body = body or {}
        self._exc = exc
        self.calls: list[tuple[str, str, Any, float]] = []

    def __call__(
        self, method: str, url: str, payload: Any, timeout: float
    ) -> tuple[int, dict[str, Any]]:
        self.calls.append((method, url, payload, timeout))
        if self._exc is not None:
            raise self._exc
        return self._status, self._body


def _client(settings: Settings, transport: _FakeTransport) -> OllamaClient:
    return OllamaClient(settings, transport=transport, timeout=3.0)  # type: ignore[arg-type]


def test_ps_valid_response_maps_only_supplied_fields(settings: Settings) -> None:
    transport = _FakeTransport(
        body={
            "models": [
                {
                    "name": "qwen2.5:3b",
                    "model": "qwen2.5:3b",
                    "size": 1_900_000_000,
                    "size_vram": 1_900_000_000,
                    "expires_at": "2026-12-29T05:00:00Z",
                },
                {"name": "embed-model", "size": True},  # bool size -> unknown
            ]
        }
    )
    models = _client(settings, transport).list_running_models()
    assert len(models) == 2
    first, second = models
    assert first.model == "qwen2.5:3b"
    assert first.size_bytes == 1_900_000_000
    assert first.size_vram_bytes == 1_900_000_000
    assert first.expires_at == "2026-12-29T05:00:00Z"
    assert second.model is None
    assert second.size_bytes is None  # bool rejected, not fabricated
    assert second.size_vram_bytes is None  # absent -> unknown
    payload = first.to_dict()
    assert set(payload) == {
        "name",
        "model",
        "size_bytes",
        "size_vram_bytes",
        "expires_at",
    }


def test_ps_is_read_only_single_get(settings: Settings) -> None:
    transport = _FakeTransport(body={"models": []})
    assert _client(settings, transport).list_running_models() == []
    assert len(transport.calls) == 1
    method, url, payload, timeout = transport.calls[0]
    assert method == "GET"
    assert url.endswith("/api/ps")
    assert payload is None  # inspection never sends a control payload
    assert timeout == 3.0
    # No load/pull/unload/reload/generate paths anywhere.
    assert not any(
        "pull" in called_url or "generate" in called_url or "embed" in called_url
        for _, called_url, _, _ in transport.calls
    )


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"models": "not-a-list"},
        {"models": [42]},
        {"models": [{"size": 123}]},  # neither name nor model
    ],
)
def test_ps_malformed_bodies_raise(settings: Settings, body: dict[str, Any]) -> None:
    client = _client(settings, _FakeTransport(body=body))
    with pytest.raises(OllamaError):
        client.list_running_models()


def test_ps_404_surfaces_status(settings: Settings) -> None:
    client = _client(settings, _FakeTransport(status=404, body={"error": "nope"}))
    with pytest.raises(OllamaError) as excinfo:
        client.list_running_models()
    assert excinfo.value.status == 404


def test_ps_unavailable_propagates(settings: Settings) -> None:
    client = _client(
        settings, _FakeTransport(exc=OllamaUnavailable("connection refused"))
    )
    with pytest.raises(OllamaUnavailable):
        client.list_running_models()


def _coordinator(
    settings: Settings, database: Database, client: OllamaClient | None
) -> RuntimeCoordinator:
    return RuntimeCoordinator(
        settings,
        database,
        metrics=RuntimeMetrics(),
        telemetry=TelemetryService(
            SystemTelemetryCollector(),
            enabled=False,  # type: ignore[arg-type]
        ),
        ollama_client=client,
    )


def test_coordinator_inspection_states(settings: Settings, database: Database) -> None:
    ok = _coordinator(
        settings,
        database,
        _client(
            settings, _FakeTransport(body={"models": [{"name": "m", "model": "m"}]})
        ),
    )
    assert ok.ollama_running_models()["status"] == "ok"
    assert ok.ollama_running_models()["models"][0]["model"] == "m"

    unsupported = _coordinator(
        settings, database, _client(settings, _FakeTransport(status=404, body={}))
    )
    assert unsupported.ollama_running_models()["status"] == "unsupported"

    unavailable = _coordinator(
        settings,
        database,
        _client(settings, _FakeTransport(exc=OllamaUnavailable("down"))),
    )
    state = unavailable.ollama_running_models()
    assert state["status"] == "unavailable"
    assert state["models"] is None

    unconfigured = _coordinator(settings, database, None)
    assert unconfigured.ollama_running_models()["status"] == "not_configured"


def test_coordinator_diagnostics_shape_and_offload_status(
    settings: Settings, database: Database
) -> None:
    coordinator = _coordinator(settings, database, None)
    diagnostics = coordinator.diagnostics()
    assert diagnostics["execution_mode"] == settings.execution_mode.value
    assert diagnostics["telemetry_enabled"] is False
    assert diagnostics["telemetry"] is None  # disabled -> unknown, not zeros
    assert diagnostics["coordination_status"] in {"ok", "degraded"}
    assert diagnostics["background_deferred"] is False
    assert diagnostics["active_generations"] == 0
    assert diagnostics["generation_slots"] == settings.generation_slots
    offload = diagnostics["offload"]
    assert offload["autonomous_controller"] == "not_implemented"
    assert offload["control"] == "unmanaged"
    # No adapter configured in this test: capabilities unknown, and
    # requested options are empty (never fabricated).
    assert offload["provider_capabilities"] is None
    assert offload["explicit_layer_control"] == "unknown"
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
            "ollama",
            "offload",
        ):
            assert key in body, key
        assert body["offload"]["autonomous_controller"] == "not_implemented"
        assert body["offload"]["control"] == "unmanaged"
        # Lifespan wires the real Ollama adapter: explicit layer
        # control is honestly unsupported; requested != observed.
        assert body["offload"]["explicit_layer_control"] == "unsupported"
        caps = body["offload"]["provider_capabilities"]
        assert caps["placement_management"] == "provider_managed"
        assert body["offload"]["active_profile"] is None
        assert body["offload"]["observed_placement"] is None
        assert body["execution_mode"] == settings.execution_mode.value
        assert body["generation_slots"] == settings.generation_slots
        assert body["ollama"]["status"] in {
            "ok",
            "unavailable",
            "unsupported",
            "not_configured",
        }
        telemetry = body["telemetry"]
        if telemetry is not None:
            assert telemetry["gpu"]["status"] in GPU_STATUSES
            # Unknown CPU% on a first sample is null, never a fake 0.0
            # claim manufactured by the endpoint.
            assert telemetry["cpu_percent"] is None or isinstance(
                telemetry["cpu_percent"], (int, float)
            )
        text = response.text
        # No filesystem paths, no env dumps, no secrets.
        assert str(tmp_path) not in text
        assert "RAG_" not in text
        assert "appdata" not in text
        # Readiness/liveness remain independent of this endpoint.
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
        }
    )
    assert custom.runtime_telemetry_history_size == 250
    assert custom.interactive_lease_ttl_seconds == 60
    assert custom.execution_mode.value == "cpu"


# ---------------------------------------------------------------------------
# Migration v5 -> v6 preserves existing data
# ---------------------------------------------------------------------------


def test_v6_to_v7_migration_preserves_rows(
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
        model="fake-qwen:2b",
    )

    # A pre-existing v6 lease row also survives.
    with database.connection() as conn:
        conn.execute(
            "INSERT INTO runtime_interactive_leases (id, request_id, owner, "
            "acquired_at, heartbeat_at, expires_at) VALUES ('lease-keep', "
            "'chat:req', 'api:req', '2026-12-29T00:00:00Z', "
            "'2026-12-29T00:00:00Z', '2099-01-01T00:00:00Z')"
        )

    # Roll the schema back to v6 shape, then re-run migrations to v7.
    with database.connection() as conn:
        conn.execute("DROP TABLE offload_benchmark_runs")
        conn.execute("DROP TABLE offload_profiles")
        conn.execute("DELETE FROM schema_migrations WHERE version = 7")
    assert database.schema_version() == 6

    assert database.initialize() == 7
    assert database.schema_version() == 7

    kept_chat = chats.get_chat(chat.id)
    assert kept_chat is not None and kept_chat.title == "Keep me"
    kept = requests.get_request("req-keep")
    assert kept is not None and kept.query == "preservation probe"
    with database.connection() as conn:
        assert (
            conn.execute("SELECT id FROM runtime_interactive_leases").fetchone()[0]
            == "lease-keep"
        )
        assert conn.execute("SELECT COUNT(*) FROM offload_profiles").fetchone()[0] == 0
        assert (
            conn.execute("SELECT COUNT(*) FROM offload_benchmark_runs").fetchone()[0]
            == 0
        )
    # Re-running initialize is idempotent.
    assert database.initialize() == 7
