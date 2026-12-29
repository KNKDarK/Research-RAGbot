"""API foundation tests: health, readiness, lifespan, error envelope.

All tests run with temporary directories/databases and no model
bundle, Qdrant, or GPU present — services must be reported honestly
(``not_initialized`` before lifespan, ``unavailable`` when probed and
unreachable), never as ready from configuration alone.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from ragbot.config import Settings
from ragbot.main import create_app


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "appdata")})


def test_health_is_liveness_only_without_lifespan(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    client = TestClient(app)  # no lifespan: nothing initialized yet
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers.get("x-request-id")


def test_readiness_before_initialization_reports_uninitialized(
    tmp_path: Path,
) -> None:
    app = create_app(_settings(tmp_path))
    client = TestClient(app)
    response = client.get("/api/v1/health/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["dependencies"]["sqlite"]["status"] == "not_initialized"
    assert body["dependencies"]["embedding"]["status"] == "not_initialized"
    assert body["dependencies"]["qdrant"]["status"] == "not_initialized"
    # Nothing was created on disk merely by constructing the app.
    assert not (tmp_path / "appdata").exists()


def test_readiness_after_lifespan_reports_sqlite_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Readiness probes Qdrant live; patch the probe so the test is
    # independent of whatever happens to run on the test machine.
    # The embedded bundle is absent in the temp app-data dir, so
    # generation/embedding report blocked honestly.
    import ragbot.api.health as health_module

    monkeypatch.setattr(health_module, "_qdrant_available", lambda settings: False)
    settings = _settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        ready = client.get("/api/v1/health/ready")
        assert ready.status_code == 200
        body = ready.json()
        assert body["status"] == "ready"
        sqlite_dep = body["dependencies"]["sqlite"]
        assert sqlite_dep["status"] == "ready"
        assert sqlite_dep["schema_version"] == 8
        assert sqlite_dep["database_name"] == "ragbot.sqlite3"
        # Probed, unreachable here: reported honestly as unavailable,
        # never as ready from configuration alone. Overall readiness
        # stays SQLite-based so imports/status keep working.
        assert body["dependencies"]["embedding"]["status"] == "blocked"
        assert body["dependencies"]["qdrant"]["status"] == "unavailable"
        # No index has been activated in this fresh database yet.
        assert body["dependencies"]["index"]["status"] == "not_initialized"
        assert client.get("/api/v1/health").json() == {"status": "ok"}
        # Lifespan created the real layout inside the temp app-data dir.
        assert settings.resolved_database_path.is_file()
        assert settings.resolved_files_dir.is_dir()
        assert settings.resolved_runtime_dir.is_dir()
        assert app.state.database is not None
        assert app.state.ready is True
    # Shutdown released the database handle from application state.
    assert app.state.database is None
    assert app.state.ready is False


def test_unknown_route_uses_consistent_error_envelope(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        response = client.get("/api/v1/nope")
    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "not_found", "message": "Not Found", "details": None}
    }


def test_unhandled_error_uses_envelope_without_leaking_details(
    tmp_path: Path,
) -> None:
    app = create_app(_settings(tmp_path))

    @app.get("/_test/boom")
    def boom(request: Request) -> None:
        raise RuntimeError("sensitive internal detail")

    client = TestClient(app, raise_server_exceptions=False)
    with client:
        response = client.get("/_test/boom")
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    assert "sensitive" not in response.text


def test_validation_error_uses_envelope(tmp_path: Path) -> None:
    from pydantic import BaseModel

    class Payload(BaseModel):
        count: int

    app = create_app(_settings(tmp_path))

    @app.post("/_test/echo")
    def echo(payload: Payload) -> Payload:
        return payload

    with TestClient(app) as client:
        response = client.post("/_test/echo", json={"count": "not-an-int"})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["details"]["errors"]


def test_startup_shutdown_twice_against_same_database(tmp_path: Path) -> None:
    """Restarting re-runs idempotent migrations and stays healthy."""
    settings = _settings(tmp_path)
    for _ in range(2):
        app = create_app(settings)
        with TestClient(app) as client:
            assert client.get("/api/v1/health/ready").status_code == 200


def _capability_request(
    tmp_path: Path,
    *,
    supervisor: object = None,
    validation: object = None,
    provider: object = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                settings=_settings(tmp_path),
                embedded_supervisor=supervisor,
                embedded_bundle_validation=validation,
                embedding_provider=provider,
            )
        )
    )


def _generation_dep(
    tmp_path: Path, supervisor: object = None, validation: object = None
) -> object:
    import ragbot.api.health as health_module

    request = _capability_request(
        tmp_path, supervisor=supervisor, validation=validation
    )
    return health_module._generation_capability(request)  # type: ignore[arg-type]


def _generation_status(
    tmp_path: Path, supervisor: object = None, validation: object = None
) -> str:
    return _generation_dep(tmp_path, supervisor, validation).status  # type: ignore[attr-defined]


def _embedding_dep(tmp_path: Path, validation: object = None) -> object:
    import ragbot.api.health as health_module

    request = _capability_request(tmp_path, validation=validation)
    return health_module._embedding_capability(request)  # type: ignore[arg-type]


class _StubSupervisor:
    """Supervisor stand-in for generation-capability probes."""

    def __init__(self, *, artifact_ok: bool = True, state: str = "ready") -> None:
        self.artifact_ok = artifact_ok
        self.artifact_reasons: tuple[str, ...] = ("missing model.gguf",)
        self.model_id = "fake-qwen:2b"
        self.state = SimpleNamespace(value=state)


def test_generation_capability_no_supervisor_never_ready_from_presence(
    tmp_path: Path,
) -> None:
    # Acceptance: an existing bundle directory (even populated) with
    # no supervisor and no cached validation must NEVER report ready
    # — disk presence is not validation. No per-request re-checks.
    bundle_dir = tmp_path / "appdata" / "runtime-bundle"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "model.gguf").write_bytes(b"GGUF" + b"fake" * 8)
    (bundle_dir / "bundle-manifest.json").write_text("{}", encoding="utf-8")
    dep = _generation_dep(tmp_path)
    assert dep.status == "unavailable"  # type: ignore[attr-defined]
    assert "not initialized or validated" in (dep.detail or "")  # type: ignore[attr-defined]
    emb = _embedding_dep(tmp_path)
    assert emb.status == "unavailable"  # type: ignore[attr-defined]


def test_generation_capability_blocked_cache_never_ready(tmp_path: Path) -> None:
    # Corrupt/hash-mismatched artifacts as recorded by startup strict
    # validation: the fallback reports blocked with the blocker code,
    # never ready.
    from ragbot.runtime.bundle import (
        EMBEDDING_BLOCKED,
        MODEL_BLOCKED,
        BundleValidation,
        SectionResult,
    )

    cached = BundleValidation(
        manifest=None,
        generation=SectionResult(
            False,
            MODEL_BLOCKED,
            ("generation_model: SHA-256 mismatch for 'model.gguf'",),
        ),
        embedding=SectionResult(
            False,
            EMBEDDING_BLOCKED,
            ("embedding.artifact: SHA-256 mismatch for 'model.safetensors'",),
        ),
    )
    gen = _generation_dep(tmp_path, validation=cached)
    assert gen.status == "blocked"  # type: ignore[attr-defined]
    assert MODEL_BLOCKED in (gen.detail or "")  # type: ignore[attr-defined]
    assert "SHA-256 mismatch" in (gen.detail or "")  # type: ignore[attr-defined]
    emb = _embedding_dep(tmp_path, validation=cached)
    assert emb.status == "blocked"  # type: ignore[attr-defined]
    assert EMBEDDING_BLOCKED in (emb.detail or "")  # type: ignore[attr-defined]


def test_generation_capability_states(tmp_path: Path) -> None:
    assert _generation_status(tmp_path, _StubSupervisor(artifact_ok=False)) == "blocked"
    assert (
        _generation_status(tmp_path, _StubSupervisor(state="failed")) == "unavailable"
    )
    assert _generation_status(tmp_path, _StubSupervisor(state="ready")) == "ready"
    # Acceptance: starting/unloading are never presented as ready.
    assert _generation_status(tmp_path, _StubSupervisor(state="starting")) == "starting"
    assert (
        _generation_status(tmp_path, _StubSupervisor(state="unloading")) == "unloading"
    )
    # Stopped after valid initialization: request-serving ready
    # (cold-wake capable), explicitly not resident.
    stopped = _generation_dep(tmp_path, _StubSupervisor(state="stopped"))
    assert stopped.status == "ready"  # type: ignore[attr-defined]
    assert "cold-wake" in (stopped.detail or "")  # type: ignore[attr-defined]
    starting = _generation_dep(tmp_path, _StubSupervisor(state="starting"))
    assert "not yet resident" in (starting.detail or "")  # type: ignore[attr-defined]
    ready = _generation_dep(tmp_path, _StubSupervisor(state="ready"))
    assert "resident" in (ready.detail or "")  # type: ignore[attr-defined]


def test_stopped_supervisor_diagnostics_stay_honest(tmp_path: Path) -> None:
    # Acceptance: a valid-but-stopped supervisor reports
    # stopped / not resident in diagnostics (health cold-wake
    # semantics never leak into residency).
    from ragbot.runtime.supervisor import LaunchOptions, SidecarSupervisor

    supervisor = SidecarSupervisor(
        executable=tmp_path / "llama-server",
        model_path=tmp_path / "model.gguf",
        model_id="fake-qwen:2b",
        launch_options=LaunchOptions(cpu_threads=2),
        artifact_ok=True,
    )
    try:
        diagnostics = supervisor.diagnostics()
        assert diagnostics["state"] == "stopped"
        assert diagnostics["model_resident"] is False
        assert diagnostics["artifact_status"] == "ready"
    finally:
        supervisor.stop()
