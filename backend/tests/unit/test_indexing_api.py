"""Phase 3 API tests: readiness index states + index status endpoint.

Probes are monkeypatched/faked — deterministic on any machine,
whether or not real Qdrant happens to be running.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import ragbot.api.health as health_module
import ragbot.api.indexing as indexing_module
from ragbot.config import Settings
from ragbot.ingestion.indexing import IndexingService, build_components
from ragbot.main import create_app
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import Database
from tests.unit.fakes import FakeEmbedder, FakeVectorIndex


@pytest.fixture()
def api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, Settings, FakeVectorIndex]]:
    vector_index = FakeVectorIndex()
    fake_embedder = FakeEmbedder(dimension=4)
    fake_embedder.artifact_ok = True  # type: ignore[attr-defined]
    monkeypatch.setattr(health_module, "_qdrant_available", lambda s: True)
    monkeypatch.setattr(
        indexing_module,
        "QdrantVectorIndex",
        lambda settings, timeout=None: vector_index,
    )
    settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_EMBED_MODEL": "fake-embed",
        }
    )
    app = create_app(settings)
    with TestClient(app) as client:
        # Health derives fingerprint identity from the live embedding
        # provider; substitute the deterministic fake for the blocked
        # production provider (no bundle in the temp app-data dir).
        app.state.embedding_provider = fake_embedder
        yield client, settings, vector_index


def _seed_active_manifest(
    database: Database, settings: Settings, vector_index: FakeVectorIndex
) -> object:
    # Health/ops compute components from the live embedding provider
    # identity; the seeding embedder uses the same FakeEmbedder
    # defaults the fixture installed on app.state.
    embedder = FakeEmbedder(4, model="fake-embed")
    service = IndexingService(database, settings, embedder, vector_index)
    return service.ensure_active_index()


def test_readiness_index_not_initialized_without_manifest(api) -> None:
    client, _settings, _vi = api
    body = client.get("/api/v1/health/ready").json()
    assert body["dependencies"]["index"]["status"] == "not_initialized"
    # Probes patched reachable: embedding/qdrant report ready honestly.
    assert body["dependencies"]["embedding"]["status"] == "ready"
    assert body["dependencies"]["qdrant"]["status"] == "ready"


def test_readiness_index_ready_with_active_manifest(
    api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, settings, vector_index = api
    app = client.app  # type: ignore[attr-defined]
    active = _seed_active_manifest(app.state.database, settings, vector_index)
    monkeypatch_target = vector_index.alias_target(settings.qdrant_collection_alias)
    assert monkeypatch_target == active.collection_name  # type: ignore[attr-defined]
    monkeypatch.setattr(
        health_module,
        "_alias_target",
        lambda s: vector_index.alias_target(s.qdrant_collection_alias),
    )
    body = client.get("/api/v1/health/ready").json()
    index_dep = body["dependencies"]["index"]
    assert index_dep["status"] == "ready"
    assert index_dep["index_version"] == active.index_version  # type: ignore[attr-defined]


def test_readiness_index_unavailable_when_provider_down(
    api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, settings, vector_index = api
    app = client.app  # type: ignore[attr-defined]
    _seed_active_manifest(app.state.database, settings, vector_index)
    monkeypatch.setattr(health_module, "_qdrant_available", lambda s: False)
    body = client.get("/api/v1/health/ready").json()
    assert body["dependencies"]["index"]["status"] == "unavailable"
    assert "qdrant" in body["dependencies"]["index"]["detail"]
    # Overall still ready: SQLite up, imports/status keep working.
    assert body["status"] == "ready"


def test_readiness_index_rebuild_required_on_config_mismatch(api) -> None:
    client, settings, vector_index = api
    app = client.app  # type: ignore[attr-defined]
    _seed_active_manifest(app.state.database, settings, vector_index)
    # Change the live embedding provider identity: the active
    # index fingerprint no longer matches the configured provider.
    other = FakeEmbedder(4, model="different-model")
    other.artifact_ok = True  # type: ignore[attr-defined]
    app.state.embedding_provider = other
    body = client.get("/api/v1/health/ready").json()
    assert body["dependencies"]["index"]["status"] == "rebuild_required"


def test_readiness_index_not_configured_when_dimension_missing(api) -> None:
    client, settings, _vi = api
    app = client.app  # type: ignore[attr-defined]
    manifests = IndexManifestRepository(app.state.database)
    manifests.create_manifest(
        manifest_id="m1",
        index_version="idx-manual",
        embedding_model="fake-embed",
        collection_name="ragbot-idx-manual",
        vector_dimension=None,
        status="active",
        metadata={"components": build_components(settings, dimension=4).to_dict()},
    )
    body = client.get("/api/v1/health/ready").json()
    assert body["dependencies"]["index"]["status"] == "not_configured"


def test_index_status_endpoint_without_active_index(api) -> None:
    client, _settings, _vi = api
    response = client.get("/api/v1/index/status")
    assert response.status_code == 200
    body = response.json()
    assert body["active"] is None
    assert body["configured_embedding_model"] == "fake-embed"
    assert body["config_matches"] is None
    assert body["rebuild_required"] is False
    assert body["maintenance_mode"] is False
    assert body["qdrant_reachable"] is True  # fake
    assert body["ready_documents"] == 0


def test_index_status_endpoint_with_active_index(api) -> None:
    client, settings, vector_index = api
    app = client.app  # type: ignore[attr-defined]
    active = _seed_active_manifest(app.state.database, settings, vector_index)
    response = client.get("/api/v1/index/status")
    assert response.status_code == 200
    body = response.json()
    assert body["active"]["index_version"] == active.index_version  # type: ignore[attr-defined]
    assert body["active"]["collection_name"] == active.collection_name  # type: ignore[attr-defined]
    assert body["active"]["vector_dimension"] == 4
    assert body["active"]["embedding_model"] == "fake-embed"
    assert body["config_matches"] is True
    assert body["rebuild_required"] is False
    assert body["alias_target"] == active.collection_name  # type: ignore[attr-defined]
    assert body["active_index_points"] == 0


def test_index_status_uninitialized_database_returns_503(tmp_path: Path) -> None:
    settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "appdata")})
    app = create_app(settings)
    client = TestClient(app)  # lifespan not run
    response = client.get("/api/v1/index/status")
    assert response.status_code == 503
    assert "not initialized" in response.json()["error"]["message"]


def test_health_liveness_never_probes(api, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _settings, _vi = api

    def explode(settings):  # pragma: no cover - must never be called
        raise AssertionError("liveness probed a dependency")

    monkeypatch.setattr(health_module, "_qdrant_available", explode)
    assert client.get("/api/v1/health").json() == {"status": "ok"}
