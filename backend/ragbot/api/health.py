"""Liveness and readiness endpoints (Phase 3 indexing awareness).

``GET /api/v1/health`` is process liveness only: it touches no
dependency and therefore returns ``ok`` whenever the process serves
HTTP at all. It never contacts Ollama/Qdrant.

``GET /api/v1/health/ready`` reports *actual* dependency states:

* ``sqlite`` — initialized+migrated (application lifespan) or not;
* ``ollama`` / ``qdrant`` — probed live (short timeout) once the
  database is initialized: ``ready`` or ``unavailable`` (never
  reported ready from configuration alone);
* ``index`` — indexing capability derived from the active manifest
  plus live probes: ``ready`` | ``unavailable`` | ``not_configured``
  | ``not_initialized`` | ``rebuild_required``.

Overall readiness stays SQLite-based: degraded indexing capability
is reported, but document import/status APIs keep working without
Ollama/Qdrant. Before the lifespan runs (database uninitialized),
every dependency reports ``not_initialized`` and nothing is probed.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ragbot.config import Settings
from ragbot.ingestion.indexing import build_components
from ragbot.providers.ollama import OllamaClient, OllamaError
from ragbot.providers.qdrant import QdrantError, QdrantVectorIndex
from ragbot.providers.reranking import LocalCrossEncoderReranker
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import fts5_available
from ragbot.storage.records import IndexManifestStatus

__all__ = ["HealthResponse", "ReadinessResponse", "router"]

router = APIRouter(prefix="/api/v1/health", tags=["health"])

#: Budget for readiness probes (separate from provider data timeouts).
PROBE_TIMEOUT_SECONDS = 2.0


def _ollama_available(settings: Settings) -> bool:
    return OllamaClient(settings, timeout=PROBE_TIMEOUT_SECONDS).is_available()


def _qdrant_available(settings: Settings) -> bool:
    return QdrantVectorIndex(settings, timeout=PROBE_TIMEOUT_SECONDS).is_available()


def _alias_target(settings: Settings) -> str | None:
    """Collection the configured alias points to (None if unset/errored)."""
    try:
        return QdrantVectorIndex(settings, timeout=PROBE_TIMEOUT_SECONDS).alias_target(
            settings.qdrant_collection_alias
        )
    except QdrantError:
        return None


class HealthResponse(BaseModel):
    status: str


class DependencyStatus(BaseModel):
    status: str
    detail: str | None = None
    schema_version: int | None = None
    database_name: str | None = None
    index_version: str | None = None


class ReadinessResponse(BaseModel):
    status: str
    dependencies: dict[str, DependencyStatus]


@router.get("", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


def _index_capability(
    request: Request, *, ollama_up: bool, qdrant_up: bool
) -> DependencyStatus:
    settings: Settings = request.app.state.settings
    database: Any = request.app.state.database
    manifests = IndexManifestRepository(database)
    active = manifests.get_active()
    if active is None:
        return DependencyStatus(
            status="not_initialized", detail="no active index manifest"
        )
    if active.vector_dimension is None:
        return DependencyStatus(
            status="not_configured",
            detail=(
                f"active index {active.index_version!r} has no recorded "
                "vector dimension"
            ),
            index_version=active.index_version,
        )
    if not (ollama_up and qdrant_up):
        missing = ", ".join(
            name
            for name, up in (("ollama", ollama_up), ("qdrant", qdrant_up))
            if not up
        )
        return DependencyStatus(
            status="unavailable",
            detail=f"indexing unavailable: {missing} unreachable",
            index_version=active.index_version,
        )
    stored = active.metadata.get("components")
    now = build_components(settings, dimension=active.vector_dimension).to_dict(
        include_dimension=False
    )
    stored_sans_dim = (
        {key: value for key, value in stored.items() if key != "dimension"}
        if isinstance(stored, dict)
        else None
    )
    if stored_sans_dim != now:
        return DependencyStatus(
            status="rebuild_required",
            detail=(
                "configured embedding/index behaviour conflicts with the "
                f"active index {active.index_version!r}"
            ),
            index_version=active.index_version,
        )
    target = _alias_target(settings)
    if target != active.collection_name:
        pending = target is not None and any(
            manifest.collection_name == target
            for manifest in manifests.list_manifests(
                status=IndexManifestStatus.BUILDING
            )
        )
        detail = (
            "activation pending reconciliation (alias already switched)"
            if pending
            else f"alias points to {target!r}, not the active collection"
        )
        return DependencyStatus(
            status="unavailable",
            detail=detail,
            index_version=active.index_version,
        )
    return DependencyStatus(status="ready", index_version=active.index_version)


def _generation_capability(settings: Settings) -> DependencyStatus:
    """Generation capability (Phase 4B); never gates overall readiness."""
    model = (settings.llm_model or "").strip()
    if not model:
        return DependencyStatus(
            status="not_configured",
            detail=(
                "RAG_LLM_MODEL is not set; generation is unavailable but "
                "document/search APIs are unaffected"
            ),
        )
    client = OllamaClient(settings, timeout=PROBE_TIMEOUT_SECONDS)
    if not client.is_available():
        return DependencyStatus(status="unavailable", detail="ollama unreachable")
    try:
        installed = client.is_model_available(model)
    except OllamaError:
        return DependencyStatus(
            status="unavailable", detail="model catalog probe failed"
        )
    if not installed:
        return DependencyStatus(
            status="model_not_installed",
            detail=f"model {model!r} is not installed locally (never auto-pulled)",
        )
    return DependencyStatus(status="ready", detail=f"model {model!r} installed locally")


def _reranking_capability(settings: Settings) -> DependencyStatus:
    """Reranking capability (Phase 5B); never gates overall readiness.

    Disabled reranking reports ``not_configured``. Enabled
    reranking probes only whether the optional local runtime
    package is importable — never loads or downloads the model.
    """
    if not settings.reranker_enabled:
        return DependencyStatus(
            status="not_configured",
            detail=(
                "RAG_RERANKER_ENABLED is false; retrieval uses RRF "
                "order only and is unaffected"
            ),
        )
    probe = LocalCrossEncoderReranker(
        settings.reranker_model,
        model_path=settings.reranker_model_path,
        batch_size=settings.rerank_batch_size,
        concurrency=settings.rerank_concurrency,
    )
    reason = probe.availability_error()
    if reason is not None:
        return DependencyStatus(
            status="unavailable",
            detail=f"{reason}; retrieval falls back to RRF order",
        )
    return DependencyStatus(
        status="ready",
        detail=(
            f"local cross-encoder runtime available for model "
            f"{settings.reranker_model!r} (loads lazily on first use)"
        ),
    )


def _retrieval_capability(request: Request) -> DependencyStatus:
    """FTS5 lexical capability (Phase 4A); dense needs the index too."""
    database: Any = getattr(request.app.state, "database", None)
    if database is None:
        return DependencyStatus(status="not_initialized")
    try:
        with database.connection() as conn:
            fts_ready = fts5_available(conn)
    except Exception:  # noqa: BLE001 - capability probe must not fail readiness
        return DependencyStatus(status="unavailable", detail="sqlite probe failed")
    if not fts_ready:
        return DependencyStatus(
            status="unavailable",
            detail="SQLite build lacks FTS5; lexical retrieval unavailable",
        )
    return DependencyStatus(status="ready", detail="fts5")


@router.get("/ready", response_model=ReadinessResponse)
def readiness(request: Request) -> JSONResponse:
    database: Any = getattr(request.app.state, "database", None)
    settings: Settings = request.app.state.settings
    if database is None:
        body = ReadinessResponse(
            status="not_ready",
            dependencies={
                "sqlite": DependencyStatus(status="not_initialized"),
                "ollama": DependencyStatus(status="not_initialized"),
                "qdrant": DependencyStatus(status="not_initialized"),
                "index": DependencyStatus(status="not_initialized"),
                "retrieval": DependencyStatus(status="not_initialized"),
                "generation": DependencyStatus(status="not_initialized"),
                "reranking": DependencyStatus(status="not_initialized"),
            },
        )
        return JSONResponse(status_code=503, content=body.model_dump())

    info = database.health()
    sqlite_status = DependencyStatus(
        status=str(info["status"]),
        schema_version=info["schema_version"],
        database_name=info["database_name"],
    )
    overall_ready = sqlite_status.status == "ready"
    ollama_up = _ollama_available(settings)
    qdrant_up = _qdrant_available(settings)
    body = ReadinessResponse(
        status="ready" if overall_ready else "not_ready",
        dependencies={
            "sqlite": sqlite_status,
            "ollama": DependencyStatus(status="ready" if ollama_up else "unavailable"),
            "qdrant": DependencyStatus(status="ready" if qdrant_up else "unavailable"),
            "index": _index_capability(
                request, ollama_up=ollama_up, qdrant_up=qdrant_up
            ),
            "retrieval": _retrieval_capability(request),
            "generation": _generation_capability(settings),
            "reranking": _reranking_capability(settings),
        },
    )
    return JSONResponse(
        status_code=200 if overall_ready else 503,
        content=body.model_dump(),
    )
