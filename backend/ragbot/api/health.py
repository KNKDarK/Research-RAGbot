"""Liveness and readiness endpoints (Phase 3 indexing awareness).

``GET /api/v1/health`` is process liveness only: it touches no
dependency and therefore returns ``ok`` whenever the process serves
HTTP at all. It never contacts Qdrant or the model sidecar.

``GET /api/v1/health/ready`` reports *actual* dependency states:

* ``sqlite`` — initialized+migrated (application lifespan) or not;
* ``generation`` / ``embedding`` — embedded bundle + supervisor /
  provider state from the lifespan (hash-verified at startup);
  ``qdrant`` — probed live (short timeout) once the database is
  initialized: ``ready`` or ``unavailable`` (never reported ready
  from configuration alone).

Readiness here is *request-serving* readiness, not warm-model
residency: ``generation: ready`` means startup validation succeeded
and a request can be accepted (cold-waking the sidecar from
``stopped``). The live lifecycle (``starting|ready|stopped|
unloading|failed``) and ``model_resident`` are reported by
``GET /api/v1/runtime`` under ``generation_runtime``; runtime
``ready`` is reached only after health + ownership checks pass.
``starting``/``unloading`` never report ``ready``, and without a
supervisor (or the cached startup validation) the embedded
dependencies never report ``ready`` from disk presence alone.
* ``index`` — indexing capability derived from the active manifest
  plus live probes: ``ready`` | ``unavailable`` | ``not_configured``
  | ``not_initialized`` | ``rebuild_required``.

Overall readiness stays SQLite-based: degraded indexing capability
is reported, but document import/status APIs keep working without
the model bundle/Qdrant. Before the lifespan runs (database uninitialized),
every dependency reports ``not_initialized`` and nothing is probed.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ragbot.config import Settings
from ragbot.ingestion.indexing import build_components
from ragbot.providers.qdrant import QdrantError, QdrantVectorIndex
from ragbot.providers.reranking import LocalCrossEncoderReranker
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import fts5_available
from ragbot.storage.records import IndexManifestStatus

__all__ = ["HealthResponse", "ReadinessResponse", "router"]

router = APIRouter(prefix="/api/v1/health", tags=["health"])

#: Budget for readiness probes (separate from provider data timeouts).
PROBE_TIMEOUT_SECONDS = 2.0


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
    request: Request, *, embedding_up: bool, qdrant_up: bool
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
    if not (embedding_up and qdrant_up):
        missing = ", ".join(
            name
            for name, up in (("embedding", embedding_up), ("qdrant", qdrant_up))
            if not up
        )
        return DependencyStatus(
            status="unavailable",
            detail=f"indexing unavailable: {missing} unreachable",
            index_version=active.index_version,
        )
    stored = active.metadata.get("components")
    provider = getattr(request.app.state, "embedding_provider", None)
    now = build_components(
        settings,
        dimension=active.vector_dimension,
        embedding_provider=str(getattr(provider, "provider_name", "embedded_local")),
        embedding_model=getattr(provider, "model_id", None),
        input_serialization=str(
            getattr(
                provider,
                "input_serialization",
                "verbatim-text-v1",
            )
        ),
        normalization=getattr(provider, "normalization", None),
        embedding_extra=dict(getattr(provider, "fingerprint_extra", {}) or {}),
    ).to_dict(include_dimension=False)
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


def _generation_capability(request: Request) -> DependencyStatus:
    """Embedded generation capability; never gates overall readiness.

    Request-serving readiness, not warm-model residency (see module
    docstring): ``ready`` requires startup-validated artifacts and
    means a request can be accepted — from ``stopped`` it cold-wakes
    the sidecar. ``starting``/``unloading`` are reported verbatim,
    never as ``ready``. Without a supervisor, only the cached
    startup validation is consulted: disk presence alone (no
    per-request re-validation) never yields ``ready``, and a cached
    failed validation reports ``blocked``.
    """
    supervisor = getattr(request.app.state, "embedded_supervisor", None)
    if supervisor is None:
        cached = getattr(request.app.state, "embedded_bundle_validation", None)
        if cached is not None and not cached.generation_ok:
            detail = cached.generation.code or "MODEL_ARTIFACT_BLOCKED"
            if cached.generation.reasons:
                detail = f"{detail}: {cached.generation.reasons[0]}"
            return DependencyStatus(status="blocked", detail=detail)
        detail = (
            "embedded bundle validated at startup; supervisor not initialized"
            if cached is not None
            else "embedded runtime not initialized or validated"
        )
        return DependencyStatus(status="unavailable", detail=detail)
    if not supervisor.artifact_ok:
        detail = "MODEL_ARTIFACT_BLOCKED"
        if supervisor.artifact_reasons:
            detail = f"{detail}: {supervisor.artifact_reasons[0]}"
        return DependencyStatus(status="blocked", detail=detail)
    state = supervisor.state.value
    model = supervisor.model_id or "configured model"
    if state == "failed":
        return DependencyStatus(
            status="unavailable",
            detail=f"embedded runtime failed to start (model {model!r})",
        )
    if state == "starting":
        return DependencyStatus(
            status="starting",
            detail=f"embedded runtime starting (model {model!r} not yet resident)",
        )
    if state == "unloading":
        return DependencyStatus(
            status="unloading",
            detail=(
                f"embedded runtime unloading (model {model!r} not resident; "
                "cold-wake on next request)"
            ),
        )
    if state == "stopped":
        return DependencyStatus(
            status="ready",
            detail=f"model {model!r} validated; sidecar stopped (cold-wake on request)",
        )
    # state == "ready": reached only after health + ownership checks.
    return DependencyStatus(
        status="ready", detail=f"model {model!r} resident (sidecar ready)"
    )


def _embedding_capability(request: Request) -> DependencyStatus:
    """Embedded embedding capability; never gates overall readiness.

    Same evidence rule as generation: without a provider, only the
    cached startup validation is consulted — disk presence alone
    never yields ``ready`` (and nothing is re-hashed per request).
    """
    provider = getattr(request.app.state, "embedding_provider", None)
    if provider is None:
        cached = getattr(request.app.state, "embedded_bundle_validation", None)
        if cached is not None and not cached.embedding_ok:
            detail = cached.embedding.code or "EMBEDDING_ARTIFACT_BLOCKED"
            if cached.embedding.reasons:
                detail = f"{detail}: {cached.embedding.reasons[0]}"
            return DependencyStatus(status="blocked", detail=detail)
        detail = (
            "embedded bundle validated at startup; embedding provider not initialized"
            if cached is not None
            else "embedded embedding provider not initialized or validated"
        )
        return DependencyStatus(status="unavailable", detail=detail)
    if not provider.artifact_ok:
        detail = "EMBEDDING_ARTIFACT_BLOCKED"
        if provider.artifact_reasons:
            detail = f"{detail}: {provider.artifact_reasons[0]}"
        return DependencyStatus(status="blocked", detail=detail)
    model = provider.model_id or "configured embedding model"
    return DependencyStatus(
        status="ready", detail=f"embedding model {model!r} present (loads lazily)"
    )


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
                "embedding": DependencyStatus(status="not_initialized"),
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
    embedding_up = _embedding_capability(request).status == "ready"
    qdrant_up = _qdrant_available(settings)
    body = ReadinessResponse(
        status="ready" if overall_ready else "not_ready",
        dependencies={
            "sqlite": sqlite_status,
            "embedding": _embedding_capability(request),
            "qdrant": DependencyStatus(status="ready" if qdrant_up else "unavailable"),
            "index": _index_capability(
                request, embedding_up=embedding_up, qdrant_up=qdrant_up
            ),
            "retrieval": _retrieval_capability(request),
            "generation": _generation_capability(request),
            "reranking": _reranking_capability(settings),
        },
    )
    return JSONResponse(
        status_code=200 if overall_ready else 503,
        content=body.model_dump(),
    )
