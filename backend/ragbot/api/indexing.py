"""Operational index-status endpoint (Phase 3, read-only).

``GET /api/v1/index/status`` reports the active index version and
collection, embedding model/dimension, measured document/chunk
counts, whether the current configuration matches the active
manifest, and whether a rebuild is required. It performs no
reconciliation writes and keeps answering (with degraded fields)
when the embedded embedding provider/Qdrant are unavailable; only an uninitialized database
yields ``503``. There is deliberately no query/chat endpoint here.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ragbot.config import Settings
from ragbot.ingestion.indexing import IndexingService
from ragbot.providers.embedding import build_embedding_provider
from ragbot.providers.qdrant import QdrantVectorIndex

__all__ = ["ActiveIndexStatus", "IndexStatusResponse", "router"]

router = APIRouter(tags=["indexing"])


class ActiveIndexStatus(BaseModel):
    index_version: str
    collection_name: str
    alias: str | None
    embedding_model: str
    vector_dimension: int | None
    document_count: int
    vector_count: int
    activated_at: str | None


class IndexStatusResponse(BaseModel):
    active: ActiveIndexStatus | None
    configured_embedding_model: str
    config_matches: bool | None
    rebuild_required: bool
    maintenance_mode: bool
    alias_target: str | None
    pending_activation: bool
    qdrant_reachable: bool
    ready_documents: int
    awaiting_documents: int
    active_index_chunks: int
    active_index_points: int | None


@router.get("/api/v1/index/status", response_model=IndexStatusResponse)
def index_status(request: Request) -> IndexStatusResponse:
    database: Any = getattr(request.app.state, "database", None)
    if database is None:
        raise HTTPException(
            status_code=503,
            detail="database is not initialized (lifespan has not run)",
        )
    settings: Settings = request.app.state.settings
    embedder = getattr(request.app.state, "embedding_provider", None) or (
        build_embedding_provider(settings)
    )
    service = IndexingService(
        database,
        settings,
        embedder,
        QdrantVectorIndex(settings, timeout=settings.qdrant_timeout_seconds),
    )
    status = service.index_status()
    return IndexStatusResponse(**status)
