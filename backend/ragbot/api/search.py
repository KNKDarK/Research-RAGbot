"""Hybrid retrieval endpoint (Phase 4A).

``POST /api/v1/search`` returns bounded, parent-aware evidence with
stable ``E*`` labels mapped to durable chunk/document ids — no LLM
generation happens here; there is no answer field to fabricate.
Read-only: searching never mutates the vector index or manifests.

Failures use the standard error envelope
(``{"error": {"code", "message", "details"}}``); the specific code
lives in ``error.code`` (``index_unavailable``, ``rebuild_required``,
``validation_error``, ``service_not_ready``, ``retrieval_unavailable``).
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from ragbot.documents import DocumentOrigin
from ragbot.retrieval.evidence import EvidenceItem
from ragbot.retrieval.service import (
    RetrievalIndexUnavailable,
    RetrievalRebuildRequired,
    RetrievalService,
)

__all__ = ["SearchApiError", "get_retrieval_service", "router"]

logger = logging.getLogger("ragbot.api.search")

router = APIRouter(tags=["search"])


class SearchApiError(Exception):
    """Search failure mapped to the standard envelope by ``main``."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.hint = hint


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    document_ids: list[str] | None = None
    origin: str | None = None
    limit: int | None = None


class EvidenceResponse(BaseModel):
    label: str
    chunk_id: str
    document_id: str
    parent_id: str | None
    filename: str
    title: str | None
    origin: str
    section_title: str | None
    page_start: int | None
    page_end: int | None
    text: str
    text_kind: str
    truncated: bool
    parent_label: str | None
    dense_rank: int | None
    dense_score: float | None
    lexical_rank: int | None
    lexical_score: float | None
    rrf_score: float
    estimated_tokens: int
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    document_ids: list[str] | None
    origin: str | None
    limit_applied: int
    evidence: list[EvidenceResponse]
    count: int
    truncated: bool
    estimated_tokens: int
    timing_ms: dict[str, float]
    degraded: bool
    dense_error: str | None
    lexical_error: str | None
    dense_candidates: int
    lexical_candidates: int
    fused_candidates: int
    rerank_applied: bool = False
    rerank_candidates: int = 0
    rerank_error: str | None = None


def get_retrieval_service(request: Request) -> RetrievalService:
    service = getattr(request.app.state, "retrieval_service", None)
    if service is None:
        raise SearchApiError(
            503,
            "service_not_ready",
            "application lifespan has not completed; retrieval is unavailable",
        )
    return service


def _evidence_response(item: EvidenceItem) -> EvidenceResponse:
    return EvidenceResponse(
        label=item.label,
        chunk_id=item.chunk_id,
        document_id=item.document_id,
        parent_id=item.parent_id,
        filename=item.filename,
        title=item.title,
        origin=item.origin.value,
        section_title=item.section_title,
        page_start=item.page_start,
        page_end=item.page_end,
        text=item.text,
        text_kind=item.text_kind,
        truncated=item.truncated,
        parent_label=item.parent_label,
        dense_rank=item.dense_rank,
        dense_score=item.dense_score,
        lexical_rank=item.lexical_rank,
        lexical_score=item.lexical_score,
        rrf_score=item.rrf_score,
        estimated_tokens=item.estimated_tokens,
        rerank_score=item.rerank_score,
    )


@router.post("/api/v1/search", response_model=SearchResponse)
def search(
    body: SearchRequest,
    service: RetrievalService = Depends(get_retrieval_service),  # noqa: B008 - FastAPI dependency marker
) -> SearchResponse:
    try:
        origin_enum = DocumentOrigin(body.origin) if body.origin is not None else None
    except ValueError:
        allowed = ", ".join(sorted(o.value for o in DocumentOrigin))
        raise SearchApiError(
            422, "validation_error", f"origin must be one of: {allowed}"
        ) from None
    try:
        result = service.search(
            body.query,
            document_ids=body.document_ids,
            origin=origin_enum,
            limit=body.limit,
        )
    except RetrievalRebuildRequired as exc:
        raise SearchApiError(
            409,
            "rebuild_required",
            str(exc),
            hint="rebuild the index first: python -m ragbot.index_admin rebuild",
        ) from exc
    except RetrievalIndexUnavailable as exc:
        raise SearchApiError(
            503,
            "index_unavailable",
            str(exc),
            hint="activate or rebuild the index: python -m ragbot.index_admin activate",
        ) from exc
    except ValueError as exc:
        raise SearchApiError(422, "validation_error", str(exc)) from exc
    except Exception as exc:  # logged, mapped to the standard envelope
        logger.exception("unexpected retrieval failure")
        raise SearchApiError(
            503, "retrieval_unavailable", f"retrieval failed: {exc}"
        ) from exc
    diagnostics = result.diagnostics
    return SearchResponse(
        query=result.query,
        document_ids=(
            list(result.document_ids) if result.document_ids is not None else None
        ),
        origin=result.origin,
        limit_applied=result.limit_applied,
        evidence=[_evidence_response(item) for item in result.evidence],
        count=result.count,
        truncated=result.truncated,
        estimated_tokens=result.estimated_tokens,
        timing_ms=result.timing_ms,
        degraded=diagnostics.degraded,
        dense_error=diagnostics.dense_error,
        lexical_error=diagnostics.lexical_error,
        dense_candidates=diagnostics.dense_candidates,
        lexical_candidates=diagnostics.lexical_candidates,
        fused_candidates=diagnostics.fused_candidates,
        rerank_applied=diagnostics.rerank_applied,
        rerank_candidates=diagnostics.rerank_candidates,
        rerank_error=diagnostics.rerank_error,
    )
