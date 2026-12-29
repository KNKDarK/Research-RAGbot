"""Phase 6A multi-paper evidence endpoint.

``POST /api/v1/reasoning/evidence`` collects a bounded, labelled
evidence bundle for an explicitly selected paper set. It is
read-only and performs no generation: no LLM calls, no chats, and
no generation requests are created. Failures use the standard
error envelope (see ``EvidenceCollectionError``).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from ragbot.reasoning.evidence import (
    CollectionResponse,
    EvidenceCollectionError,
    EvidenceRequest,
    MultiPaperEvidenceService,
)

router = APIRouter(prefix="/api/v1/reasoning", tags=["reasoning"])


def get_evidence_service(request: Request) -> MultiPaperEvidenceService:
    service = getattr(request.app.state, "multi_paper_evidence_service", None)
    if service is None:
        raise EvidenceCollectionError(
            503,
            "service_not_ready",
            "application lifespan has not completed; "
            "evidence collection is unavailable",
        )
    return service


@router.post("/evidence", response_model=CollectionResponse)
def post_evidence(
    body: EvidenceRequest,
    service: MultiPaperEvidenceService = Depends(get_evidence_service),  # noqa: B008 - FastAPI dependency marker
) -> CollectionResponse:
    return service.collect(body)
