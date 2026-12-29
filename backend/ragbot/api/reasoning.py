"""Phase 6A evidence + Phase 6B multi-paper answer endpoints.

``POST /api/v1/reasoning/evidence`` collects a bounded, labelled
evidence bundle for an explicitly selected paper set. It is
read-only and performs no generation: no LLM calls, no chats, and
no generation requests are created.

``POST /api/v1/reasoning/answer`` (Phase 6B) synthesizes a cited
answer over one such bundle with SSE streaming. Pre-stream
validation/dependency failures use the standard HTTP error
envelope; failures after streaming begins use a terminal ``error``
SSE event. Exactly one terminal event (``done`` / ``cancelled`` /
``error``) per request.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ragbot.api.chats import _citation_response, _mapping_payload, _sse_line
from ragbot.generation.multi_paper import MultiPaperGenerationService
from ragbot.generation.service import (
    ChatNotFound,
    ClientRequestConflict,
    GenerationBusy,
    GenerationNotConfigured,
    RequestInProgress,
    StreamCancelled,
    StreamDone,
    StreamError,
    StreamEvent,
    StreamEvidence,
    StreamStatus,
    StreamToken,
)
from ragbot.reasoning.evidence import (
    CollectionResponse,
    EvidenceCollectionError,
    EvidenceRequest,
    MultiPaperEvidenceService,
)
from ragbot.runtime.coordinator import RuntimeTransitioning

logger = logging.getLogger("ragbot.api.reasoning")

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


# -- Phase 6B multi-paper answer (SSE) ----------------------------------------------------


class MultiPaperAnswerRequest(BaseModel):
    """Explicit-selection multi-paper synthesis request.

    Multi-paper mode is triggered by the explicit ``document_ids``
    selection (never by classification): the same bounds as Phase
    6A evidence collection apply. ``client_request_id`` follows the
    Phase 4B idempotency rules per chat.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    chat_id: str = Field(min_length=1, max_length=256)
    query: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] = Field(min_length=1, max_length=12)
    subquestions: list[str] | None = Field(default=None, max_length=3)
    client_request_id: str = Field(min_length=1, max_length=128)


def get_multi_paper_generation_service(
    request: Request,
) -> MultiPaperGenerationService:
    service = getattr(request.app.state, "multi_paper_generation_service", None)
    if service is None:
        raise EvidenceCollectionError(
            503,
            "service_not_ready",
            "application lifespan has not completed; "
            "multi-paper generation is unavailable",
        )
    return service


def _mp_event_to_sse(event: StreamEvent) -> str:
    if isinstance(event, StreamStatus):
        payload: dict[str, Any] = {"stage": event.stage}
        if event.batch is not None:
            payload["batch"] = event.batch
        if event.total_batches is not None:
            payload["total_batches"] = event.total_batches
        return _sse_line("status", payload)
    if isinstance(event, StreamEvidence):
        payload = {"mappings": [_mapping_payload(m) for m in event.mappings]}
        if event.coverage is not None:
            payload["coverage"] = dict(event.coverage)
        return _sse_line("evidence", payload)
    if isinstance(event, StreamToken):
        return _sse_line("token", {"text": event.text})
    if isinstance(event, StreamDone):
        payload = {
            "request_id": event.request_id,
            "user_message_id": event.user_message_id,
            "assistant_message_id": event.assistant_message_id,
            "status": event.status,
            "text": event.text,
            "citations": [_citation_response(c).model_dump() for c in event.citations],
            "invalid_labels": list(event.invalid_labels),
            "warnings": list(event.warnings),
            "degraded_retrieval": event.degraded_retrieval,
            "timings_ms": dict(event.timings_ms),
            "provider_info": dict(event.provider_info),
        }
        if event.coverage is not None:
            payload["coverage"] = dict(event.coverage)
        if event.rounds_used is not None:
            payload["rounds_used"] = event.rounds_used
        if event.deferred_unprocessed is not None:
            payload["deferred_unprocessed"] = event.deferred_unprocessed
        if event.context_truncated:
            payload["context_truncated"] = True
        return _sse_line("done", payload)
    if isinstance(event, StreamCancelled):
        return _sse_line(
            "cancelled",
            {
                "request_id": event.request_id,
                "assistant_message_id": event.assistant_message_id,
                "partial_text": event.partial_text,
                "status": "cancelled",
            },
        )
    if isinstance(event, StreamError):
        return _sse_line(
            "error",
            {
                "code": event.code,
                "message": event.message,
                "retryable": event.retryable,
                "request_id": event.request_id,
            },
        )
    raise TypeError(f"unknown stream event {event!r}")  # pragma: no cover


def _mp_sse_stream(
    service: MultiPaperGenerationService, prepared: Any
) -> Iterator[str]:
    try:
        for event in service.stream_multi_paper(prepared):
            yield _mp_event_to_sse(event)
    except Exception:  # stream already started; emit error event
        logger.exception("unexpected failure during multi-paper streaming")
        yield _sse_line(
            "error",
            {
                "code": "generation_unavailable",
                "message": "generation failed unexpectedly",
                "retryable": True,
                "request_id": getattr(prepared.request, "id", None),
            },
        )


@router.post("/answer")
def post_answer(
    body: MultiPaperAnswerRequest,
    service: MultiPaperGenerationService = Depends(get_multi_paper_generation_service),  # noqa: B008 - FastAPI dependency marker
) -> StreamingResponse:
    try:
        prepared = service.prepare_multi_paper(
            chat_id=body.chat_id,
            query=body.query,
            document_ids=body.document_ids,
            subquestions=body.subquestions,
            client_request_id=body.client_request_id,
        )
    except EvidenceCollectionError:
        raise
    except GenerationNotConfigured as exc:
        raise EvidenceCollectionError(
            409,
            "generation_not_configured",
            str(exc),
            hint="MODEL_ARTIFACT_BLOCKED: supply a verified embedded bundle via RAG_RUNTIME_BUNDLE_DIR; "
            "search and document APIs work without it",
        ) from exc
    except GenerationBusy as exc:
        raise EvidenceCollectionError(
            503,
            "generation_busy",
            str(exc),
            hint="another answer is being generated; retry shortly",
        ) from exc
    except RuntimeTransitioning as exc:
        raise EvidenceCollectionError(
            409,
            "runtime_transitioning",
            str(exc),
            hint="a runtime profile transition is in progress; retry shortly",
        ) from exc
    except ChatNotFound as exc:
        raise EvidenceCollectionError(404, "chat_not_found", str(exc)) from exc
    except ClientRequestConflict as exc:
        raise EvidenceCollectionError(
            409, "client_request_id_conflict", str(exc)
        ) from exc
    except RequestInProgress as exc:
        raise EvidenceCollectionError(409, "request_in_progress", str(exc)) from exc
    except ValueError as exc:
        raise EvidenceCollectionError(422, "validation_error", str(exc)) from exc
    except Exception as exc:  # logged, mapped to the standard envelope
        logger.exception("unexpected failure preparing multi-paper generation")
        raise EvidenceCollectionError(
            503, "generation_unavailable", f"generation could not start: {exc}"
        ) from exc

    return StreamingResponse(
        _mp_sse_stream(service, prepared),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
