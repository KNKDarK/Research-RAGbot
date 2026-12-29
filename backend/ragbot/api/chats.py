"""Chat + streaming generation + evidence inspection endpoints (Phase 4B).

* ``POST /api/v1/chats`` / ``GET /api/v1/chats`` / ``GET /api/v1/chats/{id}``
  / ``GET /api/v1/chats/{id}/messages`` — persistent chat history.
  Citation metadata in responses is resolved from SQLite at read time.
* ``POST /api/v1/chat/stream`` — SSE answer streaming. Pre-stream
  validation/dependency failures use the standard HTTP error envelope;
  failures after streaming begins use a terminal ``error`` SSE event.
  Exactly one ``done`` event, only for completed answers (including
  idempotent replays of completed answers).
* ``POST /api/v1/chats/{id}/cancel`` — cooperative cancellation.
* ``GET /api/v1/evidence/{chunk_id}`` — authoritative evidence detail
  for ready documents only; never exposes filesystem paths.

History is display-only in this phase: questions are answered as
standalone grounded queries (no follow-up rewriting).
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ragbot.documents import DocumentOrigin
from ragbot.generation.citations import ResolvedCitation
from ragbot.generation.service import (
    ChatNotFound,
    ClientRequestConflict,
    EvidenceMapping,
    GenerationBusy,
    GenerationNotConfigured,
    GenerationService,
    RequestInProgress,
    StreamCancelled,
    StreamDone,
    StreamError,
    StreamEvent,
    StreamEvidence,
    StreamStatus,
    StreamToken,
)
from ragbot.ingestion.chunking import WordTokenTokenizer
from ragbot.retrieval.service import (
    RetrievalIndexUnavailable,
    RetrievalRebuildRequired,
)
from ragbot.runtime.coordinator import RuntimeTransitioning
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.records import (
    ChatRecord,
    CitationRecord,
    MessageRecord,
)
from ragbot.storage.states import DocumentStatus

__all__ = ["ChatApiError", "get_generation_service", "router"]

logger = logging.getLogger("ragbot.api.chats")

router = APIRouter(tags=["chats"])

_MAX_TITLE_CHARS = 200


class ChatApiError(Exception):
    """Chat/streaming failure mapped to the standard envelope by ``main``."""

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


# -- request/response models -------------------------------------------------------


class CreateChatRequest(BaseModel):
    title: str | None = None


class ChatResponse(BaseModel):
    id: str
    title: str | None
    created_at: str
    updated_at: str

    @classmethod
    def from_record(cls, record: ChatRecord) -> ChatResponse:
        return cls(
            id=record.id,
            title=record.title,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class CitationResponse(BaseModel):
    label: str
    chunk_id: str
    document_id: str
    filename: str
    title: str | None
    origin: str
    section_title: str | None
    page_start: int | None
    page_end: int | None


class MessageResponse(BaseModel):
    id: str
    chat_id: str
    ordinal: int
    role: str
    content: str
    model: str | None
    status: str | None
    error_message: str | None
    created_at: str
    citations: list[CitationResponse]


class ChatDetailResponse(BaseModel):
    chat: ChatResponse
    messages: list[MessageResponse]


class StreamRequest(BaseModel):
    chat_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    document_ids: list[str] | None = None
    origin: str | None = None
    limit: int | None = None
    client_request_id: str = Field(..., min_length=1, max_length=128)


class CancelRequest(BaseModel):
    request_id: str = Field(..., min_length=1)


class CancelResponse(BaseModel):
    request_id: str
    status: str


class EvidenceDetailResponse(BaseModel):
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
    parent_text: str | None
    parent_truncated: bool
    parser_version: str
    chunker_version: str
    embedding_model: str | None
    index_version: str | None


# -- dependencies --------------------------------------------------------------------


def _database(request: Request) -> Database:
    database: Any = getattr(request.app.state, "database", None)
    if database is None:
        raise ChatApiError(
            503,
            "service_not_ready",
            "application lifespan has not completed; chats are unavailable",
        )
    return database  # type: ignore[return-value]


def get_generation_service(request: Request) -> GenerationService:
    service = getattr(request.app.state, "generation_service", None)
    if service is None:
        raise ChatApiError(
            503,
            "service_not_ready",
            "application lifespan has not completed; generation is unavailable",
        )
    return service


# -- serialization helpers --------------------------------------------------------------


def _citation_response(citation: ResolvedCitation) -> CitationResponse:
    return CitationResponse(
        label=citation.label,
        chunk_id=citation.chunk_id,
        document_id=citation.document_id,
        filename=citation.filename,
        title=citation.title,
        origin=citation.origin,
        section_title=citation.section_title,
        page_start=citation.page_start,
        page_end=citation.page_end,
    )


def _resolve_message_citations(
    database: Database, message: MessageRecord
) -> list[CitationResponse]:
    """Resolve stored citation rows against current SQLite records."""
    chats = ChatRepository(database)
    documents = DocumentRepository(database)
    rows: list[CitationRecord] = chats.list_citations(message.id)
    if not rows:
        return []
    chunks = documents.get_chunks_by_ids([row.chunk_id for row in rows])
    responses: list[CitationResponse] = []
    cache: dict[str, Any] = {}
    for row in rows:
        chunk = chunks.get(row.chunk_id)
        if chunk is None:
            continue
        if chunk.document_id not in cache:
            cache[chunk.document_id] = documents.get_document(chunk.document_id)
        document = cache[chunk.document_id]
        if document is None:
            continue
        metadata = documents.get_paper_metadata(chunk.document_id)
        responses.append(
            CitationResponse(
                label=row.evidence_id,
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=document.original_filename,
                title=metadata.title if metadata else None,
                origin=chunk.origin.value,
                section_title=chunk.section_title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
            )
        )
    responses.sort(key=lambda r: int(r.label[1:]) if r.label[1:].isdigit() else 0)
    return responses


def _message_response(database: Database, message: MessageRecord) -> MessageResponse:
    return MessageResponse(
        id=message.id,
        chat_id=message.chat_id,
        ordinal=message.ordinal,
        role=message.role,
        content=message.content,
        model=message.model,
        status=message.status,
        error_message=message.error_message,
        created_at=message.created_at,
        citations=_resolve_message_citations(database, message),
    )


def _mapping_payload(mapping: EvidenceMapping) -> dict[str, Any]:
    return {
        "label": mapping.label,
        "chunk_id": mapping.chunk_id,
        "document_id": mapping.document_id,
        "parent_id": mapping.parent_id,
        "filename": mapping.filename,
        "title": mapping.title,
        "origin": mapping.origin,
        "section_title": mapping.section_title,
        "page_start": mapping.page_start,
        "page_end": mapping.page_end,
    }


def _sse_line(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _event_to_sse(event: StreamEvent) -> str:
    if isinstance(event, StreamStatus):
        return _sse_line("status", {"stage": event.stage})
    if isinstance(event, StreamEvidence):
        return _sse_line(
            "evidence",
            {"mappings": [_mapping_payload(m) for m in event.mappings]},
        )
    if isinstance(event, StreamToken):
        return _sse_line("token", {"text": event.text})
    if isinstance(event, StreamDone):
        return _sse_line(
            "done",
            {
                "request_id": event.request_id,
                "user_message_id": event.user_message_id,
                "assistant_message_id": event.assistant_message_id,
                "status": event.status,
                "text": event.text,
                "citations": [
                    _citation_response(c).model_dump() for c in event.citations
                ],
                "invalid_labels": list(event.invalid_labels),
                "warnings": list(event.warnings),
                "degraded_retrieval": event.degraded_retrieval,
                "timings_ms": dict(event.timings_ms),
                "provider_info": dict(event.provider_info),
            },
        )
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


def _sse_stream(service: GenerationService, prepared: Any) -> Iterator[str]:
    try:
        for event in service.stream(prepared):
            yield _event_to_sse(event)
    except Exception:  # stream already started; emit error event
        logger.exception("unexpected failure during answer streaming")
        yield _sse_line(
            "error",
            {
                "code": "generation_unavailable",
                "message": "generation failed unexpectedly",
                "retryable": True,
                "request_id": getattr(prepared.request, "id", None),
            },
        )


# -- chat endpoints ------------------------------------------------------------------------


@router.post("/api/v1/chats", response_model=ChatResponse, status_code=201)
def create_chat(body: CreateChatRequest, request: Request) -> ChatResponse:
    database = _database(request)
    title = (body.title or "").strip() or None
    if title is not None and len(title) > _MAX_TITLE_CHARS:
        raise ChatApiError(
            422,
            "validation_error",
            f"title must be at most {_MAX_TITLE_CHARS} characters",
        )
    record = ChatRepository(database).create_chat(
        chat_id=str(uuid.uuid4()), title=title
    )
    return ChatResponse.from_record(record)


@router.get("/api/v1/chats", response_model=list[ChatResponse])
def list_chats(
    request: Request,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> list[ChatResponse]:
    database = _database(request)
    records = ChatRepository(database).list_chats(limit=limit, offset=offset)
    return [ChatResponse.from_record(record) for record in records]


@router.get("/api/v1/chats/{chat_id}", response_model=ChatDetailResponse)
def get_chat_detail(chat_id: str, request: Request) -> ChatDetailResponse:
    database = _database(request)
    chats = ChatRepository(database)
    record = chats.get_chat(chat_id)
    if record is None:
        raise ChatApiError(404, "chat_not_found", f"chat {chat_id!r} not found")
    messages = chats.list_messages(chat_id)
    return ChatDetailResponse(
        chat=ChatResponse.from_record(record),
        messages=[_message_response(database, message) for message in messages],
    )


@router.get("/api/v1/chats/{chat_id}/messages", response_model=list[MessageResponse])
def list_chat_messages(
    chat_id: str,
    request: Request,
    limit: int = Query(500, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> list[MessageResponse]:
    database = _database(request)
    chats = ChatRepository(database)
    if chats.get_chat(chat_id) is None:
        raise ChatApiError(404, "chat_not_found", f"chat {chat_id!r} not found")
    messages = chats.list_messages(chat_id, limit=limit, offset=offset)
    return [_message_response(database, message) for message in messages]


# -- streaming generation ----------------------------------------------------------------------


@router.post("/api/v1/chat/stream")
def stream_chat(
    body: StreamRequest,
    request: Request,
    service: GenerationService = Depends(get_generation_service),  # noqa: B008 - FastAPI dependency marker
) -> StreamingResponse:
    try:
        origin_enum = DocumentOrigin(body.origin) if body.origin is not None else None
    except ValueError:
        allowed = ", ".join(sorted(o.value for o in DocumentOrigin))
        raise ChatApiError(
            422, "validation_error", f"origin must be one of: {allowed}"
        ) from None
    try:
        prepared = service.prepare(
            chat_id=body.chat_id,
            query=body.query,
            client_request_id=body.client_request_id,
            document_ids=body.document_ids,
            origin=origin_enum,
            limit=body.limit,
        )
    except GenerationNotConfigured as exc:
        raise ChatApiError(
            409,
            "generation_not_configured",
            str(exc),
            hint="MODEL_ARTIFACT_BLOCKED: supply a verified embedded bundle via RAG_RUNTIME_BUNDLE_DIR; "
            "search and document APIs work without it",
        ) from exc
    except GenerationBusy as exc:
        raise ChatApiError(
            503,
            "generation_busy",
            str(exc),
            hint="another answer is being generated; retry shortly",
        ) from exc
    except RuntimeTransitioning as exc:
        raise ChatApiError(
            409,
            "runtime_transitioning",
            str(exc),
            hint="a runtime profile transition is in progress; retry shortly",
        ) from exc
    except ChatNotFound as exc:
        raise ChatApiError(404, "chat_not_found", str(exc)) from exc
    except ClientRequestConflict as exc:
        raise ChatApiError(409, "client_request_id_conflict", str(exc)) from exc
    except RequestInProgress as exc:
        raise ChatApiError(409, "request_in_progress", str(exc)) from exc
    except RetrievalRebuildRequired as exc:
        raise ChatApiError(
            409,
            "rebuild_required",
            str(exc),
            hint="rebuild the index first: python -m ragbot.index_admin rebuild",
        ) from exc
    except RetrievalIndexUnavailable as exc:
        raise ChatApiError(
            503,
            "index_unavailable",
            str(exc),
            hint="activate or rebuild the index: python -m ragbot.index_admin activate",
        ) from exc
    except ValueError as exc:
        raise ChatApiError(422, "validation_error", str(exc)) from exc
    except Exception as exc:  # logged, mapped to the standard envelope
        logger.exception("unexpected failure preparing generation")
        raise ChatApiError(
            503, "generation_unavailable", f"generation could not start: {exc}"
        ) from exc

    return StreamingResponse(
        _sse_stream(service, prepared),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/v1/chats/{chat_id}/cancel", response_model=CancelResponse)
def cancel_generation(
    chat_id: str,
    body: CancelRequest,
    request: Request,
    service: GenerationService = Depends(get_generation_service),  # noqa: B008 - FastAPI dependency marker
) -> CancelResponse:
    _database(request)  # ensures lifespan has run (consistent 503 otherwise)
    try:
        record = service.request_cancel(body.request_id)
    except KeyError:
        raise ChatApiError(
            404,
            "generation_request_not_found",
            f"generation request {body.request_id!r} not found",
        ) from None
    if record.chat_id != chat_id:
        raise ChatApiError(
            404,
            "generation_request_not_found",
            f"generation request {body.request_id!r} not found in chat {chat_id!r}",
        )
    return CancelResponse(request_id=record.id, status=record.status.value)


# -- evidence inspection -------------------------------------------------------------------------


@router.get("/api/v1/evidence/{chunk_id}", response_model=EvidenceDetailResponse)
def get_evidence_detail(chunk_id: str, request: Request) -> EvidenceDetailResponse:
    database = _database(request)
    documents = DocumentRepository(database)
    chunks = documents.get_chunks_by_ids([chunk_id])
    chunk = chunks.get(chunk_id)
    if chunk is None:
        raise ChatApiError(
            404, "evidence_not_found", f"evidence chunk {chunk_id!r} not found"
        )
    document = documents.get_document(chunk.document_id)
    if document is None or document.status is not DocumentStatus.READY:
        raise ChatApiError(
            404, "evidence_not_found", f"evidence chunk {chunk_id!r} not found"
        )
    metadata = documents.get_paper_metadata(chunk.document_id)
    settings = request.app.state.settings
    parent_text: str | None = None
    parent_truncated = False
    if chunk.parent_id is not None:
        parent = documents.get_parent_section(chunk.parent_id)
        if parent is not None:
            tokenizer = WordTokenTokenizer()
            budget = settings.evidence_token_budget
            if tokenizer.count_tokens(parent.text) <= budget:
                parent_text = parent.text
            else:
                spans = tokenizer.tokenize_spans(parent.text)
                parent_text = parent.text[: spans[budget - 1][2]] if budget > 0 else ""
                parent_truncated = True
    return EvidenceDetailResponse(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        parent_id=chunk.parent_id,
        filename=document.original_filename,
        title=metadata.title if metadata else None,
        origin=chunk.origin.value,
        section_title=chunk.section_title,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        text=chunk.text,
        parent_text=parent_text,
        parent_truncated=parent_truncated,
        parser_version=chunk.parser_version,
        chunker_version=chunk.chunker_version,
        embedding_model=chunk.embedding_model,
        index_version=chunk.index_version,
    )
