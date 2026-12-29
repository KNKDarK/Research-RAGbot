"""Generation orchestration (Phase 4B).

Flow per request: validate configuration/chat/idempotency → acquire a
generation slot → retrieve scoped evidence through the Phase 4A
service → persist the user message + a ``running`` generation-request
row → stream the exact configured model → validate citations against
the supplied evidence → persist the terminal assistant message,
citations, and request state.

Honesty rules enforced here:

* no configured model → :class:`GenerationNotConfigured` before any
  retrieval or persistence (startup/search unaffected);
* zero evidence → the model is **not** called; the deterministic
  ``Insufficient evidence in the selected papers.`` answer is
  persisted as ``completed`` with no citations;
* index unavailable / rebuild-required propagate before any message
  is persisted — no model-memory answers, ever;
* provider failure/cancellation persists whatever partial text exists
  (or no assistant row if nothing was generated) with the true
  terminal status — ``completed`` is never claimed for partial or
  unknown output; a ``done`` event is emitted only for completed
  answers (replays of completed answers emit the persisted result);
* tokens are accumulated in memory and written to SQLite only at the
  terminal boundary — never per token.

Concurrency/cancellation: the service is used from synchronous
FastAPI endpoints (Starlette threadpool). At most
``settings.generation_slots`` streams run at once (bounded semaphore;
excess gets :class:`GenerationBusy` before streaming starts).
Cancellation is cooperative: a per-request ``threading.Event``
checked between provider fragments; setting it closes the provider
stream. Client disconnect closes this generator (``GeneratorExit``),
which persists partial output as ``cancelled`` and closes the
provider stream. This state is in-process only — the API must run as
**one process** until coordination is made durable; multiple Uvicorn
workers are unsupported.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.generation.citations import (
    CitationResolution,
    ResolvedCitation,
    validate_citations,
)
from ragbot.generation.prompt import INSUFFICIENT_EVIDENCE, build_prompt
from ragbot.providers.base import GenerationChunk, GenerationProvider
from ragbot.providers.llama_cpp import (
    ContextBudgetExceeded,
    LlamaCppError,
    LlamaCppUnavailable,
)
from ragbot.retrieval.evidence import EvidenceItem
from ragbot.retrieval.service import RetrievalResult, RetrievalService
from ragbot.runtime.bundle import bundle_generation_identity
from ragbot.runtime.leases import InteractiveLeaseHandle, InteractiveLeaseManager

if TYPE_CHECKING:  # pragma: no cover - typing only (avoids import cycle)
    from ragbot.runtime.coordinator import AdmissionToken, RuntimeCoordinator
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.generation import GenerationRequestRepository
from ragbot.storage.records import (
    CitationRecord,
    DocumentRecord,
    GenerationRequestRecord,
)
from ragbot.storage.states import GenerationRequestStatus

__all__ = [
    "MAX_QUERY_CHARS",
    "ChatNotFound",
    "ClientRequestConflict",
    "EvidenceMapping",
    "GenerationBusy",
    "GenerationError",
    "GenerationNotConfigured",
    "GenerationService",
    "PreparedGeneration",
    "ReplayPrepared",
    "RequestInProgress",
    "StreamCancelled",
    "StreamDone",
    "StreamError",
    "StreamEvent",
    "StreamEvidence",
    "StreamStatus",
    "StreamToken",
]

logger = logging.getLogger("ragbot.generation")

MAX_QUERY_CHARS = 4096
_MAX_CLIENT_REQUEST_ID_CHARS = 128
_MAX_INVALID_LABELS_IN_WARNING = 10


def _configured_generation_model(generator: object, settings: Settings) -> str | None:
    """Exact embedded generation model identity, or None when blocked."""
    model = getattr(generator, "model_id", None)
    if isinstance(model, str) and model.strip():
        return model.strip()
    return bundle_generation_identity(settings.resolved_runtime_bundle_dir)


class GenerationError(RuntimeError):
    """Base for structured generation failures (API maps codes)."""

    code = "generation_error"
    retryable = False


class GenerationNotConfigured(GenerationError):
    code = "generation_not_configured"


class GenerationBusy(GenerationError):
    code = "generation_busy"
    retryable = True


class ChatNotFound(GenerationError):
    code = "chat_not_found"


class ClientRequestConflict(GenerationError):
    code = "client_request_id_conflict"


class RequestInProgress(GenerationError):
    code = "request_in_progress"
    retryable = True


class _CancelledSignal(Exception):
    """Internal cooperative-cancellation signal (never escapes stream())."""


@dataclass(frozen=True)
class EvidenceMapping:
    """Backend-owned label→source mapping sent before answer tokens."""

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


@dataclass(frozen=True)
class StreamStatus:
    # accepted | generating | no_evidence | replaying | (Phase 6B)
    # evidence_collecting | notes_extracting | synthesizing
    stage: str
    batch: int | None = None  # Phase 6B notes batch index (1-based)
    total_batches: int | None = None


@dataclass(frozen=True)
class StreamEvidence:
    mappings: tuple[EvidenceMapping, ...]
    # Phase 6B: per-paper coverage summary for the bundle.
    coverage: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class StreamToken:
    text: str


@dataclass(frozen=True)
class StreamDone:
    request_id: str
    user_message_id: str | None
    assistant_message_id: str | None
    status: str
    text: str
    citations: tuple[ResolvedCitation, ...]
    invalid_labels: tuple[str, ...]
    warnings: tuple[str, ...]
    degraded_retrieval: bool
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    provider_info: Mapping[str, Any] = field(default_factory=dict)
    # Phase 6B multi-paper fields (None for single-paper chats).
    coverage: Mapping[str, Any] | None = None
    rounds_used: int | None = None
    deferred_unprocessed: int | None = None
    context_truncated: bool = False


@dataclass(frozen=True)
class StreamError:
    code: str
    message: str
    retryable: bool
    request_id: str | None = None


@dataclass(frozen=True)
class StreamCancelled:
    request_id: str
    assistant_message_id: str | None
    partial_text: str


StreamEvent = (
    StreamStatus
    | StreamEvidence
    | StreamToken
    | StreamDone
    | StreamError
    | StreamCancelled
)


@dataclass(frozen=True)
class PreparedGeneration:
    """A validated, persisted (running) request ready to stream."""

    request: GenerationRequestRecord
    model: str
    evidence: tuple[EvidenceItem, ...]
    prompt: str
    warnings: tuple[str, ...]
    degraded_retrieval: bool
    retrieval_timing_ms: Mapping[str, float]
    # Phase 7A interactive lease (None when coordination disabled/failed).
    lease: InteractiveLeaseHandle | None = None
    # Phase 7B admission token (None when no coordinator configured).
    admission_token: AdmissionToken | None = None


@dataclass(frozen=True)
class ReplayPrepared:
    """Terminal result of an idempotent retry (nothing re-generated)."""

    request: GenerationRequestRecord
    text: str | None
    citations: tuple[ResolvedCitation, ...]
    mappings: tuple[EvidenceMapping, ...]


def _mapping(item: EvidenceItem) -> EvidenceMapping:
    return EvidenceMapping(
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
    )


def _bounded_message(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    return text[:300] or exc.__class__.__name__


def validate_query_and_client_id(query: str, client_request_id: str) -> None:
    """Shared Phase 4B/6B input validation (identical rules/messages)."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query must be at most {MAX_QUERY_CHARS} characters")
    if (
        not isinstance(client_request_id, str)
        or not client_request_id.strip()
        or len(client_request_id) > _MAX_CLIENT_REQUEST_ID_CHARS
    ):
        raise ValueError("client_request_id must be a non-empty string <= 128 chars")


def _canonical_document_ids(
    document_ids: Sequence[str] | None,
) -> tuple[str, ...] | None:
    if document_ids is None:
        return None
    return tuple(sorted(set(document_ids)))


class GenerationService:
    """Coordinates retrieval → grounded streaming → validated persistence."""

    def __init__(
        self,
        database: Database,
        settings: Settings,
        retrieval: RetrievalService,
        generator: GenerationProvider,
        *,
        slots: threading.BoundedSemaphore | None = None,
        cancel_events: dict[str, threading.Event] | None = None,
        cancel_lock: threading.Lock | None = None,
        metrics: RuntimeMetrics | None = None,
        lease_manager: InteractiveLeaseManager | None = None,
        coordinator: RuntimeCoordinator | None = None,
    ) -> None:
        # Phase 6B sharing: the multi-paper service must draw from
        # the same generation slots and cancellation registry as
        # single-paper chats, or the concurrency bound/cancel
        # endpoint would silently not apply across modes. Lifespan
        # passes shared objects; standalone construction (tests,
        # 4B-only callers) keeps the previous private defaults.
        self._database = database
        self._settings = settings
        self._retrieval = retrieval
        self._generator = generator
        self._chats = ChatRepository(database)
        self._requests = GenerationRequestRepository(database)
        self._documents = DocumentRepository(database)
        self._slots = (
            slots
            if slots is not None
            else threading.BoundedSemaphore(settings.generation_slots)
        )
        self._cancel_events = cancel_events if cancel_events is not None else {}
        self._cancel_lock = cancel_lock if cancel_lock is not None else threading.Lock()
        self._metrics = metrics
        self._lease_manager = lease_manager
        self._coordinator = coordinator

    # -- lifecycle ---------------------------------------------------------------

    def reconcile_interrupted(self) -> int:
        """Startup reconciliation: running rows belong to a dead process."""
        reconciled = self._requests.reconcile_running()
        if self._metrics is not None:
            for _ in reconciled:
                self._metrics.record_outcome("interrupted")
        if reconciled:
            logger.warning(
                "reconciled %d interrupted generation request(s) at startup",
                len(reconciled),
            )
        return len(reconciled)

    # -- preparation (pre-stream; raises structured errors) ------------------------

    def prepare(
        self,
        *,
        chat_id: str,
        query: str,
        client_request_id: str,
        document_ids: Sequence[str] | None = None,
        origin: str | DocumentOrigin | None = None,
        limit: int | None = None,
    ) -> PreparedGeneration | ReplayPrepared:
        validate_query_and_client_id(query, client_request_id)
        if document_ids is not None:
            if len(document_ids) == 0:
                raise ValueError(
                    "document_ids must be non-empty when provided; omit it to "
                    "search all ready documents (an empty list never means all)"
                )
            for document_id in document_ids:
                if not isinstance(document_id, str) or not document_id.strip():
                    raise ValueError("document_ids entries must be non-empty strings")
        model = _configured_generation_model(self._generator, self._settings)
        if model is None:
            raise GenerationNotConfigured(
                "generation model artifact blocked: MODEL_ARTIFACT_BLOCKED; "
                "supply a verified embedded bundle via RAG_RUNTIME_BUNDLE_DIR "
                "(see .env.example)"
            )
        if self._chats.get_chat(chat_id) is None:
            raise ChatNotFound(f"chat {chat_id!r} not found")
        origin_enum = (
            DocumentOrigin(origin) if origin is not None else None
        )  # ValueError propagates for unknown origins

        existing = self._requests.get_by_client_request_id(chat_id, client_request_id)
        if existing is not None:
            return self._existing_outcome(
                existing,
                query=query,
                document_ids=document_ids,
                origin=origin_enum,
                limit=limit,
            )

        # Phase 7B: admission gate — atomic with respect to profile
        # transitions. May raise RuntimeTransitioning (bounded wait
        # exhausted); the request then never starts half-admitted.
        admission = (
            self._coordinator.enter_generation()
            if self._coordinator is not None
            else None
        )
        if not self._slots.acquire(blocking=False):
            if admission is not None:
                admission.release()
            raise GenerationBusy(
                "generation is busy (concurrency limit reached); retry shortly"
            )
        # Phase 7A: interactive lease after slot acquisition, before
        # expensive model work (retrieval). Coordination-only: on
        # failure we proceed without a lease (metric recorded).
        lease = (
            self._lease_manager.acquire(
                f"{chat_id}:{client_request_id}",
                owner=f"api:{client_request_id}",
            )
            if self._lease_manager is not None
            else None
        )
        try:
            result = self._retrieval.search(
                query,
                document_ids=document_ids,
                origin=origin_enum,
                limit=limit,
            )
        except BaseException:
            if lease is not None:
                lease.release()
            if admission is not None:
                admission.release()
            self._slots.release()
            raise

        warnings = self._degraded_warnings(result)
        user_message = self._chats.add_message(
            message_id=str(uuid.uuid4()),
            chat_id=chat_id,
            role="user",
            content=query,
        )
        request_id = str(uuid.uuid4())
        try:
            record = self._requests.create_request(
                request_id=request_id,
                chat_id=chat_id,
                client_request_id=client_request_id,
                user_message_id=user_message.id,
                query=query,
                document_ids=(list(document_ids) if document_ids is not None else None),
                origin=origin_enum.value if origin_enum else None,
                evidence_limit=limit,
                model=model,
            )
        except sqlite3.IntegrityError:
            # Concurrent duplicate submission lost the race to the
            # UNIQUE(chat_id, client_request_id) constraint.
            if lease is not None:
                lease.release()
            if admission is not None:
                admission.release()
            self._slots.release()
            raced = self._requests.get_by_client_request_id(chat_id, client_request_id)
            if raced is None:  # pragma: no cover - defensive
                raise
            return self._existing_outcome(
                raced,
                query=query,
                document_ids=document_ids,
                origin=origin_enum,
                limit=limit,
            )
        except BaseException:
            if lease is not None:
                lease.release()
            if admission is not None:
                admission.release()
            self._slots.release()
            raise
        with self._cancel_lock:
            self._cancel_events[request_id] = threading.Event()

        built = build_prompt(query, result.evidence, settings=self._settings)
        return PreparedGeneration(
            request=record,
            model=model,
            evidence=built.evidence,
            prompt=built.prompt,
            warnings=warnings,
            degraded_retrieval=result.diagnostics.degraded,
            retrieval_timing_ms=dict(result.timing_ms),
            lease=lease,
            admission_token=admission,
        )

    def _existing_outcome(
        self,
        existing: GenerationRequestRecord,
        *,
        query: str,
        document_ids: Sequence[str] | None,
        origin: DocumentOrigin | None,
        limit: int | None,
    ) -> ReplayPrepared:
        stored_ids = _canonical_document_ids(
            list(existing.document_ids) if existing.document_ids is not None else None
        )
        given_ids = _canonical_document_ids(
            list(document_ids) if document_ids is not None else None
        )
        origin_matches = existing.origin == (
            origin.value if origin is not None else None
        )
        if not (
            existing.query == query
            and stored_ids == given_ids
            and origin_matches
            and existing.evidence_limit == limit
        ):
            raise ClientRequestConflict(
                "client_request_id was already used with a different query "
                "or scope; choose a new client_request_id for a new question"
            )
        if existing.status is GenerationRequestStatus.RUNNING:
            raise RequestInProgress(
                "a generation request with this client_request_id is already running"
            )
        return self._replay_prepared(existing)

    @staticmethod
    def _degraded_warnings(result: RetrievalResult) -> tuple[str, ...]:
        diagnostics = result.diagnostics
        warnings: list[str] = []
        if diagnostics.dense_error:
            warnings.append(
                f"retrieval degraded: dense leg unavailable ({diagnostics.dense_error[:120]})"
            )
        if diagnostics.lexical_error:
            warnings.append(
                f"retrieval degraded: lexical leg unavailable ({diagnostics.lexical_error[:120]})"
            )
        return tuple(warnings)

    def _replay_prepared(self, record: GenerationRequestRecord) -> ReplayPrepared:
        text: str | None = None
        citations: list[ResolvedCitation] = []
        mappings: list[EvidenceMapping] = []
        if record.assistant_message_id is not None:
            assistant = self._chats.get_message(record.assistant_message_id)
            if assistant is not None:
                text = assistant.content
                rows = self._chats.list_citations(assistant.id)
                resolved = self._resolve_citation_rows(rows)
                citations = resolved
                mappings = [
                    EvidenceMapping(
                        label=c.label,
                        chunk_id=c.chunk_id,
                        document_id=c.document_id,
                        parent_id=c.parent_id,
                        filename=c.filename,
                        title=c.title,
                        origin=c.origin,
                        section_title=c.section_title,
                        page_start=c.page_start,
                        page_end=c.page_end,
                    )
                    for c in resolved
                ]
        return ReplayPrepared(
            request=record,
            text=text,
            citations=tuple(citations),
            mappings=tuple(mappings),
        )

    def _resolve_citation_rows(
        self, rows: Sequence[CitationRecord]
    ) -> list[ResolvedCitation]:
        resolved: list[ResolvedCitation] = []
        chunks = self._documents.get_chunks_by_ids([row.chunk_id for row in rows])
        documents: dict[str, DocumentRecord | None] = {}
        for row in rows:
            chunk = chunks.get(row.chunk_id)
            if chunk is None:
                continue
            if chunk.document_id not in documents:
                documents[chunk.document_id] = self._documents.get_document(
                    chunk.document_id
                )
            document = documents[chunk.document_id]
            if document is None:
                continue
            metadata = self._documents.get_paper_metadata(chunk.document_id)
            resolved.append(
                ResolvedCitation(
                    label=row.evidence_id,
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    parent_id=chunk.parent_id,
                    filename=document.original_filename,
                    title=metadata.title if metadata else None,
                    origin=chunk.origin.value,
                    section_title=chunk.section_title,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                )
            )
        resolved.sort(key=lambda c: int(c.label[1:]) if c.label[1:].isdigit() else 0)
        return resolved

    # -- cancellation ---------------------------------------------------------------

    def request_cancel(self, request_id: str) -> GenerationRequestRecord:
        """Signal cancellation; returns the (possibly still running) record."""
        with self._cancel_lock:
            event = self._cancel_events.get(request_id)
        if event is not None:
            event.set()
            record = self._requests.get_request(request_id)
            assert record is not None
            return record
        record = self._requests.get_request(request_id)
        if record is None:
            raise KeyError(request_id)
        if record.status is GenerationRequestStatus.RUNNING:
            # Running in the durable store but unknown to this process:
            # treat as orphaned by a dead process and reconcile it.
            return self._requests.finish_request(
                request_id,
                status=GenerationRequestStatus.INTERRUPTED,
                error_message=(
                    "generation was interrupted before completion; "
                    "the answer outcome is unknown"
                ),
            )
        return record

    def _cancel_requested(self, request_id: str) -> bool:
        with self._cancel_lock:
            event = self._cancel_events.get(request_id)
        return event is not None and event.is_set()

    def _unregister(self, request_id: str) -> None:
        with self._cancel_lock:
            self._cancel_events.pop(request_id, None)

    # -- streaming --------------------------------------------------------------------

    def stream(
        self, prepared: PreparedGeneration | ReplayPrepared
    ) -> Iterator[StreamEvent]:
        """Yield SSE-ready events for a prepared generation (or replay)."""
        if isinstance(prepared, ReplayPrepared):
            yield from self._stream_replay(prepared)
            return
        yield from self._stream_fresh(prepared)

    def _stream_replay(self, prepared: ReplayPrepared) -> Iterator[StreamEvent]:
        record = prepared.request
        yield StreamStatus("replaying")
        if prepared.mappings:
            yield StreamEvidence(prepared.mappings)
        if record.status is GenerationRequestStatus.COMPLETED:
            yield StreamDone(
                request_id=record.id,
                user_message_id=record.user_message_id,
                assistant_message_id=record.assistant_message_id,
                status=record.status.value,
                text=prepared.text or "",
                citations=prepared.citations,
                invalid_labels=(),
                warnings=record.warnings,
                degraded_retrieval=any(
                    w.startswith("retrieval degraded") for w in record.warnings
                ),
            )
        elif record.status is GenerationRequestStatus.CANCELLED:
            yield StreamCancelled(
                request_id=record.id,
                assistant_message_id=record.assistant_message_id,
                partial_text=prepared.text or "",
            )
        else:
            yield StreamError(
                code=record.status.value,
                message=record.error_message
                or "the previous generation attempt did not complete",
                retryable=record.status is GenerationRequestStatus.INTERRUPTED,
                request_id=record.id,
            )

    def _stream_fresh(self, prepared: PreparedGeneration) -> Iterator[StreamEvent]:
        request = prepared.request
        provider_stream: Iterator[GenerationChunk] | None = None
        slot_released = False
        generation_started = time.perf_counter()
        try:
            yield StreamStatus("accepted")
            yield StreamEvidence(tuple(_mapping(item) for item in prepared.evidence))
            if not prepared.evidence:
                yield StreamStatus("no_evidence")
                assistant = self._chats.add_message(
                    message_id=str(uuid.uuid4()),
                    chat_id=request.chat_id,
                    role="assistant",
                    content=INSUFFICIENT_EVIDENCE,
                    model=None,
                    status=GenerationRequestStatus.COMPLETED.value,
                )
                self._requests.finish_request(
                    request.id,
                    status=GenerationRequestStatus.COMPLETED,
                    assistant_message_id=assistant.id,
                    warnings=prepared.warnings,
                )
                if self._metrics is not None:
                    self._metrics.record_outcome("completed")
                yield StreamDone(
                    request_id=request.id,
                    user_message_id=request.user_message_id,
                    assistant_message_id=assistant.id,
                    status=GenerationRequestStatus.COMPLETED.value,
                    text=INSUFFICIENT_EVIDENCE,
                    citations=(),
                    invalid_labels=(),
                    warnings=prepared.warnings,
                    degraded_retrieval=prepared.degraded_retrieval,
                    timings_ms=dict(prepared.retrieval_timing_ms),
                )
                return

            yield StreamStatus("generating")
            parts: list[str] = []
            info: dict[str, Any] = {}
            saw_done = False
            first_token_at: float | None = None
            outcome = GenerationRequestStatus.COMPLETED
            error_message: str | None = None
            error_code: str | None = None
            retryable = False
            try:
                provider_stream = self._generator.generate_stream(prepared.prompt)
                for chunk in provider_stream:
                    if prepared.lease is not None:
                        prepared.lease.maybe_heartbeat()
                    if self._cancel_requested(request.id):
                        raise _CancelledSignal
                    if chunk.text:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        parts.append(chunk.text)
                        yield StreamToken(chunk.text)
                    if chunk.done:
                        saw_done = True
                        info = dict(chunk.info)
                        break
                if not saw_done:
                    raise LlamaCppError("generation stream ended before completion")
            except _CancelledSignal:
                outcome = GenerationRequestStatus.CANCELLED
            except GeneratorExit:
                # Client disconnect: persist partial output as cancelled
                # (no event can be yielded while closing), then re-raise.
                self._persist_terminal(
                    prepared,
                    "".join(parts),
                    GenerationRequestStatus.CANCELLED,
                    error_message="client disconnected during generation",
                    resolution=None,
                )
                raise
            except ContextBudgetExceeded as exc:
                outcome = GenerationRequestStatus.FAILED
                error_code = "CONTEXT_BUDGET_EXCEEDED"
                retryable = False
                error_message = _bounded_message(exc)
            except LlamaCppUnavailable as exc:
                outcome = GenerationRequestStatus.FAILED
                error_code = "provider_unavailable"
                retryable = True
                error_message = _bounded_message(exc)
            except LlamaCppError as exc:
                outcome = GenerationRequestStatus.FAILED
                error_code = "provider_error"
                status = getattr(exc, "status", None)
                retryable = isinstance(status, int) and status >= 500
                error_message = _bounded_message(exc)

            if self._metrics is not None:
                eval_count = info.get("eval_count")
                self._metrics.record_timing(
                    "generation_total",
                    (time.perf_counter() - generation_started) * 1000,
                    fragments=len(parts),
                    provider_eval_count=(
                        eval_count if isinstance(eval_count, int) else None
                    ),
                )
                if first_token_at is not None:
                    self._metrics.record_timing(
                        "generation_ttft",
                        (first_token_at - generation_started) * 1000,
                    )
            text = "".join(parts)
            if outcome is GenerationRequestStatus.COMPLETED and not text.strip():
                outcome = GenerationRequestStatus.FAILED
                error_code = "provider_error"
                error_message = "provider returned an empty completion"
            resolution: CitationResolution | None = None
            if outcome is GenerationRequestStatus.COMPLETED:
                resolution = validate_citations(text, prepared.evidence)
            assistant_id, _resolution = self._persist_terminal(
                prepared,
                text,
                outcome,
                error_message=error_message,
                resolution=resolution,
            )
            timings = dict(prepared.retrieval_timing_ms)
            timings["generation"] = round(
                (time.perf_counter() - generation_started) * 1000, 3
            )
            if outcome is GenerationRequestStatus.COMPLETED:
                assert resolution is not None
                yield StreamDone(
                    request_id=request.id,
                    user_message_id=request.user_message_id,
                    assistant_message_id=assistant_id,
                    status=outcome.value,
                    text=text,
                    citations=resolution.valid,
                    invalid_labels=resolution.invalid_labels,
                    warnings=self._request_warnings(prepared, resolution),
                    degraded_retrieval=prepared.degraded_retrieval,
                    timings_ms=timings,
                    provider_info=info,
                )
            elif outcome is GenerationRequestStatus.CANCELLED:
                yield StreamCancelled(
                    request_id=request.id,
                    assistant_message_id=assistant_id,
                    partial_text=text,
                )
            else:
                yield StreamError(
                    code=error_code or "provider_error",
                    message=error_message or "generation failed",
                    retryable=retryable,
                    request_id=request.id,
                )
        finally:
            # Stream cleanup FIRST: closing the provider stream runs
            # its finally (response close, then supervisor activity
            # lease release). Releasing the admission/runtime leases
            # before that would let a profile transition pass the
            # idle barrier while generation is still finishing.
            if provider_stream is not None:
                close = getattr(provider_stream, "close", None)
                if callable(close):
                    close()
            if prepared.lease is not None:
                prepared.lease.release()
            if prepared.admission_token is not None:
                prepared.admission_token.release()
            self._unregister(request.id)
            if not slot_released:
                self._slots.release()
                slot_released = True

    # -- terminal persistence ------------------------------------------------------------

    @staticmethod
    def _request_warnings(
        prepared: PreparedGeneration, resolution: CitationResolution
    ) -> tuple[str, ...]:
        warnings = list(prepared.warnings)
        if resolution.invalid_labels:
            shown = ", ".join(
                resolution.invalid_labels[:_MAX_INVALID_LABELS_IN_WARNING]
            )
            warnings.append(
                "invalid citation labels ignored (not valid sources): " + shown
            )
        return tuple(warnings)

    def _persist_terminal(
        self,
        prepared: PreparedGeneration,
        text: str,
        status: GenerationRequestStatus,
        *,
        error_message: str | None,
        resolution: CitationResolution | None,
    ) -> tuple[str | None, CitationResolution | None]:
        """Persist assistant message + citations + terminal request state."""
        if self._metrics is not None:
            self._metrics.record_outcome(status.value)
        request = prepared.request
        warnings = prepared.warnings
        if resolution is not None:
            warnings = self._request_warnings(prepared, resolution)
        assistant_id: str | None = None
        if text.strip():
            assistant = self._chats.add_message(
                message_id=str(uuid.uuid4()),
                chat_id=request.chat_id,
                role="assistant",
                content=text,
                model=prepared.model,
                error_message=error_message,
                status=status.value,
            )
            assistant_id = assistant.id
            if resolution is not None:
                by_label = {item.label: item for item in prepared.evidence}
                for citation in resolution.valid:
                    item = by_label[citation.label]
                    self._chats.add_citation(
                        message_id=assistant.id,
                        chunk_id=citation.chunk_id,
                        evidence_id=citation.label,
                        page_start=item.page_start,
                        page_end=item.page_end,
                    )
        self._requests.finish_request(
            request.id,
            status=status,
            assistant_message_id=assistant_id,
            error_message=error_message,
            warnings=warnings,
        )
        return assistant_id, resolution
