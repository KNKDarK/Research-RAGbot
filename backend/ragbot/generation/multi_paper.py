"""Phase 6B multi-paper answer synthesis.

Orchestrates one request end to end:

validate → require configured model → Phase 6A evidence collection
(exactly once) → deterministic insufficient-evidence answer when
nothing was retrieved → batched evidence-note extraction (strict
format, never streamed to the user) → bounded deferred-evidence
rounds reusing stored chunk ids → final synthesis streamed as
answer tokens → citation validation against this request's bundle
label map only → terminal persistence (assistant message +
citations + generation-request row with mode/coverage/rounds).

It subclasses :class:`GenerationService` so multi-paper requests
draw from the **same** generation slot semaphore and cancellation
registry as single-paper chats (shared via constructor injection),
and reuse the idempotency/replay/citation-row machinery. Direct
chat behaviour is unchanged.

Honesty rules:

* incomplete matrix (6A collection raises) → the request is
  persisted ``failed`` and a terminal SSE ``error`` is emitted;
  synthesis never runs;
* zero allocated evidence → the exact deterministic
  ``Insufficient evidence in the selected papers.`` answer is
  persisted ``completed`` and the model is not called for synthesis
  (note extraction is skipped too: there is nothing to extract);
* malformed/truncated notes → ``failed``, no fabricated answer;
* deferred evidence is processed in bounded rounds or explicitly
  warned about — never silently ignored, never claimed covered;
* known limitation (Phase 7A documentation, pre-release hardening):
  deferred chunks processed into notes may sit outside the final
  bundle citation map; factual claims derived solely from such
  deferred-only notes must not be presented as evidence-backed
  cited claims. Citation validation still only links bundle
  labels, but a focused pre-release fix should gate deferred-note
  influence on synthesis claims;
* note-extraction output is never streamed as answer tokens and
  never persisted as an assistant message.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.generation.citations import CitationResolution, validate_citations
from ragbot.generation.multi_paper_prompts import (
    NotesContextError,
    NotesParseError,
    PaperNote,
    build_deferred_notes_prompt,
    build_notes_prompt,
    build_synthesis_prompt,
    deterministic_no_evidence_note,
    merge_deferred_note,
    parse_notes,
)
from ragbot.generation.prompt import INSUFFICIENT_EVIDENCE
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
    _bounded_message,
    _CancelledSignal,
    validate_query_and_client_id,
)
from ragbot.providers.llama_cpp import (
    ContextBudgetExceeded,
    LlamaCppError,
    LlamaCppUnavailable,
)
from ragbot.reasoning.evidence import (
    CollectionResponse,
    EvidenceCollectionError,
    EvidenceEntry,
    EvidenceRequest,
    MultiPaperEvidenceService,
    PaperEvidence,
    resolve_facets,
)
from ragbot.retrieval.evidence import EvidenceItem
from ragbot.retrieval.service import RetrievalService
from ragbot.runtime.bundle import bundle_generation_identity
from ragbot.runtime.leases import InteractiveLeaseHandle, InteractiveLeaseManager
from ragbot.runtime.metrics import RuntimeMetrics

if TYPE_CHECKING:  # pragma: no cover - typing only (avoids import cycle)
    from ragbot.runtime.coordinator import AdmissionToken, RuntimeCoordinator
from ragbot.storage.database import Database
from ragbot.storage.records import GenerationRequestRecord
from ragbot.storage.states import GenerationRequestStatus

logger = logging.getLogger("ragbot.generation.multi_paper")


def _configured_generation_model(generator: object, settings: Settings) -> str | None:
    """Exact embedded generation model identity, or None when blocked."""
    model = getattr(generator, "model_id", None)
    if isinstance(model, str) and model.strip():
        return model.strip()
    return bundle_generation_identity(settings.resolved_runtime_bundle_dir)


__all__ = [
    "MultiPaperGenerationService",
    "PreparedMultiPaper",
]

_MAX_MULTI_QUERY_CHARS = 2000  # Phase 6A EvidenceRequest query bound
_MAX_INVALID_LABELS_IN_WARNING = 10
_INSUFFICIENT = INSUFFICIENT_EVIDENCE


class _StageFailure(Exception):
    """Internal stage failure carrying the terminal SSE error code."""

    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


@dataclass(frozen=True)
class PreparedMultiPaper:
    """A validated multi-paper request ready to stream (or already failed)."""

    request: GenerationRequestRecord
    model: str
    bundle: CollectionResponse | None
    facets: tuple[str, ...]
    matrix_hash: str | None
    evidence_items: tuple[EvidenceItem, ...]
    label_map: Mapping[str, EvidenceEntry]
    paper_rows: Mapping[str, PaperEvidence]
    warnings: tuple[str, ...]
    collection_error: EvidenceCollectionError | None = None
    # Phase 7A interactive lease (None when coordination off/failed).
    lease: InteractiveLeaseHandle | None = None
    # Phase 7B admission token (None when no coordinator configured).
    admission_token: AdmissionToken | None = None


def _matrix_hash(bundle: CollectionResponse) -> str:
    payload = {
        "active_index_version": bundle.active_index_version,
        "papers": [
            {
                "document_id": row.document_id,
                "position": row.position,
                "status": row.status,
                "facets": [[facet.facet_index, facet.status] for facet in row.facets],
                "evidence": list(row.evidence_chunk_ids),
                "deferred": list(row.deferred_chunk_ids),
            }
            for row in bundle.papers
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _entry_item(entry: EvidenceEntry, row: PaperEvidence) -> EvidenceItem:
    """Adapt a 6A bundle entry to EvidenceItem for citation validation."""
    return EvidenceItem(
        label=entry.label,
        chunk_id=entry.chunk_id,
        document_id=entry.document_id,
        parent_id=entry.parent_id,
        filename=row.filename,
        title=row.title,
        origin=DocumentOrigin(row.origin),
        section_title=entry.section_title,
        page_start=entry.page_start,
        page_end=entry.page_end,
        text=entry.text,
        text_kind=entry.text_kind,
        truncated=False,
        parent_label=None,
        dense_rank=entry.dense_rank,
        dense_score=entry.dense_score,
        lexical_rank=entry.lexical_rank,
        lexical_score=entry.lexical_score,
        rrf_score=entry.score,
        estimated_tokens=0,
        rerank_score=entry.rerank_score,
    )


def _entry_mapping(entry: EvidenceEntry, row: PaperEvidence) -> EvidenceMapping:
    return EvidenceMapping(
        label=entry.label,
        chunk_id=entry.chunk_id,
        document_id=entry.document_id,
        parent_id=entry.parent_id,
        filename=row.filename,
        title=row.title,
        origin=row.origin,
        section_title=entry.section_title,
        page_start=entry.page_start,
        page_end=entry.page_end,
    )


def _bundle_warnings(bundle: CollectionResponse) -> tuple[str, ...]:
    warnings: list[str] = []
    degraded = bundle.summary.degraded_facet_count
    if degraded:
        warnings.append(
            f"retrieval degraded for {degraded} paper/facet task(s); "
            "evidence may be incomplete"
        )
    fallback = bundle.summary.rerank_fallback_count
    if fallback:
        warnings.append(
            f"reranking fell back to RRF order for {fallback} paper/facet task(s)"
        )
    return tuple(warnings)


def _coverage_dict(
    bundle: CollectionResponse,
    *,
    rounds_used: int,
    deferred_unprocessed: int,
    context_omitted_labels: Sequence[str] = (),
    context_truncated: bool = False,
) -> dict[str, Any]:
    coverage: dict[str, Any] = bundle.summary.model_dump()
    coverage["rounds_used"] = rounds_used
    coverage["deferred_unprocessed"] = deferred_unprocessed
    coverage["context_omitted_labels"] = list(context_omitted_labels)
    coverage["context_truncated"] = bool(context_omitted_labels or context_truncated)
    coverage["papers"] = [
        {
            "document_id": row.document_id,
            "position": row.position,
            "status": row.status,
            "evidence_count": len(row.evidence_chunk_ids),
            "deferred_count": row.deferred_count,
            "deferred_unprocessed_count": row.deferred_count,
        }
        for row in bundle.papers
    ]
    return coverage


class MultiPaperGenerationService(GenerationService):
    """6B synthesis orchestration sharing the 4B generation runtime."""

    def __init__(
        self,
        database: Database,
        settings: Settings,
        retrieval: RetrievalService,
        generator: Any,
        evidence_service: MultiPaperEvidenceService,
        *,
        slots: threading.BoundedSemaphore | None = None,
        cancel_events: dict[str, threading.Event] | None = None,
        cancel_lock: threading.Lock | None = None,
        metrics: RuntimeMetrics | None = None,
        lease_manager: InteractiveLeaseManager | None = None,
        coordinator: RuntimeCoordinator | None = None,
    ) -> None:
        super().__init__(
            database,
            settings,
            retrieval,
            generator,
            slots=slots,
            cancel_events=cancel_events,
            cancel_lock=cancel_lock,
            metrics=metrics,
            lease_manager=lease_manager,
            coordinator=coordinator,
        )
        self._evidence_service = evidence_service

    # -- preparation ----------------------------------------------------------------

    def prepare_multi_paper(
        self,
        *,
        chat_id: str,
        query: str,
        document_ids: Sequence[str],
        subquestions: Sequence[str] | None,
        client_request_id: str,
    ) -> PreparedMultiPaper | Any:
        validate_query_and_client_id(query, client_request_id)
        if len(query) > _MAX_MULTI_QUERY_CHARS:
            raise ValueError(
                f"query must be at most {_MAX_MULTI_QUERY_CHARS} characters "
                "for multi-paper requests"
            )
        ids: list[str] = []
        for document_id in document_ids:
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("document_ids entries must be non-empty strings")
            ids.append(document_id.strip())
        if not ids:
            raise ValueError(
                "document_ids must be non-empty: multi-paper mode requires "
                "an explicit paper selection (2 or more papers)"
            )
        # Facet *shape* (blank/duplicate) is pre-stream validation,
        # resolved with the exact Phase 6A rules.
        facets = resolve_facets(
            query,
            list(subquestions) if subquestions is not None else None,
            max_subquestions=self._settings.multi_paper_max_subquestions,
        )
        model = _configured_generation_model(self._generator, self._settings)
        if model is None:
            raise GenerationNotConfigured(
                "generation model artifact blocked: MODEL_ARTIFACT_BLOCKED; "
                "supply a verified embedded bundle via RAG_RUNTIME_BUNDLE_DIR "
                "(see .env.example)"
            )
        if self._chats.get_chat(chat_id) is None:
            raise ChatNotFound(f"chat {chat_id!r} not found")

        existing = self._requests.get_by_client_request_id(chat_id, client_request_id)
        if existing is not None:
            return self._mp_existing_outcome(
                existing, query=query, ids=tuple(ids), facets=tuple(facets)
            )

        # Phase 7B: admission gate (atomic vs profile transitions).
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
        # Phase 7A: interactive lease before 6A collection (model work).
        lease = (
            self._lease_manager.acquire(
                f"{chat_id}:{client_request_id}",
                owner=f"api:{client_request_id}",
            )
            if self._lease_manager is not None
            else None
        )
        try:
            bundle = self._evidence_service.collect(
                EvidenceRequest(
                    query=query,
                    document_ids=list(ids),
                    subquestions=(
                        list(subquestions) if subquestions is not None else None
                    ),
                )
            )
        except EvidenceCollectionError as exc:
            return self._persist_collection_failure(
                chat_id=chat_id,
                query=query,
                ids=ids,
                facets=facets,
                client_request_id=client_request_id,
                model=model,
                exc=exc,
                lease=lease,
                admission_token=admission,
            )
        except BaseException:
            if lease is not None:
                lease.release()
            if admission is not None:
                admission.release()
            self._slots.release()
            raise

        try:
            return self._persist_success(
                chat_id=chat_id,
                query=query,
                ids=ids,
                facets=facets,
                client_request_id=client_request_id,
                model=model,
                bundle=bundle,
                lease=lease,
                admission_token=admission,
            )
        except sqlite3.IntegrityError:
            if lease is not None:
                lease.release()
            if admission is not None:
                admission.release()
            self._slots.release()
            raced = self._requests.get_by_client_request_id(chat_id, client_request_id)
            if raced is None:  # pragma: no cover - defensive
                raise
            return self._mp_existing_outcome(
                raced, query=query, ids=tuple(ids), facets=tuple(facets)
            )
        except BaseException:
            if lease is not None:
                lease.release()
            if admission is not None:
                admission.release()
            self._slots.release()
            raise

    def _persist_success(
        self,
        *,
        chat_id: str,
        query: str,
        ids: list[str],
        facets: list[str],
        client_request_id: str,
        model: str,
        bundle: CollectionResponse,
        lease: InteractiveLeaseHandle | None = None,
        admission_token: AdmissionToken | None = None,
    ) -> PreparedMultiPaper:
        paper_rows = {row.document_id: row for row in bundle.papers}
        items = tuple(
            _entry_item(entry, paper_rows[entry.document_id])
            for entry in bundle.evidence
        )
        label_map = {entry.label: entry for entry in bundle.evidence}
        matrix_hash = _matrix_hash(bundle)
        warnings = _bundle_warnings(bundle)
        user_message = self._chats.add_message(
            message_id=str(uuid.uuid4()),
            chat_id=chat_id,
            role="user",
            content=query,
        )
        request_id = str(uuid.uuid4())
        record = self._requests.create_request(
            request_id=request_id,
            chat_id=chat_id,
            client_request_id=client_request_id,
            user_message_id=user_message.id,
            query=query,
            document_ids=list(ids),
            origin=None,
            evidence_limit=None,
            model=model,
            mode="multi_paper",
            subquestions=list(facets),
            matrix_hash=matrix_hash,
        )
        with self._cancel_lock:
            self._cancel_events[request_id] = threading.Event()
        return PreparedMultiPaper(
            request=record,
            model=model,
            bundle=bundle,
            facets=tuple(bundle.facets),
            matrix_hash=matrix_hash,
            evidence_items=items,
            label_map=label_map,
            paper_rows=paper_rows,
            warnings=warnings,
            lease=lease,
            admission_token=admission_token,
        )

    def _mp_existing_outcome(
        self,
        existing: GenerationRequestRecord,
        *,
        query: str,
        ids: tuple[str, ...],
        facets: tuple[str, ...],
    ) -> Any:
        stored_ids = tuple(existing.document_ids or ())
        if not (
            existing.mode == "multi_paper"
            and existing.query == query
            and stored_ids == ids
            and tuple(existing.subquestions) == facets
        ):
            raise ClientRequestConflict(
                "client_request_id was already used with a different query "
                "or paper selection; choose a new client_request_id for a "
                "new question"
            )
        if existing.status is GenerationRequestStatus.RUNNING:
            raise RequestInProgress(
                "a generation request with this client_request_id is already running"
            )
        return self._replay_prepared(existing)

    def _persist_collection_failure(
        self,
        *,
        chat_id: str,
        query: str,
        ids: list[str],
        facets: list[str],
        client_request_id: str,
        model: str,
        exc: EvidenceCollectionError,
        lease: InteractiveLeaseHandle | None = None,
        admission_token: AdmissionToken | None = None,
    ) -> PreparedMultiPaper:
        """Persist failed (matrix incomplete) and hand back an error stream."""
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
                document_ids=list(ids),
                origin=None,
                evidence_limit=None,
                model=model,
                mode="multi_paper",
                subquestions=list(facets),
                matrix_hash=None,
            )
        except BaseException:
            if lease is not None:
                lease.release()
            if admission_token is not None:
                admission_token.release()
            self._slots.release()
            raise
        with self._cancel_lock:
            self._cancel_events[request_id] = threading.Event()
        finished = self._requests.finish_request(
            record.id,
            status=GenerationRequestStatus.FAILED,
            error_message=_bounded_message(RuntimeError(f"{exc.code}: {exc.message}")),
            warnings=(),
        )
        return PreparedMultiPaper(
            request=finished,
            model=model,
            bundle=None,
            facets=tuple(facets),
            matrix_hash=None,
            evidence_items=(),
            label_map={},
            paper_rows={},
            warnings=(),
            collection_error=exc,
            lease=lease,
            admission_token=admission_token,
        )

    # -- streaming --------------------------------------------------------------------

    def stream_multi_paper(
        self, prepared: PreparedMultiPaper | Any
    ) -> Iterator[StreamEvent]:
        from ragbot.generation.service import ReplayPrepared

        if isinstance(prepared, ReplayPrepared):
            yield from self._stream_mp_replay(prepared)
            return
        assert isinstance(prepared, PreparedMultiPaper)
        yield from self._stream_mp_fresh(prepared)

    def _stream_mp_replay(self, prepared: Any) -> Iterator[StreamEvent]:
        record = prepared.request
        yield StreamStatus("replaying")
        if prepared.mappings:
            yield StreamEvidence(prepared.mappings, coverage=record.coverage)
        elif record.coverage is not None:
            yield StreamEvidence((), coverage=record.coverage)
        coverage = record.coverage or {}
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
                degraded_retrieval=bool(coverage.get("degraded_facet_count")),
                coverage=record.coverage,
                rounds_used=record.rounds_used,
                deferred_unprocessed=coverage.get("deferred_unprocessed")
                if isinstance(coverage.get("deferred_unprocessed"), int)
                else None,
                context_truncated=bool(coverage.get("context_truncated")),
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

    def _stream_mp_fresh(self, prepared: PreparedMultiPaper) -> Iterator[StreamEvent]:
        request = prepared.request
        started = time.perf_counter()
        timings: dict[str, float] = {}
        rounds_used = 0
        deferred_unprocessed = 0
        context_omitted: tuple[str, ...] = ()
        context_truncated = False
        synthesis_parts: list[str] = []
        try:
            yield StreamStatus("evidence_collecting")
            if prepared.collection_error is not None:
                exc = prepared.collection_error
                timings["evidence"] = round((time.perf_counter() - started) * 1000, 3)
                yield StreamError(
                    code=exc.code,
                    message=exc.message,
                    retryable=exc.status_code >= 500,
                    request_id=request.id,
                )
                return
            bundle = prepared.bundle
            assert bundle is not None
            if bundle.timings.get("total_ms") is not None:
                timings["evidence"] = float(bundle.timings["total_ms"])
            initial_coverage = _coverage_dict(
                bundle,
                rounds_used=0,
                deferred_unprocessed=bundle.summary.deferred_evidence_count,
            )
            _attach_unprocessed(
                initial_coverage,
                bundle,
                {row.document_id: row.deferred_chunk_ids for row in bundle.papers},
            )
            # Per-paper unprocessed split for the initial coverage view.
            mappings = tuple(
                _entry_mapping(entry, prepared.paper_rows[entry.document_id])
                for entry in bundle.evidence
            )
            yield StreamEvidence(mappings, coverage=initial_coverage)

            if not bundle.evidence:
                yield StreamStatus("no_evidence")
                coverage = _coverage_dict(
                    bundle,
                    rounds_used=0,
                    deferred_unprocessed=0,
                )
                assistant = self._chats.add_message(
                    message_id=str(uuid.uuid4()),
                    chat_id=request.chat_id,
                    role="assistant",
                    content=_INSUFFICIENT,
                    model=None,
                    status=GenerationRequestStatus.COMPLETED.value,
                )
                self._requests.finish_request(
                    request.id,
                    status=GenerationRequestStatus.COMPLETED,
                    assistant_message_id=assistant.id,
                    warnings=prepared.warnings,
                    rounds_used=0,
                    coverage=coverage,
                )
                timings["total"] = round((time.perf_counter() - started) * 1000, 3)
                yield StreamDone(
                    request_id=request.id,
                    user_message_id=request.user_message_id,
                    assistant_message_id=assistant.id,
                    status=GenerationRequestStatus.COMPLETED.value,
                    text=_INSUFFICIENT,
                    citations=(),
                    invalid_labels=(),
                    warnings=prepared.warnings,
                    degraded_retrieval=bundle.summary.degraded_facet_count > 0,
                    timings_ms=timings,
                    coverage=coverage,
                    rounds_used=0,
                    deferred_unprocessed=0,
                )
                return

            # -- notes stage -----------------------------------------------------
            notes_started = time.perf_counter()
            notes: dict[str, PaperNote] = {}
            entries_by_paper: dict[str, list[EvidenceEntry]] = {}
            for entry in bundle.evidence:
                entries_by_paper.setdefault(entry.document_id, []).append(entry)
            evidence_papers = [
                row.document_id
                for row in bundle.papers
                if entries_by_paper.get(row.document_id)
            ]
            batches = _chunks(
                evidence_papers,
                self._settings.multi_paper_notes_max_papers_per_call,
            )
            failure: _StageFailure | None = None
            cancelled = False
            try:
                for batch_index, batch in enumerate(batches):
                    yield StreamStatus(
                        "notes_extracting",
                        batch=batch_index + 1,
                        total_batches=len(batches),
                    )
                    if self._cancel_requested(request.id):
                        raise _CancelledSignal
                    spec = [
                        (
                            doc_id,
                            prepared.paper_rows[doc_id].title,
                            prepared.paper_rows[doc_id].filename,
                            entries_by_paper[doc_id],
                        )
                        for doc_id in batch
                    ]
                    prompt, allowed = build_notes_prompt(
                        query=bundle.query,
                        facets=bundle.facets,
                        papers=spec,
                        settings=self._settings,
                    )
                    text, _info = self._drain_notes(
                        prompt, request.id, lease=prepared.lease
                    )
                    parsed = parse_notes(text, allowed, evidence_kind="label")
                    notes.update(parsed)
            except _CancelledSignal:
                cancelled = True
            except NotesContextError as exc:
                failure = _StageFailure(
                    "context_budget_exceeded", str(exc), retryable=False
                )
            except NotesParseError as exc:
                failure = _StageFailure(
                    "notes_malformed",
                    f"evidence-note extraction returned malformed output: {exc}",
                    retryable=True,
                )
            except _StageFailure as stage_exc:
                failure = stage_exc
            except GeneratorExit:
                self._finish_mp(
                    prepared,
                    "",
                    GenerationRequestStatus.CANCELLED,
                    error_message="client disconnected during generation",
                    warnings=prepared.warnings,
                    resolution=None,
                    rounds_used=rounds_used,
                    coverage=None,
                )
                raise

            # -- deferred rounds ---------------------------------------------------
            deferred_remaining: dict[str, list[str]] = {
                row.document_id: list(row.deferred_chunk_ids)
                for row in bundle.papers
                if row.deferred_chunk_ids
            }
            deferred_missing: set[str] = set()
            if failure is None and not cancelled:
                try:
                    rounds_used, deferred_missing = yield from (
                        self._deferred_rounds(
                            prepared, bundle, notes, deferred_remaining
                        )
                    )
                except GeneratorExit:
                    self._finish_mp(
                        prepared,
                        "",
                        GenerationRequestStatus.CANCELLED,
                        error_message="client disconnected during generation",
                        warnings=prepared.warnings,
                        resolution=None,
                        rounds_used=rounds_used,
                        coverage=None,
                    )
                    raise
                # _deferred_rounds signals cancellation via -1.
                if rounds_used == -1:
                    cancelled = True
                    rounds_used = 0
            deferred_unprocessed = sum(
                len(ids) for ids in deferred_remaining.values()
            ) + len(deferred_missing)
            timings["notes"] = round((time.perf_counter() - notes_started) * 1000, 3)

            warnings = list(prepared.warnings)
            if deferred_unprocessed:
                warnings.append(
                    "some evidence was not processed: "
                    f"{deferred_unprocessed} deferred chunk(s) remain "
                    "unprocessed within the configured bounds"
                )
            coverage = _coverage_dict(
                bundle,
                rounds_used=rounds_used,
                deferred_unprocessed=deferred_unprocessed,
            )
            if deferred_unprocessed:
                _attach_unprocessed(coverage, bundle, deferred_remaining)

            if cancelled:
                self._finish_mp(
                    prepared,
                    "",
                    GenerationRequestStatus.CANCELLED,
                    error_message=None,
                    warnings=tuple(warnings),
                    resolution=None,
                    rounds_used=rounds_used,
                    coverage=coverage,
                )
                yield StreamCancelled(
                    request_id=request.id,
                    assistant_message_id=None,
                    partial_text="",
                )
                return
            if failure is not None:
                self._finish_mp(
                    prepared,
                    "",
                    GenerationRequestStatus.FAILED,
                    error_message=failure.message,
                    warnings=tuple(warnings),
                    resolution=None,
                    rounds_used=rounds_used,
                    coverage=coverage,
                )
                yield StreamError(
                    code=failure.code,
                    message=failure.message,
                    retryable=failure.retryable,
                    request_id=request.id,
                )
                return

            # -- synthesis ---------------------------------------------------------
            yield StreamStatus("synthesizing")
            ordered_notes: list[tuple[PaperNote, str | None, str]] = []
            for row in bundle.papers:
                note = notes.get(row.document_id) or (
                    deterministic_no_evidence_note(row.document_id)
                )
                ordered_notes.append((note, row.title, row.filename))
            built = build_synthesis_prompt(
                query=bundle.query,
                facets=bundle.facets,
                notes=ordered_notes,
                entries=list(bundle.evidence),
                settings=self._settings,
            )
            context_omitted = built.omitted_labels
            context_truncated = built.notes_truncated or bool(context_omitted)
            if context_omitted:
                warnings.append(
                    "context budget: "
                    f"{len(context_omitted)} evidence block(s) were omitted "
                    "from the synthesis prompt"
                )
            if built.notes_truncated:
                warnings.append("context budget: evidence notes were truncated to fit")
            coverage = _coverage_dict(
                bundle,
                rounds_used=rounds_used,
                deferred_unprocessed=deferred_unprocessed,
                context_omitted_labels=context_omitted,
                context_truncated=context_truncated,
            )
            _attach_unprocessed(coverage, bundle, deferred_remaining)

            outcome = GenerationRequestStatus.COMPLETED
            error_message: str | None = None
            error_code: str | None = None
            retryable = False
            provider_info: dict[str, Any] = {}
            synth_started = time.perf_counter()
            first_token_at: float | None = None
            provider_stream: Iterator[Any] | None = None
            try:
                provider_stream = self._generator.generate_stream(built.prompt)
                saw_done = False
                for chunk in provider_stream:
                    if prepared.lease is not None:
                        prepared.lease.maybe_heartbeat()
                    if self._cancel_requested(request.id):
                        raise _CancelledSignal
                    if chunk.text:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        synthesis_parts.append(chunk.text)
                        yield StreamToken(chunk.text)
                    if chunk.done:
                        saw_done = True
                        provider_info = dict(chunk.info)
                        break
                if not saw_done:
                    raise LlamaCppError("generation stream ended before completion")
            except _CancelledSignal:
                outcome = GenerationRequestStatus.CANCELLED
            except GeneratorExit:
                self._finish_mp(
                    prepared,
                    "".join(synthesis_parts),
                    GenerationRequestStatus.CANCELLED,
                    error_message="client disconnected during generation",
                    warnings=tuple(warnings),
                    resolution=None,
                    rounds_used=rounds_used,
                    coverage=coverage,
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
            finally:
                if provider_stream is not None:
                    close = getattr(provider_stream, "close", None)
                    if callable(close):
                        close()
            if self._metrics is not None:
                eval_count = provider_info.get("eval_count")
                self._metrics.record_timing(
                    "generation_total",
                    (time.perf_counter() - synth_started) * 1000,
                    fragments=len(synthesis_parts),
                    provider_eval_count=(
                        eval_count if isinstance(eval_count, int) else None
                    ),
                )
                if first_token_at is not None:
                    self._metrics.record_timing(
                        "generation_ttft",
                        (first_token_at - synth_started) * 1000,
                    )
            timings["synthesis"] = round(
                (time.perf_counter() - synth_started) * 1000, 3
            )

            text = "".join(synthesis_parts)
            if outcome is GenerationRequestStatus.COMPLETED and not text.strip():
                outcome = GenerationRequestStatus.FAILED
                error_code = "provider_error"
                error_message = "provider returned an empty completion"
            resolution: CitationResolution | None = None
            if outcome is GenerationRequestStatus.COMPLETED:
                resolution = validate_citations(text, prepared.evidence_items)
                if resolution.invalid_labels:
                    shown = ", ".join(
                        resolution.invalid_labels[:_MAX_INVALID_LABELS_IN_WARNING]
                    )
                    warnings.append(
                        f"invalid citation labels ignored (not valid sources): {shown}"
                    )
            assistant_id = self._finish_mp(
                prepared,
                text,
                outcome,
                error_message=error_message,
                warnings=tuple(warnings),
                resolution=resolution,
                rounds_used=rounds_used,
                coverage=coverage,
            )
            timings["total"] = round((time.perf_counter() - started) * 1000, 3)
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
                    warnings=tuple(warnings),
                    degraded_retrieval=bundle.summary.degraded_facet_count > 0,
                    timings_ms=timings,
                    provider_info=provider_info,
                    coverage=coverage,
                    rounds_used=rounds_used,
                    deferred_unprocessed=deferred_unprocessed,
                    context_truncated=context_truncated,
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
            if prepared.lease is not None:
                prepared.lease.release()
            if prepared.admission_token is not None:
                prepared.admission_token.release()
            self._unregister(request.id)
            self._slots.release()

    # -- deferred rounds ------------------------------------------------------------

    def _deferred_rounds(
        self,
        prepared: PreparedMultiPaper,
        bundle: CollectionResponse,
        notes: dict[str, PaperNote],
        deferred_remaining: dict[str, list[str]],
    ) -> Generator[StreamEvent, None, tuple[int, set[str]]]:
        """Generator yielding status events; returns (rounds_used, missing_ids).

        Cancellation is signalled by returning rounds_used == -1 with
        the remaining map mutated in place. Malformed deferred output
        stops further rounds (primary notes are kept) — the caller
        reports the remainder as unprocessed with a warning.
        """
        settings = self._settings
        per_round = settings.multi_paper_deferred_per_round
        batch_size = settings.multi_paper_notes_max_papers_per_call
        missing: set[str] = set()
        rounds_used = 0
        order = [row.document_id for row in bundle.papers]
        for round_no in range(1, settings.multi_paper_max_deferred_rounds + 1):
            pending = [doc for doc in order if deferred_remaining.get(doc)]
            if not pending:
                break
            rounds_used = round_no
            for batch in _chunks(pending, batch_size):
                yield StreamStatus("notes_extracting", batch=None, total_batches=None)
                if self._cancel_requested(prepared.request.id):
                    return -1, missing
                spec: list[Any] = []
                presented: dict[str, list[str]] = {}
                for doc_id in batch:
                    wanted = deferred_remaining[doc_id][:per_round]
                    records = self._documents.get_chunks_by_ids(wanted)
                    loaded: list[
                        tuple[str, str | None, int | None, int | None, str]
                    ] = []
                    for chunk_id in wanted:
                        record = records.get(chunk_id)
                        if record is None:
                            missing.add(chunk_id)
                            deferred_remaining[doc_id] = [
                                cid
                                for cid in deferred_remaining[doc_id]
                                if cid != chunk_id
                            ]
                            continue
                        loaded.append(
                            (
                                chunk_id,
                                record.section_title,
                                record.page_start,
                                record.page_end,
                                record.text,
                            )
                        )
                    if loaded:
                        presented[doc_id] = [item[0] for item in loaded]
                        row = prepared.paper_rows[doc_id]
                        spec.append((doc_id, row.title, row.filename, loaded))
                if not spec:
                    # Everything wanted was missing from storage.
                    for doc_id in batch:
                        deferred_remaining[doc_id] = []
                    continue
                prompt, allowed = build_deferred_notes_prompt(
                    query=bundle.query,
                    facets=bundle.facets,
                    papers=spec,
                    settings=settings,
                )
                try:
                    text, _info = self._drain_notes(
                        prompt, prepared.request.id, lease=prepared.lease
                    )
                    parsed = parse_notes(text, allowed, evidence_kind="chunk")
                except _CancelledSignal:
                    return -1, missing
                except (NotesParseError, _StageFailure):
                    # Stop deferred processing; primary notes stand and
                    # the remainder is reported as unprocessed.
                    return rounds_used, missing
                for doc_id, supplementary in parsed.items():
                    primary = notes.get(doc_id) or (
                        deterministic_no_evidence_note(doc_id)
                    )
                    if primary.deterministic:
                        merged = PaperNote(
                            document_id=doc_id,
                            status="evidence_found",
                            method=supplementary.method,
                            dataset=supplementary.dataset,
                            findings=supplementary.findings,
                            limitations=supplementary.limitations,
                            evidence_labels=(),
                            missing=supplementary.missing,
                            deferred_chunk_ids=supplementary.deferred_chunk_ids,
                            deterministic=False,
                        )
                    else:
                        merged = merge_deferred_note(primary, supplementary)
                    notes[doc_id] = merged
                    done_ids = set(allowed.get(doc_id, frozenset()))
                    deferred_remaining[doc_id] = [
                        cid for cid in deferred_remaining[doc_id] if cid not in done_ids
                    ]
                # Papers whose chunks were presented but not admitted
                # by the parser (not in allowed) keep their remainder.
        return rounds_used, missing

    # -- provider helpers -------------------------------------------------------------

    def _drain_notes(
        self,
        prompt: str,
        request_id: str,
        lease: InteractiveLeaseHandle | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Drain a non-user-facing generation stream (notes stage).

        Raises _CancelledSignal on cooperative cancellation,
        _StageFailure for provider/truncation failures.
        """
        started = time.perf_counter()
        parts: list[str] = []
        info: dict[str, Any] = {}
        saw_done = False
        stream: Iterator[Any] | None = None
        try:
            stream = self._generator.generate_stream(prompt)
            for chunk in stream:
                if lease is not None:
                    lease.maybe_heartbeat()
                if self._cancel_requested(request_id):
                    raise _CancelledSignal
                if chunk.text:
                    parts.append(chunk.text)
                if chunk.done:
                    saw_done = True
                    info = dict(chunk.info)
                    break
            if not saw_done:
                raise _StageFailure(
                    "notes_truncated",
                    "evidence-note extraction stream ended before "
                    "completion (output may have been truncated)",
                    retryable=True,
                )
        except ContextBudgetExceeded as exc:
            raise _StageFailure(
                "CONTEXT_BUDGET_EXCEEDED", _bounded_message(exc), retryable=False
            ) from exc
        except LlamaCppUnavailable as exc:
            raise _StageFailure(
                "provider_unavailable", _bounded_message(exc), retryable=True
            ) from exc
        except LlamaCppError as exc:
            status = getattr(exc, "status", None)
            raise _StageFailure(
                "provider_error",
                _bounded_message(exc),
                retryable=isinstance(status, int) and status >= 500,
            ) from exc
        finally:
            if stream is not None:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            if self._metrics is not None:
                eval_count = info.get("eval_count")
                self._metrics.record_timing(
                    "notes_extraction",
                    (time.perf_counter() - started) * 1000,
                    provider_eval_count=(
                        eval_count if isinstance(eval_count, int) else None
                    ),
                )
        if info.get("done_reason") == "length":
            raise _StageFailure(
                "notes_truncated",
                "evidence-note extraction hit the output limit "
                "(num_predict); the stage was not silently shortened",
                retryable=True,
            )
        return "".join(parts), info

    # -- persistence --------------------------------------------------------------------

    def _finish_mp(
        self,
        prepared: PreparedMultiPaper,
        text: str,
        status: GenerationRequestStatus,
        *,
        error_message: str | None,
        warnings: tuple[str, ...],
        resolution: CitationResolution | None,
        rounds_used: int,
        coverage: dict[str, Any] | None,
    ) -> str | None:
        if self._metrics is not None:
            self._metrics.record_outcome(status.value)
        request = prepared.request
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
                by_label = {item.label: item for item in prepared.evidence_items}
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
            rounds_used=rounds_used,
            coverage=coverage,
        )
        return assistant_id


def _chunks(items: Sequence[str], size: int) -> list[list[str]]:
    size = max(size, 1)
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _attach_unprocessed(
    coverage: dict[str, Any],
    bundle: CollectionResponse,
    deferred_remaining: Mapping[str, Sequence[str]],
) -> None:
    for paper in coverage.get("papers", []):
        doc_id = paper.get("document_id")
        if isinstance(doc_id, str):
            paper["deferred_unprocessed_count"] = len(
                deferred_remaining.get(doc_id, ())
            )
