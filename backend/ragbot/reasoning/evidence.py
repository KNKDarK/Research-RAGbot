"""Phase 6A: bounded multi-paper evidence collection.

Collects evidence for an explicit, caller-selected list of papers
without generating anything. The endpoint is read-only: it runs the
existing hybrid ``RetrievalService`` once per (paper, facet) pair —
sequentially, one paper scope per call — then merges the per-paper
results into a deterministic evidence bundle.

Hard rules (see ``specs/phase-6a-multi-paper-evidence``):

- Selection is always explicit and ordered; an empty selection is a
  validation error, never a whole-library search.
- Every selected paper is prevalidated against authoritative SQLite
  (exists, ``ready``, active index version, retrievable child chunks)
  before any retrieval runs. Invalid selections fail explicitly and
  nothing is silently omitted.
- Retrieval errors are never reported as ``no_evidence``. Facet
  infrastructure failures (``rebuild_required`` /
  ``index_unavailable`` / other retrieval failures) fail the whole
  request with bounded per-paper errors instead of returning a
  partial matrix that could be mistaken for complete.
- Allocation is fair round-robin in canonical paper order; every
  candidate that does not fit is reported as deferred, never dropped
  silently. Raw scores from separately scoped searches are never
  compared across papers.
- ``E1..En`` labels are bundle-scoped, assigned only after
  allocation, and map back to ``chunk_id`` + ``document_id``. They
  are not persisted and are not chat citations.

No generation happens here: no LLM calls, no chats, no generation
requests, no generation semaphore.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ragbot.config import Settings
from ragbot.retrieval.evidence import EvidenceItem
from ragbot.retrieval.service import (
    RetrievalIndexUnavailable,
    RetrievalRebuildRequired,
    RetrievalResult,
    RetrievalService,
)
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.states import DocumentStatus

logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 2000
MAX_SUBQUESTION_LENGTH = 1000
MAX_DOCUMENT_ID_LENGTH = 256
# Absolute structural cap; the configured server bound
# (``multi_paper_max_papers``) may be tighter and is enforced by the
# service on top of this.
ABSOLUTE_MAX_PAPERS = 12
ABSOLUTE_MAX_SUBQUESTIONS = 3

FacetStatus = Literal["evidence_found", "no_evidence", "retrieval_error"]
PaperStatus = Literal[
    "evidence_found", "no_evidence", "retrieval_error", "budget_deferred"
]
SelectionStatus = Literal["ok", "not_found", "not_ready", "stale_index", "no_chunks"]


# ---------------------------------------------------------------------------
# Request / response contract
# ---------------------------------------------------------------------------


class EvidenceRequest(BaseModel):
    """Explicit multi-paper evidence request.

    ``document_ids`` is required, ordered, and never empty: there is
    deliberately no whole-library mode. ``subquestions`` are caller
    supplied facets (max 3); when absent the original ``query`` is
    the single facet. No candidate-count, model, or collection
    overrides are accepted (``extra="forbid"``).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_LENGTH)
    document_ids: list[str] = Field(
        min_length=1,
        max_length=ABSOLUTE_MAX_PAPERS,
    )
    subquestions: list[str] | None = Field(
        default=None,
        max_length=ABSOLUTE_MAX_SUBQUESTIONS,
    )
    per_paper_limit: int | None = Field(default=None, ge=1, le=100)


class PaperSelectionStatus(BaseModel):
    """Per-paper prevalidation outcome (bounded, no paths)."""

    document_id: str
    status: SelectionStatus
    detail: str


class PerPaperError(BaseModel):
    """Bounded per-paper/facet error carried in failure details."""

    document_id: str
    facet_index: int | None = None
    code: str
    message: str


class FacetCoverage(BaseModel):
    """Coverage state for one (paper, facet) retrieval task."""

    document_id: str
    facet_index: int
    facet: str
    status: FacetStatus
    matched_chunk_count: int = 0
    degraded: bool = False
    rerank_applied: bool = False
    rerank_candidates: int = 0
    rerank_error: str | None = None
    dropped_count: int = 0
    duration_ms: float = 0.0


class PaperEvidence(BaseModel):
    """One selected paper's row in the evidence matrix."""

    document_id: str
    position: int  # 1-based canonical position (caller order)
    title: str | None
    filename: str
    origin: str
    status: PaperStatus
    facets: list[FacetCoverage] = Field(default_factory=list)
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    deferred_chunk_ids: list[str] = Field(default_factory=list)
    deferred_count: int = 0
    errors: list[PerPaperError] = Field(default_factory=list)


class EvidenceEntry(BaseModel):
    """One allocated evidence block with its bundle-scoped label."""

    label: str  # E1..En, response-scoped only, never persisted
    chunk_id: str
    parent_id: str | None
    document_id: str
    facet_indices: list[int]
    section_title: str | None
    page_start: int | None
    page_end: int | None
    text: str
    text_kind: str  # "child" (exact child) | "parent" (parent-expanded)
    # Per-facet diagnostics of the occurrence that won allocation.
    # Scores come from separately scoped searches and are NOT
    # comparable across papers.
    score: float
    rerank_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None


class DeferredEntry(BaseModel):
    """A deduplicated candidate excluded by the evidence budget."""

    chunk_id: str
    document_id: str
    facet_indices: list[int]
    reason: Literal["not_allocated"]


class CoverageSummary(BaseModel):
    selected_paper_count: int
    papers_with_evidence: int
    papers_without_evidence: int
    papers_with_retrieval_errors: int
    included_evidence_count: int
    deferred_evidence_count: int
    degraded_facet_count: int
    rerank_applied_count: int
    rerank_fallback_count: int
    complete: bool
    truncated: bool
    degraded: bool


class CollectionResponse(BaseModel):
    query: str
    facets: list[str]
    papers: list[PaperEvidence]
    evidence: list[EvidenceEntry]
    deferred: list[DeferredEntry]
    summary: CoverageSummary
    active_index_version: str | None
    reranking_enabled: bool
    timings: dict[str, float] = Field(default_factory=dict)


class EvidenceCollectionError(Exception):
    """Collection failure mapped to the standard envelope by ``main``."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        hint: str | None = None,
        papers: list[PaperSelectionStatus] | None = None,
        per_paper_errors: list[PerPaperError] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.hint = hint
        self.papers = papers
        self.per_paper_errors = per_paper_errors


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


@dataclass
class _Collected:
    item: EvidenceItem
    facet_indices: set[int] = field(default_factory=set)


@dataclass
class _PaperWork:
    document_id: str
    position: int
    title: str | None
    filename: str
    origin: str
    valid_child_ids: set[str]
    collected: dict[str, _Collected] = field(default_factory=dict)
    facets: list[FacetCoverage] = field(default_factory=list)
    errors: list[PerPaperError] = field(default_factory=list)


def _normalize_facet_key(text: str) -> str:
    return " ".join(text.split()).casefold()


def resolve_facets(
    query: str,
    subquestions: list[str] | None,
    *,
    max_subquestions: int,
) -> list[str]:
    """Resolve caller facets (shared by 6A collection and 6B synthesis).

    Absent subquestions yield the original query as the single facet.
    Blank or duplicate-after-normalization facets are rejected.
    """
    if subquestions is None:
        return [query]
    facets: list[str] = []
    seen: set[str] = set()
    for raw in subquestions:
        facet = raw.strip()
        if not facet:
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                "subquestions must not contain blank entries",
            )
        if len(facet) > MAX_SUBQUESTION_LENGTH:
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                f"subquestion exceeds {MAX_SUBQUESTION_LENGTH} characters",
            )
        key = _normalize_facet_key(facet)
        if key in seen:
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                "subquestions must be distinct after normalization",
            )
        seen.add(key)
        facets.append(facet)
    if not facets:
        raise EvidenceCollectionError(
            422,
            "invalid_request",
            "subquestions must contain at least one facet when provided; "
            "omit the field to use the original query as the single facet",
        )
    if len(facets) > max_subquestions:
        raise EvidenceCollectionError(
            422,
            "invalid_request",
            f"at most {max_subquestions} subquestions are allowed",
        )
    return facets


class MultiPaperEvidenceService:
    """Bounded, sequential, read-only multi-paper evidence fan-out."""

    def __init__(
        self,
        database: Database,
        settings: Settings,
        retrieval: RetrievalService,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        self._settings = settings
        self._retrieval = retrieval
        self._metrics = metrics
        self._documents = DocumentRepository(database)
        self._manifests = IndexManifestRepository(database)

    # -- public -------------------------------------------------------------

    def collect(self, request: EvidenceRequest) -> CollectionResponse:
        started = time.perf_counter()
        settings = self._settings
        facets = self._resolve_facets(request)
        document_ids = self._resolve_selection(request)

        task_count = len(document_ids) * len(facets)
        if task_count > settings.multi_paper_max_tasks:
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                f"paper x facet task count {task_count} exceeds the maximum "
                f"of {settings.multi_paper_max_tasks} tasks; reduce the "
                "selected papers or subquestions",
            )
        per_paper_limit = self._resolve_per_paper_limit(request)
        total_limit = settings.multi_paper_total_limit

        prevalidation_started = time.perf_counter()
        papers, active_version = self._prevalidate(document_ids)
        prevalidation_ms = (time.perf_counter() - prevalidation_started) * 1000

        fanout_started = time.perf_counter()
        self._fan_out(papers, facets, per_paper_limit)
        self._raise_for_facet_errors(papers)
        fanout_ms = (time.perf_counter() - fanout_started) * 1000

        allocation_started = time.perf_counter()
        response = self._allocate(
            request=request,
            facets=facets,
            papers=papers,
            per_paper_limit=per_paper_limit,
            total_limit=total_limit,
            active_version=active_version,
        )
        allocation_ms = (time.perf_counter() - allocation_started) * 1000
        if self._metrics is not None:
            try:
                self._metrics.record_timing(
                    "evidence_collection",
                    (time.perf_counter() - started) * 1000,
                )
            except Exception:  # noqa: BLE001, S110 - metrics must never break collection
                pass
        response.timings = {
            "prevalidation_ms": round(prevalidation_ms, 3),
            "fanout_ms": round(fanout_ms, 3),
            "allocation_ms": round(allocation_ms, 3),
            "total_ms": round((time.perf_counter() - started) * 1000, 3),
        }
        return response

    # -- validation ---------------------------------------------------------

    def _resolve_facets(self, request: EvidenceRequest) -> list[str]:
        return resolve_facets(
            request.query,
            request.subquestions,
            max_subquestions=self._settings.multi_paper_max_subquestions,
        )

    def _resolve_selection(self, request: EvidenceRequest) -> list[str]:
        settings = self._settings
        document_ids = [d.strip() for d in request.document_ids]
        if any(not d for d in document_ids):
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                "document_ids must not contain empty identifiers",
            )
        if any(len(d) > MAX_DOCUMENT_ID_LENGTH for d in document_ids):
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                f"document_ids entries must be at most "
                f"{MAX_DOCUMENT_ID_LENGTH} characters",
            )
        if len(set(document_ids)) != len(document_ids):
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                "document_ids must not contain duplicates",
            )
        if len(document_ids) < settings.multi_paper_min_papers:
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                f"at least {settings.multi_paper_min_papers} papers must be "
                f"selected explicitly; got {len(document_ids)}. An empty or "
                "single-paper selection never broadens retrieval scope",
            )
        if len(document_ids) > settings.multi_paper_max_papers:
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                f"at most {settings.multi_paper_max_papers} papers may be "
                f"selected; got {len(document_ids)}",
            )
        return document_ids

    def _resolve_per_paper_limit(self, request: EvidenceRequest) -> int:
        bound = self._settings.multi_paper_per_paper_limit
        if request.per_paper_limit is None:
            return bound
        if request.per_paper_limit > bound:
            raise EvidenceCollectionError(
                422,
                "invalid_request",
                f"per_paper_limit must be <= {bound} (server bound)",
            )
        return request.per_paper_limit

    # -- prevalidation --------------------------------------------------------

    def _prevalidate(self, document_ids: list[str]) -> tuple[list[_PaperWork], str]:
        active = self._manifests.get_active()
        if active is None:
            raise EvidenceCollectionError(
                503,
                "index_unavailable",
                "no active index manifest exists; activate or rebuild the "
                "index before collecting evidence",
                hint="activate or rebuild the index: "
                "python -m ragbot.index_admin activate",
            )
        active_version = active.index_version
        statuses: list[PaperSelectionStatus] = []
        works: list[_PaperWork] = []
        for index, document_id in enumerate(document_ids):
            document = self._documents.get_document(document_id)
            if document is None:
                statuses.append(
                    PaperSelectionStatus(
                        document_id=document_id,
                        status="not_found",
                        detail="document not found",
                    )
                )
                continue
            if document.status != DocumentStatus.READY:
                statuses.append(
                    PaperSelectionStatus(
                        document_id=document_id,
                        status="not_ready",
                        detail=(
                            f"document status is '{document.status.value}'; "
                            "expected 'ready'"
                        ),
                    )
                )
                continue
            if document.index_version != active_version:
                statuses.append(
                    PaperSelectionStatus(
                        document_id=document_id,
                        status="stale_index",
                        detail=(
                            f"document index version "
                            f"{document.index_version!r} does not match the "
                            f"active index {active_version!r}; a rebuild is "
                            "required"
                        ),
                    )
                )
                continue
            chunks = self._documents.list_chunks(document_id)
            valid_child_ids = {
                chunk.id for chunk in chunks if chunk.index_version == active_version
            }
            if not valid_child_ids:
                statuses.append(
                    PaperSelectionStatus(
                        document_id=document_id,
                        status="no_chunks",
                        detail=(
                            "document has no retrievable child chunks in "
                            "the active index"
                        ),
                    )
                )
                continue
            metadata = self._documents.get_paper_metadata(document_id)
            statuses.append(
                PaperSelectionStatus(
                    document_id=document_id, status="ok", detail="eligible"
                )
            )
            works.append(
                _PaperWork(
                    document_id=document_id,
                    position=index + 1,
                    title=metadata.title if metadata else None,
                    filename=document.original_filename,
                    origin=document.origin.value,
                    valid_child_ids=valid_child_ids,
                )
            )
        if any(s.status != "ok" for s in statuses):
            raise EvidenceCollectionError(
                422,
                "invalid_selection",
                "one or more selected papers are not eligible for evidence "
                "collection; no retrieval was performed",
                papers=statuses,
            )
        return works, active_version

    # -- fan-out ----------------------------------------------------------------

    def _fan_out(
        self,
        papers: list[_PaperWork],
        facets: list[str],
        per_paper_limit: int,
    ) -> None:
        # Request-scoped cache keyed on the full retrieval identity
        # (paper scope, facet text). Never shared across requests.
        cache: dict[tuple[str, str], RetrievalResult] = {}
        for facet_index, facet in enumerate(facets):
            for paper in papers:
                coverage = FacetCoverage(
                    document_id=paper.document_id,
                    facet_index=facet_index,
                    facet=facet,
                    status="no_evidence",
                )
                paper.facets.append(coverage)
                started = time.perf_counter()
                key = (paper.document_id, facet)
                try:
                    if key not in cache:
                        cache[key] = self._retrieval.search(
                            facet,
                            document_ids=[paper.document_id],
                            limit=per_paper_limit,
                        )
                    result = cache[key]
                except RetrievalRebuildRequired as exc:
                    self._record_facet_error(
                        paper, coverage, "rebuild_required", str(exc)
                    )
                    coverage.duration_ms = _elapsed_ms(started)
                    continue
                except RetrievalIndexUnavailable as exc:
                    self._record_facet_error(
                        paper, coverage, "index_unavailable", str(exc)
                    )
                    coverage.duration_ms = _elapsed_ms(started)
                    continue
                except Exception as exc:  # bounded: type name only
                    logger.exception(
                        "multi-paper evidence retrieval failed for "
                        "document %s facet %d",
                        paper.document_id,
                        facet_index,
                    )
                    self._record_facet_error(
                        paper,
                        coverage,
                        "retrieval_error",
                        f"retrieval failed ({type(exc).__name__})",
                    )
                    coverage.duration_ms = _elapsed_ms(started)
                    continue
                diagnostics = result.diagnostics
                coverage.degraded = diagnostics.degraded
                coverage.rerank_applied = diagnostics.rerank_applied
                coverage.rerank_candidates = diagnostics.rerank_candidates
                coverage.rerank_error = diagnostics.rerank_error
                kept = 0
                for item in result.evidence:
                    if (
                        item.document_id != paper.document_id
                        or item.chunk_id not in paper.valid_child_ids
                    ):
                        # Scope/active-index revalidation against
                        # authoritative SQLite: never trust a hit that
                        # does not belong to this paper's active chunks.
                        coverage.dropped_count += 1
                        continue
                    entry = paper.collected.get(item.chunk_id)
                    if entry is None:
                        paper.collected[item.chunk_id] = _Collected(
                            item=item, facet_indices={facet_index}
                        )
                    else:
                        # Repeated chunk across facets: keep the best
                        # (first, in canonical facet order) occurrence,
                        # retain every facet association.
                        entry.facet_indices.add(facet_index)
                    kept += 1
                coverage.matched_chunk_count = kept
                coverage.status = "evidence_found" if kept else "no_evidence"
                coverage.duration_ms = _elapsed_ms(started)

    @staticmethod
    def _record_facet_error(
        paper: _PaperWork,
        coverage: FacetCoverage,
        code: str,
        message: str,
    ) -> None:
        coverage.status = "retrieval_error"
        paper.errors.append(
            PerPaperError(
                document_id=paper.document_id,
                facet_index=coverage.facet_index,
                code=code,
                message=message[:200],
            )
        )

    @staticmethod
    def _raise_for_facet_errors(papers: list[_PaperWork]) -> None:
        errors = [error for paper in papers for error in paper.errors]
        if not errors:
            return
        codes = {error.code for error in errors}
        if "rebuild_required" in codes:
            raise EvidenceCollectionError(
                409,
                "rebuild_required",
                "retrieval configuration conflicts with the active index "
                "for one or more selected papers; evidence collection is "
                "incomplete and must not be used",
                hint="rebuild the index first: python -m ragbot.index_admin rebuild",
                per_paper_errors=errors,
            )
        if "index_unavailable" in codes:
            raise EvidenceCollectionError(
                503,
                "index_unavailable",
                "the active index became unavailable during evidence "
                "collection; the bundle is incomplete and must not be used",
                hint="activate or rebuild the index: "
                "python -m ragbot.index_admin activate",
                per_paper_errors=errors,
            )
        raise EvidenceCollectionError(
            503,
            "retrieval_unavailable",
            "retrieval failed for one or more selected papers; the bundle "
            "is incomplete and must not be used",
            per_paper_errors=errors,
        )

    # -- allocation -----------------------------------------------------------

    def _allocate(
        self,
        *,
        request: EvidenceRequest,
        facets: list[str],
        papers: list[_PaperWork],
        per_paper_limit: int,
        total_limit: int,
        active_version: str,
    ) -> CollectionResponse:
        collected_lists = [list(paper.collected.values()) for paper in papers]
        allocated: list[list[_Collected]] = [[] for _ in papers]
        remaining = total_limit
        depth = 0
        while remaining > 0:
            progressed = False
            for index, collected in enumerate(collected_lists):
                if remaining == 0:
                    break
                if depth < len(collected) and (len(allocated[index]) < per_paper_limit):
                    allocated[index].append(collected[depth])
                    remaining -= 1
                    progressed = True
            depth += 1
            if not progressed:
                break

        evidence: list[EvidenceEntry] = []
        deferred: list[DeferredEntry] = []
        paper_rows: list[PaperEvidence] = []
        counter = 0
        for index, paper in enumerate(papers):
            allocated_ids = {entry.item.chunk_id for entry in allocated[index]}
            paper_evidence_ids: list[str] = []
            for entry in allocated[index]:
                counter += 1
                label = f"E{counter}"
                paper_evidence_ids.append(entry.item.chunk_id)
                evidence.append(_to_entry(label, entry))
            paper_deferred_ids: list[str] = []
            for entry in collected_lists[index]:
                if entry.item.chunk_id in allocated_ids:
                    continue
                paper_deferred_ids.append(entry.item.chunk_id)
                deferred.append(
                    DeferredEntry(
                        chunk_id=entry.item.chunk_id,
                        document_id=paper.document_id,
                        facet_indices=sorted(entry.facet_indices),
                        reason="not_allocated",
                    )
                )
            if paper.errors:
                status: PaperStatus = "retrieval_error"
            elif allocated[index]:
                status = "evidence_found"
            elif collected_lists[index]:
                status = "budget_deferred"
            else:
                status = "no_evidence"
            paper_rows.append(
                PaperEvidence(
                    document_id=paper.document_id,
                    position=paper.position,
                    title=paper.title,
                    filename=paper.filename,
                    origin=paper.origin,
                    status=status,
                    facets=paper.facets,
                    evidence_chunk_ids=paper_evidence_ids,
                    deferred_chunk_ids=paper_deferred_ids,
                    deferred_count=len(paper_deferred_ids),
                    errors=paper.errors,
                )
            )

        all_facets = [facet for paper in papers for facet in paper.facets]
        degraded_count = sum(1 for facet in all_facets if facet.degraded)
        summary = CoverageSummary(
            selected_paper_count=len(papers),
            papers_with_evidence=sum(
                1 for row in paper_rows if row.status == "evidence_found"
            ),
            papers_without_evidence=sum(
                1
                for row in paper_rows
                if row.status in ("no_evidence", "budget_deferred")
            ),
            papers_with_retrieval_errors=sum(
                1 for row in paper_rows if row.status == "retrieval_error"
            ),
            included_evidence_count=len(evidence),
            deferred_evidence_count=len(deferred),
            degraded_facet_count=degraded_count,
            rerank_applied_count=sum(1 for facet in all_facets if facet.rerank_applied),
            rerank_fallback_count=sum(
                1 for facet in all_facets if facet.rerank_error is not None
            ),
            # A returned bundle always completed collection: facet
            # failures raise instead of returning a partial matrix.
            complete=True,
            truncated=bool(deferred),
            degraded=degraded_count > 0,
        )
        return CollectionResponse(
            query=request.query,
            facets=facets,
            papers=paper_rows,
            evidence=evidence,
            deferred=deferred,
            summary=summary,
            active_index_version=active_version,
            reranking_enabled=self._settings.reranker_enabled,
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def _to_entry(label: str, collected: _Collected) -> EvidenceEntry:
    item = collected.item
    return EvidenceEntry(
        label=label,
        chunk_id=item.chunk_id,
        parent_id=item.parent_id,
        document_id=item.document_id,
        facet_indices=sorted(collected.facet_indices),
        section_title=item.section_title,
        page_start=item.page_start,
        page_end=item.page_end,
        text=item.text,
        text_kind=item.text_kind,
        score=item.rrf_score,
        rerank_score=item.rerank_score,
        dense_rank=item.dense_rank,
        dense_score=item.dense_score,
        lexical_rank=item.lexical_rank,
        lexical_score=item.lexical_score,
    )
