"""Hybrid retrieval service (Phase 4A): Qdrant dense + SQLite FTS5 lexical,
reciprocal-rank fusion, SQLite revalidation, parent-aware evidence.

Flow per search:

1. Validate the request (non-empty query; document scope semantics;
   origin enum; bounded limit) — deterministically, before any I/O.
2. Resolve the *active* index manifest and verify the current
   configuration still matches it. Missing → ``index_unavailable``;
   fingerprint conflict → ``rebuild_required``. The alias must point
   at the active collection or dense search refuses to run degraded
   legs aside — never silently searches a stale collection.
3. Dense leg: embed the query verbatim (same serialization as
   indexing), validate the vector (finite; dimension == manifest),
   server-side filtered search over the alias. Lexical leg: safely
   quoted FTS5 MATCH over ``chunks_fts`` with the same scope filters
   enforced in SQL. Either leg failing degrades the response
   *explicitly* (``diagnostics.degraded`` + bounded error text);
   an empty leg is not a failure.
4. Fuse by chunk id with RRF (``1 / (k + rank)``, k from settings,
   default 60); scores are never normalized-and-added across legs.
   Tie-break: fused score, then chunk_id.
5. Revalidate every candidate against SQLite: document exists and is
   ``ready``, chunk stamped with the active index version, scope
   filters re-applied. Qdrant payloads are never trusted for
   visibility.
6. Build bounded evidence (see :mod:`ragbot.retrieval.evidence`).

Retrieval is read-only: it never activates, reconciles, indexes, or
modifies manifests/vectors, and never needs a generation bundle.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.chunking import WordTokenTokenizer
from ragbot.ingestion.indexing import build_components
from ragbot.providers.base import EmbeddingProvider, RerankerProvider
from ragbot.providers.embedding import (
    EMBED_INPUT_SERIALIZATION,
    EMBED_NORMALIZATION,
    EmbeddingProviderError,
    EmbeddingRuntimeUnavailable,
)
from ragbot.providers.qdrant import (
    QdrantError,
    QdrantUnavailable,
    VectorIndexProvider,
)
from ragbot.retrieval.evidence import (
    CandidateInput,
    EvidenceBundle,
    EvidenceItem,
    build_evidence,
)
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import Database, fts5_available
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.records import (
    DocumentRecord,
    IndexManifestRecord,
    ParentSectionRecord,
)
from ragbot.storage.states import DocumentStatus

__all__ = [
    "RetrievalDiagnostics",
    "RetrievalIndexUnavailable",
    "RetrievalRebuildRequired",
    "RetrievalResult",
    "RetrievalService",
    "build_fts_match_query",
]

logger = logging.getLogger("ragbot.retrieval")


class RetrievalError(RuntimeError):
    """Base for structured retrieval failures (API maps codes)."""

    code = "retrieval_error"


class RetrievalIndexUnavailable(RetrievalError):
    """No usable active index (missing manifest, alias drift, no DB)."""

    code = "index_unavailable"


class RetrievalRebuildRequired(RetrievalError):
    """Current configuration conflicts with the active index manifest."""

    code = "rebuild_required"


@dataclass(frozen=True)
class RetrievalDiagnostics:
    degraded: bool
    dense_candidates: int
    lexical_candidates: int
    fused_candidates: int
    dense_error: str | None
    lexical_error: str | None
    # Phase 5B reranking outcome. ``rerank_applied`` is True only
    # when cross-encoder scores actually reordered candidates;
    # ``rerank_error`` is set (and ``degraded`` True) whenever an
    # enabled reranker could not be used and RRF order was kept.
    rerank_applied: bool = False
    rerank_candidates: int = 0
    rerank_error: str | None = None


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    document_ids: tuple[str, ...] | None
    origin: str | None
    limit_applied: int
    evidence: tuple[EvidenceItem, ...]
    count: int
    truncated: bool
    estimated_tokens: int
    timing_ms: dict[str, float]
    diagnostics: RetrievalDiagnostics


def build_fts_match_query(query: str) -> str:
    """Build a safe FTS5 MATCH expression from raw user text.

    The query is tokenized with the word-token rules and every token
    is emitted as a quoted phrase, joined by OR — so quotes, colons,
    parentheses, ``AND``/``OR``/``NEAR``, and ``*`` in user input are
    treated as literal text, never as FTS5 syntax. Returns ``""``
    when no lexable token exists (caller treats as no lexical hits).
    """
    tokenizer = WordTokenTokenizer()
    parts: list[str] = []
    seen: set[str] = set()
    for token, _start, _end in tokenizer.tokenize_spans(query):
        if not token.strip():
            continue
        phrase = '"' + token.replace('"', '""') + '"'
        if phrase not in seen:
            seen.add(phrase)
            parts.append(phrase)
    return " OR ".join(parts)


def _bounded_error(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    return text[:300] or exc.__class__.__name__


def _is_transient(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (EmbeddingRuntimeUnavailable, QdrantUnavailable, TimeoutError, ConnectionError),
    ):
        return True
    status = getattr(exc, "status", None)
    return isinstance(status, int) and status >= 500


@dataclass
class _FusedCandidate:
    chunk_id: str
    rrf_score: float = 0.0
    dense_rank: int | None = None
    dense_score: float | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None


class RetrievalService:
    """Read-only hybrid retrieval over the active index + SQLite FTS5."""

    def __init__(
        self,
        database: Database,
        settings: Settings,
        embedder: EmbeddingProvider,
        vector_index: VectorIndexProvider,
        reranker: RerankerProvider | None = None,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        self._database = database
        self._settings = settings
        self._embedder = embedder
        self._vector_index = vector_index
        self._reranker = reranker
        self._metrics = metrics
        self._documents = DocumentRepository(database)
        self._manifests = IndexManifestRepository(database)

    # -- public ----------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        document_ids: Sequence[str] | None = None,
        origin: str | DocumentOrigin | None = None,
        limit: int | None = None,
    ) -> RetrievalResult:
        started = time.perf_counter()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        scope_ids = self._validate_document_ids(document_ids)
        origin_enum = self._validate_origin(origin)
        effective_limit = self._effective_limit(limit)

        active = self._manifests.get_active()
        if active is None:
            raise RetrievalIndexUnavailable(
                "no active index manifest exists; run initial activation "
                "(python -m ragbot.index_admin activate) before searching"
            )
        if active.vector_dimension is None:
            raise RetrievalIndexUnavailable(
                f"active index {active.index_version!r} has no recorded vector "
                "dimension; run a rebuild to repair it"
            )
        self._check_components_match(active)

        dense_started = time.perf_counter()
        dense, dense_error = self._dense_leg(
            query,
            active_collection=active.collection_name,
            dimension=active.vector_dimension,
            document_ids=scope_ids,
            origin=origin_enum,
        )
        dense_ms = (time.perf_counter() - dense_started) * 1000

        lexical_started = time.perf_counter()
        lexical, lexical_error = self._lexical_leg(
            query,
            index_version=active.index_version,
            document_ids=scope_ids,
            origin=origin_enum,
        )
        lexical_ms = (time.perf_counter() - lexical_started) * 1000

        fused = self._fuse(dense, lexical)
        candidates = self._revalidate(
            fused,
            active_index_version=active.index_version,
            document_ids=scope_ids,
            origin=origin_enum,
        )
        # Phase 5B: optional cross-encoder reranking of the bounded
        # top-N revalidated candidates. Scope/readiness were already
        # revalidated above; reranking only reorders, and any failure
        # falls back explicitly to the RRF order (degraded + error).
        rerank_started = time.perf_counter()
        candidates, rerank_applied, rerank_count, rerank_error = self._maybe_rerank(
            query, candidates
        )
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
        bundle: EvidenceBundle = build_evidence(
            candidates,
            limit=effective_limit,
            token_budget=self._settings.evidence_token_budget,
        )
        degraded = (
            dense_error is not None
            or lexical_error is not None
            or rerank_error is not None
        )
        result = RetrievalResult(
            query=query,
            document_ids=tuple(scope_ids) if scope_ids is not None else None,
            origin=origin_enum.value if origin_enum is not None else None,
            limit_applied=effective_limit,
            evidence=bundle.items,
            count=len(bundle.items),
            truncated=bundle.truncated,
            estimated_tokens=bundle.estimated_tokens,
            timing_ms={
                "dense": round(dense_ms, 3),
                "lexical": round(lexical_ms, 3),
                "rerank": round(rerank_ms, 3),
                "total": round((time.perf_counter() - started) * 1000, 3),
            },
            diagnostics=RetrievalDiagnostics(
                degraded=degraded,
                dense_candidates=len(dense),
                lexical_candidates=len(lexical),
                fused_candidates=len(fused),
                dense_error=dense_error,
                lexical_error=lexical_error,
                rerank_applied=rerank_applied,
                rerank_candidates=rerank_count,
                rerank_error=rerank_error,
            ),
        )
        if self._metrics is not None:
            # Phase 7A: bounded latency recording from the timings
            # already measured above; never alters the result.
            try:
                self._metrics.record_timing(
                    "retrieval_total", result.timing_ms["total"]
                )
                self._metrics.record_timing(
                    "retrieval_dense", result.timing_ms["dense"]
                )
                self._metrics.record_timing(
                    "retrieval_lexical", result.timing_ms["lexical"]
                )
                # Meter the reranker only when it actually engaged
                # (candidates > 0) or failed over; a disabled reranker
                # recording ~0ms samples would be noise, not signal.
                diagnostics = result.diagnostics
                if diagnostics.rerank_candidates > 0 or diagnostics.rerank_error:
                    self._metrics.record_timing("reranker", result.timing_ms["rerank"])
                    if diagnostics.rerank_error:
                        self._metrics.record_reranker_fallback()
            except Exception:  # noqa: BLE001, S110 - metrics must never break retrieval
                pass
        return result

    # -- reranking (Phase 5B) ------------------------------------------------------

    def _maybe_rerank(
        self,
        query: str,
        candidates: list[CandidateInput],
    ) -> tuple[list[CandidateInput], bool, int, str | None]:
        """Bounded top-N cross-encoder reorder with explicit RRF fallback.

        Returns ``(ordered, applied, rerank_candidates, error)``.
        Disabled reranking is a pure no-op. Enabled reranking that
        cannot run (no provider wired, provider unavailable, bad
        scores, any provider exception) returns the original RRF
        order with a bounded error so the caller marks the result
        degraded — fallback is always explicit, never silent.
        Ordering is deterministic: ``(-score, RRF index, chunk_id)``;
        candidates beyond the top-N keep their RRF tail order.
        """
        if not self._settings.reranker_enabled:
            return candidates, False, 0, None
        if not candidates:
            return candidates, False, 0, None
        if min(self._settings.rerank_candidates, len(candidates)) <= 1:
            # Zero/one scorable candidates: ordering cannot change,
            # so inference is bypassed entirely (model never loads).
            return candidates, False, 0, None
        if self._reranker is None:
            return (
                candidates,
                False,
                0,
                "reranking is enabled but no reranker is configured; keeping RRF order",
            )
        top_n = min(self._settings.rerank_candidates, len(candidates))
        head = candidates[:top_n]
        tail = candidates[top_n:]
        try:
            if not self._reranker.is_available():
                reason_fn = getattr(self._reranker, "availability_error", None)
                reason = reason_fn() if callable(reason_fn) else None
                detail = (
                    reason
                    if isinstance(reason, str) and reason
                    else "reranker is unavailable; keeping RRF order"
                )
                return candidates, False, 0, _bounded_error(RuntimeError(detail))
            raw_scores = self._reranker.score(
                query, [candidate.chunk.text for candidate in head]
            )
            scores = [float(value) for value in raw_scores]
            if len(scores) != len(head) or any(
                not math.isfinite(score) for score in scores
            ):
                return (
                    candidates,
                    False,
                    0,
                    "reranker returned malformed scores; keeping RRF order",
                )
        except Exception as exc:  # noqa: BLE001 - explicit fallback, bounded error
            return candidates, False, 0, _bounded_error(exc)
        order = sorted(
            range(len(head)),
            key=lambda index: (-scores[index], index, head[index].chunk.id),
        )
        reranked = [replace(head[index], rerank_score=scores[index]) for index in order]
        return reranked + tail, True, top_n, None

    # -- validation ---------------------------------------------------------------

    @staticmethod
    def _validate_document_ids(
        document_ids: Sequence[str] | None,
    ) -> list[str] | None:
        if document_ids is None:
            return None
        for document_id in document_ids:
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("document_ids entries must be non-empty strings")
        unique = list(dict.fromkeys(document_ids))
        if not unique:
            raise ValueError(
                "document_ids must be non-empty when provided; omit it to "
                "search all ready documents (an empty list never means all)"
            )
        return unique

    @staticmethod
    def _validate_origin(
        origin: str | DocumentOrigin | None,
    ) -> DocumentOrigin | None:
        if origin is None:
            return None
        try:
            return DocumentOrigin(origin)
        except ValueError as exc:
            allowed = ", ".join(sorted(o.value for o in DocumentOrigin))
            raise ValueError(
                f"origin must be one of: {allowed}; got {origin!r}"
            ) from exc

    def _effective_limit(self, limit: int | None) -> int:
        if limit is None:
            requested = self._settings.final_evidence_blocks
        else:
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise ValueError("limit must be an integer")
            if limit < 1:
                raise ValueError("limit must be >= 1")
            requested = limit
        return min(requested, self._settings.retrieval_max_results)

    def _check_components_match(self, active: IndexManifestRecord) -> None:
        stored = active.metadata.get("components")
        if not isinstance(stored, dict):
            raise RetrievalRebuildRequired(
                f"active index {active.index_version!r} has no recorded fingerprint "
                "components; a rebuild is required before searching"
            )
        now = build_components(
            self._settings,
            dimension=None,
            embedding_provider=str(
                getattr(self._embedder, "provider_name", "embedded_local")
            ),
            embedding_model=getattr(self._embedder, "model_id", None)
            or getattr(self._embedder, "model", None),
            input_serialization=str(
                getattr(
                    self._embedder, "input_serialization", EMBED_INPUT_SERIALIZATION
                )
            ),
            normalization=str(
                getattr(self._embedder, "normalization", EMBED_NORMALIZATION)
            ),
            embedding_extra=dict(
                getattr(self._embedder, "fingerprint_extra", {}) or {}
            ),
        ).to_dict(include_dimension=False)
        stored_sans_dim = {
            key: value for key, value in stored.items() if key != "dimension"
        }
        if now != stored_sans_dim:
            raise RetrievalRebuildRequired(
                f"configured embedding/index behaviour conflicts with the active "
                f"index {active.index_version!r} (active model="
                f"{active.embedding_model!r}, configured model="
                f"{now.get('embedding_model')!r}); run an explicit rebuild "
                "(python -m ragbot.index_admin rebuild) before searching"
            )

    # -- legs ------------------------------------------------------------------------

    def _dense_leg(
        self,
        query: str,
        *,
        active_collection: str,
        dimension: int,
        document_ids: list[str] | None,
        origin: DocumentOrigin | None,
    ) -> tuple[dict[str, tuple[int, float]], str | None]:
        """chunk_id -> (rank, score); (hits, error) with error=None on success."""
        try:
            try:
                qdrant_up = self._vector_index.is_available()
            except (EmbeddingProviderError, QdrantError) as exc:
                if _is_transient(exc):
                    return {}, _bounded_error(exc)
                raise
            if not qdrant_up:
                return {}, "Qdrant is unavailable"
            try:
                target = self._vector_index.alias_target(
                    self._settings.qdrant_collection_alias
                )
            except (EmbeddingProviderError, QdrantError) as exc:
                if _is_transient(exc):
                    return {}, _bounded_error(exc)
                return {}, _bounded_error(exc)
            if target != active_collection:
                raise RetrievalIndexUnavailable(
                    f"alias {self._settings.qdrant_collection_alias!r} points to "
                    f"{target!r}, not the active collection "
                    f"{active_collection!r}; refusing to search a stale index"
                )
            raw = self._embedder.embed([query])
            vector = self._validate_query_vector(raw, dimension)
            hits = self._vector_index.search_points(
                self._settings.qdrant_collection_alias,
                vector,
                limit=self._settings.dense_candidates,
                document_ids=document_ids,
                origin=origin.value if origin is not None else None,
            )
        except RetrievalError:
            raise
        except IndexError as exc:  # defensive: provider returned nothing usable
            return {}, _bounded_error(exc)
        except (EmbeddingProviderError, QdrantError, ValueError) as exc:
            return {}, _bounded_error(exc)
        ranked: dict[str, tuple[int, float]] = {}
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit.payload.get("chunk_id")
            if isinstance(chunk_id, str) and chunk_id and chunk_id not in ranked:
                ranked[chunk_id] = (rank, hit.score)
        return ranked, None

    def _validate_query_vector(self, raw: object, dimension: int) -> list[float]:
        if (
            not isinstance(raw, Sequence)
            or isinstance(raw, (str, bytes))
            or len(raw) != 1
        ):
            raise ValueError("embedding provider must return exactly one query vector")
        vector = next(iter(raw))
        if (
            not isinstance(vector, Sequence)
            or isinstance(vector, (str, bytes))
            or not vector
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in vector
            )
        ):
            raise ValueError("query embedding is malformed or non-finite")
        if len(vector) != dimension:
            raise RetrievalRebuildRequired(
                f"query embedding dimension {len(vector)} does not match the "
                f"active index dimension {dimension}; the embedding model "
                "configuration conflicts with the active index — rebuild required"
            )
        return [float(value) for value in vector]

    def _lexical_leg(
        self,
        query: str,
        *,
        index_version: str,
        document_ids: list[str] | None,
        origin: DocumentOrigin | None,
    ) -> tuple[dict[str, tuple[int, float]], str | None]:
        match_query = build_fts_match_query(query)
        if not match_query:
            return {}, None
        try:
            with self._database.connection() as conn:
                if not fts5_available(conn):
                    return {}, "FTS5 is not available in this SQLite build"
            hits = self._documents.lexical_search(
                match_query,
                index_version=index_version,
                document_ids=document_ids,
                origin=origin,
                limit=self._settings.lexical_candidates,
            )
        except sqlite3.Error as exc:
            return {}, _bounded_error(exc)
        ranked: dict[str, tuple[int, float]] = {}
        for rank, (chunk_id, score) in enumerate(hits, start=1):
            if chunk_id not in ranked:
                ranked[chunk_id] = (rank, score)
        return ranked, None

    # -- fusion + revalidation ---------------------------------------------------------

    def _fuse(
        self,
        dense: dict[str, tuple[int, float]],
        lexical: dict[str, tuple[int, float]],
    ) -> list[_FusedCandidate]:
        constant = self._settings.rrf_rank_constant
        fused: dict[str, _FusedCandidate] = {}
        for chunk_id, (rank, score) in dense.items():
            entry = fused.setdefault(chunk_id, _FusedCandidate(chunk_id=chunk_id))
            entry.dense_rank = rank
            entry.dense_score = score
            entry.rrf_score += 1.0 / (constant + rank)
        for chunk_id, (rank, score) in lexical.items():
            entry = fused.setdefault(chunk_id, _FusedCandidate(chunk_id=chunk_id))
            entry.lexical_rank = rank
            entry.lexical_score = score
            entry.rrf_score += 1.0 / (constant + rank)
        return sorted(fused.values(), key=lambda item: (-item.rrf_score, item.chunk_id))

    def _revalidate(
        self,
        fused: list[_FusedCandidate],
        *,
        active_index_version: str,
        document_ids: list[str] | None,
        origin: DocumentOrigin | None,
    ) -> list[CandidateInput]:
        if not fused:
            return []
        chunks = self._documents.get_chunks_by_ids([c.chunk_id for c in fused])
        scope = set(document_ids) if document_ids is not None else None
        documents: dict[str, DocumentRecord | None] = {}
        titles: dict[str, str | None] = {}
        parents: dict[str, ParentSectionRecord | None] = {}
        candidates: list[CandidateInput] = []
        for entry in fused:
            chunk = chunks.get(entry.chunk_id)
            if chunk is None:
                continue
            if chunk.index_version != active_index_version:
                continue
            if scope is not None and chunk.document_id not in scope:
                continue
            if origin is not None and chunk.origin is not origin:
                continue
            if chunk.document_id not in documents:
                documents[chunk.document_id] = self._documents.get_document(
                    chunk.document_id
                )
                if documents[chunk.document_id] is not None:
                    metadata = self._documents.get_paper_metadata(chunk.document_id)
                    titles[chunk.document_id] = (
                        metadata.title if metadata is not None else None
                    )
            document = documents[chunk.document_id]
            if document is None or document.status is not DocumentStatus.READY:
                continue
            parent = None
            if chunk.parent_id is not None:
                if chunk.parent_id not in parents:
                    parents[chunk.parent_id] = self._documents.get_parent_section(
                        chunk.parent_id
                    )
                parent = parents[chunk.parent_id]
            candidates.append(
                CandidateInput(
                    chunk=chunk,
                    document=document,
                    parent=parent,
                    title=titles.get(chunk.document_id),
                    dense_rank=entry.dense_rank,
                    dense_score=entry.dense_score,
                    lexical_rank=entry.lexical_rank,
                    lexical_score=entry.lexical_score,
                    rrf_score=entry.rrf_score,
                )
            )
        return candidates
