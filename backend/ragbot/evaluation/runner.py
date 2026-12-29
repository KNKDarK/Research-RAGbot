"""Evaluation runner + baseline comparison (Phase 5A).

The runner executes each dataset query through the **existing**
Phase 4A ``RetrievalService`` (via a caller-supplied adapter) with
the dataset scope preserved exactly, and turns the ordered final
evidence into measured outcomes. It never calls the generation
model, never creates chats, and never writes to SQLite/Qdrant —
executing queries is the only side effect, and the adapter is
responsible for that being a pure read.

Failure honesty rules:

* a query whose execution raises (or whose adapter reports an
  error) is recorded as ``failed`` with a bounded error code/detail
  and excluded from every aggregate denominator — it never becomes
  a silent zero-result;
* valid zero-result queries are ``evaluated`` with empty
  predictions and contribute zeros to the averages;
* parent-expanded evidence counts by its child ``chunk_id`` only —
  expansion never creates extra hits;
* candidate-pool metrics are reported as **unavailable**: the
  retrieval service exposes candidate *counts* (in diagnostics),
  not the pre-evidence ordered chunk ids, and final-evidence
  metrics must not be mislabelled as candidate-pool recall.

Baseline comparison rules: dataset identity (name/revision/content
hash), retrieval config, and index identity are compared first.
When any differ the comparison is declared **incomparable**;
per-metric deltas are still listed (for inspection) but must not
be read as improvement claims. Per-query improved/regressed lists
compare ``(chunk recall@10, chunk reciprocal-rank@10)``
lexicographically. Thresholds are optional tolerated-drop bounds
per metric supplied by the caller; there are no hidden gates.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ragbot.config import Settings
from ragbot.evaluation.dataset import EvalDataset, EvalQuery
from ragbot.evaluation.metrics import (
    REPORT_KS,
    QueryOutcome,
    aggregate_outcomes,
    dedupe_preserving_order,
    first_relevant_rank,
)
from ragbot.retrieval.service import RetrievalResult

__all__ = [
    "METRIC_NAMES",
    "REPORT_SCHEMA_VERSION",
    "EvaluationFailed",
    "QueryExecution",
    "canonical_dataset_hash",
    "compare_reports",
    "ensure_any_evaluated",
    "evaluate_dataset",
    "hash_bytes",
    "retrieval_config_from_settings",
]

REPORT_SCHEMA_VERSION = 1

_METRIC_PREFIXES = (
    "chunk_hit_rate",
    "chunk_recall",
    "chunk_mrr",
    "document_hit_rate",
    "document_recall",
    "document_mrr",
)
METRIC_NAMES = tuple(f"{prefix}@{k}" for prefix in _METRIC_PREFIXES for k in REPORT_KS)
_INDEX_IDENTITY_FIELDS = (
    "index_version",
    "collection_name",
    "embedding_model",
    "vector_dimension",
)
_ERROR_DETAIL_LIMIT = 300


class EvaluationFailed(RuntimeError):
    """Raised when no query could be executed at all."""


@dataclass(frozen=True)
class QueryExecution:
    """Outcome of executing one query through the retrieval stack."""

    result: RetrievalResult | None
    error_code: str | None = None
    error_detail: str | None = None


ExecuteFn = Callable[[EvalQuery], QueryExecution]


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_dataset_hash(dataset_dict: Mapping[str, Any]) -> str:
    """Stable content hash of a dataset mapping (for in-memory datasets)."""
    canonical = json.dumps(
        dataset_dict, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hash_bytes(canonical.encode("utf-8"))


def retrieval_config_from_settings(settings: Settings) -> dict[str, Any]:
    """The retrieval-relevant slice of settings, for report records.

    Reranking keys are recorded only when reranking is enabled:
    their absence means disabled (or a pre-5B report), which keeps
    baseline comparison honest — an enabled run differs visibly
    from a disabled/legacy one, while two disabled runs compare
    equal exactly as before Phase 5B.
    """
    config: dict[str, Any] = {
        "dense_candidate_count": settings.dense_candidates,
        "lexical_candidate_count": settings.lexical_candidates,
        "rrf_rank_constant": settings.rrf_rank_constant,
        "final_evidence_blocks": settings.final_evidence_blocks,
        "evidence_token_budget": settings.evidence_token_budget,
        "retrieval_max_results": settings.retrieval_max_results,
        "child_chunk_size": settings.child_chunk_size,
        "child_chunk_overlap": settings.child_chunk_overlap,
        "parent_target_size": settings.parent_target_size,
    }
    if settings.reranker_enabled:
        config.update(
            {
                "reranking_enabled": True,
                "reranker_model": settings.reranker_model,
                "rerank_candidates": settings.rerank_candidates,
                "rerank_batch_size": settings.rerank_batch_size,
                "rerank_concurrency": settings.rerank_concurrency,
            }
        )
    return config


def _bound(
    text: Any, *, limit: int = _ERROR_DETAIL_LIMIT, scrub: Sequence[str] = ()
) -> str:
    value = " ".join(str(text or "").split())
    for needle in scrub:
        if needle:
            value = value.replace(needle, "<path>")
    return value[:limit]


def _run_one(
    query: EvalQuery, execute: ExecuteFn, *, scrub: Sequence[str]
) -> tuple[dict[str, Any], QueryOutcome]:
    gold_relevant = query.relevant_chunk_ids
    gold_acceptable = query.acceptable_chunk_ids
    gold_chunks = tuple(dict.fromkeys((*gold_relevant, *gold_acceptable)))
    gold_documents = query.relevant_document_ids

    entry: dict[str, Any] = {
        "query_id": query.query_id,
        "query": query.query,
        "category": query.category,
        "tags": list(query.tags),
        "labelled": query.labelled,
        "scope": {
            "document_ids": (
                list(query.document_ids) if query.document_ids is not None else None
            ),
            "origin": query.origin,
        },
    }

    started = time.perf_counter()
    try:
        execution = execute(query)
    except Exception as exc:  # noqa: BLE001 - recorded as a failed query, run continues
        code = getattr(exc, "code", None)
        execution = QueryExecution(
            result=None,
            error_code=str(code)
            if isinstance(code, str) and code
            else type(exc).__name__,
            error_detail=str(exc),
        )
    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    if execution.result is None:
        error_code = execution.error_code or "execution_error"
        error_detail = _bound(execution.error_detail or error_code, scrub=scrub)
        entry.update(
            {
                "status": "failed",
                "error": {"code": error_code, "detail": error_detail},
                "predicted_chunk_ids": [],
                "predicted_document_ids": [],
                "relevant_chunk_ids": list(gold_relevant),
                "acceptable_chunk_ids": list(gold_acceptable),
                "found_relevant_chunk_ids": [],
                "missing_relevant_chunk_ids": list(gold_relevant),
                "found_acceptable_chunk_ids": [],
                "missing_acceptable_chunk_ids": list(gold_acceptable),
                "relevant_document_ids": list(gold_documents),
                "found_document_ids": [],
                "missing_document_ids": list(gold_documents),
                "first_relevant_chunk_rank": None,
                "first_relevant_document_rank": None,
                "evidence_count": 0,
                "parent_expanded_count": 0,
                "truncated": False,
                "degraded": False,
                "diagnostics": None,
                "latency_ms": latency_ms,
            }
        )
        outcome = QueryOutcome(
            query_id=query.query_id,
            labelled=query.labelled,
            status="failed",
            predicted_chunk_ids=(),
            predicted_document_ids=(),
            gold_chunk_ids=gold_chunks,
            gold_document_ids=gold_documents,
            latency_ms=latency_ms,
            evidence_count=0,
            truncated=False,
            degraded=False,
            parent_expanded_count=0,
        )
        return entry, outcome

    result = execution.result
    diagnostics = result.diagnostics
    predicted_chunks = dedupe_preserving_order(
        [item.chunk_id for item in result.evidence]
    )
    predicted_documents = dedupe_preserving_order(
        [item.document_id for item in result.evidence]
    )
    predicted_chunk_set = set(predicted_chunks)
    predicted_document_set = set(predicted_documents)
    parent_expanded = sum(1 for item in result.evidence if item.text_kind == "parent")

    entry.update(
        {
            "status": "evaluated",
            "error": None,
            "predicted_chunk_ids": predicted_chunks,
            "predicted_document_ids": predicted_documents,
            "relevant_chunk_ids": list(gold_relevant),
            "acceptable_chunk_ids": list(gold_acceptable),
            "found_relevant_chunk_ids": [
                c for c in gold_relevant if c in predicted_chunk_set
            ],
            "missing_relevant_chunk_ids": [
                c for c in gold_relevant if c not in predicted_chunk_set
            ],
            "found_acceptable_chunk_ids": [
                c for c in gold_acceptable if c in predicted_chunk_set
            ],
            "missing_acceptable_chunk_ids": [
                c for c in gold_acceptable if c not in predicted_chunk_set
            ],
            "relevant_document_ids": list(gold_documents),
            "found_document_ids": [
                d for d in gold_documents if d in predicted_document_set
            ],
            "missing_document_ids": [
                d for d in gold_documents if d not in predicted_document_set
            ],
            "first_relevant_chunk_rank": first_relevant_rank(
                gold_chunks, predicted_chunks
            ),
            "first_relevant_document_rank": first_relevant_rank(
                gold_documents, predicted_documents
            ),
            "evidence_count": len(result.evidence),
            "parent_expanded_count": parent_expanded,
            "truncated": result.truncated,
            "degraded": diagnostics.degraded,
            "diagnostics": {
                "dense_candidates": diagnostics.dense_candidates,
                "lexical_candidates": diagnostics.lexical_candidates,
                "fused_candidates": diagnostics.fused_candidates,
                "dense_error": (
                    _bound(diagnostics.dense_error, scrub=scrub)
                    if diagnostics.dense_error
                    else None
                ),
                "lexical_error": (
                    _bound(diagnostics.lexical_error, scrub=scrub)
                    if diagnostics.lexical_error
                    else None
                ),
                "rerank_applied": diagnostics.rerank_applied,
                "rerank_candidates": diagnostics.rerank_candidates,
                "rerank_error": (
                    _bound(diagnostics.rerank_error, scrub=scrub)
                    if diagnostics.rerank_error
                    else None
                ),
            },
            "latency_ms": latency_ms,
        }
    )
    outcome = QueryOutcome(
        query_id=query.query_id,
        labelled=query.labelled,
        status="evaluated",
        predicted_chunk_ids=tuple(predicted_chunks),
        predicted_document_ids=tuple(predicted_documents),
        gold_chunk_ids=gold_chunks,
        gold_document_ids=gold_documents,
        latency_ms=latency_ms,
        evidence_count=len(result.evidence),
        truncated=result.truncated,
        degraded=diagnostics.degraded,
        parent_expanded_count=parent_expanded,
        rerank_applied=diagnostics.rerank_applied,
        rerank_error=diagnostics.rerank_error,
    )
    return entry, outcome


def evaluate_dataset(
    dataset: EvalDataset,
    *,
    execute: ExecuteFn,
    dataset_hash: str,
    config: Mapping[str, Any],
    mode: str,
    embedding: Mapping[str, Any] | None = None,
    active_index: Mapping[str, Any] | None = None,
    environment_verification: Mapping[str, Any] | None = None,
    app_git_commit: str | None = None,
    scrub_paths: Sequence[str] = (),
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Execute every dataset query once; return the report mapping."""
    entries: list[dict[str, Any]] = []
    outcomes: list[QueryOutcome] = []
    for query in dataset.queries:
        entry, outcome = _run_one(query, execute, scrub=scrub_paths)
        entries.append(entry)
        outcomes.append(outcome)

    generated_at = (clock or (lambda: datetime.now(UTC)))()
    meta = dataset.metadata
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": generated_at.isoformat(),
        "execution_mode": mode,
        "dataset": {
            "name": meta.name,
            "revision": meta.revision,
            "format_version": meta.format_version,
            "corpus": meta.corpus,
            "synthetic": meta.synthetic,
            "content_hash": dataset_hash,
        },
        "retrieval_config": dict(config),
        "embedding": dict(embedding) if embedding is not None else None,
        "active_index": dict(active_index) if active_index is not None else None,
        "app_git_commit": app_git_commit,
        "environment_verification": (
            dict(environment_verification)
            if environment_verification is not None
            else {}
        ),
        "candidate_pool_recall": {
            "status": "unavailable",
            "reason": (
                "RetrievalService diagnostics expose candidate counts only, "
                "not the pre-evidence ordered chunk ids; all recall/MRR "
                "metrics are computed over the ordered final evidence."
            ),
        },
        "summary": aggregate_outcomes(outcomes),
        "queries": entries,
        "errors": [
            {
                "query_id": entry["query_id"],
                "code": entry["error"]["code"],
                "detail": entry["error"]["detail"],
            }
            for entry in entries
            if entry["status"] == "failed"
        ],
    }


def ensure_any_evaluated(report: Mapping[str, Any]) -> None:
    """Raise if every query failed (infrastructure unavailable)."""
    summary = report.get("summary") or {}
    if summary.get("evaluated_query_count", 0) == 0:
        raise EvaluationFailed(
            "no query could be executed; retrieval infrastructure appears "
            "unavailable (see the report's errors list)"
        )


def _diff_mappings(
    baseline: Mapping[str, Any], current: Mapping[str, Any]
) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    for field in sorted(set(baseline) | set(current)):
        before = baseline.get(field)
        after = current.get(field)
        if before != after:
            differences.append({"field": field, "baseline": before, "current": after})
    return differences


def _index_identity(active_index: Any) -> dict[str, Any]:
    if not isinstance(active_index, Mapping):
        return {}
    return {
        field: active_index[field]
        for field in _INDEX_IDENTITY_FIELDS
        if field in active_index
    }


def _entry_chunk_score(entry: Mapping[str, Any]) -> tuple[float, float]:
    if entry.get("status") != "evaluated":
        return (0.0, 0.0)
    gold = list(
        dict.fromkeys(
            [
                *(entry.get("relevant_chunk_ids") or []),
                *(entry.get("acceptable_chunk_ids") or []),
            ]
        )
    )
    if not gold:
        return (0.0, 0.0)
    predictions = list(entry.get("predicted_chunk_ids") or [])
    top = predictions[:10]
    recall = len(set(gold) & set(top)) / len(set(gold))
    rank = first_relevant_rank(gold, top)
    reciprocal = 1.0 / rank if rank is not None else 0.0
    return (recall, reciprocal)


def compare_reports(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    thresholds: Mapping[str, float] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Compare two evaluation reports; see module docstring for rules."""
    thresholds = dict(thresholds or {})
    for metric, tolerance in thresholds.items():
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or tolerance < 0
        ):
            raise ValueError(f"threshold for {metric!r} must be a non-negative number")

    baseline_dataset = baseline.get("dataset") or {}
    current_dataset = current.get("dataset") or {}
    reasons: list[str] = []
    dataset_compatible = True
    for field in ("name", "revision", "content_hash"):
        if baseline_dataset.get(field) is None or baseline_dataset.get(
            field
        ) != current_dataset.get(field):
            dataset_compatible = False
            reasons.append(
                f"dataset {field} differs or is missing "
                f"(baseline={baseline_dataset.get(field)!r}, "
                f"current={current_dataset.get(field)!r})"
            )

    config_differences = _diff_mappings(
        baseline.get("retrieval_config") or {},
        current.get("retrieval_config") or {},
    )
    if config_differences:
        fields = ", ".join(d["field"] for d in config_differences)
        reasons.append(f"retrieval_config differs in: {fields}")

    index_differences = _diff_mappings(
        _index_identity(baseline.get("active_index")),
        _index_identity(current.get("active_index")),
    )
    if index_differences:
        fields = ", ".join(d["field"] for d in index_differences)
        reasons.append(f"active index identity differs in: {fields}")

    comparable = dataset_compatible and not config_differences and not index_differences
    # Phase 5B hardening: label the comparison kind explicitly.
    # "reproducibility" = same dataset+config+index (comparable);
    # "configuration_ab" = same dataset, deliberately different
    # reranker/retrieval configuration or index (deltas are an A/B
    # inspection aid, not a reproducibility verdict);
    # "incomparable" = dataset identity itself differs.
    if not dataset_compatible:
        comparison_kind = "incomparable"
    elif comparable:
        comparison_kind = "reproducibility"
    else:
        comparison_kind = "configuration_ab"

    baseline_summary = baseline.get("summary") or {}
    current_summary = current.get("summary") or {}
    metric_rows: list[dict[str, Any]] = []
    for metric in METRIC_NAMES:
        before = baseline_summary.get(metric)
        after = current_summary.get(metric)
        if not isinstance(before, (int, float)) or not isinstance(after, (int, float)):
            continue
        delta = float(after) - float(before)
        allowed_drop = thresholds.get(metric)
        metric_rows.append(
            {
                "metric": metric,
                "baseline": float(before),
                "current": float(after),
                "delta": delta,
                "direction": (
                    "improved"
                    if delta > 0
                    else "regressed"
                    if delta < 0
                    else "unchanged"
                ),
                "below_threshold": (
                    bool(delta < -float(allowed_drop))
                    if allowed_drop is not None
                    else None
                ),
            }
        )

    def _by_id(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        result: dict[str, Mapping[str, Any]] = {}
        for entry in report.get("queries") or []:
            if isinstance(entry, Mapping) and isinstance(entry.get("query_id"), str):
                result.setdefault(entry["query_id"], entry)
        return result

    baseline_queries = _by_id(baseline)
    current_queries = _by_id(current)
    improved: list[str] = []
    regressed: list[str] = []
    newly_failed: list[str] = []
    newly_evaluated: list[str] = []
    for query_id in sorted(set(baseline_queries) & set(current_queries)):
        before_entry = baseline_queries[query_id]
        after_entry = current_queries[query_id]
        if (
            before_entry.get("status") == "evaluated"
            and after_entry.get("status") == "failed"
        ):
            newly_failed.append(query_id)
        elif (
            before_entry.get("status") == "failed"
            and after_entry.get("status") == "evaluated"
        ):
            newly_evaluated.append(query_id)
        before_score = _entry_chunk_score(before_entry)
        after_score = _entry_chunk_score(after_entry)
        if after_score > before_score:
            improved.append(query_id)
        elif after_score < before_score:
            regressed.append(query_id)

    generated_at = (clock or (lambda: datetime.now(UTC)))()
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": generated_at.isoformat(),
        "comparable": comparable,
        "comparison_kind": comparison_kind,
        "verdict": "comparable" if comparable else "incomparable",
        "incomparability_reasons": reasons,
        "dataset_compatible": dataset_compatible,
        "config_differences": config_differences,
        "index_differences": index_differences,
        "thresholds_applied": thresholds,
        "baseline_execution_mode": baseline.get("execution_mode"),
        "current_execution_mode": current.get("execution_mode"),
        "baseline_dataset": {
            "name": baseline_dataset.get("name"),
            "revision": baseline_dataset.get("revision"),
            "content_hash": baseline_dataset.get("content_hash"),
        },
        "current_dataset": {
            "name": current_dataset.get("name"),
            "revision": current_dataset.get("revision"),
            "content_hash": current_dataset.get("content_hash"),
        },
        "metric_deltas": metric_rows,
        "per_query_changes": {
            "improved_query_ids": improved,
            "regressed_query_ids": regressed,
            "newly_failed_query_ids": newly_failed,
            "newly_evaluated_query_ids": newly_evaluated,
            "added_query_ids": sorted(set(current_queries) - set(baseline_queries)),
            "removed_query_ids": sorted(set(baseline_queries) - set(current_queries)),
        },
        "note": (
            "Deltas are listed for inspection even when incomparable; "
            "differences caused by dataset/config/index changes must not "
            "be read as retrieval-quality improvements."
        ),
    }
