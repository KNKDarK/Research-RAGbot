"""Deterministic retrieval-quality metrics (Phase 5A).

Definitions (gold set ``G``, ordered unique predictions ``P``):

* ``recall@k = |G ∩ P@k| / |G|`` — ``P@k`` is the first ``k``
  predictions; predictions shorter than ``k`` are used whole.
* ``hit@k`` — 1 when ``G ∩ P@k`` is non-empty, else 0; the hit rate
  is the mean over eligible queries.
* ``reciprocal rank@k`` — ``1/rank`` of the first relevant item when
  it occurs within ``k``, else 0. Chunk MRR uses exact relevant
  chunks (gold ∪ acceptable substitutes); document MRR uses ordered
  predicted documents — the two are always reported separately.
* Macro averages are means over **eligible labelled, successfully
  evaluated** queries. Valid zero-result labelled queries are
  eligible and contribute zeros — never excluded to improve scores.
  Failed queries are excluded from denominators and reported
  separately. Chunk metrics require chunk gold; document metrics
  require document gold.
* Latency percentiles use the **nearest-rank** method:
  ``sorted[ceil(q/100 * n) - 1]`` (95th percentile of 20 values is
  the 19th). Latency is reported descriptively only.

All functions are pure and dependency-light (standard library only).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "REPORT_KS",
    "QueryOutcome",
    "aggregate_outcomes",
    "dedupe_preserving_order",
    "first_relevant_rank",
    "hit_at_k",
    "percentile_nearest_rank",
    "recall_at_k",
    "reciprocal_rank_at_k",
]

#: Cutoffs reported for every aggregate metric.
REPORT_KS = (1, 3, 6, 10)


@dataclass(frozen=True)
class QueryOutcome:
    """One executed query's evaluation record (runner-produced)."""

    query_id: str
    labelled: bool
    status: str  # "evaluated" | "failed"
    predicted_chunk_ids: tuple[str, ...]
    predicted_document_ids: tuple[str, ...]
    gold_chunk_ids: tuple[str, ...]  # relevant ∪ acceptable
    gold_document_ids: tuple[str, ...]
    latency_ms: float | None
    evidence_count: int
    truncated: bool
    degraded: bool
    parent_expanded_count: int
    rerank_applied: bool = False
    rerank_error: str | None = None


def dedupe_preserving_order(ids: Sequence[str]) -> list[str]:
    """Deduplicate ids keeping first-appearance (rank) order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def recall_at_k(gold: Sequence[str], predictions: Sequence[str], k: int) -> float:
    if not gold:
        return 0.0
    found = set(predictions[:k]) & set(gold)
    return len(found) / len(set(gold))


def hit_at_k(gold: Sequence[str], predictions: Sequence[str], k: int) -> bool:
    gold_set = set(gold)
    return any(item in gold_set for item in predictions[:k])


def first_relevant_rank(gold: Sequence[str], predictions: Sequence[str]) -> int | None:
    """1-based rank of the first relevant prediction, or None."""
    gold_set = set(gold)
    for index, item in enumerate(predictions, start=1):
        if item in gold_set:
            return index
    return None


def reciprocal_rank_at_k(
    gold: Sequence[str], predictions: Sequence[str], k: int
) -> float:
    rank = first_relevant_rank(gold, predictions[:k])
    return 1.0 / rank if rank is not None else 0.0


def percentile_nearest_rank(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(q / 100 * len(ordered))
    index = min(max(rank - 1, 0), len(ordered) - 1)
    return ordered[index]


def aggregate_outcomes(outcomes: Sequence[QueryOutcome]) -> dict:
    """Aggregate per-query outcomes into the reportable summary metrics."""
    evaluated = [o for o in outcomes if o.status == "evaluated"]
    labelled_evaluated = [o for o in evaluated if o.labelled]
    chunk_eligible = [o for o in labelled_evaluated if o.gold_chunk_ids]
    document_eligible = [o for o in labelled_evaluated if o.gold_document_ids]

    summary: dict[str, object] = {
        "query_count": len(outcomes),
        "evaluated_query_count": len(evaluated),
        "labelled_query_count": sum(1 for o in outcomes if o.labelled),
        "unlabelled_query_count": sum(1 for o in outcomes if not o.labelled),
        "failed_query_count": sum(1 for o in outcomes if o.status == "failed"),
        "zero_result_query_count": sum(1 for o in evaluated if o.evidence_count == 0),
        "zero_result_labelled_query_count": sum(
            1 for o in labelled_evaluated if o.evidence_count == 0
        ),
        "truncated_evidence_query_count": sum(1 for o in evaluated if o.truncated),
        "degraded_retrieval_query_count": sum(1 for o in evaluated if o.degraded),
        "chunk_eligible_query_count": len(chunk_eligible),
        "document_eligible_query_count": len(document_eligible),
        "parent_expanded_evidence_count": sum(
            o.parent_expanded_count for o in evaluated
        ),
        "rerank_applied_query_count": sum(1 for o in evaluated if o.rerank_applied),
        "rerank_fallback_query_count": sum(
            1 for o in evaluated if o.rerank_error is not None
        ),
    }

    def _mean(values: list[float]) -> float:
        return statistics.fmean(values) if values else 0.0

    for k in REPORT_KS:
        summary[f"chunk_hit_rate@{k}"] = _mean(
            [
                1.0 if hit_at_k(o.gold_chunk_ids, o.predicted_chunk_ids, k) else 0.0
                for o in chunk_eligible
            ]
        )
        summary[f"chunk_recall@{k}"] = _mean(
            [
                recall_at_k(o.gold_chunk_ids, o.predicted_chunk_ids, k)
                for o in chunk_eligible
            ]
        )
        summary[f"chunk_mrr@{k}"] = _mean(
            [
                reciprocal_rank_at_k(o.gold_chunk_ids, o.predicted_chunk_ids, k)
                for o in chunk_eligible
            ]
        )
        summary[f"document_hit_rate@{k}"] = _mean(
            [
                1.0
                if hit_at_k(o.gold_document_ids, o.predicted_document_ids, k)
                else 0.0
                for o in document_eligible
            ]
        )
        summary[f"document_recall@{k}"] = _mean(
            [
                recall_at_k(o.gold_document_ids, o.predicted_document_ids, k)
                for o in document_eligible
            ]
        )
        summary[f"document_mrr@{k}"] = _mean(
            [
                reciprocal_rank_at_k(o.gold_document_ids, o.predicted_document_ids, k)
                for o in document_eligible
            ]
        )

    evidence_counts = [o.evidence_count for o in evaluated]
    distribution: dict[str, int] = {}
    for count in evidence_counts:
        distribution[str(count)] = distribution.get(str(count), 0) + 1
    summary["evidence_count_distribution"] = {
        "min": min(evidence_counts) if evidence_counts else 0,
        "max": max(evidence_counts) if evidence_counts else 0,
        "mean": _mean([float(c) for c in evidence_counts]),
        "by_count": dict(sorted(distribution.items(), key=lambda kv: int(kv[0]))),
    }

    latencies = [o.latency_ms for o in evaluated if o.latency_ms is not None]
    summary["latency_ms"] = {
        "count": len(latencies),
        "p50": percentile_nearest_rank(latencies, 50),
        "p95": percentile_nearest_rank(latencies, 95),
        "method": "nearest-rank",
    }
    return summary
