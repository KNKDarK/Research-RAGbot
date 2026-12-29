"""Deterministic retrieval metrics tests with known values (Phase 5A)."""

from __future__ import annotations

import pytest

from ragbot.evaluation.metrics import (
    QueryOutcome,
    aggregate_outcomes,
    dedupe_preserving_order,
    first_relevant_rank,
    hit_at_k,
    percentile_nearest_rank,
    recall_at_k,
    reciprocal_rank_at_k,
)


def _outcome(
    query_id: str,
    *,
    labelled: bool = True,
    status: str = "evaluated",
    predicted_chunks: tuple[str, ...] = (),
    predicted_docs: tuple[str, ...] = (),
    gold_chunks: tuple[str, ...] = (),
    gold_docs: tuple[str, ...] = (),
    latency_ms: float | None = 1.0,
    evidence_count: int | None = None,
    truncated: bool = False,
    degraded: bool = False,
    parent_expanded: int = 0,
) -> QueryOutcome:
    return QueryOutcome(
        query_id=query_id,
        labelled=labelled,
        status=status,
        predicted_chunk_ids=predicted_chunks,
        predicted_document_ids=predicted_docs,
        gold_chunk_ids=gold_chunks,
        gold_document_ids=gold_docs,
        latency_ms=latency_ms,
        evidence_count=len(predicted_chunks)
        if evidence_count is None
        else evidence_count,
        truncated=truncated,
        degraded=degraded,
        parent_expanded_count=parent_expanded,
    )


# ---------------------------------------------------------------------------
# Primitive metrics
# ---------------------------------------------------------------------------


def test_dedupe_preserving_order() -> None:
    assert dedupe_preserving_order(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
    assert dedupe_preserving_order([]) == []


def test_recall_partial_and_perfect() -> None:
    gold = ["g1", "g2", "g3", "g4"]
    predictions = ["x", "g2", "g1", "y"]
    assert recall_at_k(gold, predictions, 4) == pytest.approx(0.5)
    assert recall_at_k(gold, predictions, 2) == pytest.approx(0.25)
    assert recall_at_k(gold, predictions, 1) == 0.0
    assert recall_at_k(gold, gold, 4) == 1.0
    assert recall_at_k([], predictions, 4) == 0.0


def test_hit_and_reciprocal_rank_positions() -> None:
    gold = ["g1"]
    at_first = ["g1", "x"]
    at_middle = ["x", "y", "g1"]
    beyond_k = ["x"] * 6 + ["g1"]
    assert hit_at_k(gold, at_first, 1) is True
    assert reciprocal_rank_at_k(gold, at_first, 10) == pytest.approx(1.0)
    assert first_relevant_rank(gold, at_middle) == 3
    assert reciprocal_rank_at_k(gold, at_middle, 10) == pytest.approx(1 / 3)
    # Relevant item exists but beyond the cutoff: contributes 0 at k,
    # and is only credited by larger k.
    assert hit_at_k(gold, beyond_k, 6) is False
    assert reciprocal_rank_at_k(gold, beyond_k, 6) == 0.0
    assert reciprocal_rank_at_k(gold, beyond_k, 10) == pytest.approx(1 / 7)
    assert first_relevant_rank(gold, ["x", "y"]) is None
    assert hit_at_k(gold, [], 10) is False


def test_percentile_nearest_rank_method() -> None:
    values = [float(i) for i in range(1, 21)]  # 1.0 .. 20.0
    assert percentile_nearest_rank(values, 50) == 10.0
    assert percentile_nearest_rank(values, 95) == 19.0
    assert percentile_nearest_rank(values, 100) == 20.0
    assert percentile_nearest_rank([7.5], 95) == 7.5
    assert percentile_nearest_rank([], 50) is None
    # Unsorted input is handled.
    assert percentile_nearest_rank([30.0, 10.0, 20.0], 50) == 20.0


# ---------------------------------------------------------------------------
# Aggregation semantics
# ---------------------------------------------------------------------------


def test_aggregate_perfect_partial_and_zero_result_labelled() -> None:
    perfect = _outcome(
        "perfect",
        predicted_chunks=("g1", "g2"),
        predicted_docs=("d1",),
        gold_chunks=("g1", "g2"),
        gold_docs=("d1",),
    )
    partial = _outcome(
        "partial",
        predicted_chunks=("x", "y", "g3"),
        predicted_docs=("d9", "d2"),
        gold_chunks=("g3", "g4"),
        gold_docs=("d2",),
    )
    zero = _outcome("zero", gold_chunks=("g9",), gold_docs=("d9",))
    summary = aggregate_outcomes([perfect, partial, zero])

    assert summary["query_count"] == 3
    assert summary["evaluated_query_count"] == 3
    assert summary["failed_query_count"] == 0
    assert summary["zero_result_query_count"] == 1
    assert summary["zero_result_labelled_query_count"] == 1
    # Zero-result labelled query is in every denominator.
    assert summary["chunk_hit_rate@6"] == pytest.approx(2 / 3)
    assert summary["chunk_recall@6"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert summary["chunk_mrr@6"] == pytest.approx((1.0 + 1 / 3 + 0.0) / 3)
    assert summary["document_hit_rate@6"] == pytest.approx(2 / 3)
    assert summary["document_recall@6"] == pytest.approx((1.0 + 1.0 + 0.0) / 3)
    assert summary["document_mrr@6"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)


def test_failed_queries_excluded_from_denominators_but_counted() -> None:
    perfect = _outcome(
        "ok",
        predicted_chunks=("g1",),
        predicted_docs=("d1",),
        gold_chunks=("g1",),
        gold_docs=("d1",),
    )
    failed = _outcome(
        "bad",
        status="failed",
        gold_chunks=("g2",),
        gold_docs=("d2",),
        latency_ms=None,
    )
    summary = aggregate_outcomes([perfect, failed])
    assert summary["failed_query_count"] == 1
    assert summary["evaluated_query_count"] == 1
    assert summary["chunk_eligible_query_count"] == 1
    # Not silently converted to zero recall: the success stands alone.
    assert summary["chunk_recall@6"] == 1.0
    assert summary["chunk_hit_rate@6"] == 1.0


def test_unlabelled_queries_excluded_from_aggregates() -> None:
    labelled = _outcome(
        "labelled",
        predicted_chunks=("g1",),
        predicted_docs=("d1",),
        gold_chunks=("g1",),
        gold_docs=("d1",),
    )
    diagnostic = _outcome(
        "diag",
        labelled=False,
        predicted_chunks=("anything",),
        predicted_docs=("dX",),
        evidence_count=1,
    )
    summary = aggregate_outcomes([labelled, diagnostic])
    assert summary["query_count"] == 2
    assert summary["labelled_query_count"] == 1
    assert summary["unlabelled_query_count"] == 1
    assert summary["chunk_recall@6"] == 1.0
    assert summary["chunk_eligible_query_count"] == 1


def test_chunk_and_document_mrr_are_separate() -> None:
    # Document appears first, but its gold child chunk only fifth:
    # document MRR@1 credits it, chunk MRR@1 must not.
    outcome = _outcome(
        "mixed",
        predicted_chunks=("c1", "c2", "c3", "c4", "gold"),
        predicted_docs=("d1", "d2"),
        gold_chunks=("gold",),
        gold_docs=("d1",),
    )
    summary = aggregate_outcomes([outcome])
    assert summary["document_mrr@1"] == 1.0
    assert summary["chunk_mrr@1"] == 0.0
    assert summary["chunk_mrr@6"] == pytest.approx(0.2)
    assert summary["document_mrr@6"] == 1.0


def test_document_only_gold_does_not_enter_chunk_denominator() -> None:
    doc_only = _outcome(
        "doc-only",
        predicted_chunks=("c1",),
        predicted_docs=("d1",),
        gold_chunks=(),
        gold_docs=("d1",),
    )
    summary = aggregate_outcomes([doc_only])
    assert summary["chunk_eligible_query_count"] == 0
    assert summary["document_eligible_query_count"] == 1
    assert summary["chunk_recall@6"] == 0.0  # empty denominator convention
    assert summary["document_hit_rate@6"] == 1.0


def test_degraded_truncated_and_parent_expansion_reporting() -> None:
    a = _outcome(
        "a",
        predicted_chunks=("g1",),
        predicted_docs=("d1",),
        gold_chunks=("g1", "g2"),
        gold_docs=("d1",),
        truncated=True,
        degraded=True,
        parent_expanded=2,
    )
    b = _outcome(
        "b",
        predicted_chunks=("g2",),
        predicted_docs=("d1",),
        gold_chunks=("g2",),
        gold_docs=("d1",),
        parent_expanded=1,
    )
    summary = aggregate_outcomes([a, b])
    assert summary["truncated_evidence_query_count"] == 1
    assert summary["degraded_retrieval_query_count"] == 1
    assert summary["parent_expanded_evidence_count"] == 3
    # Parent expansion did not invent the missing gold child g2 for "a".
    assert summary["chunk_recall@6"] == pytest.approx((0.5 + 1.0) / 2)


def test_evidence_distribution_and_latency_summary() -> None:
    outcomes = [
        _outcome("a", predicted_chunks=("c1",), latency_ms=10.0),
        _outcome("b", predicted_chunks=("c1", "c2"), latency_ms=20.0),
        _outcome("c", predicted_chunks=(), latency_ms=30.0),
    ]
    summary = aggregate_outcomes(outcomes)
    distribution = summary["evidence_count_distribution"]
    assert distribution["min"] == 0
    assert distribution["max"] == 2
    assert distribution["mean"] == pytest.approx(1.0)
    assert distribution["by_count"] == {"0": 1, "1": 1, "2": 1}
    latency = summary["latency_ms"]
    assert latency["count"] == 3
    assert latency["p50"] == 20.0
    assert latency["method"] == "nearest-rank"


def test_all_failed_aggregates_are_zero_not_errors() -> None:
    failed = _outcome("x", status="failed", gold_chunks=("g1",), latency_ms=None)
    summary = aggregate_outcomes([failed])
    assert summary["evaluated_query_count"] == 0
    assert summary["failed_query_count"] == 1
    assert summary["chunk_recall@6"] == 0.0
    assert summary["latency_ms"]["p50"] is None
