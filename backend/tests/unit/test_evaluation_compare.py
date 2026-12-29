"""Baseline comparison tests (Phase 5A)."""

from __future__ import annotations

from typing import Any

import pytest

from ragbot.evaluation.runner import compare_reports


def _report(
    *,
    content_hash: str = "hash-1",
    config: dict[str, Any] | None = None,
    active_index: dict[str, Any] | None = None,
    chunk_recall6: float = 0.8,
    chunk_mrr6: float = 0.5,
    queries: list[dict[str, Any]] | None = None,
    mode: str = "fakes",
) -> dict[str, Any]:
    if config is None:
        config = {"rrf_rank_constant": 60, "dense_candidate_count": 30}
    if active_index is None:
        active_index = {
            "index_version": "idx-aaa",
            "collection_name": "ragbot-idx-aaa",
            "embedding_model": "bge-m3",
            "vector_dimension": 1024,
            "document_count": 10,
        }
    summary: dict[str, Any] = {
        "query_count": len(queries or []),
        "chunk_recall@6": chunk_recall6,
        "chunk_mrr@6": chunk_mrr6,
        "chunk_hit_rate@6": 1.0,
    }
    return {
        "schema_version": 1,
        "execution_mode": mode,
        "dataset": {
            "name": "suite",
            "revision": "1",
            "content_hash": content_hash,
        },
        "retrieval_config": config,
        "active_index": active_index,
        "summary": summary,
        "queries": queries or [],
    }


def _entry(
    query_id: str,
    *,
    status: str = "evaluated",
    predicted: list[str] | None = None,
    gold: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "query_id": query_id,
        "status": status,
        "relevant_chunk_ids": gold or ["g1"],
        "acceptable_chunk_ids": [],
        "predicted_chunk_ids": predicted or [],
    }


def test_identical_reports_are_comparable_with_zero_deltas() -> None:
    queries = [_entry("q1", predicted=["g1"])]
    baseline = _report(queries=queries)
    current = _report(queries=[_entry("q1", predicted=["g1"])])
    comparison = compare_reports(baseline, current)
    assert comparison["comparable"] is True
    assert comparison["verdict"] == "comparable"
    assert comparison["incomparability_reasons"] == []
    rows = {row["metric"]: row for row in comparison["metric_deltas"]}
    assert rows["chunk_recall@6"]["delta"] == pytest.approx(0.0)
    assert rows["chunk_recall@6"]["direction"] == "unchanged"
    assert rows["chunk_recall@6"]["below_threshold"] is None
    changes = comparison["per_query_changes"]
    assert changes["improved_query_ids"] == []
    assert changes["regressed_query_ids"] == []


def test_dataset_hash_mismatch_is_incomparable_but_deltas_listed() -> None:
    baseline = _report(content_hash="hash-1", chunk_recall6=0.5)
    current = _report(content_hash="hash-2", chunk_recall6=0.9)
    comparison = compare_reports(baseline, current)
    assert comparison["comparable"] is False
    assert comparison["dataset_compatible"] is False
    assert any(
        "content_hash" in reason for reason in comparison["incomparability_reasons"]
    )
    rows = {row["metric"]: row for row in comparison["metric_deltas"]}
    assert rows["chunk_recall@6"]["delta"] == pytest.approx(0.4)
    assert "must not be read as retrieval-quality improvements" in comparison["note"]


def test_config_difference_is_incomparable_and_named() -> None:
    baseline = _report()
    current = _report(config={"rrf_rank_constant": 10, "dense_candidate_count": 30})
    comparison = compare_reports(baseline, current)
    assert comparison["comparable"] is False
    fields = [d["field"] for d in comparison["config_differences"]]
    assert fields == ["rrf_rank_constant"]
    diff = comparison["config_differences"][0]
    assert diff["baseline"] == 60
    assert diff["current"] == 10


def test_index_identity_difference_is_incomparable() -> None:
    baseline = _report()
    current_index = {
        "index_version": "idx-bbb",
        "collection_name": "ragbot-idx-bbb",
        "embedding_model": "bge-m3",
        "vector_dimension": 1024,
        "document_count": 10,
    }
    current = _report(active_index=current_index)
    comparison = compare_reports(baseline, current)
    assert comparison["comparable"] is False
    fields = {d["field"] for d in comparison["index_differences"]}
    assert "index_version" in fields
    assert "collection_name" in fields


def test_document_count_change_alone_stays_comparable() -> None:
    baseline = _report()
    current_index = dict(baseline["active_index"])
    current_index["document_count"] = 11  # volatile field, not identity
    current = _report(active_index=current_index)
    comparison = compare_reports(baseline, current)
    assert comparison["comparable"] is True


def test_improved_regressed_and_newly_failed_detection() -> None:
    baseline_queries = [
        _entry("q-improved", predicted=["a", "b", "c", "d", "g1"]),  # rank 5
        _entry("q-regressed", predicted=["g1"]),  # rank 1
        _entry("q-failed-now", predicted=["g1"]),
        _entry("q-same", predicted=["g1"]),
    ]
    current_queries = [
        _entry("q-improved", predicted=["g1", "a"]),  # rank 1 -> improved
        _entry("q-regressed", predicted=["x", "y"]),  # lost -> regressed
        _entry("q-failed-now", status="failed", predicted=[]),
        _entry("q-same", predicted=["g1"]),
        _entry("q-added", predicted=["g1"]),
    ]
    comparison = compare_reports(
        _report(queries=baseline_queries), _report(queries=current_queries)
    )
    changes = comparison["per_query_changes"]
    assert changes["improved_query_ids"] == ["q-improved"]
    assert changes["regressed_query_ids"] == ["q-failed-now", "q-regressed"]
    assert changes["newly_failed_query_ids"] == ["q-failed-now"]
    assert changes["newly_evaluated_query_ids"] == []
    assert changes["added_query_ids"] == ["q-added"]
    assert changes["removed_query_ids"] == []


def test_threshold_flags_only_beyond_tolerated_drop() -> None:
    baseline = _report(chunk_recall6=0.8)
    current = _report(chunk_recall6=0.6)  # delta -0.2
    strict = compare_reports(baseline, current, thresholds={"chunk_recall@6": 0.1})
    lenient = compare_reports(baseline, current, thresholds={"chunk_recall@6": 0.5})
    strict_row = {r["metric"]: r for r in strict["metric_deltas"]}["chunk_recall@6"]
    lenient_row = {r["metric"]: r for r in lenient["metric_deltas"]}["chunk_recall@6"]
    assert strict_row["direction"] == "regressed"
    assert strict_row["below_threshold"] is True
    assert lenient_row["below_threshold"] is False
    assert strict["thresholds_applied"] == {"chunk_recall@6": 0.1}


def test_negative_threshold_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        compare_reports(_report(), _report(), thresholds={"chunk_recall@6": -0.1})


def test_missing_metric_in_one_report_skips_row() -> None:
    baseline = _report()
    current = _report()
    current["summary"] = {"query_count": 0}
    comparison = compare_reports(baseline, current)
    assert comparison["metric_deltas"] == []


def test_comparison_kind_reproducibility_for_identical_runs() -> None:
    comparison = compare_reports(_report(), _report())
    assert comparison["comparison_kind"] == "reproducibility"
    assert comparison["comparable"] is True


def test_comparison_kind_configuration_ab_for_reranker_toggle() -> None:
    baseline = _report(config={"rrf_rank_constant": 60})
    current = _report(
        config={
            "rrf_rank_constant": 60,
            "reranking_enabled": True,
            "reranker_model": "BAAI/bge-reranker-v2-m3",
            "rerank_candidates": 12,
        }
    )
    comparison = compare_reports(baseline, current)
    assert comparison["comparison_kind"] == "configuration_ab"
    assert comparison["dataset_compatible"] is True
    assert comparison["comparable"] is False


def test_comparison_kind_incomparable_for_dataset_mismatch() -> None:
    comparison = compare_reports(
        _report(content_hash="hash-1"), _report(content_hash="hash-2")
    )
    assert comparison["comparison_kind"] == "incomparable"
