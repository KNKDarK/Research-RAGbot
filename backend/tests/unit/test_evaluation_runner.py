"""Evaluation runner tests with stubbed execution (Phase 5A)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from ragbot.documents import DocumentOrigin
from ragbot.evaluation.dataset import EvalQuery, parse_dataset
from ragbot.evaluation.runner import (
    EvaluationFailed,
    QueryExecution,
    ensure_any_evaluated,
    evaluate_dataset,
)
from ragbot.retrieval.evidence import EvidenceItem
from ragbot.retrieval.service import RetrievalDiagnostics, RetrievalResult


def _item(
    chunk_id: str,
    document_id: str = "doc-1",
    *,
    text_kind: str = "child",
    label: str = "E1",
) -> EvidenceItem:
    return EvidenceItem(
        label=label,
        chunk_id=chunk_id,
        document_id=document_id,
        parent_id="parent-1",
        filename="paper.txt",
        title="Paper",
        origin=DocumentOrigin.UPLOADED,
        section_title=None,
        page_start=1,
        page_end=1,
        text="evidence text",
        text_kind=text_kind,
        truncated=False,
        parent_label=None,
        dense_rank=1,
        dense_score=0.9,
        lexical_rank=None,
        lexical_score=None,
        rrf_score=0.01,
        estimated_tokens=3,
    )


def _result(
    items: list[EvidenceItem],
    *,
    degraded: bool = False,
    truncated: bool = False,
    dense_error: str | None = None,
    lexical_error: str | None = None,
    dense_candidates: int = 5,
    lexical_candidates: int = 3,
) -> RetrievalResult:
    return RetrievalResult(
        query="q",
        document_ids=None,
        origin=None,
        limit_applied=6,
        evidence=tuple(items),
        count=len(items),
        truncated=truncated,
        estimated_tokens=10,
        timing_ms={"dense": 1.0, "lexical": 1.0, "total": 2.0},
        diagnostics=RetrievalDiagnostics(
            degraded=degraded,
            dense_candidates=dense_candidates,
            lexical_candidates=lexical_candidates,
            fused_candidates=7,
            dense_error=dense_error,
            lexical_error=lexical_error,
        ),
    )


def _dataset(queries: list[dict[str, Any]]):
    return parse_dataset(
        {
            "format_version": 1,
            "name": "runner-suite",
            "revision": "1",
            "corpus": "corpus-1",
            "synthetic": False,
            "queries": queries,
        }
    )


def _query_dict(**overrides: Any) -> dict[str, Any]:
    query: dict[str, Any] = {
        "query_id": "q1",
        "query": "alpha",
        "relevant_chunk_ids": ["g1"],
        "relevant_document_ids": ["doc-1"],
    }
    query.update(overrides)
    return query


def _run(dataset, execute, **kwargs):
    kwargs.setdefault("dataset_hash", "abc123")
    kwargs.setdefault("config", {"rrf_rank_constant": 60})
    kwargs.setdefault("mode", "fakes")
    return evaluate_dataset(dataset, execute=execute, **kwargs)


# ---------------------------------------------------------------------------
# Evaluated paths
# ---------------------------------------------------------------------------


def test_perfect_query_metrics_and_entry_shape() -> None:
    dataset = _dataset([_query_dict()])

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(result=_result([_item("g1"), _item("other", label="E2")]))

    report = _run(dataset, execute)
    entry = report["queries"][0]
    assert entry["status"] == "evaluated"
    assert entry["error"] is None
    assert entry["predicted_chunk_ids"] == ["g1", "other"]
    assert entry["predicted_document_ids"] == ["doc-1"]
    assert entry["found_relevant_chunk_ids"] == ["g1"]
    assert entry["missing_relevant_chunk_ids"] == []
    assert entry["found_document_ids"] == ["doc-1"]
    assert entry["first_relevant_chunk_rank"] == 1
    assert entry["first_relevant_document_rank"] == 1
    assert entry["evidence_count"] == 2
    assert isinstance(entry["latency_ms"], float)
    summary = report["summary"]
    assert summary["chunk_hit_rate@6"] == 1.0
    assert summary["chunk_recall@6"] == 1.0
    assert summary["chunk_mrr@6"] == 1.0
    assert report["dataset"]["content_hash"] == "abc123"
    assert report["retrieval_config"] == {"rrf_rank_constant": 60}
    assert report["candidate_pool_recall"]["status"] == "unavailable"


def test_zero_result_query_is_evaluated_not_failed() -> None:
    dataset = _dataset([_query_dict()])

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(result=_result([]))

    report = _run(dataset, execute)
    entry = report["queries"][0]
    assert entry["status"] == "evaluated"
    assert entry["predicted_chunk_ids"] == []
    assert entry["first_relevant_chunk_rank"] is None
    assert report["summary"]["zero_result_labelled_query_count"] == 1
    assert report["summary"]["chunk_hit_rate@6"] == 0.0


def test_partial_recall_and_beyond_k_rank() -> None:
    dataset = _dataset([_query_dict(relevant_chunk_ids=["g1", "g2", "g3", "g4"])])
    items = [_item(f"x{i}", label=f"E{i}") for i in range(6)] + [
        _item("g1", label="E7")
    ]

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(result=_result(items))

    report = _run(dataset, execute)
    summary = report["summary"]
    # Gold at rank 7: invisible at k<=6, credited at k=10.
    assert summary["chunk_hit_rate@6"] == 0.0
    assert summary["chunk_recall@6"] == 0.0
    assert summary["chunk_mrr@6"] == 0.0
    assert summary["chunk_hit_rate@10"] == 1.0
    assert summary["chunk_recall@10"] == pytest.approx(0.25)
    assert report["queries"][0]["first_relevant_chunk_rank"] == 7


def test_predicted_ids_deduped_preserving_rank() -> None:
    dataset = _dataset([_query_dict(relevant_chunk_ids=["g1", "g2"])])

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(
            result=_result(
                [_item("x"), _item("g1", label="E2"), _item("g1", label="E3")]
            )
        )

    report = _run(dataset, execute)
    entry = report["queries"][0]
    assert entry["predicted_chunk_ids"] == ["x", "g1"]
    assert entry["first_relevant_chunk_rank"] == 2


def test_parent_expansion_counts_child_once_and_never_other_children() -> None:
    dataset = _dataset([_query_dict(relevant_chunk_ids=["g1", "g2"])])

    def execute(_: EvalQuery) -> QueryExecution:
        # A parent-expanded item carries g1's chunk_id; its parent text
        # also covering g2's section must NOT count g2 as found.
        return QueryExecution(result=_result([_item("g1", text_kind="parent")]))

    report = _run(dataset, execute)
    entry = report["queries"][0]
    assert entry["parent_expanded_count"] == 1
    assert entry["found_relevant_chunk_ids"] == ["g1"]
    assert entry["missing_relevant_chunk_ids"] == ["g2"]
    assert report["summary"]["chunk_recall@6"] == pytest.approx(0.5)
    assert report["summary"]["parent_expanded_evidence_count"] == 1


def test_acceptable_substitutes_count_at_chunk_level_but_reported_separately() -> None:
    dataset = _dataset([_query_dict(acceptable_chunk_ids=["alt-1"])])

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(result=_result([_item("alt-1")]))

    report = _run(dataset, execute)
    entry = report["queries"][0]
    assert entry["found_relevant_chunk_ids"] == []
    assert entry["found_acceptable_chunk_ids"] == ["alt-1"]
    assert entry["first_relevant_chunk_rank"] == 1
    assert report["summary"]["chunk_hit_rate@6"] == 1.0
    assert report["summary"]["chunk_recall@6"] == pytest.approx(0.5)  # 1 of {g1, alt-1}


def test_scope_preserved_exactly_to_execution() -> None:
    captured: list[EvalQuery] = []
    dataset = _dataset(
        [_query_dict(document_ids=["doc-9", "doc-7"], origin="uploaded")]
    )

    def execute(query: EvalQuery) -> QueryExecution:
        captured.append(query)
        return QueryExecution(result=_result([]))

    report = _run(dataset, execute)
    assert captured[0].document_ids == ("doc-9", "doc-7")
    assert captured[0].origin == "uploaded"
    entry = report["queries"][0]
    assert entry["scope"] == {
        "document_ids": ["doc-9", "doc-7"],
        "origin": "uploaded",
    }


def test_degraded_and_truncated_and_diagnostics_reported() -> None:
    dataset = _dataset([_query_dict()])

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(
            result=_result(
                [_item("g1")],
                degraded=True,
                truncated=True,
                dense_error="Qdrant is unavailable",
                dense_candidates=0,
                lexical_candidates=4,
            )
        )

    report = _run(dataset, execute)
    entry = report["queries"][0]
    assert entry["degraded"] is True
    assert entry["truncated"] is True
    assert entry["diagnostics"]["dense_candidates"] == 0
    assert entry["diagnostics"]["lexical_candidates"] == 4
    assert entry["diagnostics"]["dense_error"] == "Qdrant is unavailable"
    assert entry["diagnostics"]["lexical_error"] is None
    assert report["summary"]["degraded_retrieval_query_count"] == 1
    assert report["summary"]["truncated_evidence_query_count"] == 1


def test_document_metrics_separate_from_chunk_metrics() -> None:
    dataset = _dataset(
        [_query_dict(relevant_chunk_ids=[], relevant_document_ids=["doc-1"])]
    )

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(result=_result([_item("anything")]))

    report = _run(dataset, execute)
    summary = report["summary"]
    assert summary["chunk_eligible_query_count"] == 0
    assert summary["document_eligible_query_count"] == 1
    assert summary["document_hit_rate@6"] == 1.0
    entry = report["queries"][0]
    assert entry["first_relevant_chunk_rank"] is None
    assert entry["first_relevant_document_rank"] == 1


# ---------------------------------------------------------------------------
# Failure handling: never masquerade as poor retrieval
# ---------------------------------------------------------------------------


def test_adapter_error_recorded_as_failed_not_zero() -> None:
    dataset = _dataset([_query_dict()])

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(
            result=None,
            error_code="index_unavailable",
            error_detail="no active index manifest",
        )

    report = _run(dataset, execute)
    entry = report["queries"][0]
    assert entry["status"] == "failed"
    assert entry["error"] == {
        "code": "index_unavailable",
        "detail": "no active index manifest",
    }
    assert report["errors"] == [
        {
            "query_id": "q1",
            "code": "index_unavailable",
            "detail": "no active index manifest",
        }
    ]
    summary = report["summary"]
    assert summary["failed_query_count"] == 1
    assert summary["evaluated_query_count"] == 0
    assert summary["chunk_eligible_query_count"] == 0
    assert summary["zero_result_query_count"] == 0
    with pytest.raises(EvaluationFailed):
        ensure_any_evaluated(report)


def test_raising_execute_is_failed_and_run_continues() -> None:
    dataset = _dataset(
        [
            _query_dict(query_id="boom"),
            _query_dict(query_id="fine"),
        ]
    )

    def execute(query: EvalQuery) -> QueryExecution:
        if query.query_id == "boom":
            raise RuntimeError("provider exploded")
        return QueryExecution(result=_result([_item("g1")]))

    report = _run(dataset, execute)
    statuses = {q["query_id"]: q["status"] for q in report["queries"]}
    assert statuses == {"boom": "failed", "fine": "evaluated"}
    boom = report["queries"][0]
    assert boom["error"]["code"] == "RuntimeError"
    assert "provider exploded" in boom["error"]["detail"]
    # The successful query alone drives the headline metrics.
    assert report["summary"]["chunk_recall@6"] == 1.0
    ensure_any_evaluated(report)  # does not raise


# ---------------------------------------------------------------------------
# Report hygiene
# ---------------------------------------------------------------------------


def test_error_details_bounded_and_paths_scrubbed() -> None:
    dataset = _dataset([_query_dict()])
    long_detail = "failure near /secret/home/user/data/ragbot.sqlite3 " + ("x" * 500)

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(result=None, error_code="boom", error_detail=long_detail)

    report = _run(dataset, execute, scrub_paths=["/secret/home/user/data"])
    detail = report["queries"][0]["error"]["detail"]
    assert "/secret/home" not in detail
    assert "<path>" in detail
    assert len(detail) <= 300


def test_report_serializes_stably_and_contains_no_paths() -> None:
    dataset = _dataset([_query_dict()])

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(result=_result([_item("g1")]))

    report = _run(dataset, execute)
    first = json.dumps(report, sort_keys=True, ensure_ascii=False)
    second = json.dumps(report, sort_keys=True, ensure_ascii=False)
    assert first == second
    assert "\\" not in first
    assert "/tmp/" not in first
    assert set(report["summary"]) >= {"query_count", "chunk_recall@6"}


def test_unlabelled_query_executed_but_excluded_from_summary() -> None:
    dataset = _dataset(
        [
            _query_dict(query_id="labelled"),
            _query_dict(
                query_id="diag",
                relevant_chunk_ids=[],
                relevant_document_ids=[],
                labelled=False,
            ),
        ]
    )

    def execute(_: EvalQuery) -> QueryExecution:
        return QueryExecution(result=_result([_item("g1")]))

    report = _run(dataset, execute)
    summary = report["summary"]
    assert summary["query_count"] == 2
    assert summary["unlabelled_query_count"] == 1
    assert summary["chunk_eligible_query_count"] == 1
    assert summary["chunk_recall@6"] == 1.0
