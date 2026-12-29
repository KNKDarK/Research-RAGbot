"""Smoke-fixture integration tests (Phase 5A).

Real import/chunk/index/retrieval code paths over temp storage with
fixture-local fake providers. The fixture is SYNTHETIC: these tests
verify harness mechanics and reproducibility, never real-world
retrieval quality.
"""

from __future__ import annotations

import json
from pathlib import Path

from ragbot.evaluation.runner import (
    QueryExecution,
    compare_reports,
    evaluate_dataset,
    retrieval_config_from_settings,
)
from ragbot.evaluation.smoke import SmokeFixture, build_smoke_fixture
from ragbot.retrieval.service import RetrievalError
from ragbot.storage.catalog import IndexManifestRepository

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _evaluate(fixture: SmokeFixture) -> dict:
    service = fixture.service

    def execute(query):  # type: ignore[no-untyped-def]
        try:
            result = service.search(
                query.query, document_ids=query.document_ids, origin=query.origin
            )
        except RetrievalError as exc:
            return QueryExecution(
                result=None, error_code=exc.code, error_detail=str(exc)
            )
        return QueryExecution(result=result)

    manifest = IndexManifestRepository(fixture.database).get_active()
    assert manifest is not None
    return evaluate_dataset(
        fixture.dataset,
        execute=execute,
        dataset_hash=fixture.content_hash,
        config=retrieval_config_from_settings(fixture.settings),
        mode="fakes",
        active_index={
            "index_version": manifest.index_version,
            "collection_name": manifest.collection_name,
            "embedding_model": manifest.embedding_model,
            "vector_dimension": manifest.vector_dimension,
            "status": manifest.status.value,
            "document_count": manifest.document_count,
            "vector_count": manifest.vector_count,
        },
    )


def _table_counts(fixture: SmokeFixture) -> dict[str, int]:
    counts: dict[str, int] = {}
    with fixture.database.connection() as conn:
        for table in (
            "documents",
            "chunks",
            "index_manifests",
            "chats",
            "generation_requests",
        ):
            row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            counts[table] = int(row[0])
    return counts


def test_fixture_has_multiple_chunks_per_document(tmp_path) -> None:
    fixture = build_smoke_fixture(tmp_path / "fx")
    assert set(fixture.document_ids) == {"turbines", "coffee", "bees", "tides"}
    for topic, chunk_ids in fixture.chunk_ids.items():
        assert len(chunk_ids) >= 3, topic
    assert fixture.dataset.metadata.synthetic is True
    assert fixture.dataset.metadata.corpus == "smoke-fixture-v1"


def test_smoke_evaluation_known_outcomes(tmp_path) -> None:
    fixture = build_smoke_fixture(tmp_path / "fx")
    report = _evaluate(fixture)
    summary = report["summary"]

    assert summary["query_count"] == 8
    assert summary["labelled_query_count"] == 7
    assert summary["unlabelled_query_count"] == 1
    assert summary["failed_query_count"] == 0
    assert summary["evaluated_query_count"] == 8
    # Every labelled chunk-gold query finds its gold within the
    # production evidence limit (6) on this synthetic fixture.
    assert summary["chunk_eligible_query_count"] == 6
    assert summary["chunk_hit_rate@6"] == 1.0
    assert summary["chunk_recall@6"] == 1.0
    assert summary["document_hit_rate@10"] == 1.0
    assert summary["degraded_retrieval_query_count"] == 0

    entries = {q["query_id"]: q for q in report["queries"]}
    # Lexical-distinctive token found by the lexical leg.
    zephyr = entries["q-lexical-zephyr"]
    assert zephyr["first_relevant_chunk_rank"] == 1
    assert zephyr["diagnostics"]["lexical_candidates"] >= 1
    # Acceptable substitute reported separately from strict gold.
    overview = entries["q-turbine-overview"]
    assert overview["found_acceptable_chunk_ids"]
    # Scoped query: every prediction comes from the scoped document.
    scoped = entries["q-scoped-turbine"]
    turbine_doc = fixture.document_ids["turbines"]
    assert scoped["predicted_document_ids"] == [turbine_doc]
    assert scoped["scope"]["document_ids"] == [turbine_doc]
    # Document-only gold: chunk metrics claim nothing, document does.
    doc_only = entries["q-tides-document-only"]
    assert doc_only["first_relevant_chunk_rank"] is None
    assert doc_only["first_relevant_document_rank"] == 1
    # Unlabelled diagnostic: executed, lexical leg clean, excluded
    # from aggregates (dense nearest-neighbour may still return).
    diagnostic = entries["q-no-match-diagnostic"]
    assert diagnostic["status"] == "evaluated"
    assert diagnostic["labelled"] is False
    assert diagnostic["diagnostics"]["lexical_candidates"] == 0
    # Parent expansion happened but never inflated chunk recall.
    assert summary["parent_expanded_evidence_count"] > 0


def test_smoke_fixture_is_reproducible_across_builds(tmp_path) -> None:
    first = build_smoke_fixture(tmp_path / "a")
    second = build_smoke_fixture(tmp_path / "b")
    assert first.dataset_dict == second.dataset_dict
    assert first.content_hash == second.content_hash
    assert first.document_ids == second.document_ids
    assert first.chunk_ids == second.chunk_ids
    first_summary = _evaluate(first)["summary"]
    second_summary = _evaluate(second)["summary"]
    numeric = {k: v for k, v in first_summary.items() if isinstance(v, (int, float))}
    for key, value in numeric.items():
        assert second_summary[key] == value, key


def test_evaluation_leaves_fixture_state_unchanged(tmp_path) -> None:
    fixture = build_smoke_fixture(tmp_path / "fx")
    before = _table_counts(fixture)
    _evaluate(fixture)
    after = _table_counts(fixture)
    assert after == before
    assert after["chats"] == 0
    assert after["generation_requests"] == 0
    assert after["documents"] == 4
    assert after["index_manifests"] == 1


def test_committed_smoke_dataset_matches_builder_output(tmp_path) -> None:
    committed = json.loads(
        (BACKEND_DIR / "eval" / "smoke-dataset.json").read_text(encoding="utf-8")
    )
    fixture = build_smoke_fixture(tmp_path / "fx")
    assert committed == fixture.dataset_dict


def test_committed_baseline_compares_equal_to_fresh_run(tmp_path) -> None:
    baseline = json.loads(
        (BACKEND_DIR / "eval" / "baseline-smoke.json").read_text(encoding="utf-8")
    )
    fixture = build_smoke_fixture(tmp_path / "fx")
    fresh = _evaluate(fixture)
    comparison = compare_reports(baseline, fresh)
    assert comparison["comparable"] is True
    changes = comparison["per_query_changes"]
    assert changes["improved_query_ids"] == []
    assert changes["regressed_query_ids"] == []
    assert changes["newly_failed_query_ids"] == []
