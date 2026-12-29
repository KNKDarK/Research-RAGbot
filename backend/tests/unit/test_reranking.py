"""Phase 5B reranking tests: provider, service fallback, config, A/B.

Service tests run the real RetrievalService over the Phase 5A smoke
fixture (temp SQLite, fake embedder/index) with a scripted
FakeReranker. No model is downloaded and sentence-transformers is
not required: the local provider's unavailable path is what runs
in this sandbox, and its live path stays unverified here.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest

from ragbot.api.health import _reranking_capability
from ragbot.config import ConfigurationError, Settings
from ragbot.evaluate import main
from ragbot.evaluation.smoke import SmokeFixture, build_smoke_fixture
from ragbot.providers.reranking import (
    LocalCrossEncoderReranker,
    RerankerError,
    RerankerUnavailable,
)
from ragbot.retrieval.service import RetrievalService
from ragbot.storage.documents import DocumentRepository
from tests.unit.fakes import FakeReranker

QUERY = "wind turbine blade pitch anemometer nacelle rotor"


@pytest.fixture(scope="module")
def fixture(tmp_path_factory: pytest.TempPathFactory) -> SmokeFixture:
    return build_smoke_fixture(tmp_path_factory.mktemp("fx"))


def _service(fixture: SmokeFixture, reranker, **overrides) -> RetrievalService:
    settings = dataclasses.replace(fixture.settings, **overrides)
    return RetrievalService(
        fixture.database,
        settings,
        fixture.embedder,
        fixture.vector_index,
        reranker=reranker,
    )


def _baseline_ids(fixture: SmokeFixture) -> list[str]:
    result = fixture.service.search(QUERY)
    return [item.chunk_id for item in result.evidence]


# ---------------------------------------------------------------------------
# Disabled: pure no-op, provider never called
# ---------------------------------------------------------------------------


def test_disabled_reranking_is_noop(fixture: SmokeFixture) -> None:
    fake = FakeReranker(scores={"zephyrquill": 99.0})
    service = _service(fixture, fake)  # fixture settings: disabled
    result = service.search(QUERY)
    assert [item.chunk_id for item in result.evidence] == _baseline_ids(fixture)
    assert fake.calls == []
    assert result.diagnostics.rerank_applied is False
    assert result.diagnostics.rerank_candidates == 0
    assert result.diagnostics.rerank_error is None
    assert result.diagnostics.degraded is False
    assert all(item.rerank_score is None for item in result.evidence)


# ---------------------------------------------------------------------------
# Enabled: deterministic reorder, tie-breaks, bounded top-N
# ---------------------------------------------------------------------------


def test_enabled_reranking_reorders_by_score(fixture: SmokeFixture) -> None:
    zephyr_chunk = fixture.dataset.queries[0].relevant_chunk_ids[0]
    fake = FakeReranker(scores={"zephyrquill": 10.0})
    service = _service(fixture, fake, reranker_enabled=True, rerank_candidates=50)
    result = service.search(QUERY)
    assert result.evidence[0].chunk_id == zephyr_chunk
    assert result.evidence[0].rerank_score == pytest.approx(10.0)
    assert result.diagnostics.rerank_applied is True
    assert result.diagnostics.rerank_error is None
    assert result.diagnostics.rerank_candidates > 0
    # Provider saw exactly the bounded candidate texts, once.
    assert len(fake.calls) == 1
    assert len(fake.calls[0][1]) == result.diagnostics.rerank_candidates


def test_tied_scores_keep_rrf_order(fixture: SmokeFixture) -> None:
    fake = FakeReranker(score_fn=lambda _q, _t: 0.5)
    service = _service(fixture, fake, reranker_enabled=True)
    result = service.search(QUERY)
    assert [item.chunk_id for item in result.evidence] == _baseline_ids(fixture)
    assert result.diagnostics.rerank_applied is True


def test_top_n_bound_preserves_tail_order(fixture: SmokeFixture) -> None:
    baseline_ids = _baseline_ids(fixture)
    repository = DocumentRepository(fixture.database)
    second_text = repository.get_chunks_by_ids([baseline_ids[1]])[baseline_ids[1]].text
    fake = FakeReranker(score_fn=lambda _q, text: 10.0 if text == second_text else 0.0)
    service = _service(fixture, fake, reranker_enabled=True, rerank_candidates=2)
    result = service.search(QUERY)
    result_ids = [item.chunk_id for item in result.evidence]
    # Head (top-2) swapped; everything after is the untouched RRF tail.
    assert result_ids[0] == baseline_ids[1]
    assert result_ids[1] == baseline_ids[0]
    assert result_ids[2:] == baseline_ids[2:]
    assert result.diagnostics.rerank_candidates == 2
    assert len(fake.calls[0][1]) == 2


def test_empty_candidates_never_call_reranker(fixture: SmokeFixture) -> None:
    fake = FakeReranker()
    service = _service(fixture, fake, reranker_enabled=True)
    result = service.search(QUERY, document_ids=["doc-does-not-exist"])
    assert result.evidence == ()
    assert fake.calls == []
    assert result.diagnostics.rerank_applied is False
    assert result.diagnostics.rerank_error is None


# ---------------------------------------------------------------------------
# Explicit RRF fallback on every failure mode
# ---------------------------------------------------------------------------


def test_provider_exception_falls_back_to_rrf(fixture: SmokeFixture) -> None:
    fake = FakeReranker(fail_with=RerankerError("scorer exploded"))
    service = _service(fixture, fake, reranker_enabled=True)
    result = service.search(QUERY)
    assert [item.chunk_id for item in result.evidence] == _baseline_ids(fixture)
    assert result.diagnostics.rerank_applied is False
    assert result.diagnostics.rerank_error is not None
    assert "scorer exploded" in result.diagnostics.rerank_error
    assert result.diagnostics.degraded is True
    assert result.diagnostics.dense_error is None
    assert result.diagnostics.lexical_error is None
    assert all(item.rerank_score is None for item in result.evidence)


def test_unavailable_provider_falls_back_to_rrf(fixture: SmokeFixture) -> None:
    fake = FakeReranker(available=False)
    service = _service(fixture, fake, reranker_enabled=True)
    result = service.search(QUERY)
    assert [item.chunk_id for item in result.evidence] == _baseline_ids(fixture)
    assert "unavailable" in (result.diagnostics.rerank_error or "")
    assert result.diagnostics.degraded is True


def test_enabled_without_provider_falls_back(fixture: SmokeFixture) -> None:
    service = _service(fixture, None, reranker_enabled=True)
    result = service.search(QUERY)
    assert [item.chunk_id for item in result.evidence] == _baseline_ids(fixture)
    assert "no reranker is configured" in (result.diagnostics.rerank_error or "")
    assert result.diagnostics.degraded is True


def test_malformed_scores_fall_back(fixture: SmokeFixture) -> None:
    fake = FakeReranker(score_fn=lambda _q, _t: float("inf"))
    service = _service(fixture, fake, reranker_enabled=True)
    result = service.search(QUERY)
    assert [item.chunk_id for item in result.evidence] == _baseline_ids(fixture)
    assert "malformed" in (result.diagnostics.rerank_error or "")


def test_rerank_timing_recorded(fixture: SmokeFixture) -> None:
    fake = FakeReranker()
    service = _service(fixture, fake, reranker_enabled=True)
    result = service.search(QUERY)
    assert "rerank" in result.timing_ms
    assert result.timing_ms["rerank"] >= 0.0


# ---------------------------------------------------------------------------
# Local provider: unavailable path (no downloads, no heavy import)
# ---------------------------------------------------------------------------


def test_local_provider_availability_matches_environment() -> None:
    provider = LocalCrossEncoderReranker("some/model")
    expected = importlib.util.find_spec("sentence_transformers") is not None
    assert provider.is_available() is expected


def test_local_provider_score_empty_and_unavailable() -> None:
    provider = LocalCrossEncoderReranker("some/model")
    assert provider.score("query", []) == []
    if importlib.util.find_spec("sentence_transformers") is None:
        with pytest.raises(RerankerUnavailable):
            provider.score("query", ["some text"])


# ---------------------------------------------------------------------------
# Configuration: conservative defaults + validation + env parsing
# ---------------------------------------------------------------------------


def test_reranking_defaults_are_disabled_and_conservative() -> None:
    settings = Settings()
    assert settings.reranker_enabled is False
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert settings.rerank_candidates == 20
    assert settings.rerank_batch_size == 16


def test_reranking_env_parsing() -> None:
    enabled = Settings.from_env(
        {
            "RAG_RERANKER_ENABLED": "true",
            "RAG_RERANK_BATCH_SIZE": "32",
            "RAG_RERANK_CANDIDATES": "7",
        }
    )
    assert enabled.reranker_enabled is True
    assert enabled.rerank_batch_size == 32
    assert enabled.rerank_candidates == 7
    disabled = Settings.from_env({})
    assert disabled.reranker_enabled is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"rerank_batch_size": 0},
        {"rerank_batch_size": 2048},
        {"rerank_candidates": 0},
    ],
)
def test_rerank_bounds_validated(overrides: dict) -> None:
    with pytest.raises(ConfigurationError):
        Settings(**overrides)


# ---------------------------------------------------------------------------
# Health capability
# ---------------------------------------------------------------------------


def test_reranking_capability_states() -> None:
    disabled = _reranking_capability(Settings(reranker_enabled=False))
    assert disabled.status == "not_configured"
    enabled = _reranking_capability(Settings(reranker_enabled=True))
    expected = (
        "ready"
        if importlib.util.find_spec("sentence_transformers") is not None
        else "unavailable"
    )
    assert enabled.status == expected
    assert enabled.detail


# ---------------------------------------------------------------------------
# CLI A/B against the Phase 5A harness
# ---------------------------------------------------------------------------


def _run_main(args: list[str]) -> int:
    return main(args)


def test_cli_rerank_ab_reports_and_incomparable_comparison(tmp_path: Path) -> None:
    off_path = tmp_path / "off.json"
    on_path = tmp_path / "on.json"
    assert _run_main(["--output", str(off_path)]) == 0
    assert _run_main(["--rerank", "--output", str(on_path)]) == 0

    off = json.loads(off_path.read_text(encoding="utf-8"))
    on = json.loads(on_path.read_text(encoding="utf-8"))
    # Disabled run: no rerank config keys (legacy-compatible shape).
    assert "reranking_enabled" not in off["retrieval_config"]
    assert off["summary"]["rerank_applied_query_count"] == 0
    # Enabled run: keys present, reranking applied, no fallback.
    assert on["retrieval_config"]["reranking_enabled"] is True
    assert on["retrieval_config"]["rerank_candidates"] == 20
    assert on["summary"]["rerank_applied_query_count"] == 8
    assert on["summary"]["rerank_fallback_query_count"] == 0
    for entry in on["queries"]:
        assert entry["diagnostics"]["rerank_applied"] is True

    comparison_path = tmp_path / "comparison.json"
    code = _run_main(
        [
            "compare",
            "--baseline",
            str(off_path),
            "--current",
            str(on_path),
            "--output",
            str(comparison_path),
        ]
    )
    assert code == 0
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    # A/B runs differ by configuration: incomparable by design,
    # with the differences named and deltas available for inspection.
    assert comparison["verdict"] == "incomparable"
    fields = {d["field"] for d in comparison["config_differences"]}
    assert "reranking_enabled" in fields
    assert comparison["metric_deltas"]


def test_cli_rerank_flag_rejected_for_live_modes(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _run_main(
            [
                "--rerank",
                "--mode",
                "sqlite",
                "--allow-live",
                "--dataset",
                str(tmp_path / "d.json"),
                "--output",
                str(tmp_path / "r.json"),
            ]
        )
    assert excinfo.value.code == 2


def test_fixture_rerank_is_deterministic(tmp_path: Path) -> None:
    first = build_smoke_fixture(tmp_path / "a", rerank=True)
    second = build_smoke_fixture(tmp_path / "b", rerank=True)
    assert first.dataset_dict == second.dataset_dict
    first_ids = [i.chunk_id for i in first.service.search(QUERY).evidence]
    second_ids = [i.chunk_id for i in second.service.search(QUERY).evidence]
    assert first_ids == second_ids
    assert first.reranker is not None
    assert first.reranker is first.service._reranker  # type: ignore[attr-defined]
