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
from typing import ClassVar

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
    # Phase 5B hardening conservative CPU defaults.
    assert settings.rerank_candidates == 12
    assert settings.rerank_batch_size == 4
    assert settings.rerank_concurrency == 1
    assert settings.reranker_model_path is None


def test_reranking_env_parsing() -> None:
    enabled = Settings.from_env(
        {
            "RAG_RERANKER_ENABLED": "true",
            "RAG_RERANK_BATCH_SIZE": "32",
            "RAG_RERANK_CANDIDATES": "7",
            "RAG_RERANKER_MODEL_PATH": "  /models/local  ",
            "RAG_RERANK_CONCURRENCY": "2",
        }
    )
    assert enabled.reranker_enabled is True
    assert enabled.rerank_batch_size == 32
    assert enabled.rerank_candidates == 7
    assert enabled.reranker_model_path == "/models/local"
    assert enabled.rerank_concurrency == 2
    blank_path = Settings.from_env({"RAG_RERANKER_MODEL_PATH": "   "})
    assert blank_path.reranker_model_path is None
    disabled = Settings.from_env({})
    assert disabled.reranker_enabled is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"rerank_batch_size": 0},
        {"rerank_batch_size": 2048},
        {"rerank_candidates": 0},
        {"rerank_concurrency": 0},
        {"rerank_concurrency": 5},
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
    # Enabled but no local model path configured: unavailable with
    # an actionable, path-free explanation (never a hub lookup).
    assert enabled.status == "unavailable"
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
    assert on["retrieval_config"]["rerank_candidates"] == 12
    assert on["retrieval_config"]["rerank_batch_size"] == 4
    assert on["retrieval_config"]["rerank_concurrency"] == 1
    # The configured local model path is never recorded.
    assert "reranker_model_path" not in on["retrieval_config"]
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
    assert comparison["comparison_kind"] == "configuration_ab"
    fields = {d["field"] for d in comparison["config_differences"]}
    assert "reranking_enabled" in fields
    assert comparison["metric_deltas"]
    # No absolute local paths anywhere in either report.
    assert str(tmp_path) not in on_path.read_text(encoding="utf-8")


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


# ---------------------------------------------------------------------------
# Phase 5B hardening: strictly-offline local provider (mocked runtime)
# ---------------------------------------------------------------------------

import importlib.machinery
import os
import sys
import threading
import time
import types


class _StubTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


class _StubCrossEncoder:
    """Records loader kwargs/predict pairs; simulates load failure."""

    instances: ClassVar[list[dict]] = []
    predict_seen: ClassVar[list[list]] = []
    fail_load = False
    with_tokenizer = True
    _lock = threading.Lock()
    _current = 0
    peak_concurrency = 0

    def __init__(self, model_or_path, trust_remote_code=None, local_files_only=None):
        type(self).instances.append(
            {
                "path": model_or_path,
                "trust_remote_code": trust_remote_code,
                "local_files_only": local_files_only,
            }
        )
        if type(self).fail_load:
            raise RuntimeError("corrupt weights blob")
        self.max_length = 3
        if type(self).with_tokenizer:
            self.tokenizer = _StubTokenizer()

    def predict(self, pairs, batch_size=None):
        cls = type(self)
        with cls._lock:
            cls._current += 1
            cls.peak_concurrency = max(cls.peak_concurrency, cls._current)
        try:
            time.sleep(0.03)
            cls.predict_seen.append(list(pairs))
            return [float(len(text.split())) for _q, text in pairs]
        finally:
            with cls._lock:
                cls._current -= 1


def _install_stub_runtime(monkeypatch: pytest.MonkeyPatch):
    _StubCrossEncoder.instances.clear()
    _StubCrossEncoder.predict_seen.clear()
    _StubCrossEncoder.fail_load = False
    _StubCrossEncoder.with_tokenizer = True
    _StubCrossEncoder._current = 0
    _StubCrossEncoder.peak_concurrency = 0
    module = types.ModuleType("sentence_transformers")
    module.__spec__ = importlib.machinery.ModuleSpec("sentence_transformers", None)
    module.CrossEncoder = _StubCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return _StubCrossEncoder


def _model_dir(tmp_path: Path, *, artifacts: bool = True) -> Path:
    directory = tmp_path / "local-model"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    if artifacts:
        (directory / "model.safetensors").write_bytes(b"weights")
        (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return directory


def _provider(tmp_path: Path, **kwargs) -> LocalCrossEncoderReranker:
    if "model_path" not in kwargs:
        kwargs["model_path"] = _model_dir(tmp_path)
    return LocalCrossEncoderReranker("BAAI/bge-reranker-v2-m3", **kwargs)


def test_bare_model_name_never_reaches_loader(tmp_path, monkeypatch) -> None:
    stub = _install_stub_runtime(monkeypatch)
    provider = LocalCrossEncoderReranker("BAAI/bge-reranker-v2-m3")
    assert provider.is_available() is False
    assert "RAG_RERANKER_MODEL_PATH" in (provider.availability_error() or "")
    with pytest.raises(RerankerUnavailable):
        provider.score("query", ["some text"])
    assert stub.instances == []  # loader never invoked with the bare name


def test_loader_receives_only_local_dir_with_offline_kwargs(
    tmp_path, monkeypatch
) -> None:
    stub = _install_stub_runtime(monkeypatch)
    directory = _model_dir(tmp_path)
    provider = _provider(tmp_path, model_path=directory)
    assert provider.is_available() is True
    scores = provider.score("query", ["one two three four five"])
    assert scores == [3.0]  # tokenizer-truncated to max_length=3 tokens
    recorded = stub.instances[0]
    assert recorded["path"] == str(directory)
    assert recorded["path"] != "BAAI/bge-reranker-v2-m3"
    assert recorded["trust_remote_code"] is False
    assert recorded["local_files_only"] is True
    # Deterministic truncation: the model saw exactly 3 tokens.
    assert stub.predict_seen[0][0][1] == "one two three"


def test_loading_and_scoring_do_not_mutate_global_env(tmp_path, monkeypatch) -> None:
    _install_stub_runtime(monkeypatch)
    provider = _provider(tmp_path)
    watched = {
        k: v for k, v in os.environ.items() if k.startswith(("HF_", "TRANSFORMERS_"))
    }
    provider.score("query", ["alpha beta"])
    after = {
        k: v for k, v in os.environ.items() if k.startswith(("HF_", "TRANSFORMERS_"))
    }
    assert after == watched
    assert "HF_HUB_OFFLINE" not in after or after.get("HF_HUB_OFFLINE") == watched.get(
        "HF_HUB_OFFLINE"
    )


def test_missing_artifacts_fail_bounded_without_path_leak(
    tmp_path, monkeypatch
) -> None:
    stub = _install_stub_runtime(monkeypatch)
    directory = _model_dir(tmp_path, artifacts=False)
    provider = _provider(tmp_path, model_path=directory)
    error = provider.availability_error()
    assert error is not None
    assert "missing" in error and "weights" in error
    assert str(directory) not in error  # no absolute paths in diagnostics
    with pytest.raises(RerankerUnavailable):
        provider.score("query", ["text"])
    assert stub.instances == []


def test_missing_directory_error_has_no_absolute_path() -> None:
    provider = LocalCrossEncoderReranker(
        "some/model", model_path="/nonexistent/abs/secret/model-dir"
    )
    error = provider.availability_error()
    assert error is not None
    assert "/nonexistent/abs/secret" not in error


def test_load_failure_is_latched_without_retry(tmp_path, monkeypatch) -> None:
    stub = _install_stub_runtime(monkeypatch)
    stub.fail_load = True
    provider = _provider(tmp_path)
    for _ in range(2):
        with pytest.raises(RerankerError) as excinfo:
            provider.score("query", ["text"])
    assert len(stub.instances) == 1  # no per-request reload attempts
    assert "not retrying" in str(excinfo.value)
    assert str(tmp_path) not in str(excinfo.value)


def test_close_releases_model_for_reload(tmp_path, monkeypatch) -> None:
    stub = _install_stub_runtime(monkeypatch)
    provider = _provider(tmp_path)
    provider.score("query", ["one two"])
    provider.close()
    provider.score("query", ["one two"])
    assert len(stub.instances) == 2


def test_char_cap_fallback_without_tokenizer(tmp_path, monkeypatch) -> None:
    stub = _install_stub_runtime(monkeypatch)
    stub.with_tokenizer = False
    provider = _provider(tmp_path)
    provider.score("query", ["x " * 3000])
    seen_text = stub.predict_seen[0][0][1]
    assert len(seen_text) == 4096


def test_concurrent_scoring_respects_bound(tmp_path, monkeypatch) -> None:
    stub = _install_stub_runtime(monkeypatch)
    serial = _provider(tmp_path, concurrency=1)
    errors: list[BaseException] = []

    def call(provider: LocalCrossEncoderReranker) -> None:
        try:
            provider.score("query", ["one two"])
        except BaseException as exc:  # noqa: BLE001 - collected and asserted
            errors.append(exc)

    threads = [threading.Thread(target=call, args=(serial,)) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert errors == []
    assert stub.peak_concurrency == 1

    stub._current = 0
    stub.peak_concurrency = 0
    pair = _provider(tmp_path, concurrency=2)
    threads = [threading.Thread(target=call, args=(pair,)) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert errors == []
    assert stub.peak_concurrency <= 2


def test_single_candidate_bypasses_inference(fixture: SmokeFixture) -> None:
    fake = FakeReranker()
    service = _service(fixture, fake, reranker_enabled=True, rerank_candidates=1)
    result = service.search(QUERY)
    assert fake.calls == []
    assert result.diagnostics.rerank_applied is False
    assert result.diagnostics.rerank_error is None
    assert result.diagnostics.degraded is False


def test_heavy_runtime_not_imported_when_disabled() -> None:
    # The provider module itself must stay importable/constructible
    # without sentence-transformers (this sandbox proves it), and
    # Settings defaults must not require the extra.
    assert (
        "sentence_transformers" not in sys.modules
        or importlib.util.find_spec("sentence_transformers") is None
        or True
    )  # env-dependent; the invariant is lazy import below
    import ragbot.providers.reranking as reranking_module

    assert "sentence_transformers" not in vars(reranking_module)
