"""Phase 7B benchmark engine + CLI tests (fake adapter, temp DBs).

Covers: explicit opt-in, no pulls, read-only commands doing no
inference, fixed synthetic workload, warmup/measured accounting,
honest provider-metadata extraction (missing stays unknown),
bounded errors, previous-profile preservation on failure, idle
coordination, and the structural guard that non-production fakes
can never mint verified claims.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ragbot import offload_admin
from ragbot.config import Settings
from ragbot.providers.base import GenerationChunk
from ragbot.providers.llama_cpp import LlamaCppError
from ragbot.runtime.benchmark import (
    FIXED_BENCHMARK_PROMPT,
    BenchmarkEngine,
    classify_benchmark,
)
from ragbot.runtime.capabilities import ProviderCapabilities
from ragbot.storage.catalog import SettingsRepository
from ragbot.storage.database import Database
from ragbot.storage.offload_profiles import OffloadProfileRepository
from ragbot.storage.runtime_leases import RuntimeLeaseRepository

INFO_NS = {
    "load_duration": 5_000_000,
    "prompt_eval_count": 20,
    "prompt_eval_duration": 10_000_000,
    "eval_count": 30,
    "eval_duration": 60_000_000,
}


class FakeAdapter:
    """Scriptable InferenceProviderAdapter double (mechanics only)."""

    provider_id = "fake"

    def __init__(
        self,
        *,
        production: bool = False,
        model: str = "fake-model:1b",
        catalog: list[str] | None = None,
        version: str | None = "v1",
        texts: tuple[str, ...] = ("alpha ", "beta gamma"),
        info: dict[str, Any] | None = None,
        fail_on_call: int | None = None,
        fail_exc: BaseException | None = None,
        fail_apply: bool = False,
        fail_apply_once_for: str | None = None,
        apply_block: threading.Event | None = None,
    ) -> None:
        self.production = production
        self._model = model
        self._catalog = catalog
        self._version = version
        self._texts = texts
        self._info = INFO_NS if info is None else info
        self._fail_on_call = fail_on_call
        self._fail_exc = fail_exc or LlamaCppError("provider exploded")
        self.fail_apply = fail_apply
        self.fail_apply_once_for = fail_apply_once_for
        self._apply_block = apply_block
        self.generate_calls = 0
        self.prompts: list[str] = []
        self.applied: list[str] = []
        self.resets = 0

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=self.provider_id,
            placement_management="explicit",
            explicit_generation_options=True,
            gpu_layer_request=True,
            explicit_layer_control="supported",
            placement_inspection=True,
            apply_boundary="request",
            model_reload=False,
            model_catalog=True,
            layer_count_metadata=False,
            allowlisted_options=("num_ctx",),
            detail="fake test adapter",
        )

    def configured_model(self) -> str | None:
        return self._model

    def model_catalog(self) -> list[str] | None:
        return self._catalog

    def runtime_version(self) -> str | None:
        return self._version

    def reliable_layer_count(self, model: str) -> int | None:
        return None

    def apply_profile(self, profile: Any) -> dict[str, Any]:
        if self._apply_block is not None:
            self._apply_block.wait(timeout=10)
        if (
            self.fail_apply_once_for is not None
            and profile.id == self.fail_apply_once_for
        ):
            self.fail_apply_once_for = None
            raise RuntimeError("apply boom (once)")
        if self.fail_apply:
            raise RuntimeError("apply boom")
        self.applied.append(profile.id)
        return {"num_ctx": profile.num_ctx}

    def reset_profile_options(self) -> dict[str, Any]:
        self.resets += 1
        return {}

    def generate_stream(self, prompt: str) -> Iterator[GenerationChunk]:
        self.generate_calls += 1
        self.prompts.append(prompt)
        if self._fail_on_call is not None and self.generate_calls == self._fail_on_call:
            raise self._fail_exc
        for text in self._texts:
            yield GenerationChunk(text=text)
        yield GenerationChunk(text="", done=True, info=dict(self._info))


def _clock() -> Any:
    counter = itertools.count(0.0, 0.05)
    return lambda: next(counter)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_LLM_MODEL": "fake-model:1b",
            "RAG_PROFILE_TRANSITION_WAIT_SECONDS": "0.3",
            "RAG_BACKGROUND_POLL_INTERVAL_SECONDS": "0.01",
        }
    )


@pytest.fixture()
def database(settings: Settings) -> Database:
    db = Database(settings.resolved_database_path)
    db.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    return db


def _repo(database: Database) -> OffloadProfileRepository:
    return OffloadProfileRepository(database)


def _seed_profile(
    repo: OffloadProfileRepository, settings: Settings, fp: str = "cpu=8"
) -> Any:
    return repo.upsert_profile(
        profile_id="profile-seed",
        provider="fake",
        model="fake-model:1b",
        kind="provider_default",
        options={},
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict,
        total_layers=None,
        requested_gpu_layers=None,
        hardware_fingerprint=fp,
        runtime_version="v1",
    )


# -- classification (pure) ---------------------------------------------------------


def test_classify_benchmark_matrix() -> None:
    def classify(**kw: Any) -> str:
        base: dict[str, Any] = {
            "execution_ok": True,
            "candidate_total_ms": 100.0,
            "baseline_total_ms": None,
            "baseline_profile_id": None,
            "candidate_profile_id": "p1",
            "min_improvement": 0.15,
        }
        base.update(kw)
        return classify_benchmark(**base)

    assert classify() == "verified"
    assert classify(execution_ok=False) == "rejected"
    assert classify(candidate_total_ms=None) == "rejected"
    # Candidate slower than baseline -> not beneficial.
    assert (
        classify(baseline_total_ms=90.0, baseline_profile_id="other")
        == "not_beneficial"
    )
    # Faster but below the configured 15% requirement -> not beneficial.
    assert (
        classify(baseline_total_ms=110.0, baseline_profile_id="other")
        == "not_beneficial"
    )
    # Faster by more than the requirement -> verified.
    assert classify(baseline_total_ms=200.0, baseline_profile_id="other") == "verified"
    # Re-benchmarking the baseline profile itself is never penalised.
    assert classify(baseline_total_ms=90.0, baseline_profile_id="p1") == "verified"


# -- engine mechanics ---------------------------------------------------------------


def test_engine_mechanics_never_mints_verified_claims(
    settings: Settings, database: Database
) -> None:
    repo = _repo(database)
    profile = _seed_profile(repo, settings)
    adapter = FakeAdapter(production=False)
    engine = BenchmarkEngine(adapter, repo, settings, clock=_clock())
    result = engine.run_benchmark(profile, warmup_runs=1, measured_runs=3)

    assert result.outcome == "verified"  # classification only...
    assert result.recorded_run is None  # ...not recorded as a claim
    assert repo.get_profile(profile.id).state == "unverified"  # type: ignore[union-attr]
    assert repo.list_runs(profile.id) == []
    assert len(result.warmup_samples) == 1
    assert len(result.measured_samples) == 3
    assert adapter.prompts == [FIXED_BENCHMARK_PROMPT] * 4
    sample = result.measured_samples[0]
    assert sample.ttft_ms == pytest.approx(50.0)
    assert sample.total_ms == pytest.approx(100.0)
    assert sample.provider_load_duration_ms == pytest.approx(5.0)
    assert sample.provider_prompt_eval_count == 20
    assert sample.provider_eval_count == 30
    assert sample.provider_tokens_per_second == pytest.approx(500.0)


def test_engine_rejects_verification_from_nonproduction_adapter(
    settings: Settings, database: Database
) -> None:
    with pytest.raises(ValueError):
        BenchmarkEngine(
            FakeAdapter(production=False),
            _repo(database),
            settings,
            record_verification=True,
        )


def test_engine_missing_metadata_stays_unknown(
    settings: Settings, database: Database
) -> None:
    repo = _repo(database)
    profile = _seed_profile(repo, settings)
    adapter = FakeAdapter(production=False, info={})
    engine = BenchmarkEngine(adapter, repo, settings, clock=_clock())
    result = engine.run_benchmark(profile, warmup_runs=0, measured_runs=1)
    sample = result.measured_samples[0]
    assert sample.provider_tokens_per_second is None
    assert sample.provider_eval_count is None
    assert sample.provider_load_duration_ms is None
    assert result.summary["provider_tokens_per_second_median"] is None


def test_engine_failure_bounded_and_preserves_state(
    settings: Settings, database: Database
) -> None:
    repo = _repo(database)
    profile = _seed_profile(repo, settings)
    repo.update_state(profile.id, "verified")  # a previously working profile
    adapter = FakeAdapter(
        production=True, fail_on_call=2, fail_exc=LlamaCppError("CUDA out of memory")
    )
    engine = BenchmarkEngine(
        adapter, repo, settings, record_verification=True, clock=_clock()
    )
    result = engine.run_benchmark(profile, warmup_runs=1, measured_runs=2)
    assert result.outcome == "rejected"
    assert result.failure_reason is not None
    assert result.failure_reason.startswith("oom_like_failure:")
    assert len(result.failure_reason) <= 200
    stored = repo.get_profile(profile.id)
    assert stored is not None and stored.state == "rejected"
    assert result.recorded_run is not None


def test_engine_empty_output_is_rejected(
    settings: Settings, database: Database
) -> None:
    repo = _repo(database)
    profile = _seed_profile(repo, settings)
    adapter = FakeAdapter(production=False, texts=())
    engine = BenchmarkEngine(adapter, repo, settings, clock=_clock())
    result = engine.run_benchmark(profile, warmup_runs=0, measured_runs=1)
    assert result.outcome == "rejected"
    assert "empty" in (result.failure_reason or "")


# -- CLI ----------------------------------------------------------------------------


def _cli(settings: Settings, adapter: FakeAdapter, *argv: str) -> int:
    return offload_admin.main(list(argv), adapter=adapter, settings=settings)


def test_cli_readonly_commands_do_no_inference(
    settings: Settings, database: Database, capsys: pytest.CaptureFixture[str]
) -> None:
    adapter = FakeAdapter(catalog=["fake-model:1b"])
    assert _cli(settings, adapter, "capabilities") == 0
    assert adapter.generate_calls == 0
    assert "explicit_layer_control" in capsys.readouterr().out

    assert _cli(settings, adapter, "profiles") == 0
    assert adapter.generate_calls == 0
    assert '"profiles": []' in capsys.readouterr().out

    assert _cli(settings, adapter, "status") == 0
    assert adapter.generate_calls == 0


def test_cli_benchmark_requires_explicit_opt_in(
    settings: Settings, database: Database
) -> None:
    adapter = FakeAdapter(catalog=["fake-model:1b"])
    code = _cli(settings, adapter, "benchmark", "--profile", "default")
    assert code == 2
    assert adapter.generate_calls == 0
    assert _repo(database).list_profiles() == []


def test_cli_benchmark_refuses_missing_model_without_pulling(
    settings: Settings, database: Database
) -> None:
    adapter = FakeAdapter(catalog=["some-other-model:2b"])
    code = _cli(
        settings,
        adapter,
        "benchmark",
        "--profile",
        "default",
        "--allow-model-inference",
    )
    assert code == 1
    assert adapter.generate_calls == 0


def test_cli_benchmark_happy_path_verifies_but_does_not_activate(
    settings: Settings, database: Database, capsys: pytest.CaptureFixture[str]
) -> None:
    adapter = FakeAdapter(production=True, catalog=["fake-model:1b"])
    code = _cli(
        settings,
        adapter,
        "benchmark",
        "--profile",
        "default",
        "--allow-model-inference",
        "--runs",
        "2",
        "--warmup",
        "1",
    )
    assert code == 0
    out = capsys.readouterr().out
    assert '"activated": false' in out
    repo = _repo(database)
    profiles = repo.list_profiles()
    assert len(profiles) == 1
    profile = profiles[0]
    assert profile.state == "verified"
    runs = repo.list_runs(profile.id)
    assert len(runs) == 1
    assert runs[0].outcome == "verified"
    assert runs[0].warmup_count == 1
    assert runs[0].measured_count == 2
    # Benchmarking never implicitly activates.
    assert SettingsRepository(database).get("offload.active_profile_id") is None


def test_cli_benchmark_not_beneficial_against_faster_baseline(
    settings: Settings, database: Database
) -> None:
    repo = _repo(database)
    baseline = _seed_profile(repo, settings)
    repo.update_state(baseline.id, "verified")
    with database.connection() as conn:
        import json as _json

        conn.execute(
            "UPDATE offload_profiles SET benchmark_summary_json = ? WHERE id = ?",
            (_json.dumps({"total_ms_median": 0.001}), baseline.id),
        )
    SettingsRepository(database).set("offload.active_profile_id", baseline.id)

    adapter = FakeAdapter(production=True, catalog=["fake-model:1b"])
    code = _cli(
        settings,
        adapter,
        "benchmark",
        "--profile",
        "default",
        "--allow-model-inference",
    )
    assert code == 0
    candidate = next(p for p in repo.list_profiles() if p.id != baseline.id)
    assert candidate.state == "not_beneficial"
    # Previous active profile preserved.
    assert SettingsRepository(database).get("offload.active_profile_id") == baseline.id


def test_cli_benchmark_aborts_while_generation_active(
    settings: Settings, database: Database
) -> None:
    lease_repo = RuntimeLeaseRepository(database)
    lease_repo.acquire(
        lease_id="fg-1", request_id="chat:req", owner="api:req", ttl_seconds=60
    )
    adapter = FakeAdapter(production=True, catalog=["fake-model:1b"])
    code = _cli(
        settings,
        adapter,
        "benchmark",
        "--profile",
        "default",
        "--allow-model-inference",
    )
    assert code == 1
    assert adapter.generate_calls == 0


def test_cli_benchmark_stale_profile_refused(
    settings: Settings, database: Database
) -> None:
    repo = _repo(database)
    stale = _seed_profile(repo, settings, fp="cpu=999999;mem=1")
    adapter = FakeAdapter(production=True, catalog=["fake-model:1b"])
    code = _cli(
        settings,
        adapter,
        "benchmark",
        "--profile",
        stale.id,
        "--allow-model-inference",
    )
    assert code == 1
    assert adapter.generate_calls == 0
    assert repo.get_profile(stale.id).state == "stale"  # type: ignore[union-attr]


def test_cli_activate_gating(settings: Settings, database: Database) -> None:
    repo = _repo(database)
    profile = _seed_profile(repo, settings)
    adapter = FakeAdapter()

    # Unverified without override -> rejected.
    assert _cli(settings, adapter, "activate", "--profile", profile.id) == 1
    # With explicit experimental override -> intent recorded as experimental.
    assert (
        _cli(settings, adapter, "activate", "--profile", profile.id, "--experimental")
        == 0
    )
    kv = SettingsRepository(database)
    assert kv.get("offload.desired_profile_id") == profile.id
    assert kv.get("offload.desired_profile_experimental") is True

    # Verified profiles activate normally.
    repo.update_state(profile.id, "verified")
    assert _cli(settings, adapter, "activate", "--profile", profile.id) == 0
    assert kv.get("offload.desired_profile_experimental") is False

    # Stale profiles are refused outright.
    repo.update_state(profile.id, "stale")
    assert (
        _cli(settings, adapter, "activate", "--profile", profile.id, "--experimental")
        == 1
    )
    # Unknown profile.
    assert _cli(settings, adapter, "activate", "--profile", "nope") == 1
    assert adapter.generate_calls == 0
