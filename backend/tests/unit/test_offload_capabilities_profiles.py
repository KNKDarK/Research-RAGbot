"""Embedded-runtime capability/profile tests (fakes + temp SQLite).

Verifies the honest embedded stance: GPU layers are requested at
sidecar launch (default CPU profile requests 0) and applied by
restart at the idle barrier, requested options are never reported as
observed placement, no layer count is assumed, and profile identity
stales correctly when model/runtime/context/hardware change.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ragbot.config import Settings
from ragbot.providers.llama_cpp import LlamaCppGenerationProvider
from ragbot.runtime.capabilities import LlamaCppAdapter, UnsupportedProfileError
from ragbot.runtime.profiles import (
    build_embedded_default_spec,
    hardware_fingerprint,
    is_compatible,
    profile_id_for,
)
from ragbot.runtime.supervisor import LaunchOptions, RuntimeHandle
from ragbot.storage.database import Database
from ragbot.storage.offload_profiles import (
    MAX_RUNS_PER_PROFILE,
    OffloadProfileRepository,
    bounded_reason,
)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "appdata")})


@pytest.fixture()
def database(settings: Settings) -> Database:
    db = Database(settings.resolved_database_path)
    db.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    return db


class _Lease:
    def __init__(self) -> None:
        self.handle = RuntimeHandle(
            base_url="http://127.0.0.1:9",
            api_key="test-key",
            model_id="fake-qwen:2b",
            instance_id="test-instance",
        )
        self.released = False

    def release(self) -> None:
        self.released = True


class _StubSupervisor:
    """Minimal supervisor double: records restarts, never launches."""

    def __init__(self, settings: Settings) -> None:
        self.model_id = "fake-qwen:2b"
        self.artifact_ok = True
        self.artifact_reasons: tuple[str, ...] = ()
        self._options = LaunchOptions(
            context_tokens=settings.num_ctx,
            batch_size=settings.llama_batch_size,
            micro_batch_size=settings.llama_micro_batch_size,
            mmap_enabled=settings.llama_mmap_enabled,
            requested_gpu_layers=0,
            cpu_threads=4,
        )
        self.restarts: list[LaunchOptions] = []
        self.leases: list[_Lease] = []

    @property
    def launch_options(self) -> LaunchOptions:
        return self._options

    def restart_with_options(self, options: LaunchOptions) -> None:
        self.restarts.append(options)
        self._options = options

    def begin_activity(self) -> _Lease:
        lease = _Lease()
        self.leases.append(lease)
        return lease


def _adapter(
    settings: Settings,
) -> tuple[LlamaCppAdapter, _StubSupervisor, LlamaCppGenerationProvider]:
    supervisor = _StubSupervisor(settings)
    provider = LlamaCppGenerationProvider(supervisor, settings)  # type: ignore[arg-type]
    supervisor._options = provider.desired_launch_options()
    adapter = LlamaCppAdapter(provider, supervisor, settings, runtime_version="1.0")  # type: ignore[arg-type]
    return adapter, supervisor, provider


class _FakeStreamResponse:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = payloads
        self.closed = False

    def iter_chunks(self) -> Iterator[bytes]:
        yield b'data: {"choices":[{"delta":{"content":"synthetic"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    def close(self) -> None:
        self.closed = True


# -- capability contract ---------------------------------------------------------


def test_embedded_capabilities_are_honest(settings: Settings) -> None:
    adapter, _supervisor, _provider = _adapter(settings)
    caps = adapter.capabilities()
    assert caps.provider == "embedded_llamacpp"
    assert caps.placement_management == "explicit"
    assert caps.explicit_layer_control == "supported"
    assert caps.gpu_layer_request is True
    assert caps.placement_inspection is False
    assert caps.model_reload is True
    assert caps.layer_count_metadata is False
    assert caps.model_catalog is True
    assert caps.apply_boundary == "restart"
    assert set(caps.allowlisted_options) == {
        "num_ctx",
        "num_predict",
        "temperature",
        "batch_size",
        "micro_batch_size",
        "n_gpu_layers",
        "mmap",
    }
    # Requested is never observed; no layer count is manufactured.
    assert adapter.reliable_layer_count("fake-qwen:2b") is None


def test_no_layer_options_in_per_request_payload(settings: Settings) -> None:
    payloads: list[dict[str, Any]] = []

    def opener(url: str, *, headers: Any, body: bytes, timeout: float) -> Any:
        import json

        payloads.append(json.loads(body.decode("utf-8")))
        return _FakeStreamResponse(payloads)

    supervisor = _StubSupervisor(settings)
    provider = LlamaCppGenerationProvider(
        supervisor,
        settings,
        stream_opener=opener,  # type: ignore[arg-type]
    )
    provider._tokenize = lambda handle, prompt, timeout: None  # type: ignore[method-assign]
    text = provider.generate("hello")
    assert text == "synthetic"
    payload = payloads[-1]
    assert payload["stream"] is True
    assert payload["temperature"] == settings.temperature
    assert payload["max_tokens"] == settings.num_predict
    # GPU layers are launch-time only: never in the per-request body,
    # and no external-provider layer option name appears anywhere.
    assert "n_gpu_layers" not in payload
    for forbidden in ("num_gpu", "num_thread", "main_gpu", "tensor_split"):
        assert forbidden not in payload


def test_profile_option_allowlist_enforced_by_provider(settings: Settings) -> None:
    _adapter_obj, _supervisor, provider = _adapter(settings)

    effective = provider.set_profile_options({"num_ctx": 2048})
    assert effective["num_ctx"] == 2048
    assert effective["num_predict"] == settings.num_predict
    assert provider.profile_options() == {"num_ctx": 2048}

    with pytest.raises(TypeError):
        provider.set_profile_options({"num_gpu": 5})
    with pytest.raises(TypeError):
        provider.set_profile_options({"num_ctx": True})  # bool is not numeric here
    with pytest.raises(TypeError):
        provider.set_profile_options({"num_ctx": "2048"})
    with pytest.raises(ValueError):
        provider.set_profile_options({"n_gpu_layers": -1})
    # Rejected updates leave the previous requested options untouched.
    assert provider.profile_options() == {"num_ctx": 2048}

    reset = provider.set_profile_options({})
    assert reset["num_ctx"] == settings.num_ctx
    assert provider.profile_options() == {}


def _profile_record(
    database: Database,
    settings: Settings,
    *,
    kind: str,
    options: dict[str, Any],
    profile_id: str | None = None,
    provider: str = "embedded_llamacpp",
    requested_gpu_layers: int | None = None,
) -> Any:
    repo = OffloadProfileRepository(database)
    return repo.upsert_profile(
        profile_id=profile_id or f"p-{kind}",
        provider=provider,
        model="fake-qwen:2b",
        kind=kind,
        options=options,
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict,
        total_layers=None,
        requested_gpu_layers=requested_gpu_layers,
        hardware_fingerprint="cpu=8;mem=1024;gpu_status=unknown;gpu_name=unknown;gpu_count=unknown",
        runtime_version="1.0",
    )


def test_adapter_apply_profile_kinds(settings: Settings, database: Database) -> None:
    adapter, supervisor, _provider = _adapter(settings)

    default = _profile_record(database, settings, kind="provider_default", options={})
    effective = adapter.apply_profile(default)
    assert effective["num_ctx"] == settings.num_ctx

    cpu = _profile_record(database, settings, kind="cpu_requested", options={})
    assert adapter.apply_profile(cpu)["n_gpu_layers"] == 0

    cpu_gpu = _profile_record(
        database,
        settings,
        kind="cpu_requested",
        options={"n_gpu_layers": 3},
        profile_id="p-cpu-gpu",
    )
    with pytest.raises(UnsupportedProfileError):
        adapter.apply_profile(cpu_gpu)

    explicit = _profile_record(
        database,
        settings,
        kind="explicit_gpu_layers",
        options={"n_gpu_layers": 2},
        profile_id="p-explicit",
        requested_gpu_layers=2,
    )
    effective_explicit = adapter.apply_profile(explicit)
    assert effective_explicit["n_gpu_layers"] == 2
    # Launch-affecting change restarts the owned sidecar (barrier).
    assert [o.requested_gpu_layers for o in supervisor.restarts] == [2]

    managed = _profile_record(
        database,
        settings,
        kind="provider_managed_gpu",
        options={},
        profile_id="p-managed",
    )
    with pytest.raises(UnsupportedProfileError):
        adapter.apply_profile(managed)

    sneaky = _profile_record(
        database,
        settings,
        kind="provider_default",
        options={"num_gpu": 3},
        profile_id="p-sneaky",
    )
    with pytest.raises(UnsupportedProfileError):
        adapter.apply_profile(sneaky)

    # Historical external-provider profiles are never silently mapped.
    historical = _profile_record(
        database,
        settings,
        kind="provider_default",
        options={},
        profile_id="p-historical",
        provider="ollama",
    )
    with pytest.raises(UnsupportedProfileError):
        adapter.apply_profile(historical)


# -- identity / fingerprints -------------------------------------------------------


def test_profile_id_stability_and_sensitivity(settings: Settings) -> None:
    base: dict[str, Any] = {
        "provider": "embedded_llamacpp",
        "model": "fake-qwen:2b",
        "runtime_version": "1.0",
        "kind": "cpu_requested",
        "options": {},
        "num_ctx": 4096,
        "num_predict": 768,
        "total_layers": None,
        "requested_gpu_layers": 0,
        "fingerprint": "cpu=8",
    }
    first = profile_id_for(**base)  # type: ignore[arg-type]
    assert first == profile_id_for(**base)  # type: ignore[arg-type]
    assert first.startswith("profile-")
    for change in (
        {"model": "other:2b"},
        {"runtime_version": "2.0"},
        {"num_ctx": 8192},
        {"num_predict": 512},
        {"fingerprint": "cpu=16"},
        {"kind": "explicit_gpu_layers"},
        {"options": {"num_ctx": 2048}},
        {"requested_gpu_layers": 4},
        {"total_layers": 32},
    ):
        assert profile_id_for(**{**base, **change}) != first  # type: ignore[arg-type]


def test_build_embedded_default_spec(settings: Settings) -> None:
    adapter, _supervisor, _provider = _adapter(settings)
    spec = build_embedded_default_spec(
        adapter, settings, "cpu=8;mem=1024", runtime_version="1.0"
    )
    assert spec.kind == "cpu_requested"
    assert spec.provider == "embedded_llamacpp"
    assert spec.options == {}
    assert spec.total_layers is None  # never assumed from size/name
    assert spec.requested_gpu_layers == 0
    assert spec.model == "fake-qwen:2b"
    assert spec.num_ctx == settings.num_ctx


def test_hardware_fingerprint_unknowns(settings: Settings) -> None:
    unknown = hardware_fingerprint(
        cpu_count=None,
        memory_total_bytes=None,
        gpu_status="unknown",
        gpu_name=None,
        gpu_count=None,
    )
    assert "cpu=unknown" in unknown
    assert "mem=unknown" in unknown
    known = hardware_fingerprint(
        cpu_count=8,
        memory_total_bytes=1024,
        gpu_status="available",
        gpu_name="Fake GPU",
        gpu_count=1,
    )
    assert known != unknown
    assert "gpu_name=Fake GPU" in known


def test_is_compatible_stales_on_any_identity_change(
    settings: Settings, database: Database
) -> None:
    adapter, _supervisor, _provider = _adapter(settings)
    fingerprint = "cpu=8;mem=1024"
    spec = build_embedded_default_spec(
        adapter, settings, fingerprint, runtime_version="1.0"
    )
    repo = OffloadProfileRepository(database)
    profile = repo.upsert_profile(**spec.upsert_kwargs())

    def compatible(**overrides: Any) -> bool:
        kwargs: dict[str, Any] = {
            "provider": "embedded_llamacpp",
            "model": "fake-qwen:2b",
            "runtime_version": "1.0",
            "num_ctx": settings.num_ctx,
            "num_predict": settings.num_predict,
            "fingerprint": fingerprint,
        }
        kwargs.update(overrides)
        return is_compatible(profile, **kwargs)

    assert compatible() is True
    assert compatible(model="other:2b") is False
    assert compatible(runtime_version="2.0") is False
    assert compatible(runtime_version=None) is False  # unknown != known stored
    assert compatible(num_ctx=settings.num_ctx + 1) is False
    assert compatible(num_predict=settings.num_predict + 1) is False
    assert compatible(fingerprint="cpu=16;mem=1024") is False
    assert compatible(provider="ollama") is False


# -- repository ---------------------------------------------------------------------


def test_repository_upsert_preserves_state_and_prunes_runs(
    settings: Settings, database: Database
) -> None:
    adapter, _supervisor, _provider = _adapter(settings)
    spec = build_embedded_default_spec(
        adapter, settings, "cpu=8", runtime_version="1.0"
    )
    repo = OffloadProfileRepository(database)

    created = repo.upsert_profile(**spec.upsert_kwargs())
    assert created.state == "unverified"
    repo.update_state(created.id, "verified")
    again = repo.upsert_profile(**spec.upsert_kwargs())
    assert again.state == "verified"  # re-upsert never resets verification

    for index in range(MAX_RUNS_PER_PROFILE + 3):
        repo.record_benchmark(
            profile_id=created.id,
            outcome="verified",
            failure_reason=None,
            warmup_count=1,
            measured_count=3,
            ttft_ms=float(index),
            total_ms=float(index),
            provider_load_duration_ms=None,
            provider_prompt_eval_count=None,
            provider_prompt_eval_duration_ms=None,
            provider_eval_count=None,
            provider_eval_duration_ms=None,
            provider_tokens_per_second=None,
            memory_before_bytes=None,
            memory_after_bytes=None,
            new_state="verified",
            benchmark_summary={"total_ms_median": float(index)},
        )
    runs = repo.list_runs(created.id)
    assert len(runs) == MAX_RUNS_PER_PROFILE
    # Bound reasons are truncated for storage safety.
    assert bounded_reason("x" * 500) is not None
    assert len(bounded_reason("x" * 500) or "") == 200


def test_repository_counts_only_verified_compatible(
    settings: Settings, database: Database
) -> None:
    adapter, _supervisor, _provider = _adapter(settings)
    repo = OffloadProfileRepository(database)
    spec = build_embedded_default_spec(
        adapter, settings, "cpu=8", runtime_version="1.0"
    )
    profile = repo.upsert_profile(**spec.upsert_kwargs())
    assert repo.count_verified_compatible("cpu=8") == 0
    repo.update_state(profile.id, "verified")
    assert repo.count_verified_compatible("cpu=8") == 1
    assert repo.count_verified_compatible("cpu=16") == 0
    repo.update_state(profile.id, "stale")
    assert repo.count_verified_compatible("cpu=8") == 0
