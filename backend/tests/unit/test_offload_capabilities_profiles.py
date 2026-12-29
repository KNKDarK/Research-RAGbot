"""Phase 7B capability/profile tests (fake transports + temp SQLite).

Verifies the conservative Ollama capability stance: no implicit
layer options are ever sent, requested options are never reported
as observed placement, no layer count is assumed, and profile
identity stales correctly when model/runtime/context/hardware change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ragbot.config import Settings
from ragbot.providers.ollama import OllamaClient
from ragbot.runtime.capabilities import OllamaAdapter, UnsupportedProfileError
from ragbot.runtime.profiles import (
    build_provider_default_spec,
    hardware_fingerprint,
    is_compatible,
    profile_id_for,
)
from ragbot.storage.database import Database
from ragbot.storage.offload_profiles import (
    MAX_RUNS_PER_PROFILE,
    OffloadProfileRepository,
    bounded_reason,
)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_LLM_MODEL": "fake-qwen:2b",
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


class _RecordingTransport:
    """Captures /api/generate payloads; serves one done record."""

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    def __call__(
        self, method: str, url: str, payload: Any, timeout: float
    ) -> tuple[int, dict[str, Any]]:
        self.payloads.append(payload)
        return 200, {"response": "synthetic answer", "done": True}


def _stream_transport(payloads: list[dict[str, Any]]):
    def transport(method: str, url: str, payload: Any, timeout: float):
        payloads.append(payload)
        yield b'{"response":"synthetic","done":false}\n'
        yield b'{"response":"","done":true,"eval_count":10,"eval_duration":100000000}\n'

    return transport


# -- capability contract ---------------------------------------------------------


def test_ollama_capabilities_are_conservative(settings: Settings) -> None:
    adapter = OllamaAdapter(OllamaClient(settings), settings)
    caps = adapter.capabilities()
    assert caps.provider == "ollama"
    assert caps.placement_management == "provider_managed"
    assert caps.explicit_layer_control == "unsupported"
    assert caps.gpu_layer_request is False
    assert caps.placement_inspection is False
    assert caps.model_reload is False
    assert caps.layer_count_metadata is False
    assert caps.model_catalog is True
    assert caps.apply_boundary == "request"
    assert set(caps.allowlisted_options) == {
        "num_ctx",
        "num_predict",
        "temperature",
    }
    payload = caps.to_dict()
    assert payload["explicit_layer_control"] == "unsupported"
    # No layer-count or placement claim is ever manufactured.
    assert adapter.reliable_layer_count("fake-qwen:2b") is None


def test_no_implicit_layer_options_in_requests(settings: Settings) -> None:
    transport = _RecordingTransport()
    client = OllamaClient(settings, transport=transport)  # type: ignore[arg-type]
    client.generate("hello")
    options = transport.payloads[-1]["options"]
    assert set(options) == {"temperature", "num_ctx", "num_predict"}
    for forbidden in ("num_gpu", "num_thread", "main_gpu", "tensor_split"):
        assert forbidden not in options

    streamed: list[dict[str, Any]] = []
    streaming_client = OllamaClient(
        settings,
        stream_transport=_stream_transport(streamed),  # type: ignore[arg-type]
    )
    list(streaming_client.generate_stream("hello"))
    streamed_options = streamed[-1]["options"]
    assert set(streamed_options) == {"temperature", "num_ctx", "num_predict"}


def test_profile_option_allowlist_enforced_by_client(settings: Settings) -> None:
    transport = _RecordingTransport()
    client = OllamaClient(settings, transport=transport)  # type: ignore[arg-type]

    effective = client.set_profile_options({"num_ctx": 2048})
    assert effective["num_ctx"] == 2048
    assert effective["num_predict"] == settings.num_predict
    assert client.profile_options == {"num_ctx": 2048}

    with pytest.raises(ValueError):
        client.set_profile_options({"num_gpu": 5})
    with pytest.raises(TypeError):
        client.set_profile_options({"num_ctx": True})  # bool is not numeric here
    with pytest.raises(TypeError):
        client.set_profile_options({"num_ctx": "2048"})
    # Rejected updates leave the previous requested options untouched.
    assert client.profile_options == {"num_ctx": 2048}

    client.generate("hello")
    assert transport.payloads[-1]["options"]["num_ctx"] == 2048

    reset = client.set_profile_options({})
    assert reset["num_ctx"] == settings.num_ctx
    assert client.profile_options == {}


def _profile_record(
    database: Database,
    settings: Settings,
    *,
    kind: str,
    options: dict[str, Any],
    profile_id: str | None = None,
) -> Any:
    repo = OffloadProfileRepository(database)
    return repo.upsert_profile(
        profile_id=profile_id or f"p-{kind}",
        provider="ollama",
        model="fake-qwen:2b",
        kind=kind,
        options=options,
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict,
        total_layers=None,
        requested_gpu_layers=None,
        hardware_fingerprint="cpu=8;mem=1024;gpu_status=unknown;gpu_name=unknown;gpu_count=unknown",
        runtime_version="0.0.0",
    )


def test_adapter_apply_profile_kinds(settings: Settings, database: Database) -> None:
    adapter = OllamaAdapter(OllamaClient(settings), settings)

    default = _profile_record(database, settings, kind="provider_default", options={})
    effective = adapter.apply_profile(default)
    assert effective["num_ctx"] == settings.num_ctx

    for kind in ("cpu_requested", "explicit_gpu_layers", "provider_managed_gpu"):
        profile = _profile_record(database, settings, kind=kind, options={})
        with pytest.raises(UnsupportedProfileError):
            adapter.apply_profile(profile)

    sneaky = _profile_record(
        database,
        settings,
        kind="provider_default",
        options={"num_gpu": 3},
        profile_id="p-sneaky",
    )
    with pytest.raises(UnsupportedProfileError):
        adapter.apply_profile(sneaky)


# -- identity / fingerprints -------------------------------------------------------


def test_profile_id_stability_and_sensitivity(settings: Settings) -> None:
    base: dict[str, Any] = {
        "provider": "ollama",
        "model": "fake-qwen:2b",
        "runtime_version": "1.0",
        "kind": "provider_default",
        "options": {},
        "num_ctx": 8192,
        "num_predict": 1024,
        "total_layers": None,
        "requested_gpu_layers": None,
        "fingerprint": "cpu=8",
    }
    first = profile_id_for(**base)  # type: ignore[arg-type]
    assert first == profile_id_for(**base)  # type: ignore[arg-type]
    assert first.startswith("profile-")
    for change in (
        {"model": "other:2b"},
        {"runtime_version": "2.0"},
        {"num_ctx": 4096},
        {"num_predict": 512},
        {"fingerprint": "cpu=16"},
        {"kind": "cpu_requested"},
        {"options": {"num_ctx": 2048}},
        {"total_layers": 32},
    ):
        assert profile_id_for(**{**base, **change}) != first  # type: ignore[arg-type]


def test_build_provider_default_spec(settings: Settings) -> None:
    adapter = OllamaAdapter(OllamaClient(settings), settings)
    spec = build_provider_default_spec(
        adapter, settings, "cpu=8;mem=1024", runtime_version="1.2.3"
    )
    assert spec.kind == "provider_default"
    assert spec.options == {}
    assert spec.total_layers is None  # never assumed from size/name
    assert spec.requested_gpu_layers is None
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
    adapter = OllamaAdapter(OllamaClient(settings), settings)
    fingerprint = "cpu=8;mem=1024"
    spec = build_provider_default_spec(
        adapter, settings, fingerprint, runtime_version="1.0"
    )
    repo = OffloadProfileRepository(database)
    profile = repo.upsert_profile(**spec.upsert_kwargs())

    def compatible(**overrides: Any) -> bool:
        kwargs: dict[str, Any] = {
            "provider": "ollama",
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
    assert compatible(provider="other") is False


# -- repository ---------------------------------------------------------------------


def test_repository_upsert_preserves_state_and_prunes_runs(
    settings: Settings, database: Database
) -> None:
    adapter = OllamaAdapter(OllamaClient(settings), settings)
    spec = build_provider_default_spec(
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
    adapter = OllamaAdapter(OllamaClient(settings), settings)
    repo = OffloadProfileRepository(database)
    spec = build_provider_default_spec(
        adapter, settings, "cpu=8", runtime_version="1.0"
    )
    profile = repo.upsert_profile(**spec.upsert_kwargs())
    assert repo.count_verified_compatible("cpu=8") == 0
    repo.update_state(profile.id, "verified")
    assert repo.count_verified_compatible("cpu=8") == 1
    assert repo.count_verified_compatible("cpu=16") == 0
    repo.update_state(profile.id, "stale")
    assert repo.count_verified_compatible("cpu=8") == 0
