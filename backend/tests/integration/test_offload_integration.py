"""Live offload inspection/benchmark integration tests (``integration``).

Each test is separately gated and self-skips cleanly when its
prerequisites are absent — a skip is NOT verification:

- capability inspection: needs a reachable local Ollama server.
- CPU benchmark: additionally needs ``RAGBOT_LIVE_BENCHMARK=1`` and
  the exact configured model already installed (never pulls).
- NVIDIA inspection: needs ``RAGBOT_NVIDIA_BENCHMARK=1`` and
  ``nvidia-smi`` on PATH.
- AMD inspection: needs ``RAGBOT_AMD_BENCHMARK=1``; Phase 7B makes
  no ROCm claims — this only asserts honest unsupported reporting.

Report CPU, NVIDIA, and AMD verification separately: run with
``pytest -m integration`` and read each test's outcome individually.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.providers.ollama import OllamaClient
from ragbot.runtime.benchmark import BenchmarkEngine
from ragbot.runtime.capabilities import OllamaAdapter
from ragbot.runtime.profiles import build_provider_default_spec
from ragbot.runtime.telemetry import (
    GPU_STATUSES,
    NvidiaSmiGpuCollector,
    SystemTelemetryCollector,
    TelemetryService,
)
from ragbot.storage.database import Database
from ragbot.storage.offload_profiles import OffloadProfileRepository

pytestmark = pytest.mark.integration


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "offload-appdata")})


def _reachable_client(settings: Settings) -> OllamaClient:
    client = OllamaClient(settings, timeout=5.0)
    if not client.is_available():
        pytest.skip("local Ollama server is not reachable")
    return client


def test_capability_inspection_when_ollama_reachable(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = _reachable_client(settings)
    adapter = OllamaAdapter(client, settings, probe_client=client)
    caps = adapter.capabilities()
    # Honest Phase 7B stance against a real server.
    assert caps.explicit_layer_control == "unsupported"
    assert caps.placement_management == "provider_managed"
    assert caps.gpu_layer_request is False
    assert adapter.reliable_layer_count("any-model") is None
    catalog = adapter.model_catalog()
    assert catalog is None or isinstance(catalog, list)


def test_cpu_benchmark_when_explicitly_enabled(tmp_path: Path) -> None:
    if os.environ.get("RAGBOT_LIVE_BENCHMARK") != "1":
        pytest.skip("set RAGBOT_LIVE_BENCHMARK=1 to run a real benchmark")
    settings = _settings(tmp_path)
    client = _reachable_client(settings)
    adapter = OllamaAdapter(
        OllamaClient(settings, timeout=settings.generation_timeout_seconds),
        settings,
        probe_client=client,
    )
    model = adapter.configured_model()
    if model is None:
        pytest.skip("RAG_LLM_MODEL is not configured")
    catalog = adapter.model_catalog()
    if catalog is None or model not in catalog:
        pytest.skip(f"model {model!r} not installed locally; never pulling")

    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    telemetry = TelemetryService(SystemTelemetryCollector(), enabled=True)
    snapshot = telemetry.collect(force=True)
    from ragbot.runtime.profiles import fingerprint_from_snapshot

    spec = build_provider_default_spec(
        adapter,
        settings,
        fingerprint_from_snapshot(snapshot),
        runtime_version=adapter.runtime_version(),
    )
    repo = OffloadProfileRepository(database)
    profile = repo.upsert_profile(**spec.upsert_kwargs())
    engine = BenchmarkEngine(
        adapter, repo, settings, telemetry=telemetry, record_verification=True
    )
    result = engine.run_benchmark(profile, warmup_runs=1, measured_runs=2)
    assert result.outcome == "verified", result.failure_reason
    assert result.recorded_run is not None
    assert result.measured_samples
    assert all(s.total_ms > 0 for s in result.measured_samples)


def test_nvidia_inspection_when_explicitly_enabled() -> None:
    if os.environ.get("RAGBOT_NVIDIA_BENCHMARK") != "1":
        pytest.skip("set RAGBOT_NVIDIA_BENCHMARK=1 for NVIDIA inspection")
    if shutil.which("nvidia-smi") is None:
        pytest.skip("nvidia-smi not present on this host")
    info = NvidiaSmiGpuCollector().collect_gpu()
    assert info.status in GPU_STATUSES
    # Detection alone proves nothing about offload control; the
    # adapter stance must remain provider-managed/unsupported.
    settings = Settings.from_env()
    caps = OllamaAdapter(OllamaClient(settings), settings).capabilities()
    assert caps.explicit_layer_control == "unsupported"


def test_amd_inspection_when_explicitly_enabled() -> None:
    if os.environ.get("RAGBOT_AMD_BENCHMARK") != "1":
        pytest.skip("set RAGBOT_AMD_BENCHMARK=1 for AMD/ROCm inspection")
    settings = Settings.from_env()
    client = _reachable_client(settings)
    caps = OllamaAdapter(client, settings).capabilities()
    # Phase 7B implements no ROCm adapter: report honestly.
    assert caps.explicit_layer_control == "unsupported"
    assert caps.placement_management == "provider_managed"
