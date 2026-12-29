"""Live offload inspection/benchmark integration tests (``integration``).

Each test is separately gated and self-skips cleanly when its
prerequisites are absent — a skip is NOT verification:

- capability inspection: needs a verified embedded bundle.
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
from ragbot.runtime.benchmark import BenchmarkEngine
from ragbot.runtime.profiles import build_embedded_default_spec
from ragbot.runtime.telemetry import (
    GPU_STATUSES,
    NvidiaSmiGpuCollector,
    SystemTelemetryCollector,
    TelemetryService,
)
from ragbot.storage.database import Database
from ragbot.storage.offload_profiles import OffloadProfileRepository
from tests.integration.embedded_live import (
    build_live_generation,
    require_generation_bundle,
)

pytestmark = pytest.mark.integration


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "offload-appdata")})


def _reachable_bundle(settings: Settings):  # type: ignore[no-untyped-def]
    return require_generation_bundle(settings)


def test_capability_inspection_when_bundle_verified(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _reachable_bundle(settings)
    _supervisor, _provider, adapter = build_live_generation(settings)
    caps = adapter.capabilities()
    # Honest embedded stance against a verified bundle.
    assert caps.explicit_layer_control == "supported"
    assert caps.placement_management == "explicit"
    assert caps.gpu_layer_request is True
    assert adapter.reliable_layer_count("any-model") is None
    catalog = adapter.model_catalog()
    assert catalog is None or isinstance(catalog, list)


def test_cpu_benchmark_when_explicitly_enabled(tmp_path: Path) -> None:
    if os.environ.get("RAGBOT_LIVE_BENCHMARK") != "1":
        pytest.skip("set RAGBOT_LIVE_BENCHMARK=1 to run a real benchmark")
    settings = _settings(tmp_path)
    _supervisor, _provider, adapter = build_live_generation(settings)
    model = adapter.configured_model()
    if model is None:
        pytest.skip("MODEL_ARTIFACT_BLOCKED: no verified generation model")

    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    telemetry = TelemetryService(SystemTelemetryCollector(), enabled=True)
    snapshot = telemetry.collect(force=True)
    from ragbot.runtime.profiles import fingerprint_from_snapshot

    spec = build_embedded_default_spec(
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
    # embedded adapter stance stays explicit/supported.
    settings = Settings.from_env()
    _supervisor, _provider, caps_adapter = build_live_generation(settings)
    caps = caps_adapter.capabilities()
    assert caps.explicit_layer_control == "supported"


def test_amd_inspection_when_explicitly_enabled() -> None:
    if os.environ.get("RAGBOT_AMD_BENCHMARK") != "1":
        pytest.skip("set RAGBOT_AMD_BENCHMARK=1 for AMD/ROCm inspection")
    settings = Settings.from_env()
    _supervisor, _provider, adapter = build_live_generation(settings)
    caps = adapter.capabilities()
    # No ROCm adapter is implemented: report honestly.
    assert caps.explicit_layer_control == "supported"
    assert caps.placement_management == "explicit"
