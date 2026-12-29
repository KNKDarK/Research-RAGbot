"""Phase 7A telemetry + metrics tests (fake runners/collectors only).

Covers: CPU-first sampling semantics (unknown != 0), GPU collector
failure matrix with fixed argv and no acceleration implication,
throttled/bounded TelemetryService history, and content-free bounded
metrics aggregates. No GPU tool is required or invoked for real.
"""

from __future__ import annotations

import subprocess
import threading
import time

import pytest

from ragbot.runtime.metrics import OPERATIONS, RuntimeMetrics
from ragbot.runtime.telemetry import (
    GPU_STATUSES,
    NvidiaSmiGpuCollector,
    SystemSample,
    SystemTelemetryCollector,
    TelemetryService,
)


def _completed(
    stdout: str = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["nvidia-smi"], returncode=returncode, stdout=stdout, stderr=""
    )


class _RecordingRunner:
    def __init__(self, result: object) -> None:
        self._result = result
        self.calls: list[tuple[list[str], float]] = []

    def __call__(self, argv: list[str], *, timeout: float) -> object:
        self.calls.append((list(argv), timeout))
        if isinstance(self._result, BaseException):
            raise self._result
        return self._result


# -- system collector ---------------------------------------------------------


def test_system_collector_reports_real_fields_and_unknown_cpu_first() -> None:
    collector = SystemTelemetryCollector()
    first = collector.collect_system()
    # First sample: no prior reading exists, so CPU% must be unknown
    # (None), never a fabricated 0.0.
    assert first.cpu_percent is None
    assert first.cpu_count is None or first.cpu_count >= 1
    second = collector.collect_system()
    assert second.cpu_percent is None or isinstance(second.cpu_percent, float)
    # Memory/RSS fields are ints when /proc exists; None is acceptable
    # elsewhere, but never a fabricated string.
    for value in (
        second.memory_total_bytes,
        second.memory_available_bytes,
        second.process_rss_bytes,
        second.load_average_1m,
    ):
        assert value is None or isinstance(value, (int, float))


# -- GPU collector --------------------------------------------------------------


def test_gpu_missing_tool_is_unknown_not_unavailable() -> None:
    runner = _RecordingRunner(FileNotFoundError("no nvidia-smi"))
    info = NvidiaSmiGpuCollector(runner=runner).collect_gpu()  # type: ignore[arg-type]
    assert info.status == "unknown"
    assert info.name is None
    assert info.total_vram_bytes is None
    assert info.free_vram_bytes is None


def test_gpu_nonzero_and_timeout_are_unavailable() -> None:
    nonzero = NvidiaSmiGpuCollector(
        runner=_RecordingRunner(_completed(returncode=9))  # type: ignore[arg-type]
    ).collect_gpu()
    assert nonzero.status == "unavailable"
    timeout_runner = _RecordingRunner(
        subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=2.0)
    )
    timed_out = NvidiaSmiGpuCollector(runner=timeout_runner).collect_gpu()  # type: ignore[arg-type]
    assert timed_out.status == "unavailable"


def test_gpu_empty_success_is_not_detected() -> None:
    info = NvidiaSmiGpuCollector(
        runner=_RecordingRunner(_completed(stdout=""))  # type: ignore[arg-type]
    ).collect_gpu()
    assert info.status == "not_detected"
    assert info.device_count == 0


def test_gpu_malformed_output_is_unavailable() -> None:
    info = NvidiaSmiGpuCollector(
        runner=_RecordingRunner(_completed(stdout="garbage output\n"))  # type: ignore[arg-type]
    ).collect_gpu()
    assert info.status == "unavailable"
    assert info.name is None


def test_gpu_valid_rows_sum_vram_and_use_fixed_argv() -> None:
    runner = _RecordingRunner(
        _completed(stdout="Fake GPU A, 8192, 6000\nFake GPU B, 4096, 1000\n")
    )
    collector = NvidiaSmiGpuCollector(runner=runner, timeout=1.5)  # type: ignore[arg-type]
    info = collector.collect_gpu()
    assert info.status == "available"
    assert info.name == "Fake GPU A"
    assert info.total_vram_bytes == (8192 + 4096) * 1024 * 1024
    assert info.free_vram_bytes == (6000 + 1000) * 1024 * 1024
    assert info.device_count == 2
    # Fixed argv, bounded timeout, no shell interpolation surface.
    assert runner.calls == [(list(NvidiaSmiGpuCollector.ARGV), 1.5)]
    assert NvidiaSmiGpuCollector.ARGV[0] == "nvidia-smi"
    assert all(
        " " not in part.strip() or "," in part
        for part in NvidiaSmiGpuCollector.ARGV[1:]
    )
    # Detection implies nothing about acceleration/offload placement.
    payload = info.to_dict()
    assert set(payload) == {
        "status",
        "name",
        "total_vram_bytes",
        "free_vram_bytes",
        "device_count",
    }
    assert payload["status"] in GPU_STATUSES


def test_gpu_partial_malformed_rows_are_skipped() -> None:
    runner = _RecordingRunner(
        _completed(stdout="bad,row\nGood GPU, 2048, 512\nx, notanint, 3\n")
    )
    info = NvidiaSmiGpuCollector(runner=runner).collect_gpu()  # type: ignore[arg-type]
    assert info.status == "available"
    assert info.device_count == 1
    assert info.name == "Good GPU"


# -- telemetry service ----------------------------------------------------------


class _StubSystem:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self._fail = fail

    def collect_system(self) -> SystemSample:
        self.calls += 1
        if self._fail:
            raise RuntimeError("synthetic collector failure")
        return SystemSample(
            cpu_count=8,
            cpu_percent=12.5,
            load_average_1m=0.25,
            memory_total_bytes=1024,
            memory_available_bytes=512,
            process_rss_bytes=128,
        )


def test_telemetry_service_throttles_and_latest_never_samples() -> None:
    stub = _StubSystem()
    service = TelemetryService(
        stub,
        enabled=True,
        history_size=10,
        min_interval_seconds=60.0,  # type: ignore[arg-type]
    )
    assert service.latest() is None
    assert stub.calls == 0  # latest() must not sample
    first = service.collect()
    assert first is not None
    assert first.cpu_percent == 12.5
    assert first.gpu.status == "unknown"  # no GPU collector configured
    second = service.collect()
    assert second is first  # throttled: same snapshot, no resample
    assert stub.calls == 1
    forced = service.collect(force=True)
    assert forced is not None and forced is not first
    assert stub.calls == 2
    assert service.latest() is forced


def test_telemetry_service_disabled_collects_nothing() -> None:
    stub = _StubSystem()
    service = TelemetryService(stub, enabled=False)  # type: ignore[arg-type]
    assert service.collect() is None
    assert service.collect(force=True) is None
    assert service.latest() is None
    assert stub.calls == 0


def test_telemetry_service_bounded_history_and_failure_degradation() -> None:
    stub = _StubSystem()
    service = TelemetryService(
        stub,
        enabled=True,
        history_size=3,
        min_interval_seconds=0.0,  # type: ignore[arg-type]
    )
    for _ in range(5):
        assert service.collect(force=True) is not None
    assert len(service._history) == 3  # bounded deque

    failing = _StubSystem(fail=True)
    degraded = TelemetryService(failing, enabled=True)  # type: ignore[arg-type]
    assert degraded.collect() is None
    assert degraded.collection_failures == 1
    assert degraded.latest() is None  # never raises, never fabricates


def test_telemetry_snapshot_dict_shape() -> None:
    service = TelemetryService(_StubSystem(), enabled=True)  # type: ignore[arg-type]
    snapshot = service.collect(force=True)
    assert snapshot is not None
    payload = snapshot.to_dict()
    assert payload["cpu_count"] == 8
    assert payload["cpu_percent"] == 12.5
    assert payload["gpu"]["status"] in GPU_STATUSES
    assert isinstance(payload["collected_at"], str)
    assert isinstance(payload["monotonic_s"], float)


# -- metrics --------------------------------------------------------------------


def test_metrics_aggregate_timing_outcomes_and_deferrals() -> None:
    metrics = RuntimeMetrics()
    metrics.record_timing(
        "generation_total", 120.0, fragments=5, provider_eval_count=42
    )
    metrics.record_timing("generation_total", 80.0, fragments=3)
    metrics.record_timing("generation_ttft", 15.0)
    metrics.record_timing("not_an_operation", 1.0)  # ignored: fixed op set
    metrics.record_timing("generation_total", -1.0)  # ignored: negative
    metrics.record_outcome("completed")
    metrics.record_outcome("cancelled")
    metrics.record_outcome("bogus")  # ignored: fixed outcome keys
    metrics.record_deferral(1.25)
    metrics.record_coordination_failure()
    metrics.record_reranker_fallback()

    snapshot = metrics.snapshot()
    generation = snapshot["operations"]["generation_total"]
    assert generation["count"] == 2
    assert generation["total_ms"] == 200.0
    assert generation["avg_ms"] == 100.0
    assert generation["max_ms"] == 120.0
    assert generation["fragments_total_estimate"] == 8
    assert generation["last_fragments_estimate"] == 3
    assert generation["provider_eval_count_total"] == 42
    assert set(snapshot["operations"]) <= OPERATIONS
    assert snapshot["generation_outcomes"] == {
        "completed": 1,
        "cancelled": 1,
        "failed": 0,
        "interrupted": 0,
    }
    assert snapshot["background_embedding"] == {
        "deferral_episodes": 1,
        "deferred_total_seconds": 1.25,
    }
    assert snapshot["coordination_failures"] == 1
    assert snapshot["reranker_fallbacks"] == 1


def test_metrics_snapshot_contains_no_free_text() -> None:
    metrics = RuntimeMetrics()
    metrics.record_timing("retrieval_total", 5.0)
    metrics.record_outcome("failed")
    snapshot = metrics.snapshot()

    def leaves(node: object) -> list[object]:
        if isinstance(node, dict):
            out: list[object] = []
            for value in node.values():
                out.extend(leaves(value))
            return out
        if isinstance(node, list):
            out = []
            for value in node:
                out.extend(leaves(value))
            return out
        return [node]

    for leaf in leaves(snapshot):
        # Keys carry the labels; values are numbers/bools/None only.
        assert leaf is None or isinstance(leaf, (int, float, bool)), leaf


def test_metrics_recent_samples_are_bounded() -> None:
    metrics = RuntimeMetrics()
    for index in range(200):
        metrics.record_timing("embedding_batch", float(index))
    operation = metrics.snapshot()["operations"]["embedding_batch"]
    assert operation["count"] == 200
    assert len(operation["recent_ms"]) == 50


def test_metrics_threadsafe_recording() -> None:
    metrics = RuntimeMetrics()

    def record() -> None:
        for _ in range(250):
            metrics.record_timing("retrieval_dense", 1.0)
            metrics.record_outcome("completed")

    threads = [threading.Thread(target=record) for _ in range(4)]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert time.monotonic() - started < 10
    snapshot = metrics.snapshot()
    assert snapshot["operations"]["retrieval_dense"]["count"] == 1000
    assert snapshot["generation_outcomes"]["completed"] == 1000


@pytest.mark.parametrize("operation", sorted(OPERATIONS))
def test_metrics_accepts_every_declared_operation(operation: str) -> None:
    metrics = RuntimeMetrics()
    metrics.record_timing(operation, 1.0)
    assert metrics.snapshot()["operations"][operation]["count"] == 1
