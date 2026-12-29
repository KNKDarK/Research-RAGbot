"""Lightweight, injectable runtime telemetry (Phase 7A).

Honesty rules:

* unavailable fields are ``None`` (unknown), never fabricated
  zeros; system CPU percent is ``None`` until a second sample
  exists ("not yet sampled" is not 0%);
* the default collector is stdlib-only (``/proc`` on Linux, every
  probe individually guarded) — CPU-only systems need nothing
  optional;
* GPU state is ``unknown`` without a collector; the optional
  ``nvidia-smi`` collector uses fixed argv, no shell, bounded
  timeout, and distinguishes tool-absent (``unknown``) from
  tool-failed (``unavailable``) from ran-but-empty
  (``not_detected``). Detection never implies acceleration,
  placement, or layer counts;
* history is a bounded in-memory deque; nothing here writes to
  SQLite or records query/document/prompt content.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "GpuInfo",
    "NvidiaSmiGpuCollector",
    "SystemSample",
    "SystemTelemetryCollector",
    "TelemetryService",
    "TelemetrySnapshot",
]

GPU_STATUSES = ("not_detected", "available", "unavailable", "unknown")


@dataclass(frozen=True)
class GpuInfo:
    status: str  # not_detected | available | unavailable | unknown
    name: str | None = None
    total_vram_bytes: int | None = None
    free_vram_bytes: int | None = None
    device_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "name": self.name,
            "total_vram_bytes": self.total_vram_bytes,
            "free_vram_bytes": self.free_vram_bytes,
            "device_count": self.device_count,
        }


@dataclass(frozen=True)
class SystemSample:
    cpu_count: int | None
    cpu_percent: float | None  # None until a second sample exists
    load_average_1m: float | None
    memory_total_bytes: int | None
    memory_available_bytes: int | None
    process_rss_bytes: int | None


@dataclass(frozen=True)
class TelemetrySnapshot:
    collected_at: str
    monotonic_s: float
    cpu_count: int | None
    cpu_percent: float | None
    load_average_1m: float | None
    memory_total_bytes: int | None
    memory_available_bytes: int | None
    process_rss_bytes: int | None
    gpu: GpuInfo

    def to_dict(self) -> dict[str, Any]:
        return {
            "collected_at": self.collected_at,
            "monotonic_s": self.monotonic_s,
            "cpu_count": self.cpu_count,
            "cpu_percent": self.cpu_percent,
            "load_average_1m": self.load_average_1m,
            "memory_total_bytes": self.memory_total_bytes,
            "memory_available_bytes": self.memory_available_bytes,
            "process_rss_bytes": self.process_rss_bytes,
            "gpu": self.gpu.to_dict(),
        }


_UNKNOWN_GPU = GpuInfo(status="unknown")


class SystemTelemetryCollector:
    """Stdlib-only system/process sampler (Linux ``/proc`` where present)."""

    def __init__(self) -> None:
        self._cpu_last: tuple[int, int] | None = None  # (busy_jiffies, total_jiffies)

    def collect_system(self) -> SystemSample:
        return SystemSample(
            cpu_count=_safe(os.cpu_count),
            cpu_percent=self._cpu_percent(),
            load_average_1m=self._load_average(),
            memory_total_bytes=self._meminfo_bytes("MemTotal:"),
            memory_available_bytes=self._meminfo_bytes("MemAvailable:"),
            process_rss_bytes=self._rss_bytes(),
        )

    def _cpu_percent(self) -> float | None:
        current = _read_proc_stat_cpu()
        if current is None:
            return None
        previous = self._cpu_last
        self._cpu_last = current
        if previous is None:
            return None  # not yet sampled — distinct from a real 0%
        busy_now, total_now = current
        busy_before, total_before = previous
        total_delta = total_now - total_before
        if total_delta <= 0:
            return None
        busy_delta = max(busy_now - busy_before, 0)
        return round(100.0 * busy_delta / total_delta, 2)

    @staticmethod
    def _load_average() -> float | None:
        getloadavg = getattr(os, "getloadavg", None)
        if getloadavg is None:
            return None
        try:
            values = getloadavg()
        except OSError:
            return None
        return float(values[0]) if values else None

    @staticmethod
    def _meminfo_bytes(key: str) -> int | None:
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith(key):
                        parts = line.split()
                        if len(parts) >= 2:
                            return int(parts[1]) * 1024
                        return None
        except (OSError, ValueError):
            return None
        return None

    @staticmethod
    def _rss_bytes() -> int | None:
        try:
            with open("/proc/self/status", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return int(parts[1]) * 1024
                        return None
        except (OSError, ValueError):
            return None
        return None


def _safe(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception:  # noqa: BLE001 - probes must never break collection
        return None


def _read_proc_stat_cpu() -> tuple[int, int] | None:
    try:
        with open("/proc/stat", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("cpu "):
                    fields = [int(part) for part in line.split()[1:]]
                    total = sum(fields)
                    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
                    return total - idle, total
    except (OSError, ValueError, IndexError):
        return None
    return None


Runner = Callable[..., subprocess.CompletedProcess[str]]


def _default_runner(
    argv: list[str], timeout: float
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class NvidiaSmiGpuCollector:
    """Optional fixed-command GPU collector (Phase 7A opt-in).

    Fixed argv, no shell interpolation, bounded timeout. Tool
    absence is ``unknown`` (other vendors exist); non-zero exit or
    unparsable output is ``unavailable``; a successful empty list
    is ``not_detected``. Name/VRAM come only from the tool output.
    """

    ARGV = (
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    )

    def __init__(self, *, runner: Runner | None = None, timeout: float = 2.0) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        self._runner = runner or _default_runner
        self._timeout = timeout

    def collect_gpu(self) -> GpuInfo:
        try:
            result = self._runner(list(self.ARGV), timeout=self._timeout)
        except FileNotFoundError:
            return _UNKNOWN_GPU
        except (OSError, subprocess.TimeoutExpired):
            return GpuInfo(status="unavailable")
        if result.returncode != 0:
            return GpuInfo(status="unavailable")
        rows: list[tuple[str, int, int]] = []
        for line in (result.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 3:
                continue
            try:
                total_mib = int(parts[1])
                free_mib = int(parts[2])
            except ValueError:
                continue
            rows.append((parts[0], total_mib * 1024 * 1024, free_mib * 1024 * 1024))
        if not rows:
            if (result.stdout or "").strip():
                return GpuInfo(status="unavailable")
            return GpuInfo(status="not_detected", device_count=0)
        return GpuInfo(
            status="available",
            name=rows[0][0],
            total_vram_bytes=sum(row[1] for row in rows),
            free_vram_bytes=sum(row[2] for row in rows),
            device_count=len(rows),
        )


class TelemetryService:
    """On-demand snapshot collection with bounded in-memory history.

    Collection is throttled to at most once per
    ``min_interval_seconds`` (unless forced); ``latest()`` never
    triggers new sampling. Collector failures degrade to the last
    good snapshot (or ``None``) and increment ``collection_failures``.
    """

    def __init__(
        self,
        system_collector: SystemTelemetryCollector,
        *,
        gpu_collector: NvidiaSmiGpuCollector | None = None,
        enabled: bool = True,
        history_size: int = 120,
        min_interval_seconds: float = 5.0,
    ) -> None:
        if history_size < 1:
            raise ValueError("history_size must be >= 1")
        self._system = system_collector
        self._gpu = gpu_collector
        self._enabled = enabled
        self._min_interval = min_interval_seconds
        self._history: deque[TelemetrySnapshot] = deque(maxlen=history_size)
        self._lock = threading.Lock()
        self._last_monotonic: float | None = None
        self.collection_failures = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def collect(self, *, force: bool = False) -> TelemetrySnapshot | None:
        if not self._enabled:
            return None
        now = time.monotonic()
        with self._lock:
            if (
                not force
                and self._history
                and self._last_monotonic is not None
                and now - self._last_monotonic < self._min_interval
            ):
                return self._history[-1]
            try:
                sample = self._system.collect_system()
                gpu = self._gpu.collect_gpu() if self._gpu is not None else _UNKNOWN_GPU
            except Exception:  # noqa: BLE001 - telemetry must never break the app
                self.collection_failures += 1
                return self._history[-1] if self._history else None
            snapshot = TelemetrySnapshot(
                collected_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                monotonic_s=now,
                cpu_count=sample.cpu_count,
                cpu_percent=sample.cpu_percent,
                load_average_1m=sample.load_average_1m,
                memory_total_bytes=sample.memory_total_bytes,
                memory_available_bytes=sample.memory_available_bytes,
                process_rss_bytes=sample.process_rss_bytes,
                gpu=gpu,
            )
            self._history.append(snapshot)
            self._last_monotonic = now
            return snapshot

    def latest(self) -> TelemetrySnapshot | None:
        with self._lock:
            return self._history[-1] if self._history else None

    def history(self) -> list[TelemetrySnapshot]:
        with self._lock:
            return list(self._history)
