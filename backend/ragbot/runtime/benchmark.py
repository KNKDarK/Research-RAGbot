"""Explicit opt-in offload benchmark engine (Phase 7B).

Runs a fixed synthetic workload through a provider adapter and
classifies the outcome honestly:

- ``verified`` — real execution completed successfully with a
  compatible fingerprint (does NOT imply faster).
- ``not_beneficial`` — executed, but improvement over the active
  verified baseline is below ``offload_min_improvement``.
- ``rejected`` — execution failed / unsupported / timed out /
  invalid output (incl. OOM-like provider failures).
- ``stale`` — decided by callers via fingerprint compatibility;
  the engine itself never runs an incompatible profile.

Honesty rules: tokens/second is computed ONLY from provider-
supplied eval count/duration; streamed fragment rates are labelled
estimates and never qualify throughput verification. Missing
provider metadata stays ``None`` (unknown).

Verification guard: the engine will only record verification when
constructed with ``record_verification=True`` *and* a production
adapter. Fake-provider mechanics runs never write verified claims.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ragbot.config import Settings
from ragbot.providers.llama_cpp import LlamaCppError
from ragbot.runtime.capabilities import (
    InferenceProviderAdapter,
    UnsupportedProfileError,
)
from ragbot.runtime.telemetry import TelemetryService
from ragbot.storage.offload_profiles import OffloadProfileRepository, bounded_reason
from ragbot.storage.records import OffloadBenchmarkRunRecord, OffloadProfileRecord

__all__ = [
    "FIXED_BENCHMARK_PROMPT",
    "BenchmarkEngine",
    "BenchmarkResult",
    "BenchmarkSample",
    "classify_benchmark",
]

logger = logging.getLogger("ragbot.runtime.benchmark")

#: Fixed synthetic workload. Never user content; identical for every
#: profile/run so comparisons are apples-to-apples.
FIXED_BENCHMARK_PROMPT = (
    "Write a short paragraph about the water cycle. Use four sentences."
)

_OOM_HINTS = ("out of memory", "cuda", "oom", "memory allocation", "hip")


@dataclass(frozen=True)
class BenchmarkSample:
    """One drained generation (warmup or measured)."""

    ttft_ms: float | None
    total_ms: float
    fragments: int
    provider_load_duration_ms: float | None
    provider_prompt_eval_count: int | None
    provider_prompt_eval_duration_ms: float | None
    provider_eval_count: int | None
    provider_eval_duration_ms: float | None
    provider_tokens_per_second: float | None


@dataclass(frozen=True)
class BenchmarkResult:
    outcome: str  # verified | not_beneficial | rejected
    failure_reason: str | None
    warmup_samples: tuple[BenchmarkSample, ...]
    measured_samples: tuple[BenchmarkSample, ...]
    summary: dict[str, Any]
    recorded_run: OffloadBenchmarkRunRecord | None


def _ns_to_ms(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) / 1_000_000.0


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def classify_benchmark(
    *,
    execution_ok: bool,
    candidate_total_ms: float | None,
    baseline_total_ms: float | None,
    baseline_profile_id: str | None,
    candidate_profile_id: str,
    min_improvement: float,
) -> str:
    """Pure outcome classification (see module docstring)."""
    if not execution_ok or candidate_total_ms is None:
        return "rejected"
    if (
        baseline_total_ms is not None
        and baseline_profile_id is not None
        and baseline_profile_id != candidate_profile_id
        and baseline_total_ms > 0
    ):
        improvement = (baseline_total_ms - candidate_total_ms) / baseline_total_ms
        if improvement < min_improvement:
            return "not_beneficial"
    return "verified"


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _median_int(values: list[int]) -> int | None:
    result = _median([float(v) for v in values])
    return round(result) if result is not None else None


class BenchmarkEngine:
    """Runs fixed-workload benchmarks through an adapter."""

    def __init__(
        self,
        adapter: InferenceProviderAdapter,
        profiles: OffloadProfileRepository,
        settings: Settings,
        *,
        telemetry: TelemetryService | None = None,
        record_verification: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if record_verification and not adapter.production:
            raise ValueError(
                "non-production adapters cannot record verification claims"
            )
        self._adapter = adapter
        self._profiles = profiles
        self._settings = settings
        self._telemetry = telemetry
        self._record_verification = record_verification
        self._clock = clock

    # -- workload ---------------------------------------------------------------

    def _run_once(self) -> BenchmarkSample:
        """Drain one fixed-prompt generation, timing honestly."""
        started = self._clock()
        first_token_at: float | None = None
        fragments = 0
        text_parts = 0
        info: dict[str, Any] = {}
        saw_done = False
        for chunk in self._adapter.generate_stream(FIXED_BENCHMARK_PROMPT):
            if chunk.text:
                if first_token_at is None:
                    first_token_at = self._clock()
                fragments += 1
                text_parts += len(chunk.text)
            if chunk.done:
                saw_done = True
                info = dict(chunk.info)
                break
        total_ms = (self._clock() - started) * 1000.0
        if not saw_done:
            raise LlamaCppError("benchmark stream ended before completion")
        if text_parts == 0:
            raise LlamaCppError("benchmark produced empty output")
        eval_count = _as_int(info.get("eval_count")) or _as_int(
            info.get("completion_tokens")
        )
        eval_duration_ms = _ns_to_ms(info.get("eval_duration"))
        tokens_per_second: float | None = None
        if eval_count is not None and eval_duration_ms:
            tokens_per_second = eval_count / (eval_duration_ms / 1000.0)
        return BenchmarkSample(
            ttft_ms=((first_token_at - started) * 1000.0 if first_token_at else None),
            total_ms=total_ms,
            fragments=fragments,
            provider_load_duration_ms=_ns_to_ms(info.get("load_duration")),
            provider_prompt_eval_count=(
                _as_int(info.get("prompt_eval_count"))
                or _as_int(info.get("prompt_tokens"))
            ),
            provider_prompt_eval_duration_ms=_ns_to_ms(
                info.get("prompt_eval_duration")
            ),
            provider_eval_count=eval_count,
            provider_eval_duration_ms=eval_duration_ms,
            provider_tokens_per_second=tokens_per_second,
        )

    def _memory_snapshot(self) -> int | None:
        if self._telemetry is None or not self._telemetry.enabled:
            return None
        try:
            snapshot = self._telemetry.collect(force=True)
        except Exception:  # noqa: BLE001 - telemetry must never break benchmarking
            return None
        return snapshot.memory_available_bytes if snapshot else None

    # -- top level ----------------------------------------------------------------

    def run_benchmark(
        self,
        profile: OffloadProfileRecord,
        *,
        warmup_runs: int = 1,
        measured_runs: int = 3,
        baseline_total_ms: float | None = None,
        baseline_profile_id: str | None = None,
    ) -> BenchmarkResult:
        """Execute warmup + measured runs and classify/record."""
        if not 0 <= warmup_runs <= 3:
            raise ValueError("warmup_runs must be between 0 and 3")
        if not 1 <= measured_runs <= 10:
            raise ValueError("measured_runs must be between 1 and 10")

        memory_before = self._memory_snapshot()
        warmup_samples: list[BenchmarkSample] = []
        measured_samples: list[BenchmarkSample] = []
        failure_reason: str | None = None
        try:
            # Applying is the caller's profile options on THIS process's
            # adapter client only; it never activates the profile in
            # any long-running API process.
            self._adapter.apply_profile(profile)
            for _ in range(warmup_runs):
                warmup_samples.append(self._run_once())
            for _ in range(measured_runs):
                measured_samples.append(self._run_once())
        except UnsupportedProfileError as exc:
            failure_reason = f"unsupported_profile: {exc}"
        except LlamaCppError as exc:
            failure_reason = self._classify_provider_error(exc)
        except Exception as exc:  # noqa: BLE001 - bounded, never raw dumps
            failure_reason = f"benchmark_error: {type(exc).__name__}: {exc}"
        memory_after = self._memory_snapshot()

        execution_ok = failure_reason is None and bool(measured_samples)
        totals = [s.total_ms for s in measured_samples]
        candidate_total = _median(totals)
        outcome = classify_benchmark(
            execution_ok=execution_ok,
            candidate_total_ms=candidate_total,
            baseline_total_ms=baseline_total_ms,
            baseline_profile_id=baseline_profile_id,
            candidate_profile_id=profile.id,
            min_improvement=self._settings.offload_min_improvement,
        )
        if not execution_ok and failure_reason is None:
            failure_reason = "benchmark produced no measured samples"

        summary: dict[str, Any] = {
            "warmup_runs": len(warmup_samples),
            "measured_runs": len(measured_samples),
            "ttft_ms_median": _median(
                [s.ttft_ms for s in measured_samples if s.ttft_ms is not None]
            ),
            "total_ms_median": candidate_total,
            "provider_tokens_per_second_median": _median(
                [
                    s.provider_tokens_per_second
                    for s in measured_samples
                    if s.provider_tokens_per_second is not None
                ]
            ),
        }

        recorded: OffloadBenchmarkRunRecord | None = None
        if self._record_verification:
            recorded = self._profiles.record_benchmark(
                profile_id=profile.id,
                outcome=outcome,
                failure_reason=bounded_reason(failure_reason),
                warmup_count=len(warmup_samples),
                measured_count=len(measured_samples),
                ttft_ms=summary["ttft_ms_median"],
                total_ms=candidate_total,
                provider_load_duration_ms=_median(
                    [
                        s.provider_load_duration_ms
                        for s in measured_samples
                        if s.provider_load_duration_ms is not None
                    ]
                ),
                provider_prompt_eval_count=_median_int(
                    [
                        s.provider_prompt_eval_count
                        for s in measured_samples
                        if s.provider_prompt_eval_count is not None
                    ]
                ),
                provider_prompt_eval_duration_ms=_median(
                    [
                        s.provider_prompt_eval_duration_ms
                        for s in measured_samples
                        if s.provider_prompt_eval_duration_ms is not None
                    ]
                ),
                provider_eval_count=_median_int(
                    [
                        s.provider_eval_count
                        for s in measured_samples
                        if s.provider_eval_count is not None
                    ]
                ),
                provider_eval_duration_ms=_median(
                    [
                        s.provider_eval_duration_ms
                        for s in measured_samples
                        if s.provider_eval_duration_ms is not None
                    ]
                ),
                provider_tokens_per_second=summary["provider_tokens_per_second_median"],
                memory_before_bytes=memory_before,
                memory_after_bytes=memory_after,
                new_state=outcome,
                benchmark_summary=summary,
            )
        return BenchmarkResult(
            outcome=outcome,
            failure_reason=bounded_reason(failure_reason),
            warmup_samples=tuple(warmup_samples),
            measured_samples=tuple(measured_samples),
            summary=summary,
            recorded_run=recorded,
        )

    @staticmethod
    def _classify_provider_error(exc: LlamaCppError) -> str:
        message = bounded_reason(str(exc)) or "provider error"
        lowered = message.lower()
        if any(hint in lowered for hint in _OOM_HINTS):
            return f"oom_like_failure: {message}"
        return f"provider_error: {message}"
