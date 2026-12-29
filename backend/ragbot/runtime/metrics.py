"""Bounded in-memory inference/pipeline metrics (Phase 7A).

Design constraints:

* numbers and enum-like labels only — the recording API has no
  text parameters, so query/prompt/document content cannot leak
  into metrics by construction;
* every aggregate is capped: fixed operation set, bounded recent
  sample deques, fixed outcome keys;
* token/fragment counts are recorded only when measured/provided:
  streamed-fragment counts are labelled estimates in snapshots,
  provider ``eval_count`` is accumulated only when the provider
  actually supplied it — never fabricated.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

__all__ = ["OPERATIONS", "RuntimeMetrics"]

OPERATIONS = frozenset(
    {
        "retrieval_total",
        "retrieval_dense",
        "retrieval_lexical",
        "reranker",
        "evidence_collection",
        "notes_extraction",
        "synthesis",
        "generation_ttft",
        "generation_total",
        "embedding_batch",
    }
)

_OUTCOMES = ("completed", "cancelled", "failed", "interrupted")
_RECENT_LIMIT = 50


@dataclass
class _OperationAggregate:
    count: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    last_ms: float = 0.0
    recent_ms: deque[float] = field(default_factory=lambda: deque(maxlen=_RECENT_LIMIT))
    fragments_total: int = 0
    last_fragments: int | None = None
    provider_eval_total: int = 0
    last_provider_eval: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "total_ms": round(self.total_ms, 3),
            "avg_ms": round(self.total_ms / self.count, 3) if self.count else None,
            "max_ms": round(self.max_ms, 3),
            "last_ms": round(self.last_ms, 3),
            "recent_ms": [round(value, 3) for value in self.recent_ms],
            "fragments_total_estimate": self.fragments_total,
            "last_fragments_estimate": self.last_fragments,
            "provider_eval_count_total": self.provider_eval_total,
            "last_provider_eval_count": self.last_provider_eval,
        }


class RuntimeMetrics:
    """Thread-safe bounded metrics registry (process-local)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._operations: dict[str, _OperationAggregate] = {}
        self._outcomes: dict[str, int] = {name: 0 for name in _OUTCOMES}
        self._deferral_episodes = 0
        self._deferral_total_seconds = 0.0
        self._coordination_failures = 0
        self._reranker_fallbacks = 0

    def record_timing(
        self,
        operation: str,
        duration_ms: float,
        *,
        fragments: int | None = None,
        provider_eval_count: int | None = None,
    ) -> None:
        if operation not in OPERATIONS or duration_ms < 0:
            return
        with self._lock:
            aggregate = self._operations.get(operation)
            if aggregate is None:
                aggregate = _OperationAggregate()
                self._operations[operation] = aggregate
            aggregate.count += 1
            aggregate.total_ms += duration_ms
            aggregate.max_ms = max(aggregate.max_ms, duration_ms)
            aggregate.last_ms = duration_ms
            aggregate.recent_ms.append(duration_ms)
            if fragments is not None and fragments >= 0:
                aggregate.fragments_total += fragments
                aggregate.last_fragments = fragments
            if provider_eval_count is not None and provider_eval_count >= 0:
                aggregate.provider_eval_total += provider_eval_count
                aggregate.last_provider_eval = provider_eval_count

    def record_outcome(self, status: str) -> None:
        if status not in _OUTCOMES:
            return
        with self._lock:
            self._outcomes[status] += 1

    def record_deferral(self, waited_seconds: float) -> None:
        if waited_seconds < 0:
            return
        with self._lock:
            self._deferral_episodes += 1
            self._deferral_total_seconds += waited_seconds

    def record_reranker_fallback(self) -> None:
        """Count searches where an enabled reranker was unusable and
        RRF order was kept (Phase 5B fallback). Bounded counter."""
        with self._lock:
            self._reranker_fallbacks += 1

    def record_coordination_failure(self) -> None:
        with self._lock:
            self._coordination_failures += 1

    @property
    def coordination_failures(self) -> int:
        with self._lock:
            return self._coordination_failures

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "operations": {
                    name: aggregate.to_dict()
                    for name, aggregate in sorted(self._operations.items())
                },
                "generation_outcomes": dict(self._outcomes),
                "background_embedding": {
                    "deferral_episodes": self._deferral_episodes,
                    "deferred_total_seconds": round(self._deferral_total_seconds, 3),
                },
                "coordination_failures": self._coordination_failures,
                "reranker_fallbacks": self._reranker_fallbacks,
            }
