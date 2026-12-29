"""Interactive lease manager + background gate (Phase 7A).

Foreground generation acquires a short-lived SQLite lease after
validation/slot acquisition and heartbeats it at stage boundaries
and between streamed fragments when due (never a thread per
token). Background embedding checks the gate before each new
batch; the already-started batch always finishes.

Failure policy (documented conservative behaviour):

* lease acquisition failure → generation proceeds **without** a
  lease (correctness unaffected), the failure is counted in
  metrics and surfaced as degraded coordination — never reported
  as "paused" when no lease is active;
* gate read failure → treated as deferred for that poll (the
  worker retries next interval; job lease heartbeats continue);
* crashed owners stop heartbeating → leases expire within one TTL
  and background work resumes automatically.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Protocol

from ragbot.config import Settings
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.storage.runtime_leases import RuntimeLeaseRepository

logger = logging.getLogger("ragbot.runtime.leases")

__all__ = [
    "BackgroundGate",
    "InteractiveLeaseHandle",
    "InteractiveLeaseManager",
    "LeaseBackgroundGate",
]


class BackgroundGate(Protocol):
    """Cooperative foreground-activity gate for background workers."""

    def background_deferred(self) -> bool:
        """True while interactive generation is active (or unknown)."""
        ...


class InteractiveLeaseHandle:
    """One acquired interactive lease with due-time heartbeating."""

    def __init__(
        self,
        repository: RuntimeLeaseRepository,
        *,
        lease_id: str,
        request_id: str,
        ttl_seconds: int,
        heartbeat_interval_seconds: float,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        self.lease_id = lease_id
        self.request_id = request_id
        self._repository = repository
        self._ttl = ttl_seconds
        self._interval = heartbeat_interval_seconds
        self._metrics = metrics
        self._next_beat = time.monotonic() + heartbeat_interval_seconds
        self._released = False
        self._lock = threading.Lock()

    def maybe_heartbeat(self) -> bool:
        """Heartbeat iff due. Returns False if the lease is lost/gone."""
        with self._lock:
            if self._released:
                return False
            if time.monotonic() < self._next_beat:
                return True
            self._next_beat = time.monotonic() + self._interval
        try:
            renewed = self._repository.heartbeat(self.lease_id, ttl_seconds=self._ttl)
        except Exception:
            logger.warning("interactive lease heartbeat failed", exc_info=True)
            if self._metrics is not None:
                self._metrics.record_coordination_failure()
            return False
        if not renewed:
            logger.warning(
                "interactive lease %s lost (expired or reaped)", self.lease_id
            )
        return renewed

    def release(self) -> None:
        """Idempotent release; failures are logged (expiry still applies)."""
        with self._lock:
            if self._released:
                return
            self._released = True
        try:
            self._repository.release(self.lease_id)
        except Exception:
            logger.warning("interactive lease release failed", exc_info=True)
            if self._metrics is not None:
                self._metrics.record_coordination_failure()


class InteractiveLeaseManager:
    def __init__(
        self,
        repository: RuntimeLeaseRepository,
        settings: Settings,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        self._repository = repository
        self._ttl = settings.interactive_lease_ttl_seconds
        self._interval = float(settings.interactive_lease_heartbeat_seconds)
        self._metrics = metrics

    def acquire(self, request_id: str, *, owner: str) -> InteractiveLeaseHandle | None:
        """Acquire a lease; None (with metric) if coordination failed."""
        lease_id = uuid.uuid4().hex
        try:
            self._repository.acquire(
                lease_id=lease_id,
                request_id=request_id,
                owner=owner,
                ttl_seconds=self._ttl,
            )
        except Exception:
            logger.warning(
                "interactive lease acquisition failed for %s",
                request_id,
                exc_info=True,
            )
            if self._metrics is not None:
                self._metrics.record_coordination_failure()
            return None
        return InteractiveLeaseHandle(
            self._repository,
            lease_id=lease_id,
            request_id=request_id,
            ttl_seconds=self._ttl,
            heartbeat_interval_seconds=self._interval,
            metrics=self._metrics,
        )


class LeaseBackgroundGate:
    """SQLite-backed gate over active interactive leases."""

    def __init__(
        self,
        repository: RuntimeLeaseRepository,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        self._repository = repository
        self._metrics = metrics
        self._last_failure_at: float = 0.0

    def background_deferred(self) -> bool:
        try:
            return bool(self._repository.list_active())
        except Exception:
            logger.warning("interactive lease check failed; deferring", exc_info=True)
            if self._metrics is not None:
                self._metrics.record_coordination_failure()
            return True

    def active_lease_count(self) -> int:
        try:
            return len(self._repository.list_active())
        except Exception:
            logger.warning("interactive lease count failed", exc_info=True)
            if self._metrics is not None:
                self._metrics.record_coordination_failure()
            return 0
