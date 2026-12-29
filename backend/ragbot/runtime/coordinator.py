"""Runtime coordinator: shared slots/cancel registry + diagnostics.

Owns the objects lifespan shares between single-paper and
multi-paper generation (slot semaphore, cancellation registry),
the interactive-lease manager/gate, bounded metrics, the telemetry
service, and the cached Ollama running-model inspection. The
diagnostics dict is read-only and bounded: no paths, no raw
provider bodies, no query/document content.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from ragbot.config import Settings
from ragbot.providers.ollama import OllamaClient, OllamaError, OllamaUnavailable
from ragbot.runtime.leases import (
    InteractiveLeaseManager,
    LeaseBackgroundGate,
)
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.runtime.telemetry import TelemetryService
from ragbot.storage.database import Database
from ragbot.storage.runtime_leases import RuntimeLeaseRepository

logger = logging.getLogger("ragbot.runtime")

__all__ = ["RuntimeCoordinator"]


class RuntimeCoordinator:
    def __init__(
        self,
        settings: Settings,
        database: Database,
        *,
        metrics: RuntimeMetrics,
        telemetry: TelemetryService,
        ollama_client: OllamaClient | None = None,
        slots: threading.BoundedSemaphore | None = None,
        cancel_events: dict[str, threading.Event] | None = None,
        cancel_lock: threading.Lock | None = None,
    ) -> None:
        self.settings = settings
        self.metrics = metrics
        self.telemetry = telemetry
        self.slots = (
            slots
            if slots is not None
            else threading.BoundedSemaphore(settings.generation_slots)
        )
        self.cancel_events: dict[str, threading.Event] = (
            cancel_events if cancel_events is not None else {}
        )
        self.cancel_lock = cancel_lock if cancel_lock is not None else threading.Lock()
        self.lease_repository = RuntimeLeaseRepository(database)
        self.lease_manager = InteractiveLeaseManager(
            self.lease_repository, settings, metrics
        )
        self.background_gate = LeaseBackgroundGate(self.lease_repository, metrics)
        self._ollama_client = ollama_client
        self._ps_cache: dict[str, Any] | None = None
        self._ps_at = 0.0
        self._ps_lock = threading.Lock()

    # -- live state -------------------------------------------------------------

    def active_generations(self) -> int:
        with self.cancel_lock:
            return len(self.cancel_events)

    def background_deferred(self) -> bool:
        return self.background_gate.background_deferred()

    def coordination_status(self) -> str:
        return "degraded" if self.metrics.coordination_failures else "ok"

    # -- Ollama running-model inspection (cached, read-only) ----------------------

    def ollama_running_models(self) -> dict[str, Any]:
        """Cached ``/api/ps`` inspection; never loads/unloads anything."""
        if self._ollama_client is None:
            return {"status": "not_configured", "models": None, "error": None}
        now = time.monotonic()
        interval = self.settings.runtime_telemetry_interval_seconds
        with self._ps_lock:
            if self._ps_cache is not None and now - self._ps_at < interval:
                return {**self._ps_cache, "cached": True}
        result: dict[str, Any]
        try:
            models = self._ollama_client.list_running_models()
            result = {
                "status": "ok",
                "models": [model.to_dict() for model in models],
                "error": None,
            }
        except OllamaUnavailable as exc:
            result = {
                "status": "unavailable",
                "models": None,
                "error": _bounded(str(exc)),
            }
        except OllamaError as exc:
            status = (
                "unsupported" if getattr(exc, "status", None) == 404 else "unavailable"
            )
            result = {"status": status, "models": None, "error": _bounded(str(exc))}
        except Exception as exc:  # inspection must never break diagnostics
            logger.warning("ollama running-model inspection failed", exc_info=True)
            result = {
                "status": "unavailable",
                "models": None,
                "error": _bounded(f"{type(exc).__name__}: {exc}"),
            }
        with self._ps_lock:
            self._ps_cache = result
            self._ps_at = now
        return {**result, "cached": False}

    # -- diagnostics ----------------------------------------------------------------

    def diagnostics(self) -> dict[str, Any]:
        snapshot = self.telemetry.collect() if self.telemetry.enabled else None
        return {
            "execution_mode": self.settings.execution_mode.value,
            "telemetry_enabled": self.telemetry.enabled,
            "coordination_status": self.coordination_status(),
            "background_deferred": self.background_deferred(),
            "active_interactive_leases": self.background_gate.active_lease_count(),
            "active_generations": self.active_generations(),
            "generation_slots": self.settings.generation_slots,
            "metrics": self.metrics.snapshot(),
            "telemetry": snapshot.to_dict() if snapshot is not None else None,
            "ollama": self.ollama_running_models(),
            "offload": {
                "status": "not_implemented",
                "control": "unmanaged",
                "detail": (
                    "adaptive model placement is not implemented in "
                    "Phase 7A (Phase 7B); execution_mode and offload_* "
                    "settings are reserved metadata and do not change "
                    "model placement, loading, or layer counts"
                ),
            },
        }


def _bounded(text: str, limit: int = 200) -> str:
    cleaned = " ".join(text.split())
    return cleaned[:limit]
