"""Runtime coordinator: shared slots/cancel registry + diagnostics.

Phase 7A: owns the objects lifespan shares between single-paper and
multi-paper generation (slot semaphore, cancellation registry),
the interactive-lease manager/gate, bounded metrics, the telemetry
service, and the cached Ollama running-model inspection.

Phase 7B: owns the generation admission gate and the idle profile
transition barrier. Checking idleness and starting a transition is
atomic with respect to request admission (single condition lock):
new generations either enter before the transition starts (and the
transition waits, bounded, for them to finish) or wait bounded
behind it / receive ``RuntimeTransitioning``. Options therefore
never change mid-stream, and a request always finishes under the
profile it started with. This application tracks only its own
requests — external Ollama clients are outside its control.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

from ragbot.config import Settings
from ragbot.providers.ollama import OllamaClient, OllamaError, OllamaUnavailable
from ragbot.runtime.capabilities import (
    InferenceProviderAdapter,
    UnsupportedProfileError,
)
from ragbot.runtime.leases import (
    InteractiveLeaseManager,
    LeaseBackgroundGate,
)
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.runtime.profiles import (
    ACTIVE_EXPERIMENTAL_KEY,
    ACTIVE_PROFILE_KEY,
    DESIRED_EXPERIMENTAL_KEY,
    DESIRED_PROFILE_KEY,
    fingerprint_from_snapshot,
    is_compatible,
)
from ragbot.runtime.telemetry import TelemetryService
from ragbot.storage.catalog import SettingsRepository
from ragbot.storage.database import Database
from ragbot.storage.offload_profiles import OffloadProfileRepository, bounded_reason
from ragbot.storage.records import OffloadProfileRecord
from ragbot.storage.runtime_leases import RuntimeLeaseRepository

logger = logging.getLogger("ragbot.runtime")

__all__ = [
    "AdmissionToken",
    "ProfileTransitionError",
    "RuntimeCoordinator",
    "RuntimeTransitioning",
    "TransitionInProgress",
    "TransitionOutcome",
]

_ACTIVE_PROFILE_KEY = ACTIVE_PROFILE_KEY
_ACTIVE_EXPERIMENTAL_KEY = ACTIVE_EXPERIMENTAL_KEY
_DESIRED_PROFILE_KEY = DESIRED_PROFILE_KEY
_DESIRED_EXPERIMENTAL_KEY = DESIRED_EXPERIMENTAL_KEY


class RuntimeTransitioning(RuntimeError):
    """Generation admission was refused: a profile transition is in
    progress and the bounded admission wait elapsed. Maps to HTTP
    409 ``runtime_transitioning`` at the API layer."""


class TransitionInProgress(RuntimeError):
    """Another profile transition is already running (deterministic
    rejection — transitions are never queued implicitly)."""


class ProfileTransitionError(RuntimeError):
    """A profile transition could not be completed safely. The
    previous working profile is preserved/restored where supported
    and the bounded reason is latched for diagnostics."""


@dataclass(frozen=True)
class TransitionOutcome:
    profile_id: str
    applied: bool
    experimental: bool
    requested_options: dict[str, Any]


class AdmissionToken:
    """One admitted generation (reader side of the transition gate).

    Released exactly once by the generation lifecycle (stream
    ``finally`` or prepare-failure paths), mirroring the Phase 7A
    interactive-lease handle. Cancellation/disconnect cannot leak
    it: every terminal path in the generation services releases it.
    """

    def __init__(self, coordinator: RuntimeCoordinator) -> None:
        self._coordinator = coordinator
        self._released = False
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._coordinator._exit_generation()

    @property
    def released(self) -> bool:
        return self._released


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
        adapter: InferenceProviderAdapter | None = None,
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
        # Phase 7B: profile transitions + admission gate.
        self._adapter = adapter
        self._profiles = OffloadProfileRepository(database)
        self._kv = SettingsRepository(database)
        self._cond = threading.Condition()
        self._active_admissions = 0
        self._transitioning = False
        self._applied_profile_id: str | None = None
        self._applied_experimental = False
        self._applied_requested_options: dict[str, Any] = {}
        self._last_transition_error: str | None = None

    # -- live state -------------------------------------------------------------

    def active_generations(self) -> int:
        with self.cancel_lock:
            return len(self.cancel_events)

    def background_deferred(self) -> bool:
        return self.background_gate.background_deferred()

    def coordination_status(self) -> str:
        return "degraded" if self.metrics.coordination_failures else "ok"

    # -- generation admission gate (Phase 7B) ------------------------------------

    def enter_generation(self) -> AdmissionToken:
        """Admit one generation under the current profile.

        Processes any persisted operator activation intent first
        (applied atomically at this idle boundary when possible),
        then waits boundedly if a transition is in progress.
        Raises :class:`RuntimeTransitioning` when the bounded wait
        elapses — requests never race a transition.
        """
        self._process_pending_intent()
        deadline = time.monotonic() + self.settings.profile_transition_wait_seconds
        with self._cond:
            while self._transitioning:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeTransitioning(
                        "runtime profile transition in progress; retry shortly"
                    )
                self._cond.wait(timeout=min(remaining, 0.25))
            self._active_admissions += 1
        return AdmissionToken(self)

    def _exit_generation(self) -> None:
        with self._cond:
            if self._active_admissions > 0:
                self._active_admissions -= 1
            self._cond.notify_all()

    def _generation_idle(self) -> bool:
        with self._cond:
            return self._active_admissions == 0 and not self._transitioning

    # -- profile transitions (Phase 7B) ------------------------------------------

    def current_fingerprint(self) -> str:
        snapshot = self.telemetry.collect() if self.telemetry.enabled else None
        return fingerprint_from_snapshot(snapshot)

    def _current_runtime_version(self) -> str | None:
        if self._adapter is None:
            return None
        try:
            return self._adapter.runtime_version()
        except Exception:  # noqa: BLE001 - probe failure must never break startup/diagnostics
            return None

    def transition_to(
        self,
        profile_id: str,
        *,
        experimental: bool = False,
        wait_seconds: float | None = None,
    ) -> TransitionOutcome:
        """Apply a profile at an idle request boundary (barrier).

        Serialized: a concurrent transition is rejected
        deterministically with :class:`TransitionInProgress`.
        Failures restore the previous profile where supported and
        latch a bounded error; the previous state is never silently
        replaced by the failed target.
        """
        with self._cond:
            if self._transitioning:
                raise TransitionInProgress("a profile transition is already running")
            self._transitioning = True
        try:
            return self._run_transition(profile_id, experimental, wait_seconds)
        finally:
            with self._cond:
                self._transitioning = False
                self._cond.notify_all()

    def _run_transition(
        self, profile_id: str, experimental: bool, wait_seconds: float | None
    ) -> TransitionOutcome:
        if self._adapter is None:
            raise self._fail("no inference provider adapter is configured")
        profile = self._profiles.get_profile(profile_id)
        if profile is None:
            raise self._fail("unknown profile id")
        self._check_eligible(profile, experimental)
        self._wait_until_idle(wait_seconds)

        # Coordinate background deferral through the existing lease
        # mechanism; without it we cannot transition safely.
        lease = self.lease_manager.acquire(
            f"transition:{profile_id}:{uuid.uuid4().hex[:8]}",
            owner="profile-transition",
        )
        if lease is None:
            raise self._fail(
                "could not acquire the coordination lease; transition "
                "aborted (background work cannot be coordinated safely)"
            )
        previous_id = self._applied_profile_id
        try:
            try:
                requested = self._adapter.apply_profile(profile)
            except UnsupportedProfileError as exc:
                raise self._fail(_bounded(str(exc))) from exc
            except Exception as exc:
                self._restore_previous(previous_id)
                raise self._fail(
                    f"provider failed to apply profile: {_bounded(str(exc))}"
                ) from exc
        finally:
            lease.release()

        with self._cond:
            self._applied_profile_id = profile.id
            self._applied_experimental = experimental and profile.state != "verified"
            self._applied_requested_options = dict(requested)
            self._last_transition_error = None
        self._kv.set(_ACTIVE_PROFILE_KEY, profile.id)
        self._kv.set(_ACTIVE_EXPERIMENTAL_KEY, bool(self._applied_experimental))
        if self._kv.get(_DESIRED_PROFILE_KEY) == profile.id:
            self._kv.delete(_DESIRED_PROFILE_KEY)
            self._kv.delete(_DESIRED_EXPERIMENTAL_KEY)
        logger.info(
            "offload profile applied id=%s kind=%s experimental=%s",
            profile.id,
            profile.kind,
            self._applied_experimental,
        )
        return TransitionOutcome(
            profile_id=profile.id,
            applied=True,
            experimental=self._applied_experimental,
            requested_options=dict(requested),
        )

    def _check_eligible(
        self, profile: OffloadProfileRecord, experimental: bool
    ) -> None:
        if profile.state == "stale":
            raise self._fail(
                "profile is stale (identity no longer matches the current "
                "model/runtime/context/hardware); re-run a benchmark"
            )
        if profile.state != "verified" and not experimental:
            raise self._fail(
                "profile is not verified; activation requires a successful "
                "benchmark or an explicit experimental override"
            )
        if not is_compatible(
            profile,
            provider=self._adapter.provider_id,  # type: ignore[union-attr]
            model=self._adapter.configured_model(),  # type: ignore[union-attr]
            runtime_version=self._current_runtime_version(),
            num_ctx=self.settings.num_ctx,
            num_predict=self.settings.num_predict,
            fingerprint=self.current_fingerprint(),
        ):
            raise self._fail(
                "profile identity is incompatible with the current "
                "model/runtime/context/hardware (stale); re-run a benchmark"
            )

    def _wait_until_idle(self, wait_seconds: float | None) -> None:
        budget = (
            self.settings.profile_transition_wait_seconds
            if wait_seconds is None
            else wait_seconds
        )
        deadline = time.monotonic() + budget
        with self._cond:
            while self._active_admissions > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise self._fail(
                        "generation still active after the bounded wait; "
                        "transition aborted without interrupting it"
                    )
                self._cond.wait(timeout=min(remaining, 0.1))

    def _restore_previous(self, previous_id: str | None) -> None:
        """Best-effort restoration of the previously applied profile."""
        try:
            if previous_id is not None:
                previous = self._profiles.get_profile(previous_id)
                if previous is not None and self._adapter is not None:
                    self._adapter.apply_profile(previous)
                    return
            if self._adapter is not None:
                self._adapter.reset_profile_options()
        except Exception:
            logger.warning("profile rollback also failed", exc_info=True)

    def _fail(self, reason: str) -> ProfileTransitionError:
        message = bounded_reason(reason) or "profile transition failed"
        self._last_transition_error = message
        return ProfileTransitionError(message)

    def _process_pending_intent(self) -> None:
        """Apply a persisted operator activation intent when idle.

        Runs at admission time (low frequency relative to model
        work). Never breaks admission: any failure is latched in
        diagnostics, the intent is cleared, and the previous
        profile remains in force.
        """
        try:
            desired = self._kv.get(_DESIRED_PROFILE_KEY)
            if not desired or not isinstance(desired, str):
                return
            experimental = bool(self._kv.get(_DESIRED_EXPERIMENTAL_KEY, False))
            with self._cond:
                busy = self._transitioning or self._active_admissions > 0
            if busy:
                return  # leave pending for a later idle boundary
            if (
                desired == self._applied_profile_id
                and experimental == self._applied_experimental
            ):
                self._kv.delete(_DESIRED_PROFILE_KEY)
                self._kv.delete(_DESIRED_EXPERIMENTAL_KEY)
                return
            try:
                self.transition_to(desired, experimental=experimental, wait_seconds=0)
            except Exception as exc:  # noqa: BLE001 - deliberate: this boundary must never break admission/startup/diagnostics
                logger.warning(
                    "pending profile activation failed: %s", _bounded(str(exc))
                )
                self._last_transition_error = bounded_reason(str(exc))
                self._kv.delete(_DESIRED_PROFILE_KEY)
                self._kv.delete(_DESIRED_EXPERIMENTAL_KEY)
        except Exception:
            logger.warning("profile intent check failed", exc_info=True)

    def record_activation_intent(self, profile_id: str, *, experimental: bool) -> None:
        """Persist operator activation intent (CLI boundary).

        The API applies it atomically at the next idle admission.
        """
        self._kv.set(_DESIRED_PROFILE_KEY, profile_id)
        self._kv.set(_DESIRED_EXPERIMENTAL_KEY, bool(experimental))

    def restore_at_startup(self) -> None:
        """Re-apply a persisted *verified* profile without any model
        load or inference. Unverified/experimental selections are
        never auto-restored; incompatible ones are left inactive.
        """
        try:
            active_id = self._kv.get(_ACTIVE_PROFILE_KEY)
            if not active_id or not isinstance(active_id, str):
                return
            if bool(self._kv.get(_ACTIVE_EXPERIMENTAL_KEY, False)):
                return  # experimental: operator must re-activate explicitly
            if self._adapter is None:
                return
            profile = self._profiles.get_profile(active_id)
            if profile is None or profile.state != "verified":
                return
            if not is_compatible(
                profile,
                provider=self._adapter.provider_id,
                model=self._adapter.configured_model(),
                runtime_version=self._current_runtime_version(),
                num_ctx=self.settings.num_ctx,
                num_predict=self.settings.num_predict,
                fingerprint=self.current_fingerprint(),
            ):
                return
            requested = self._adapter.apply_profile(profile)
            self._applied_profile_id = profile.id
            self._applied_experimental = False
            self._applied_requested_options = dict(requested)
            logger.info("restored verified offload profile %s at startup", profile.id)
        except Exception:
            logger.warning("startup profile restore skipped", exc_info=True)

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
        except Exception as exc:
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
            "offload": self._offload_diagnostics(snapshot),
        }

    def _offload_diagnostics(self, snapshot: Any) -> dict[str, Any]:
        """Bounded Phase 7B offload block (requested ≠ observed).

        Read-only and lightweight: no model load, no benchmark, no
        GPU-tool invocation beyond the throttled telemetry collect
        the caller already performed.
        """
        capabilities = self._adapter.capabilities().to_dict() if self._adapter else None
        fingerprint = fingerprint_from_snapshot(snapshot)
        active_profile: dict[str, Any] | None = None
        observed_placement: dict[str, Any] | None = None
        last_benchmark: dict[str, Any] | None = None
        if self._applied_profile_id is not None:
            record = self._profiles.get_profile(self._applied_profile_id)
            if record is not None:
                active_profile = {
                    "id": record.id,
                    "kind": record.kind,
                    "state": record.state,
                    "experimental": self._applied_experimental,
                }
                observed_placement = record.observed_placement
                run = self._profiles.latest_run(record.id)
                if run is not None:
                    last_benchmark = {
                        "profile_id": run.profile_id,
                        "recorded_at": run.recorded_at,
                        "outcome": run.outcome,
                        "ttft_ms": run.ttft_ms,
                        "total_ms": run.total_ms,
                        "provider_tokens_per_second": run.provider_tokens_per_second,
                    }
        with self._cond:
            transitioning = self._transitioning
        try:
            desired = self._kv.get(_DESIRED_PROFILE_KEY)
        except Exception:  # noqa: BLE001 - deliberate: this boundary must never break admission/startup/diagnostics
            desired = None
        return {
            "autonomous_controller": "not_implemented",
            "control": "unmanaged",
            "provider_capabilities": capabilities,
            "explicit_layer_control": (
                capabilities["explicit_layer_control"] if capabilities else "unknown"
            ),
            "active_profile": active_profile,
            "requested_options": dict(self._applied_requested_options),
            "observed_placement": observed_placement,
            "compatible_verified_profiles": (
                self._profiles.count_verified_compatible(fingerprint)
            ),
            "last_benchmark": last_benchmark,
            "transition": {
                "state": "in_progress" if transitioning else "idle",
                "desired_profile_id": desired if isinstance(desired, str) else None,
                "last_error": self._last_transition_error,
            },
            "detail": (
                "manual operator-activated profiles only (Phase 7B); "
                "autonomous adaptation is not implemented. Requested "
                "options are reported separately from observed "
                "placement (unknown unless a benchmark observed it)."
            ),
        }


def _bounded(text: str, limit: int = 200) -> str:
    cleaned = " ".join(text.split())
    return cleaned[:limit]
