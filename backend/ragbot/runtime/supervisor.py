"""App-owned llama.cpp sidecar supervisor (migration §3).

One supervisor owns at most one ``llama-server`` child process,
bound to ``127.0.0.1`` on an app-allocated port with a per-launch
API key. Lifecycle::

    stopped -> starting -> ready -> unloading -> stopped
                     └────────────→ failed

Idle unloading is real process termination (never suspension).
Startup is serialized: concurrent callers await the same launch.
Generation activity leases (held across admission, streaming,
cancellation cleanup, and release) block unloading; entrants during
an unload serialize behind it and then cold-wake exactly one
replacement runtime. Restart attempts are bounded with backoff and
a latched failure state — never an unbounded restart loop.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from ragbot.runtime.bundle import MODEL_BLOCKED

logger = logging.getLogger("ragbot.runtime.supervisor")

__all__ = [
    "ActivityLease",
    "ArtifactBlockedError",
    "LaunchOptions",
    "RuntimeHandle",
    "SidecarState",
    "SidecarSupervisor",
    "SidecarUnavailable",
    "SupervisorError",
    "creation_flags_for",
    "detect_cpu_threads",
]

_LOG_TAIL_CHARS = 8192
_CREATE_NO_WINDOW = 0x0800_0000
_CREATE_NEW_PROCESS_GROUP = 0x0000_0200


def _bounded(text: str, limit: int = 200) -> str:
    cleaned = "".join(ch if ch.isprintable() or ch == " " else " " for ch in text)
    return " ".join(cleaned.split())[:limit]


class SupervisorError(RuntimeError):
    """Base supervisor failure with a bounded message."""


class ArtifactBlockedError(SupervisorError):
    code = MODEL_BLOCKED

    def __init__(self, reasons: Sequence[str] = ()) -> None:
        detail = "; ".join(reasons[:3]) or "generation artifacts unavailable"
        super().__init__(f"{MODEL_BLOCKED}: {_bounded(detail)}")
        self.reasons = tuple(reasons)


class SidecarUnavailable(SupervisorError):
    """Runtime could not start / is latched failed / shutting down."""


class SidecarState(StrEnum):
    STOPPED = "stopped"
    STARTING = "starting"
    READY = "ready"
    UNLOADING = "unloading"
    FAILED = "failed"


@dataclass(frozen=True)
class LaunchOptions:
    context_tokens: int = 4096
    batch_size: int = 128
    micro_batch_size: int = 32
    mmap_enabled: bool = True
    requested_gpu_layers: int = 0
    cpu_threads: int = 4


@dataclass(frozen=True)
class RuntimeHandle:
    base_url: str
    api_key: str
    model_id: str
    instance_id: str


def creation_flags_for(platform_name: str | None = None) -> int:
    """Windows creation flags (0 on POSIX); pure for unit tests."""
    name = (platform_name or sys.platform).lower()
    if name.startswith("win"):
        return _CREATE_NO_WINDOW | _CREATE_NEW_PROCESS_GROUP
    return 0


def _physical_core_count() -> int | None:
    # Linux: /proc/cpuinfo reports physical cores per socket. Other
    # platforms fall through to the logical-affinity fallback; the
    # stdlib exposes no portable physical-core API.
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        if line.lower().startswith("cpu cores"):
            try:
                return int(line.split(":", 1)[1].strip())
            except (IndexError, ValueError):
                return None
    return None


def detect_cpu_threads(
    explicit: int | None, *, logical_count: int | None = None
) -> tuple[int, str]:
    """(threads, source): physical minus reserve, clamped to [1, 64]."""
    if explicit is not None:
        return max(1, min(64, explicit)), "explicit"
    physical = _physical_core_count()
    if physical:
        return max(1, min(64, physical - 2)), "physical"
    if logical_count is None:
        try:
            logical_count = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            logical_count = os.cpu_count()
    if logical_count:
        return max(1, min(64, logical_count - 2)), "logical-fallback"
    return 2, "fallback"


@dataclass
class ActivityLease:
    """One generation operation's hold on the runtime (never unloaded)."""

    _supervisor: SidecarSupervisor
    handle: RuntimeHandle
    _released: bool = field(default=False, init=False)

    def __enter__(self) -> RuntimeHandle:
        return self.handle

    def __exit__(self, *exc: object) -> None:
        self.release()

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._supervisor._end_activity()


class SidecarSupervisor:
    """Owns exactly one generation sidecar process (see module doc)."""

    def __init__(
        self,
        *,
        executable: Path,
        model_path: Path,
        model_id: str | None,
        launch_options: LaunchOptions,
        artifact_ok: bool = True,
        artifact_reasons: Sequence[str] = (),
        idle_unload_seconds: float = 120.0,
        startup_timeout_seconds: float = 120.0,
        shutdown_timeout_seconds: float = 10.0,
        max_restart_attempts: int = 3,
        health_interval_seconds: float = 0.1,
        executable_prefix: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None,
        unload_guard: Callable[[], bool] | None = None,
        health_checker: Callable[[RuntimeHandle], bool] | None = None,
        popen_factory: Callable[..., Any] = subprocess.Popen,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._executable = Path(executable)
        self._model_path = Path(model_path)
        self._model_id = model_id
        self._options = launch_options
        self._artifact_ok = artifact_ok
        self._artifact_reasons = tuple(artifact_reasons)
        self._idle_seconds = float(idle_unload_seconds)
        self._startup_timeout = float(startup_timeout_seconds)
        self._shutdown_timeout = float(shutdown_timeout_seconds)
        self._max_attempts = max(1, int(max_restart_attempts))
        self._health_interval = max(0.01, float(health_interval_seconds))
        self._prefix = tuple(executable_prefix)
        self._extra_env = dict(extra_env or {})
        self._unload_guard = unload_guard
        self._health_checker = health_checker
        self._popen = popen_factory
        self._clock = clock
        self._sleep = sleep

        self._cond = threading.Condition(threading.RLock())
        self._state = SidecarState.STOPPED
        self._proc: Any | None = None
        self._handle: RuntimeHandle | None = None
        self._active_leases = 0
        self._start_in_progress = False
        self._stop_requested = False
        self._latched = False
        self._consecutive_failures = 0
        self._idle_timer: threading.Timer | None = None
        self._log_tail: deque[str] = deque()
        self._log_chars = 0
        self._starts = 0
        self._wakes = 0
        self._idle_unloads = 0
        self._ever_started = False
        self._last_used_at: datetime | None = None
        self._last_startup_ms: float | None = None
        self._last_error: str | None = None

    # -- introspection ----------------------------------------------------------

    @property
    def state(self) -> SidecarState:
        with self._cond:
            self._reconcile_crash_locked()
            return self._state

    def _reconcile_crash_locked(self) -> None:
        """Reflect an unexpected exit in public state (cond held).

        The owned process can die between polls (crash while
        ready); public observers (health, diagnostics) must never
        report it resident/ready. Mirrors the crash branch in
        ``_ensure_ready`` without consuming restart attempts.
        """
        if self._state is not SidecarState.READY or self._proc is None:
            return
        try:
            exited = self._proc.poll() is not None
        except Exception:
            logger.debug("runtime poll failed during reconcile", exc_info=True)
            return
        if exited:
            self._state = SidecarState.FAILED
            self._handle = None
            self._proc = None
            self._last_error = "runtime process exited unexpectedly"
            self._cond.notify_all()

    @property
    def artifact_ok(self) -> bool:
        return self._artifact_ok

    @property
    def artifact_reasons(self) -> tuple[str, ...]:
        return self._artifact_reasons

    @property
    def model_id(self) -> str | None:
        return self._model_id

    @property
    def launch_options(self) -> LaunchOptions:
        with self._cond:
            return self._options

    def diagnostics(self) -> dict[str, Any]:
        with self._cond:
            self._reconcile_crash_locked()
            return {
                "provider": "embedded_llamacpp",
                "model_id": self._model_id,
                "artifact_status": ("ready" if self._artifact_ok else MODEL_BLOCKED),
                "state": self._state.value,
                "model_resident": self._state is SidecarState.READY,
                "idle_unload_seconds": self._idle_seconds,
                "idle_unload_enabled": self._idle_seconds > 0,
                "active_leases": self._active_leases,
                "last_used_at": (
                    self._last_used_at.isoformat(timespec="seconds")
                    if self._last_used_at is not None
                    else None
                ),
                "last_startup_ms": (
                    round(self._last_startup_ms, 1)
                    if self._last_startup_ms is not None
                    else None
                ),
                "starts": self._starts,
                "wake_count": self._wakes,
                "idle_unloads": self._idle_unloads,
                "last_error": self._last_error,
                "requested_gpu_layers": self._options.requested_gpu_layers,
                "cpu_threads": self._options.cpu_threads,
                "observed_gpu_placement": "unknown",
                "autonomous_offload": "not_implemented",
            }

    # -- activity leases ----------------------------------------------------------

    def begin_activity(self) -> ActivityLease:
        """Acquire a lease: serializes with unload, cold-wakes if needed."""
        with self._cond:
            if self._stop_requested:
                raise SidecarUnavailable("runtime supervisor is shut down")
            self._cancel_idle_locked()
            self._active_leases += 1
        try:
            handle = self._ensure_ready()
        except BaseException:
            with self._cond:
                self._active_leases -= 1
                self._cond.notify_all()
            raise
        return ActivityLease(self, handle)

    def _end_activity(self) -> None:
        with self._cond:
            self._active_leases = max(0, self._active_leases - 1)
            self._last_used_at = datetime.now(UTC)
            remaining = self._active_leases
            self._cond.notify_all()
        if remaining == 0:
            self._schedule_idle()

    def _schedule_idle(self, delay: float | None = None) -> None:
        if self._idle_seconds <= 0:
            return
        with self._cond:
            self._cancel_idle_locked()
            timer = threading.Timer(
                self._idle_seconds if delay is None else delay, self._idle_due
            )
            timer.daemon = True
            self._idle_timer = timer
            timer.start()

    def _cancel_idle_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _idle_due(self) -> None:
        with self._cond:
            self._idle_timer = None
            if (
                self._stop_requested
                or self._active_leases > 0
                or self._start_in_progress
                or self._state is not SidecarState.READY
            ):
                return
            if self._unload_guard is not None and not self._unload_guard():
                # Transition in progress: retry shortly.
                self._schedule_idle(delay=min(1.0, self._idle_seconds))
                return
            self._state = SidecarState.UNLOADING
            proc = self._proc
            self._cond.notify_all()
        self._terminate_owned(proc)
        with self._cond:
            if self._proc is proc:
                self._proc = None
                self._handle = None
            self._idle_unloads += 1
            if self._state is SidecarState.UNLOADING:
                self._state = SidecarState.STOPPED
            self._cond.notify_all()

    # -- startup --------------------------------------------------------------------

    def ensure_ready(self) -> RuntimeHandle:
        """Return a ready handle, starting the sidecar if required."""
        return self._ensure_ready()

    def start_background(self) -> None:
        """Spawn a daemon thread to start now; failures latch, not raise."""
        if not self._artifact_ok:
            return
        thread = threading.Thread(
            target=self._startup_worker, name="ragbot-sidecar-start", daemon=True
        )
        thread.start()

    def _startup_worker(self) -> None:
        try:
            self._ensure_ready()
        except (ArtifactBlockedError, SidecarUnavailable, SupervisorError) as exc:
            logger.info(
                "embedded runtime background start deferred: %s", _bounded(str(exc))
            )

    def _ensure_ready(self) -> RuntimeHandle:
        if not self._artifact_ok:
            raise ArtifactBlockedError(self._artifact_reasons)
        attempts_left = self._max_attempts
        while True:
            starter = False
            with self._cond:
                while True:
                    if self._stop_requested:
                        raise SidecarUnavailable("runtime supervisor is shut down")
                    if self._state is SidecarState.READY and self._proc is not None:
                        if self._proc.poll() is None and self._handle is not None:
                            return self._handle
                        # Crashed while ready: record, fall through to restart.
                        self._state = SidecarState.FAILED
                        self._handle = None
                        self._proc = None
                        self._last_error = "runtime process exited unexpectedly"
                        logger.warning("embedded runtime crashed; will restart")
                    if self._latched:
                        raise SidecarUnavailable(
                            f"runtime failed after {self._max_attempts} attempt(s): "
                            f"{self._last_error or 'startup failed'}"
                        )
                    if self._start_in_progress or self._state is SidecarState.UNLOADING:
                        self._cond.wait(timeout=0.25)
                        continue
                    self._start_in_progress = True
                    self._state = SidecarState.STARTING
                    starter = True
                    break
            if not starter:  # pragma: no cover - loop always breaks with starter
                continue
            try:
                handle = self._launch_and_wait()
            except BaseException as exc:
                with self._cond:
                    self._start_in_progress = False
                    self._consecutive_failures += 1
                    self._last_error = _bounded(str(exc)) or type(exc).__name__
                    attempts_left -= 1
                    if self._stop_requested:
                        self._state = SidecarState.STOPPED
                    elif (
                        attempts_left <= 0
                        or self._consecutive_failures >= self._max_attempts
                    ):
                        self._latched = True
                        self._state = SidecarState.FAILED
                    else:
                        self._state = SidecarState.FAILED
                    self._cond.notify_all()
                if (
                    isinstance(exc, (KeyboardInterrupt, SystemExit))
                    or self._stop_requested
                ):
                    raise
                if attempts_left <= 0:
                    raise SidecarUnavailable(
                        f"runtime failed to start: {self._last_error}"
                    ) from exc
                self._sleep(
                    min(2.0, 0.25 * (2 ** (self._max_attempts - attempts_left)))
                )
                continue
            with self._cond:
                self._start_in_progress = False
                self._consecutive_failures = 0
                self._latched = False
                self._state = SidecarState.READY
                self._last_error = None
                self._cond.notify_all()
            return handle

    def _launch_and_wait(self) -> RuntimeHandle:
        started_at = self._clock()
        port = self._allocate_port()
        api_key = secrets.token_hex(32)
        instance_id = uuid.uuid4().hex
        handle = RuntimeHandle(
            base_url=f"http://127.0.0.1:{port}",
            api_key=api_key,
            model_id=self._model_id or "",
            instance_id=instance_id,
        )
        with self._cond:
            options = self._options
        argv = self._build_argv(handle, options)
        env = dict(os.environ)
        env["RAGBOT_INSTANCE_ID"] = instance_id
        env.update(self._extra_env)
        kwargs: dict[str, Any] = {
            "shell": False,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "env": env,
        }
        flags = creation_flags_for()
        if flags:
            kwargs["creationflags"] = flags
        else:
            kwargs["start_new_session"] = True
        try:
            proc = self._popen(argv, **kwargs)
        except OSError as exc:
            raise SidecarUnavailable(
                f"cannot launch runtime executable: {exc}"
            ) from exc
        with self._cond:
            self._proc = proc
            self._handle = handle
            self._starts += 1
            if self._ever_started:
                self._wakes += 1
            self._ever_started = True
            stop_requested = self._stop_requested
        self._start_log_readers(proc)
        if stop_requested:
            self._terminate_owned(proc)
            raise SidecarUnavailable("runtime startup aborted by shutdown")
        deadline = started_at + self._startup_timeout
        while True:
            with self._cond:
                if self._stop_requested:
                    self._terminate_owned(proc)
                    raise SidecarUnavailable("runtime startup aborted by shutdown")
            if proc.poll() is not None:
                tail = self._log_tail_text()
                raise SidecarUnavailable(
                    f"runtime exited during startup (code {proc.poll()})"
                    + (f": {tail}" if tail else "")
                )
            if self._check_ready(handle):
                with self._cond:
                    self._last_startup_ms = (self._clock() - started_at) * 1000.0
                return handle
            if self._clock() >= deadline:
                self._terminate_owned(proc)
                raise SidecarUnavailable(
                    f"runtime not ready within {self._startup_timeout:g}s"
                )
            self._sleep(self._health_interval)

    def _build_argv(self, handle: RuntimeHandle, options: LaunchOptions) -> list[str]:
        argv = [
            str(self._executable),
            *self._prefix,
            "--model",
            str(self._model_path),
            "--host",
            "127.0.0.1",
            "--port",
            handle.base_url.rsplit(":", 1)[-1],
            "--ctx-size",
            str(options.context_tokens),
            "--batch-size",
            str(options.batch_size),
            "--ubatch-size",
            str(options.micro_batch_size),
            "--parallel",
            "1",
            "--threads",
            str(options.cpu_threads),
            "--n-gpu-layers",
            str(options.requested_gpu_layers),
            "--mmap" if options.mmap_enabled else "--no-mmap",
            "--api-key",
            handle.api_key,
        ]
        return argv

    @staticmethod
    def _allocate_port() -> int:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    def _check_ready(self, handle: RuntimeHandle) -> bool:
        if self._health_checker is not None:
            try:
                return bool(self._health_checker(handle))
            except Exception:  # noqa: BLE001 - checker failure = not ready
                return False
        return self._http_ready(handle)

    def _http_ready(self, handle: RuntimeHandle) -> bool:
        headers = {"Authorization": f"Bearer {handle.api_key}"}
        try:
            req = urllib.request.Request(f"{handle.base_url}/health", headers=headers)
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status != 200:
                    return False
            req = urllib.request.Request(f"{handle.base_url}/props", headers=headers)
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status != 200:
                    return False
                props = json.loads(resp.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, OSError, ValueError):
            return False
        model_path = str(props.get("model_path", ""))
        # Ownership: the responding instance must be serving our artifact.
        return Path(model_path).name == self._model_path.name and bool(model_path)

    # -- unload / restart / stop ---------------------------------------------------

    def unload_now(self) -> bool:
        """Terminate the owned process now if idle. False when blocked."""
        with self._cond:
            if self._active_leases > 0:
                return False
            if self._unload_guard is not None and not self._unload_guard():
                return False
            if self._state is SidecarState.STOPPED:
                return True
            if self._state is SidecarState.STARTING:
                return False
            self._cancel_idle_locked()
            self._state = SidecarState.UNLOADING
            proc = self._proc
            self._cond.notify_all()
        self._terminate_owned(proc)
        with self._cond:
            if self._proc is proc:
                self._proc = None
                self._handle = None
            if self._state is SidecarState.UNLOADING:
                self._state = SidecarState.STOPPED
            self._cond.notify_all()
        return True

    def restart_with_options(self, options: LaunchOptions) -> RuntimeHandle | None:
        """Apply launch options at an idle barrier (restart if resident)."""
        with self._cond:
            if self._active_leases > 0:
                raise SupervisorError(
                    "cannot restart runtime while generation is active"
                )
            self._options = options
            was_resident = self._state in (SidecarState.READY, SidecarState.STARTING)
            self._latched = False
            self._consecutive_failures = 0
        if was_resident:
            self.unload_now()
            return self._ensure_ready()
        return None

    def reset_failure(self) -> None:
        """Clear a latched failure (operator/profile change path)."""
        with self._cond:
            self._latched = False
            self._consecutive_failures = 0
            if self._state is SidecarState.FAILED:
                self._state = SidecarState.STOPPED
            self._cond.notify_all()

    def stop(self) -> None:
        """Idempotent shutdown from any state; terminates owned process."""
        with self._cond:
            self._stop_requested = True
            self._cancel_idle_locked()
            proc = self._proc
            if proc is not None:
                self._state = SidecarState.UNLOADING
            self._cond.notify_all()
        self._terminate_owned(proc)
        with self._cond:
            if self._proc is proc:
                self._proc = None
                self._handle = None
            self._start_in_progress = False
            self._state = SidecarState.STOPPED
            self._cond.notify_all()

    # -- process helpers ------------------------------------------------------------

    def _terminate_owned(self, proc: Any | None) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
        except Exception as exc:  # noqa: BLE001 - dead handle cleanup is best-effort
            logger.debug("runtime poll failed: %s", exc)
            return
        try:
            proc.terminate()
        except (OSError, ProcessLookupError) as exc:
            logger.debug("runtime terminate signal failed: %s", exc)
        try:
            proc.wait(timeout=self._shutdown_timeout)
            return
        except subprocess.TimeoutExpired:
            logger.debug("runtime graceful stop timed out; escalating")
        except Exception as exc:  # noqa: BLE001 - escalate below
            logger.debug("runtime wait failed; escalating: %s", exc)
        self._kill_tree(proc)
        try:
            proc.wait(timeout=self._shutdown_timeout)
        except Exception:  # noqa: BLE001 - nothing further can be done safely
            logger.warning(
                "owned runtime process did not exit after forced termination"
            )

    @staticmethod
    def _kill_tree(proc: Any) -> None:
        pid = getattr(proc, "pid", None)
        if not isinstance(pid, int):
            try:
                proc.kill()
            except Exception as exc:  # noqa: BLE001 - best effort
                logger.debug("runtime kill failed: %s", exc)
            return
        if sys.platform.startswith("win"):
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
                return
            except (OSError, subprocess.TimeoutExpired) as exc:
                logger.debug("taskkill fallback: %s", exc)
        else:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
                return
            except (ProcessLookupError, PermissionError, OSError) as exc:
                logger.debug("process-group kill fallback: %s", exc)
        try:
            proc.kill()
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.debug("runtime kill failed: %s", exc)

    def _start_log_readers(self, proc: Any) -> None:
        for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            if stream is None:
                continue
            thread = threading.Thread(
                target=self._drain_stream, args=(stream,), daemon=True
            )
            thread.start()

    def _drain_stream(self, stream: Any) -> None:
        try:
            for raw in iter(stream.readline, b""):
                if isinstance(raw, bytes):
                    line = raw.decode("utf-8", "replace")
                else:
                    line = str(raw)
                line = _bounded(line, 500)
                if not line:
                    continue
                with self._cond:
                    self._log_tail.append(line)
                    self._log_chars += len(line)
                    while self._log_chars > _LOG_TAIL_CHARS and self._log_tail:
                        self._log_chars -= len(self._log_tail.popleft())
        except (OSError, ValueError):
            return

    def _log_tail_text(self) -> str:
        with self._cond:
            return _bounded(" ".join(list(self._log_tail)[-3:]), 200)
