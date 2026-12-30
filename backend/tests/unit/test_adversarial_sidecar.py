"""Phase 2 adversarial real-subprocess sidecar tests.

Real forged-process races: concurrent cold starts (one owned
process), concurrent activity leases, hard-kill recovery,
mid-stream crash behavior (no fabricated completion), natural
early exit, foreign-port collision, ownership failure, idle-0
semantics, and shutdown terminality. Each test tracks only the
process its supervisor launched (via the pidfile) and stops its
supervisor in ``finally``. These run in the normal suite like the
other fake-sidecar tests — never skipped.
"""

from __future__ import annotations

import os
import signal
import socket
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from ragbot.providers.llama_cpp import LlamaCppError
from ragbot.runtime.supervisor import (
    SidecarState,
    SidecarSupervisor,
    SidecarUnavailable,
)
from tests.unit.test_supervisor_sidecar import (
    FAKE_SIDECAR_SOURCE,
    _make_supervisor,
    _pid_alive,
    _provider_for,
    _read_pid,
    _wait_for,
)


@pytest.fixture()
def adv_sidecar_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake_sidecar.py"
    script.write_text(FAKE_SIDECAR_SOURCE, encoding="utf-8")
    (tmp_path / "model.gguf").write_bytes(b"GGUF" + b"fake" * 16)
    return script


def _wait_proc_exited(supervisor: SidecarSupervisor) -> bool:
    return _wait_for(
        lambda: (
            supervisor.state is SidecarState.FAILED
            or supervisor._proc is None
            or supervisor._proc.poll() is not None
        )
    )


def test_concurrent_cold_start_single_owned_process(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    supervisor, pidfile = _make_supervisor(tmp_path, adv_sidecar_script)
    try:
        urls: list[str] = []
        errors: list[Exception] = []

        def worker() -> None:
            try:
                urls.append(supervisor.ensure_ready().base_url)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert errors == []
        assert len(set(urls)) == 1
        diagnostics = supervisor.diagnostics()
        assert diagnostics["starts"] == 1
        assert diagnostics["state"] == "ready"
        pid = _read_pid(pidfile)
        assert pid is not None and _pid_alive(pid)
    finally:
        supervisor.stop()


def test_concurrent_leases_single_process(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    supervisor, _pidfile = _make_supervisor(tmp_path, adv_sidecar_script)
    release_event = threading.Event()
    errors: list[Exception] = []
    try:

        def worker() -> None:
            try:
                lease = supervisor.begin_activity()
                try:
                    assert release_event.wait(timeout=30)
                finally:
                    lease.release()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for thread in threads:
            thread.start()
        # Leases increment before startup completes, so synchronize
        # on READY + all leases held before asserting single start.
        assert _wait_for(
            lambda: (
                supervisor.state is SidecarState.READY
                and supervisor.diagnostics()["active_leases"] == 6
            )
        )
        assert supervisor.diagnostics()["starts"] == 1
        release_event.set()
        for thread in threads:
            thread.join(timeout=30)
        assert errors == []
        assert supervisor.diagnostics()["active_leases"] == 0
        assert supervisor.diagnostics()["starts"] == 1
    finally:
        release_event.set()
        supervisor.stop()


def test_hard_kill_then_cold_wake_recovers(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    supervisor, provider = _provider_for(tmp_path, adv_sidecar_script)
    # _provider_for hid the pidfile; recover it from the supervisor's env.
    pidfile = Path(supervisor._extra_env["FAKE_SIDECAR_PIDFILE"])
    try:
        assert provider.generate("hello") == "The test passed. ✓"
        pid = _read_pid(pidfile)
        assert pid is not None and _pid_alive(pid)
        os.kill(pid, signal.SIGKILL)
        assert _wait_proc_exited(supervisor)
        diagnostics = supervisor.diagnostics()
        assert diagnostics["state"] == "failed"
        assert diagnostics["model_resident"] is False
        assert diagnostics["starts"] == 1
        # A later request cold-wakes a fresh owned process.
        assert provider.generate("again") == "The test passed. ✓"
        after = supervisor.diagnostics()
        assert after["starts"] == 2
        assert after["state"] == "ready"
        assert after["model_resident"] is True
    finally:
        supervisor.stop()


def test_crash_after_first_chunk_no_fabricated_completion(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    supervisor, provider = _provider_for(
        tmp_path, adv_sidecar_script, chat="crash-after-first"
    )
    try:
        pieces: list[str] = []
        with pytest.raises(LlamaCppError):
            for chunk in provider.generate_stream("hello"):
                assert chunk.done is False
                pieces.append(chunk.text)
        assert "".join(pieces) == "The "
        assert supervisor.diagnostics()["active_leases"] == 0
        assert _wait_proc_exited(supervisor)
        diagnostics = supervisor.diagnostics()
        assert diagnostics["model_resident"] is False
        assert diagnostics["state"] == "failed"
    finally:
        supervisor.stop()


def test_crash_before_first_chunk_releases_and_reconciles(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    supervisor, provider = _provider_for(
        tmp_path, adv_sidecar_script, chat="crash-before-first"
    )
    try:
        with pytest.raises((LlamaCppError, urllib.error.URLError, OSError)):
            list(provider.generate_stream("hello"))
        assert supervisor.diagnostics()["active_leases"] == 0
        assert _wait_proc_exited(supervisor)
        assert supervisor.diagnostics()["model_resident"] is False
    finally:
        supervisor.stop()


def test_natural_early_exit_fails_bounded_and_reconciles(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    supervisor, _pidfile = _make_supervisor(
        tmp_path, adv_sidecar_script, mode="exit-fast"
    )
    try:
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        diagnostics = supervisor.diagnostics()
        assert diagnostics["model_resident"] is False
        assert diagnostics["state"] == "failed"
        first_starts = diagnostics["starts"]
        assert 1 <= first_starts <= 3  # bounded by max_restart_attempts=3
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        # Latched/bounded: a second failure cycle cannot grow starts
        # without limit.
        assert supervisor.diagnostics()["starts"] <= first_starts + 3
    finally:
        supervisor.stop()


def test_idle_zero_keeps_resident(tmp_path: Path, adv_sidecar_script: Path) -> None:
    supervisor, pidfile = _make_supervisor(tmp_path, adv_sidecar_script)
    try:
        supervisor.ensure_ready()
        pid = _read_pid(pidfile)
        assert pid is not None and _pid_alive(pid)
        time.sleep(0.5)
        diagnostics = supervisor.diagnostics()
        assert diagnostics["state"] == "ready"
        assert diagnostics["model_resident"] is True
        assert diagnostics["idle_unload_enabled"] is False
        assert diagnostics["idle_unloads"] == 0
        assert _pid_alive(pid)
    finally:
        supervisor.stop()


def test_foreign_port_collision_fails_bounded(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    supervisor, _pidfile = _make_supervisor(
        tmp_path,
        adv_sidecar_script,
        extra_env={"FAKE_SIDECAR_FORCE_PORT": str(port)},
        max_restart_attempts=2,
        startup_timeout_seconds=5.0,
    )
    try:
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        diagnostics = supervisor.diagnostics()
        assert diagnostics["model_resident"] is False
        assert diagnostics["starts"] <= 3
    finally:
        supervisor.stop()
        sock.close()


def test_no_props_ownership_fails_honestly(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    supervisor, _pidfile = _make_supervisor(
        tmp_path,
        adv_sidecar_script,
        mode="no-props",
        startup_timeout_seconds=3.0,
        max_restart_attempts=1,
    )
    try:
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        assert supervisor.diagnostics()["model_resident"] is False
    finally:
        supervisor.stop()


def test_stop_after_crash_idempotent_and_terminal(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    supervisor, pidfile = _make_supervisor(tmp_path, adv_sidecar_script)
    try:
        supervisor.ensure_ready()
        pid = _read_pid(pidfile)
        assert pid is not None
        os.kill(pid, signal.SIGKILL)
        assert _wait_proc_exited(supervisor)
        supervisor.stop()
        supervisor.stop()
        assert supervisor.state is SidecarState.STOPPED
        assert supervisor.diagnostics()["model_resident"] is False
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
    finally:
        supervisor.stop()


def test_provider_stream_abandoned_early_releases_lease(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    supervisor, provider = _provider_for(tmp_path, adv_sidecar_script)
    try:
        stream = provider.generate_stream("hello")
        first = next(stream)
        assert first.text == "The "
        stream.close()
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_kill_during_held_lease_then_release_is_safe(
    tmp_path: Path, adv_sidecar_script: Path
) -> None:
    # Lease held across a hard kill: releasing afterwards must not
    # raise, resurrect, or report residency.
    supervisor, pidfile = _make_supervisor(tmp_path, adv_sidecar_script)
    try:
        lease = supervisor.begin_activity()
        pid = _read_pid(pidfile)
        assert pid is not None
        os.kill(pid, signal.SIGKILL)
        assert _wait_proc_exited(supervisor)
        lease.release()  # must not raise
        diagnostics = supervisor.diagnostics()
        assert diagnostics["active_leases"] == 0
        assert diagnostics["model_resident"] is False
    finally:
        supervisor.stop()


_ = Any  # silence unused-import style checkers if Any unused above
