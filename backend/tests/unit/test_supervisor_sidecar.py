"""§3 supervisor tests against a REAL fake sidecar subprocess.

A small Python HTTP server stands in for ``llama-server``: it
serves ``/health`` + ``/props`` (ownership proof), ``/v1/chat/
completions`` SSE, and ``/tokenize``. Behavior is selected by env
vars (mode / chat flavor / delay). These tests prove actual
process lifecycle: delayed readiness, wrong-instance rejection,
one process under concurrency, idle unload by real termination,
cold wake, no unload under lease, crash restart + latching,
forced termination, and shutdown from every state — with no
surviving children. Nothing is downloaded; the "model" is a
tiny placeholder file.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from ragbot.config import Settings
from ragbot.providers.llama_cpp import (
    ContextBudgetExceeded,
    LlamaCppError,
    LlamaCppGenerationProvider,
)
from ragbot.runtime.bundle import MODEL_BLOCKED
from ragbot.runtime.supervisor import (
    ArtifactBlockedError,
    LaunchOptions,
    SidecarState,
    SidecarSupervisor,
    SidecarUnavailable,
)

FAKE_SIDECAR_SOURCE = r"""
import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = {}
for _i, _arg in enumerate(sys.argv[1:]):
    if _arg.startswith("--") and _i + 2 <= len(sys.argv):
        ARGS[_arg] = sys.argv[_i + 2] if _i + 2 < len(sys.argv) else ""

MODE = os.environ.get("FAKE_SIDECAR_MODE", "ready")
CHAT = os.environ.get("FAKE_SIDECAR_CHAT", "ok")
DELAY = float(os.environ.get("FAKE_SIDECAR_DELAY", "0.8"))
PIDFILE = os.environ.get("FAKE_SIDECAR_PIDFILE", "")

if PIDFILE:
    with open(PIDFILE, "w", encoding="utf-8") as _handle:
        _handle.write(str(os.getpid()))

if MODE == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

if MODE == "exit-fast":
    sys.stderr.write("fake sidecar boom\n")
    sys.stderr.flush()
    sys.exit(3)

if MODE == "never-ready":
    while True:
        time.sleep(3600)

if MODE == "delayed":
    time.sleep(DELAY)


def _sse(payloads):
    lines = []
    for payload in payloads:
        if payload == "[DONE]":
            lines.append("data: [DONE]\n")
        else:
            lines.append("data: " + json.dumps(payload) + "\n")
    return "".join(lines).encode("utf-8")


def _chat_body():
    if CHAT == "crash-after-first":
        return _sse([{"choices": [{"delta": {"content": "The "}}]}])
    if CHAT == "eof":
        return _sse([{"choices": [{"delta": {"content": "partial "}}]}])
    if CHAT == "malformed":
        good = _sse([{"choices": [{"delta": {"content": "ok "}}]}])
        return good + b"data: {broken-json\n" + _sse(["[DONE]"])
    return b": fake sidecar stream\n" + _sse([
        {"choices": [{"delta": {"reasoning_content": "hidden reasoning"}}]},
        {"choices": [{"delta": {"content": "The "}}]},
        {"choices": [{"delta": {"content": "test "}}]},
        {"choices": [{"delta": {"content": "passed. \u2713"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}},
        "[DONE]",
    ])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok"})
        elif self.path == "/props" and MODE == "no-props":
            self._json({"error": "no props here"}, status=404)
        elif self.path == "/props":
            model_path = ARGS.get("--model", "")
            if MODE == "wrong-model":
                model_path = "/fake/someone-else.gguf"
            self._json({"model_path": model_path,
                        "default_generation_settings": {"n_ctx": 4096}})
        else:
            self._json({"error": "not found"}, status=404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            payload = {}
        if self.path == "/tokenize":
            content = str(payload.get("content", ""))
            count = max(1, len(content.encode("utf-8")))
            self._json({"tokens": [0] * count})
            return
        if self.path == "/v1/chat/completions":
            if CHAT == "crash-before-first":
                os._exit(4)
            body = _chat_body()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            if CHAT == "crash-after-first":
                os._exit(4)
            return
        self._json({"error": "not found"}, status=404)


port = int(os.environ.get("FAKE_SIDECAR_FORCE_PORT") or ARGS.get("--port", "0"))
server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
server.daemon_threads = True
server.serve_forever()
"""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_for(predicate: Any, timeout: float = 5.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _read_pid(pidfile: Path) -> int | None:
    try:
        return int(pidfile.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


@pytest.fixture()
def sidecar_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake_sidecar.py"
    script.write_text(FAKE_SIDECAR_SOURCE, encoding="utf-8")
    (tmp_path / "model.gguf").write_bytes(b"GGUF" + b"fake" * 16)
    return script


def _make_supervisor(
    tmp_path: Path,
    script: Path,
    *,
    mode: str | None = "ready",
    extra_env: dict[str, str] | None = None,
    **kwargs: Any,
) -> tuple[SidecarSupervisor, Path]:
    pidfile = tmp_path / "sidecar.pid"
    env: dict[str, str] = {"FAKE_SIDECAR_PIDFILE": str(pidfile)}
    if mode is not None:
        env["FAKE_SIDECAR_MODE"] = mode
    env.update(extra_env or {})
    params: dict[str, Any] = {
        "idle_unload_seconds": 0.0,
        "startup_timeout_seconds": 10.0,
        "shutdown_timeout_seconds": 1.0,
        "max_restart_attempts": 3,
        "health_interval_seconds": 0.05,
    }
    params.update(kwargs)
    supervisor = SidecarSupervisor(
        executable=Path(sys.executable),
        executable_prefix=(str(script),),
        model_path=tmp_path / "model.gguf",
        model_id="fake-model-q4",
        launch_options=LaunchOptions(cpu_threads=2),
        artifact_ok=True,
        extra_env=env,
        **params,
    )
    return supervisor, pidfile


def test_delayed_readiness_eventually_ready(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, pidfile = _make_supervisor(
        tmp_path,
        sidecar_script,
        mode="delayed",
        extra_env={"FAKE_SIDECAR_DELAY": "0.8"},
    )
    try:
        started = time.monotonic()
        handle = supervisor.ensure_ready()
        elapsed = time.monotonic() - started
        assert elapsed >= 0.7  # waited out the delayed bind
        assert supervisor.state is SidecarState.READY
        assert handle.base_url.startswith("http://127.0.0.1:")
        pid = _read_pid(pidfile)
        assert pid is not None and _pid_alive(pid)
        diagnostics = supervisor.diagnostics()
        assert diagnostics["provider"] == "embedded_llamacpp"
        assert diagnostics["model_resident"] is True
        assert diagnostics["starts"] == 1
    finally:
        supervisor.stop()


def test_exit_fast_fails_bounded_then_latches(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, pidfile = _make_supervisor(
        tmp_path, sidecar_script, mode="exit-fast", max_restart_attempts=2
    )
    try:
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        assert supervisor.state is SidecarState.FAILED
        assert supervisor.diagnostics()["starts"] == 2
        pid = _read_pid(pidfile)
        assert pid is not None
        assert _wait_for(lambda: not _pid_alive(pid))
        # Latched: no new launch attempts until reset.
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        assert supervisor.diagnostics()["starts"] == 2
    finally:
        supervisor.stop()


def test_wrong_instance_never_becomes_ready(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, pidfile = _make_supervisor(
        tmp_path,
        sidecar_script,
        mode="wrong-model",
        startup_timeout_seconds=1.2,
        max_restart_attempts=1,
    )
    try:
        with pytest.raises(SidecarUnavailable, match="not ready"):
            supervisor.ensure_ready()
        assert supervisor.state is SidecarState.FAILED
        pid = _read_pid(pidfile)
        assert pid is not None
        assert _wait_for(lambda: not _pid_alive(pid), timeout=3.0)
    finally:
        supervisor.stop()


def test_never_ready_times_out_and_process_terminated(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, pidfile = _make_supervisor(
        tmp_path,
        sidecar_script,
        mode="never-ready",
        startup_timeout_seconds=1.0,
        max_restart_attempts=1,
    )
    try:
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        pid = _read_pid(pidfile)
        assert pid is not None
        assert _wait_for(lambda: not _pid_alive(pid), timeout=3.0)
    finally:
        supervisor.stop()


def test_concurrent_ready_single_process(tmp_path: Path, sidecar_script: Path) -> None:
    supervisor, _pidfile = _make_supervisor(
        tmp_path,
        sidecar_script,
        mode="delayed",
        extra_env={"FAKE_SIDECAR_DELAY": "0.6"},
    )
    barrier = threading.Barrier(8)
    handles: list[Any] = []
    errors: list[BaseException] = []

    def worker() -> None:
        barrier.wait(timeout=10)
        try:
            handles.append(supervisor.ensure_ready())
        except BaseException as exc:  # noqa: BLE001 - collected for assert
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        assert errors == []
        assert len(handles) == 8
        assert len({h.instance_id for h in handles}) == 1
        assert supervisor.diagnostics()["starts"] == 1
    finally:
        supervisor.stop()


def test_idle_unload_terminates_then_cold_wake(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, pidfile = _make_supervisor(
        tmp_path, sidecar_script, mode="ready", idle_unload_seconds=0.4
    )
    try:
        with supervisor.begin_activity():
            pid1 = _read_pid(pidfile)
        assert pid1 is not None and _pid_alive(pid1)
        assert _wait_for(lambda: supervisor.state is SidecarState.STOPPED, timeout=4.0)
        assert _wait_for(lambda: not _pid_alive(pid1), timeout=3.0)
        diagnostics = supervisor.diagnostics()
        assert diagnostics["idle_unloads"] == 1
        assert diagnostics["starts"] == 1
        assert diagnostics["wake_count"] == 0

        with supervisor.begin_activity():
            pid2 = _read_pid(pidfile)
        assert pid2 is not None and pid2 != pid1 and _pid_alive(pid2)
        diagnostics = supervisor.diagnostics()
        assert diagnostics["starts"] == 2
        assert diagnostics["wake_count"] == 1
    finally:
        supervisor.stop()


def test_no_idle_unload_while_lease_held(tmp_path: Path, sidecar_script: Path) -> None:
    supervisor, pidfile = _make_supervisor(
        tmp_path, sidecar_script, mode="ready", idle_unload_seconds=0.4
    )
    try:
        lease = supervisor.begin_activity()
        pid = _read_pid(pidfile)
        time.sleep(1.2)  # well past the idle timeout
        assert supervisor.state is SidecarState.READY
        assert pid is not None and _pid_alive(pid)
        assert supervisor.diagnostics()["idle_unloads"] == 0
        lease.release()
        assert _wait_for(lambda: supervisor.state is SidecarState.STOPPED, timeout=4.0)
    finally:
        supervisor.stop()


def test_crash_while_ready_restarts_on_next_activity(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, pidfile = _make_supervisor(tmp_path, sidecar_script, mode="ready")
    try:
        first = supervisor.ensure_ready()
        pid1 = _read_pid(pidfile)
        assert pid1 is not None
        os.kill(pid1, signal.SIGKILL)
        # Wait until the supervisor's own poll observes the death
        # (poll reaps the child; a zombie still answers kill(pid, 0)).
        proc = supervisor._proc
        assert proc is not None
        assert _wait_for(lambda: proc.poll() is not None, timeout=3.0)
        assert not _pid_alive(pid1)
        second = supervisor.ensure_ready()
        assert second.instance_id != first.instance_id
        assert supervisor.diagnostics()["starts"] == 2
        pid2 = _read_pid(pidfile)
        assert pid2 is not None and pid2 != pid1 and _pid_alive(pid2)
    finally:
        supervisor.stop()


def test_diagnostics_never_report_resident_after_unexpected_exit(
    tmp_path: Path, sidecar_script: Path
) -> None:
    # Acceptance (f): after the owned process exits unexpectedly,
    # public state/diagnostics must not keep reporting ready/resident
    # while awaiting the next ensure_ready poll.
    supervisor, pidfile = _make_supervisor(tmp_path, sidecar_script, mode="ready")
    try:
        supervisor.ensure_ready()
        assert supervisor.diagnostics()["model_resident"] is True
        pid = _read_pid(pidfile)
        assert pid is not None
        os.kill(pid, signal.SIGKILL)
        proc = supervisor._proc
        assert proc is not None
        assert _wait_for(lambda: proc.poll() is not None, timeout=3.0)
        assert not _pid_alive(pid)
        diagnostics = supervisor.diagnostics()
        assert diagnostics["model_resident"] is False
        assert diagnostics["state"] == "failed"
        assert supervisor.state is SidecarState.FAILED
    finally:
        supervisor.stop()


def test_shutdown_while_ready(tmp_path: Path, sidecar_script: Path) -> None:
    supervisor, pidfile = _make_supervisor(tmp_path, sidecar_script, mode="ready")
    supervisor.ensure_ready()
    pid = _read_pid(pidfile)
    supervisor.stop()
    assert supervisor.state is SidecarState.STOPPED
    assert pid is not None
    assert _wait_for(lambda: not _pid_alive(pid), timeout=3.0)
    with pytest.raises(SidecarUnavailable):
        supervisor.begin_activity()
    supervisor.stop()  # idempotent


def test_shutdown_during_startup(tmp_path: Path, sidecar_script: Path) -> None:
    supervisor, pidfile = _make_supervisor(
        tmp_path,
        sidecar_script,
        mode="delayed",
        extra_env={"FAKE_SIDECAR_DELAY": "5.0"},
        startup_timeout_seconds=30.0,
    )
    supervisor.start_background()
    assert _wait_for(lambda: _read_pid(pidfile) is not None, timeout=3.0)
    pid = _read_pid(pidfile)
    assert pid is not None and _pid_alive(pid)
    supervisor.stop()
    assert supervisor.state is SidecarState.STOPPED
    assert _wait_for(lambda: not _pid_alive(pid), timeout=4.0)


def test_stubborn_process_force_terminated_on_stop(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, pidfile = _make_supervisor(
        tmp_path, sidecar_script, mode="stubborn", shutdown_timeout_seconds=0.8
    )
    supervisor.ensure_ready()
    pid = _read_pid(pidfile)
    assert pid is not None and _pid_alive(pid)
    started = time.monotonic()
    supervisor.stop()
    assert time.monotonic() - started < 8.0
    assert _wait_for(lambda: not _pid_alive(pid), timeout=3.0)


def test_unload_now_blocked_by_lease(tmp_path: Path, sidecar_script: Path) -> None:
    supervisor, pidfile = _make_supervisor(tmp_path, sidecar_script, mode="ready")
    try:
        lease = supervisor.begin_activity()
        pid = _read_pid(pidfile)
        assert supervisor.unload_now() is False
        assert pid is not None and _pid_alive(pid)
        lease.release()
        assert supervisor.unload_now() is True
        assert supervisor.state is SidecarState.STOPPED
        assert _wait_for(lambda: not _pid_alive(pid), timeout=3.0)
    finally:
        supervisor.stop()


def test_artifact_blocked_never_launches(tmp_path: Path, sidecar_script: Path) -> None:
    supervisor = SidecarSupervisor(
        executable=Path(sys.executable),
        executable_prefix=(str(sidecar_script),),
        model_path=tmp_path / "model.gguf",
        model_id="fake-model-q4",
        launch_options=LaunchOptions(cpu_threads=2),
        artifact_ok=False,
        artifact_reasons=("generation_model: missing file",),
    )
    try:
        with pytest.raises(ArtifactBlockedError) as caught:
            supervisor.ensure_ready()
        assert caught.value.code == MODEL_BLOCKED
        assert supervisor.diagnostics()["starts"] == 0
        with pytest.raises(ArtifactBlockedError):
            supervisor.begin_activity()
    finally:
        supervisor.stop()


def test_latched_failure_reset_recovers_when_mode_fixed(
    tmp_path: Path, sidecar_script: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SIDECAR_MODE", "wrong-model")
    supervisor, pidfile = _make_supervisor(
        tmp_path,
        sidecar_script,
        mode=None,
        startup_timeout_seconds=1.0,
        max_restart_attempts=1,
    )
    try:
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        assert supervisor.state is SidecarState.FAILED
        monkeypatch.setenv("FAKE_SIDECAR_MODE", "ready")
        # Still latched until an explicit reset.
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        assert supervisor.diagnostics()["starts"] == 1
        supervisor.reset_failure()
        handle = supervisor.ensure_ready()
        assert handle.base_url.startswith("http://127.0.0.1:")
        pid = _read_pid(pidfile)
        assert pid is not None and _pid_alive(pid)
    finally:
        supervisor.stop()


def _provider_for(
    tmp_path: Path, script: Path, *, chat: str = "ok", **supervisor_kwargs: Any
) -> tuple[SidecarSupervisor, LlamaCppGenerationProvider]:
    supervisor, _pidfile = _make_supervisor(
        tmp_path,
        script,
        mode="ready",
        extra_env={"FAKE_SIDECAR_CHAT": chat},
        **supervisor_kwargs,
    )
    settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "data")})
    return supervisor, LlamaCppGenerationProvider(supervisor, settings)


def test_provider_streams_through_fake_sidecar(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, provider = _provider_for(tmp_path, sidecar_script)
    try:
        chunks = list(provider.generate_stream("Reply that the test passed."))
        text = "".join(c.text for c in chunks if not c.done)
        assert text == "The test passed. ✓"
        assert "hidden reasoning" not in text
        done = chunks[-1]
        assert done.done
        assert done.info["prompt_tokens"] == 9
        assert done.info["completion_tokens"] == 4
        assert "app_measured_total_ms" in done.info
        assert supervisor.diagnostics()["active_leases"] == 0
        assert supervisor.diagnostics()["starts"] == 1
    finally:
        supervisor.stop()


def test_provider_eof_without_done_raises_and_releases_lease(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, provider = _provider_for(tmp_path, sidecar_script, chat="eof")
    try:
        with pytest.raises(LlamaCppError, match="before \\[DONE\\]"):
            list(provider.generate_stream("hello"))
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_provider_malformed_stream_raises_and_releases_lease(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, provider = _provider_for(tmp_path, sidecar_script, chat="malformed")
    try:
        with pytest.raises(LlamaCppError, match="malformed JSON"):
            list(provider.generate_stream("hello"))
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_provider_exact_tokenize_budget_fails_closed(
    tmp_path: Path, sidecar_script: Path
) -> None:
    # Estimate ((3100+2)//3 = 1034) passes; the runtime counts one
    # token per byte (3100) → 3100 + 768 reserved + 256 reserve
    # exceeds the 4096 context → fail closed, tokenized numbers.
    supervisor, provider = _provider_for(tmp_path, sidecar_script)
    try:
        with pytest.raises(ContextBudgetExceeded) as caught:
            list(provider.generate_stream("x" * 3100))
        message = str(caught.value)
        assert "tokenized" in message
        assert caught.value.required_tokens == 3100 + 256
        assert caught.value.available_tokens == 4096 - 768
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_provider_cold_wakes_after_idle_unload(
    tmp_path: Path, sidecar_script: Path
) -> None:
    supervisor, provider = _provider_for(
        tmp_path, sidecar_script, idle_unload_seconds=0.4
    )
    try:
        first = provider.generate("hi")
        assert first == "The test passed. ✓"
        assert _wait_for(lambda: supervisor.state is SidecarState.STOPPED, timeout=4.0)
        second = provider.generate("hi again")
        assert second == "The test passed. ✓"
        diagnostics = supervisor.diagnostics()
        assert diagnostics["starts"] == 2
        assert diagnostics["wake_count"] == 1
        assert json.loads(json.dumps(diagnostics))["state"] in {
            "ready",
            "stopped",
        }
    finally:
        supervisor.stop()
