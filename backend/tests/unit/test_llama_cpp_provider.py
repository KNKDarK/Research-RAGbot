"""§4 provider transport tests (stub opener + fake popen supervisor).

Covers the launch-security contract (arg array, ``shell=False``,
loopback bind, per-launch secret, instance env), lease lifetime
during streaming (including generator-close cancellation), the
fail-closed context budget (estimated and exact paths), HTTP
error mapping, and the profile-options allowlist. The real
subprocess path is covered by ``test_supervisor_sidecar.py``.
"""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from ragbot.config import Settings
from ragbot.providers.llama_cpp import (
    ContextBudgetExceeded,
    LlamaCppError,
    LlamaCppGenerationProvider,
    LlamaCppUnavailable,
)
from ragbot.runtime.supervisor import LaunchOptions, SidecarSupervisor


class _FakeProc:
    pid = 424242

    def __init__(self) -> None:
        self.stdout = io.BytesIO(b"")
        self.stderr = io.BytesIO(b"")
        self.returncode: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class _RecordingPopen:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.proc = _FakeProc()

    def __call__(self, argv: Any, **kwargs: Any) -> _FakeProc:
        self.calls.append({"argv": list(argv), "kwargs": dict(kwargs)})
        return self.proc


class _StubResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    def iter_chunks(self) -> Any:
        yield from self._chunks

    def close(self) -> None:
        self.closed = True


class _Opener:
    def __init__(
        self,
        response: _StubResponse | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, **kwargs: Any) -> _StubResponse:
        self.calls.append({"url": url, **kwargs})
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


def _sse(content: str) -> bytes:
    record = {"choices": [{"delta": {"content": content}}]}
    return f"data: {json.dumps(record)}\n".encode()


def _full_stream() -> _StubResponse:
    usage = {
        "choices": [{"delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
    return _StubResponse(
        [
            _sse("Hel"),
            _sse("lo"),
            f"data: {json.dumps(usage)}\n".encode(),
            b"data: [DONE]\n",
        ]
    )


def _make_provider(
    tmp_path: Path, opener: _Opener
) -> tuple[SidecarSupervisor, _RecordingPopen, LlamaCppGenerationProvider]:
    popen = _RecordingPopen()
    supervisor = SidecarSupervisor(
        executable=tmp_path / "llama-server",
        model_path=tmp_path / "model.gguf",
        model_id="fake-model-q4",
        launch_options=LaunchOptions(cpu_threads=2),
        artifact_ok=True,
        idle_unload_seconds=0.0,
        health_checker=lambda handle: True,
        popen_factory=popen,
    )
    settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "data")})
    provider = LlamaCppGenerationProvider(
        supervisor, settings, stream_opener=opener, clock=lambda: 1000.0
    )
    return supervisor, popen, provider


def test_happy_stream_payload_and_info(tmp_path: Path) -> None:
    opener = _Opener(response=_full_stream())
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        chunks = list(provider.generate_stream("Say hello"))
        assert "".join(c.text for c in chunks if not c.done) == "Hello"
        done = chunks[-1]
        assert done.done
        assert done.info["prompt_tokens"] == 5
        assert done.info["completion_tokens"] == 3
        assert done.info["finish_reason"] == "stop"
        assert "app_measured_total_ms" in done.info
        assert len(opener.calls) == 1
        call = opener.calls[0]
        assert call["url"].endswith("/v1/chat/completions")
        assert call["url"].startswith("http://127.0.0.1:")
        payload = json.loads(call["body"].decode("utf-8"))
        assert payload["stream"] is True
        assert payload["model"] == "fake-model-q4"
        assert payload["max_tokens"] == 768
        assert payload["temperature"] == 0.1
        assert call["headers"]["Authorization"].startswith("Bearer ")
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_generate_joins_content(tmp_path: Path) -> None:
    opener = _Opener(response=_full_stream())
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        assert provider.generate("Say hello") == "Hello"
    finally:
        supervisor.stop()


def test_launch_security_argv_and_env(tmp_path: Path) -> None:
    opener = _Opener(response=_full_stream())
    supervisor, popen, _provider = _make_provider(tmp_path, opener)
    try:
        handle = supervisor.ensure_ready()
        assert len(popen.calls) == 1
        call = popen.calls[0]
        argv = call["argv"]
        kwargs = call["kwargs"]
        assert kwargs["shell"] is False
        assert argv[0] == str(tmp_path / "llama-server")
        assert argv[argv.index("--host") + 1] == "127.0.0.1"
        assert argv[argv.index("--parallel") + 1] == "1"
        assert argv[argv.index("--ctx-size") + 1] == "4096"
        assert argv[argv.index("--n-gpu-layers") + 1] == "0"
        assert "--mmap" in argv
        api_key = argv[argv.index("--api-key") + 1]
        assert len(api_key) == 64
        assert all(c in "0123456789abcdef" for c in api_key)
        assert kwargs["env"]["RAGBOT_INSTANCE_ID"] == handle.instance_id
        assert "--model" in argv
        assert str(tmp_path / "model.gguf") in argv
    finally:
        supervisor.stop()


def test_lease_held_during_stream_and_released_on_close(tmp_path: Path) -> None:
    response = _StubResponse([_sse("one"), _sse("two"), b"data: [DONE]\n"])
    opener = _Opener(response=response)
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        stream = provider.generate_stream("hello")
        first = next(stream)
        assert first.text == "one"
        assert supervisor.diagnostics()["active_leases"] == 1
        stream.close()  # cancellation
        assert supervisor.diagnostics()["active_leases"] == 0
        assert response.closed is True
    finally:
        supervisor.stop()


def test_oversized_prompt_fails_closed_without_waking_sidecar(
    tmp_path: Path,
) -> None:
    opener = _Opener(response=_full_stream())
    supervisor, popen, provider = _make_provider(tmp_path, opener)
    try:
        prompt = "x" * 20_000
        with pytest.raises(ContextBudgetExceeded) as caught:
            list(provider.generate_stream(prompt))
        expected_estimate = (len(prompt.encode("utf-8")) + 2) // 3
        assert caught.value.required_tokens == expected_estimate + 256
        assert caught.value.available_tokens == 4096 - 768
        assert caught.value.code == "CONTEXT_BUDGET_EXCEEDED"
        assert opener.calls == []
        assert popen.calls == []  # sidecar never launched
        assert supervisor.diagnostics()["starts"] == 0
    finally:
        supervisor.stop()


def test_exact_tokenize_count_enforced_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opener = _Opener(response=_full_stream())
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        monkeypatch.setattr(provider, "_tokenize", lambda handle, prompt, timeout: 4000)
        with pytest.raises(ContextBudgetExceeded, match="tokenized"):
            list(provider.generate_stream("tiny prompt"))
        assert opener.calls == []  # chat never opened
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def _http_error(status: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "http://127.0.0.1:9/v1/chat/completions",
        status,
        "error",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(body),
    )


def test_http_400_context_error_maps_to_budget(tmp_path: Path) -> None:
    body = b'{"error": {"message": "n_ctx exceeded: context length too large"}}'
    opener = _Opener(error=_http_error(400, body))
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        with pytest.raises(ContextBudgetExceeded):
            list(provider.generate_stream("hello"))
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_http_500_maps_to_unavailable_with_status(tmp_path: Path) -> None:
    body = b'{"error": {"message": "server on fire"}}'
    opener = _Opener(error=_http_error(500, body))
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        with pytest.raises(LlamaCppUnavailable) as caught:
            list(provider.generate_stream("hello"))
        assert caught.value.status == 500
        assert "server on fire" in str(caught.value)
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_connection_failure_maps_to_unavailable(tmp_path: Path) -> None:
    opener = _Opener(error=urllib.error.URLError("connection refused"))
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        with pytest.raises(LlamaCppUnavailable):
            list(provider.generate_stream("hello"))
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_eof_without_done_mid_stream_raises_and_releases(tmp_path: Path) -> None:
    opener = _Opener(response=_StubResponse([_sse("partial")]))
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        with pytest.raises(LlamaCppError, match="before \\[DONE\\]"):
            list(provider.generate_stream("hello"))
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_profile_options_allowlist_and_defaults(tmp_path: Path) -> None:
    opener = _Opener(response=_full_stream())
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        defaults = provider.generation_options()
        assert defaults["num_ctx"] == 4096
        assert defaults["num_predict"] == 768
        assert defaults["temperature"] == 0.1
        assert defaults["n_gpu_layers"] == 0
        assert defaults["mmap"] is True

        merged = provider.set_profile_options(
            {"temperature": 0.5, "num_predict": 128, "n_gpu_layers": 0}
        )
        assert merged["temperature"] == 0.5
        assert merged["num_predict"] == 128
        assert provider.desired_launch_options().context_tokens == 4096

        with pytest.raises(TypeError):
            provider.set_profile_options({"ollama_num_gpu": 12})
        with pytest.raises(ValueError):
            provider.set_profile_options({"temperature": 3.0})
        with pytest.raises(ValueError):
            provider.set_profile_options({"n_gpu_layers": -1})
        with pytest.raises(TypeError):
            provider.set_profile_options({"mmap": "yes"})  # type: ignore[dict-item]
        with pytest.raises(TypeError):
            provider.set_profile_options({"num_ctx": "4096"})  # type: ignore[dict-item]
        # Failed updates leave the previous options intact.
        assert provider.generation_options()["temperature"] == 0.5
    finally:
        supervisor.stop()


def test_model_id_delegates_to_supervisor(tmp_path: Path) -> None:
    opener = _Opener(response=_full_stream())
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        assert provider.model_id == "fake-model-q4"
        assert provider.supervisor is supervisor
    finally:
        supervisor.stop()
