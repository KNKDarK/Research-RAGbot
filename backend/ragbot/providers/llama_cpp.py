"""Embedded llama.cpp generation provider (migration §4).

Speaks the pinned runtime's OpenAI-compatible streaming API
(``POST /v1/chat/completions``, ``stream=true``) on the supervisor's
loopback instance, preserving the existing :class:`GenerationProvider`
interface. Content is concatenated exactly; reasoning fields are never
emitted as answer text; nothing is fabricated after EOF/failure and a
request is never replayed after partial output. Oversized prompts
fail closed with ``CONTEXT_BUDGET_EXCEEDED`` before generation.
"""

from __future__ import annotations

import codecs
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Protocol

from ragbot.config import Settings
from ragbot.providers.base import GenerationChunk
from ragbot.runtime.supervisor import (
    LaunchOptions,
    RuntimeHandle,
    SidecarSupervisor,
    detect_cpu_threads,
)

logger = logging.getLogger("ragbot.providers.llama_cpp")

__all__ = [
    "CHAT_OVERHEAD_RESERVE_TOKENS",
    "ContextBudgetExceeded",
    "LlamaCppError",
    "LlamaCppGenerationProvider",
    "LlamaCppUnavailable",
    "SSEChatParser",
]

#: Conservative reserve for chat-template/system overhead not present
#: in the tokenized rendered prompt.
CHAT_OVERHEAD_RESERVE_TOKENS = 256


def _bounded(text: str, limit: int = 200) -> str:
    cleaned = "".join(ch if ch.isprintable() or ch == " " else " " for ch in text)
    return " ".join(cleaned.split())[:limit]


class LlamaCppError(RuntimeError):
    """Provider/protocol failure with a bounded message."""

    code = "provider_error"

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class LlamaCppUnavailable(LlamaCppError):
    code = "provider_unavailable"


class ContextBudgetExceeded(LlamaCppError):
    """Prompt cannot fit the configured context; never truncated."""

    code = "CONTEXT_BUDGET_EXCEEDED"

    def __init__(
        self,
        message: str,
        *,
        required_tokens: int | None = None,
        available_tokens: int | None = None,
    ) -> None:
        super().__init__(_bounded(message))
        self.required_tokens = required_tokens
        self.available_tokens = available_tokens


class _StreamResponse(Protocol):
    def iter_chunks(self) -> Iterator[bytes]: ...

    def close(self) -> None: ...


class _UrllibStreamResponse:
    def __init__(self, response: Any) -> None:
        self._response = response

    def iter_chunks(self) -> Iterator[bytes]:
        while True:
            chunk = self._response.read(8192)
            if not chunk:
                return
            yield chunk

    def close(self) -> None:
        try:
            self._response.close()
        except Exception:
            logger.debug("stream close failed", exc_info=True)


class SSEChatParser:
    """Incremental parser for OpenAI-compatible SSE chat streams.

    Handles arbitrary byte fragmentation (including split UTF-8),
    LF/CRLF framing, comments, empty deltas, multiple records per
    read, ``[DONE]``, provider error payloads, and malformed JSON.
    Reasoning deltas are dropped, never emitted as content.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._buffer = ""
        self._done = False
        self._usage: dict[str, Any] = {}
        self._finish_reason: str | None = None

    @property
    def saw_done(self) -> bool:
        return self._done

    def feed(self, text: str) -> list[GenerationChunk]:
        self._buffer += text
        chunks: list[GenerationChunk] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            chunks.extend(self._process_line(line.rstrip("\r")))
        return chunks

    def feed_bytes(self, raw: bytes) -> list[GenerationChunk]:
        return self.feed(self._decoder.decode(raw))

    def finish(self) -> GenerationChunk:
        """Flush the decoder/buffer; require ``[DONE]`` (never fabricate)."""
        tail = self._decoder.decode(b"", final=True)
        if tail:
            self.feed(tail)
        if self._buffer.strip():
            pending, self._buffer = self._buffer, ""
            self._process_line(pending.rstrip("\r"))
        if not self._done:
            raise LlamaCppError("stream ended before [DONE] (unexpected EOF)")
        info: dict[str, Any] = {}
        if self._usage:
            info["usage"] = dict(self._usage)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = self._usage.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    info[key] = value
        if self._finish_reason:
            info["finish_reason"] = self._finish_reason
        return GenerationChunk(text="", done=True, info=info)

    def _process_line(self, line: str) -> list[GenerationChunk]:
        if not line or line.startswith(":"):
            return []
        if not line.startswith("data:"):
            return []
        payload = line[len("data:") :]
        payload = payload.removeprefix(" ")
        if payload.strip() == "[DONE]":
            self._done = True
            return []
        try:
            record = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise LlamaCppError("malformed JSON in provider stream") from exc
        if not isinstance(record, dict):
            raise LlamaCppError("unexpected provider stream record")
        error = record.get("error")
        if error:
            message = ""
            if isinstance(error, dict):
                raw_message = error.get("message")
                if isinstance(raw_message, str):
                    message = raw_message
            elif isinstance(error, str):
                message = error
            detail = _bounded(message or "provider error")
            if "context" in detail.lower():
                raise ContextBudgetExceeded(
                    f"provider rejected request context: {detail}"
                )
            raise LlamaCppUnavailable(f"provider error: {detail}")
        usage = record.get("usage")
        if isinstance(usage, dict):
            self._usage = usage
        choices = record.get("choices")
        if not isinstance(choices, list) or not choices:
            return []
        first = choices[0]
        if not isinstance(first, dict):
            return []
        finish = first.get("finish_reason")
        if isinstance(finish, str) and finish:
            self._finish_reason = finish
        delta = first.get("delta")
        if not isinstance(delta, dict):
            message_delta = first.get("message")
            delta = message_delta if isinstance(message_delta, dict) else {}
        content = delta.get("content")  # reasoning_content intentionally ignored
        if content is None or content == "":
            return []
        if not isinstance(content, str):
            raise LlamaCppError("provider stream content delta is not text")
        return [GenerationChunk(text=content)]


class LlamaCppGenerationProvider:
    """GenerationProvider over the app-owned llama.cpp sidecar."""

    PROFILE_OPTION_KEYS = frozenset(
        {
            "num_ctx",
            "num_predict",
            "temperature",
            "batch_size",
            "micro_batch_size",
            "n_gpu_layers",
            "mmap",
        }
    )
    LAUNCH_OPTION_KEYS = frozenset(
        {"num_ctx", "batch_size", "micro_batch_size", "n_gpu_layers", "mmap"}
    )

    def __init__(
        self,
        supervisor: SidecarSupervisor,
        settings: Settings,
        *,
        stream_opener: Callable[..., _StreamResponse] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._supervisor = supervisor
        self._settings = settings
        self._stream_opener = stream_opener or self._default_stream_opener
        self._clock = clock
        self._profile_options: dict[str, Any] = {}
        self._cpu_threads, self._cpu_threads_source = detect_cpu_threads(
            settings.cpu_threads
        )

    # -- profile options -----------------------------------------------------------

    def set_profile_options(self, options: Mapping[str, Any] | None) -> dict[str, Any]:
        """Replace requested options (allowlist-enforced, typed)."""
        incoming = dict(options or {})
        for key, value in incoming.items():
            if key not in self.PROFILE_OPTION_KEYS:
                raise TypeError(f"profile option {key!r} is not allowlisted")
            if key == "temperature":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError("temperature must be a number")
                if not 0.0 <= float(value) <= 2.0:
                    raise ValueError("temperature must be within [0, 2]")
            elif key == "mmap":
                if not isinstance(value, bool):
                    raise TypeError("mmap must be a boolean")
            else:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"{key} must be an integer")
                if key == "n_gpu_layers":
                    if value < 0:
                        raise ValueError("n_gpu_layers must be >= 0")
                elif value <= 0:
                    raise ValueError(f"{key} must be > 0")
        self._profile_options = incoming
        return self.generation_options()

    def generation_options(self) -> dict[str, Any]:
        """Effective requested options (settings defaults + profile)."""
        settings = self._settings
        merged: dict[str, Any] = {
            "num_ctx": settings.num_ctx,
            "num_predict": settings.num_predict,
            "temperature": settings.temperature,
            "batch_size": settings.llama_batch_size,
            "micro_batch_size": settings.llama_micro_batch_size,
            "n_gpu_layers": 0,
            "mmap": settings.llama_mmap_enabled,
        }
        merged.update(self._profile_options)
        return merged

    def profile_options(self) -> dict[str, Any]:
        return dict(self._profile_options)

    def desired_launch_options(self) -> LaunchOptions:
        effective = self.generation_options()
        return LaunchOptions(
            context_tokens=int(effective["num_ctx"]),
            batch_size=int(effective["batch_size"]),
            micro_batch_size=int(effective["micro_batch_size"]),
            mmap_enabled=bool(effective["mmap"]),
            requested_gpu_layers=int(effective["n_gpu_layers"]),
            cpu_threads=self._cpu_threads,
        )

    @property
    def cpu_threads_source(self) -> str:
        return self._cpu_threads_source

    @property
    def model_id(self) -> str | None:
        return self._supervisor.model_id

    @property
    def supervisor(self) -> SidecarSupervisor:
        return self._supervisor

    # -- context budget -------------------------------------------------------------

    @staticmethod
    def _estimate_tokens(prompt: str) -> int:
        # Conservative: ~3 UTF-8 bytes/token overestimates English
        # (~4 chars/token) and stays safe for denser scripts.
        return max(1, (len(prompt.encode("utf-8")) + 2) // 3)

    def _check_budget(
        self, prompt_tokens: int, options: Mapping[str, Any], *, exact: bool
    ) -> None:
        available = int(options["num_ctx"]) - int(options["num_predict"])
        required = prompt_tokens + CHAT_OVERHEAD_RESERVE_TOKENS
        if required > available:
            kind = "tokenized" if exact else "estimated"
            raise ContextBudgetExceeded(
                f"prompt exceeds the {options['num_ctx']}-token context "
                f"({kind} prompt tokens {prompt_tokens} + "
                f"reserved output {options['num_predict']} + chat reserve "
                f"{CHAT_OVERHEAD_RESERVE_TOKENS} > context budget)",
                required_tokens=required,
                available_tokens=available,
            )

    # -- transport --------------------------------------------------------------------

    def _default_stream_opener(
        self, url: str, *, headers: Mapping[str, str], body: bytes, timeout: float
    ) -> _StreamResponse:
        request = urllib.request.Request(
            url, data=body, headers=dict(headers), method="POST"
        )
        response = urllib.request.urlopen(request, timeout=timeout)
        return _UrllibStreamResponse(response)

    def _open_chat(
        self, handle: RuntimeHandle, payload: dict[str, Any], timeout: float
    ) -> _StreamResponse:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {handle.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        try:
            return self._stream_opener(
                f"{handle.base_url}/v1/chat/completions",
                headers=headers,
                body=body,
                timeout=timeout,
            )
        except urllib.error.HTTPError as exc:
            detail = self._read_error_body(exc)
            if exc.code == 400 and "context" in detail.lower():
                raise ContextBudgetExceeded(
                    f"provider rejected request context (HTTP 400): {detail}"
                ) from exc
            raise LlamaCppUnavailable(
                f"provider HTTP {exc.code}: {detail}", status=exc.code
            ) from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise LlamaCppUnavailable(f"cannot reach embedded runtime: {exc}") from exc

    @staticmethod
    def _read_error_body(exc: urllib.error.HTTPError) -> str:
        try:
            raw = exc.read() if hasattr(exc, "read") else b""
        except Exception:  # noqa: BLE001 - error detail is best-effort
            raw = b""
        if isinstance(raw, bytes):
            text = raw.decode("utf-8", "replace")
        else:
            text = str(raw)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                error = parsed.get("error")
                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    return _bounded(error["message"])
                if isinstance(error, str):
                    return _bounded(error)
        except ValueError:
            pass
        return _bounded(text) or "request failed"

    def _tokenize(
        self, handle: RuntimeHandle, prompt: str, timeout: float
    ) -> int | None:
        """Exact runtime token count when /tokenize is available."""
        body = json.dumps({"content": prompt}).encode("utf-8")
        request = urllib.request.Request(
            f"{handle.base_url}/tokenize",
            data=body,
            headers={
                "Authorization": f"Bearer {handle.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, OSError, ValueError):
            return None
        tokens = data.get("tokens") if isinstance(data, dict) else None
        if isinstance(tokens, list):
            return len(tokens)
        return None

    # -- generation ---------------------------------------------------------------------

    def generate(self, prompt: str) -> str:
        return "".join(
            chunk.text for chunk in self.generate_stream(prompt) if not chunk.done
        )

    def generate_stream(self, prompt: str) -> Iterator[GenerationChunk]:
        options = self.generation_options()
        # Conservative pre-check before waking the sidecar for a
        # prompt that plainly cannot fit.
        self._check_budget(self._estimate_tokens(prompt), options, exact=False)
        lease = self._supervisor.begin_activity()
        try:
            handle = lease.handle
            timeout = self._settings.generation_timeout_seconds
            exact_tokens = self._tokenize(handle, prompt, timeout)
            if exact_tokens is not None:
                self._check_budget(exact_tokens, options, exact=True)
            model_id = self._supervisor.model_id or handle.model_id
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
                "temperature": float(options["temperature"]),
                "max_tokens": int(options["num_predict"]),
            }
            response = self._open_chat(handle, payload, timeout)
            parser = SSEChatParser()
            started = self._clock()
            first_at: float | None = None
            try:
                for raw in response.iter_chunks():
                    if self._clock() - started > timeout:
                        raise LlamaCppUnavailable(
                            "generation exceeded the configured timeout"
                        )
                    for chunk in parser.feed_bytes(raw):
                        if first_at is None:
                            first_at = self._clock()
                        yield chunk
                terminal = parser.finish()
            finally:
                response.close()
            info = dict(terminal.info)
            ended = self._clock()
            info["app_measured_total_ms"] = round((ended - started) * 1000.0, 3)
            if first_at is not None:
                info["app_measured_ttft_ms"] = round((first_at - started) * 1000.0, 3)
            yield GenerationChunk(text=terminal.text, done=True, info=info)
        finally:
            lease.release()
