"""Phase 3 adversarial streaming fuzz + context-budget boundary tests.

Every byte-split point (LF and CRLF streams), seeded random chunk
boundaries, error-after-partial behavior, and exact/one-over budget
accounting. The provider harness is shared with
test_llama_cpp_provider (fake popen supervisor + stub opener).
"""

from __future__ import annotations

import io
import json
import random
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from ragbot.providers.llama_cpp import (
    ContextBudgetExceeded,
    LlamaCppError,
    LlamaCppUnavailable,
    SSEChatParser,
)
from tests.unit.test_llama_cpp_provider import _make_provider, _Opener, _StubResponse

_FULL_PIECES = ["café ", "→ résumé ", "✓ done"]


def _record(delta: dict[str, Any], **extra: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"choices": [{"delta": delta, "finish_reason": None}]}
    record.update(extra)
    return record


def _stream_bytes(*, crlf: bool = False) -> bytes:
    lines = [
        ": keep-alive",
        "data: "
        + json.dumps(_record({"reasoning_content": "hidden"}), ensure_ascii=False),
    ]
    for piece in _FULL_PIECES:
        lines.append(
            "data: " + json.dumps(_record({"content": piece}), ensure_ascii=False)
        )
    lines.append(
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 9,
                    "total_tokens": 20,
                },
            }
        )
    )
    lines.append("data: [DONE]")
    sep = "\r\n" if crlf else "\n"
    return (sep.join(lines) + sep).encode("utf-8")


def _run_parser(chunks: list[bytes]) -> tuple[str, Any]:
    parser = SSEChatParser()
    pieces: list[str] = []
    for chunk in chunks:
        pieces.extend(c.text for c in parser.feed_bytes(chunk))
    terminal = parser.finish()
    return "".join(pieces), terminal


_EXPECTED = "".join(_FULL_PIECES)


@pytest.mark.parametrize("crlf", [False, True])
def test_every_byte_split_point(crlf: bool) -> None:
    payload = _stream_bytes(crlf=crlf)
    for split in range(len(payload) + 1):
        text, terminal = _run_parser([payload[:split], payload[split:]])
        assert text == _EXPECTED, f"split={split} crlf={crlf}"
        assert terminal.done
        assert terminal.info["completion_tokens"] == 9
        assert "hidden" not in text


def test_seeded_random_chunk_boundaries() -> None:
    rng = random.Random(20261229)
    payload = _stream_bytes(crlf=True)
    for _trial in range(200):
        chunks: list[bytes] = []
        pos = 0
        while pos < len(payload):
            step = rng.randint(1, 17)
            chunks.append(payload[pos : pos + step])
            pos += step
        text, terminal = _run_parser(chunks)
        assert text == _EXPECTED
        assert terminal.info["total_tokens"] == 20


def test_error_after_partial_content_emits_only_prefix() -> None:
    parser = SSEChatParser()
    good = _record({"content": "kept "})
    chunks = parser.feed(f"data: {json.dumps(good)}\n")
    assert [c.text for c in chunks] == ["kept "]
    bad = {"error": {"message": "provider died mid-stream"}}
    with pytest.raises(LlamaCppUnavailable, match="provider died"):
        parser.feed(f"data: {json.dumps(bad)}\n")
    # No fabricated completion: finish() still requires [DONE].
    with pytest.raises(LlamaCppError):
        parser.finish()


def test_garbage_and_structurally_invalid_payloads() -> None:
    for payload in ["not json at all", "[1,2]", '"just a string"', "42", "null"]:
        parser = SSEChatParser()
        with pytest.raises(LlamaCppError):
            parser.feed(f"data: {payload}\n")


def test_long_error_message_is_bounded() -> None:
    parser = SSEChatParser()
    record = {"error": {"message": "PROMPT-SENTINEL " + "x" * 5000}}
    with pytest.raises(LlamaCppUnavailable) as caught:
        parser.feed(f"data: {json.dumps(record)}\n")
    assert len(str(caught.value)) <= 230


# -- context budget boundaries ---------------------------------------------------


def test_exact_fit_and_one_token_over(tmp_path: Path, monkeypatch: Any) -> None:
    # available = 4096 - 768 = 3328; required = tokens + 256.
    # tokens=3072 -> required 3328 (fits, comparison is strict >).
    opener = _Opener(response=_StubResponse([b"data: [DONE]\n"]))
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        monkeypatch.setattr(provider, "_tokenize", lambda handle, prompt, timeout: 3072)
        chunks = list(provider.generate_stream("fits exactly"))
        assert chunks[-1].done
        assert len(opener.calls) == 1

        monkeypatch.setattr(provider, "_tokenize", lambda handle, prompt, timeout: 3073)
        with pytest.raises(ContextBudgetExceeded) as caught:
            list(provider.generate_stream("one token over"))
        assert caught.value.required_tokens == 3329
        assert caught.value.available_tokens == 3328
        assert len(opener.calls) == 1  # chat never opened for the over-budget call
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_tokenizer_failure_falls_back_to_conservative_estimate(
    tmp_path: Path,
) -> None:
    # _make_provider's supervisor launches a fake proc with no HTTP
    # server, so the real _tokenize gets connection-refused -> None
    # -> conservative estimate governs (message says "estimated").
    opener = _Opener(response=_StubResponse([b"data: [DONE]\n"]))
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        with pytest.raises(ContextBudgetExceeded, match="estimated"):
            list(provider.generate_stream("x" * 20_000))
        assert opener.calls == []
    finally:
        supervisor.stop()


def test_long_unicode_prompt_rejected_before_wake(tmp_path: Path) -> None:
    # 5000 x 'é' = 10000 UTF-8 bytes -> estimate 3334 tokens;
    # 3334 + 256 > 3328 available. Must raise pre-lease/pre-wake.
    opener = _Opener(response=_StubResponse([b"data: [DONE]\n"]))
    supervisor, popen, provider = _make_provider(tmp_path, opener)
    try:
        with pytest.raises(ContextBudgetExceeded) as caught:
            list(provider.generate_stream("é" * 5000))
        assert caught.value.required_tokens == 3334 + 256
        assert opener.calls == []
        assert popen.calls == []  # sidecar never launched
        assert supervisor.diagnostics()["starts"] == 0
    finally:
        supervisor.stop()


def test_http_400_without_context_word_is_not_budget_error(tmp_path: Path) -> None:
    error = urllib.error.HTTPError(
        "http://127.0.0.1:9/v1/chat/completions",
        400,
        "Bad Request",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b'{"error": {"message": "invalid request: bad api key"}}'),
    )
    opener = _Opener(error=error)
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    try:
        with pytest.raises(LlamaCppUnavailable) as caught:
            list(provider.generate_stream("hello"))
        assert caught.value.status == 400
        assert not isinstance(caught.value, ContextBudgetExceeded)
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()


def test_provider_timeout_mid_stream_releases_lease(tmp_path: Path) -> None:
    # Clock jumps past the generation timeout between chunks: the
    # provider must raise (never fabricate the rest) and release.
    ticks = iter([0.0, 0.0, 10_000.0, 10_000.0, 10_000.0])
    opener = _Opener(
        response=_StubResponse(
            [
                b'data: {"choices": [{"delta": {"content": "part "}}]}\n',
                b'data: {"choices": [{"delta": {"content": "rest"}}]}\n',
                b"data: [DONE]\n",
            ]
        )
    )
    supervisor, _popen, provider = _make_provider(tmp_path, opener)
    provider._clock = lambda: next(ticks, 10_000.0)  # type: ignore[attr-defined]
    try:
        pieces: list[str] = []
        with pytest.raises(LlamaCppUnavailable, match="timeout"):
            for chunk in provider.generate_stream("hello"):
                pieces.append(chunk.text)
        assert "".join(pieces) == "part "
        assert supervisor.diagnostics()["active_leases"] == 0
    finally:
        supervisor.stop()
