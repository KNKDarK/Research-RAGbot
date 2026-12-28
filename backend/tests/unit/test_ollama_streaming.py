"""Ollama streaming generation tests (Phase 4B): JSON-lines reassembly
across arbitrary transport reads, failure taxonomy, closure contract.
Fake stream transports only — no server required and no model pulls.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from ragbot.config import Settings
from ragbot.providers.ollama import (
    OllamaClient,
    OllamaError,
    OllamaUnavailable,
)


def _record(obj: object) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


class FakeStreamTransport:
    """Yields preset byte chunks; records requests and closure."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.requests: list[tuple[str, str, object, float]] = []
        self.closed = False

    def __call__(
        self, method: str, url: str, payload: object, timeout: float
    ) -> Iterator[bytes]:
        self.requests.append((method, url, payload, timeout))

        def gen() -> Iterator[bytes]:
            try:
                yield from self.chunks
            finally:
                self.closed = True

        return gen()


def _client(transport: FakeStreamTransport) -> OllamaClient:
    settings = Settings.from_env({"RAG_LLM_MODEL": "fake-qwen:2b"})
    return OllamaClient(settings, timeout=3.0, stream_transport=transport)


def test_stream_reassembles_records_split_at_arbitrary_boundaries() -> None:
    full = (
        _record({"response": "Hello ", "done": False})
        + _record({"response": "wörld", "done": False})
        + _record({"response": "!", "done": True, "eval_count": 3})
    )
    # Split every 3 bytes: mid-record and mid-UTF-8-character splits.
    chunks = [full[i : i + 3] for i in range(0, len(full), 3)]
    transport = FakeStreamTransport(chunks)
    client = _client(transport)
    pieces = list(client.generate_stream("question"))
    assert "".join(chunk.text for chunk in pieces) == "Hello wörld!"
    assert pieces[-1].done is True
    assert pieces[-1].info == {"eval_count": 3}
    assert transport.closed is True
    method, url, payload, timeout = transport.requests[0]
    assert method == "POST"
    assert url.endswith("/api/generate")
    assert payload["model"] == "fake-qwen:2b"
    assert payload["stream"] is True
    assert payload["options"] == {
        "temperature": 0.1,
        "num_ctx": 8192,
        "num_predict": 1024,
    }
    assert timeout == 3.0


def test_multiple_records_in_one_read_and_blank_lines() -> None:
    blob = (
        b"\n"
        + _record({"response": "a", "done": False})
        + b"\n\n"
        + _record({"response": "b", "done": False})
        + _record({"response": "", "done": True})
        + b"\n"
    )
    transport = FakeStreamTransport([blob])
    pieces = list(_client(transport).generate_stream("q"))
    assert [chunk.text for chunk in pieces] == ["a", "b", ""]
    assert pieces[-1].done is True


def test_final_record_without_trailing_newline_is_accepted() -> None:
    blob = _record({"response": "x", "done": False}) + json.dumps(
        {"response": "y", "done": True}
    ).encode("utf-8")
    transport = FakeStreamTransport([blob])
    pieces = list(_client(transport).generate_stream("q"))
    assert "".join(chunk.text for chunk in pieces) == "xy"


def test_provider_error_record_raises_typed_error_and_closes() -> None:
    transport = FakeStreamTransport(
        [_record({"response": "part", "done": False}), _record({"error": "boom"})]
    )
    client = _client(transport)
    iterator = client.generate_stream("q")
    assert next(iterator).text == "part"
    with pytest.raises(OllamaError, match="boom"):
        next(iterator)
    assert transport.closed is True


def test_malformed_json_and_unexpected_eof_raise_and_close() -> None:
    transport = FakeStreamTransport([b"this is not json\n"])
    with pytest.raises(OllamaError, match="malformed JSON"):
        list(_client(transport).generate_stream("q"))
    assert transport.closed is True

    truncated = FakeStreamTransport([_record({"response": "x", "done": False})])
    with pytest.raises(OllamaError, match="without a terminal done"):
        list(_client(truncated).generate_stream("q"))
    assert truncated.closed is True


def test_invalid_shapes_are_rejected() -> None:
    cases = [
        _record([1, 2, 3]),  # non-object record
        _record({"response": 42, "done": True}),  # non-text fragment
        _record({"response": "x", "done": "yes"}),  # non-boolean done
    ]
    for blob in cases:
        transport = FakeStreamTransport([blob])
        with pytest.raises(OllamaError):
            list(_client(transport).generate_stream("q"))
        assert transport.closed is True


def test_thinking_fields_are_never_answer_text() -> None:
    blob = _record(
        {"thinking": "secret reasoning", "response": "", "done": False}
    ) + _record({"response": "final", "done": True})
    transport = FakeStreamTransport([blob])
    pieces = list(_client(transport).generate_stream("q"))
    assert "".join(chunk.text for chunk in pieces) == "final"
    assert all("secret" not in chunk.text for chunk in pieces)


def test_exact_concatenation_without_added_whitespace() -> None:
    blob = b"".join(
        _record({"response": fragment, "done": False})
        for fragment in ["a", "", " b ", "c"]
    ) + _record({"response": "", "done": True})
    transport = FakeStreamTransport([blob])
    pieces = list(_client(transport).generate_stream("q"))
    assert "".join(chunk.text for chunk in pieces) == "a b c"


def test_early_consumer_close_closes_transport() -> None:
    blob = _record({"response": "one", "done": False}) + _record(
        {"response": "two", "done": True}
    )
    transport = FakeStreamTransport([blob])
    iterator = _client(transport).generate_stream("q")
    assert next(iterator).text == "one"
    iterator.close()
    assert transport.closed is True


def test_connect_failure_and_http_error_propagate() -> None:
    def unreachable(method: str, url: str, payload: object, timeout: float):
        raise OllamaUnavailable("connection refused")
        yield b""  # pragma: no cover - makes this a generator

    settings = Settings.from_env({"RAG_LLM_MODEL": "fake-qwen:2b"})
    client = OllamaClient(settings, stream_transport=unreachable)
    with pytest.raises(OllamaUnavailable):
        list(client.generate_stream("q"))

    def http_error(method: str, url: str, payload: object, timeout: float):
        raise OllamaError(
            "Ollama POST /api/generate returned HTTP 404: model not found", status=404
        )
        yield b""  # pragma: no cover

    client = OllamaClient(settings, stream_transport=http_error)
    with pytest.raises(OllamaError, match="404") as excinfo:
        list(client.generate_stream("q"))
    assert excinfo.value.status == 404


def test_missing_model_configuration_is_refused_before_transport() -> None:
    transport = FakeStreamTransport([])
    settings = Settings.from_env({})
    client = OllamaClient(settings, stream_transport=transport)
    with pytest.raises(Exception, match="RAG_LLM_MODEL|not configured|llm"):
        list(client.generate_stream("q"))
    assert transport.requests == []


def test_no_pull_or_gpu_fields_in_request_payload() -> None:
    transport = FakeStreamTransport([_record({"response": "", "done": True})])
    list(_client(transport).generate_stream("q"))
    payload = transport.requests[0][2]
    assert "pull" not in payload
    assert not any("gpu" in key.lower() for key in payload)
    assert not any("gpu" in key.lower() for key in payload["options"])
