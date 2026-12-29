"""§4 SSEChatParser tests: fragmentation, UTF-8 splits, error shapes.

The parser is transport-independent: every case feeds crafted SSE
bytes/text directly, including byte-at-a-time fragmentation.
"""

from __future__ import annotations

import json

import pytest

from ragbot.providers.base import GenerationChunk
from ragbot.providers.llama_cpp import (
    ContextBudgetExceeded,
    LlamaCppError,
    LlamaCppUnavailable,
    SSEChatParser,
)


def _event(content: str | None = None, **extra: object) -> str:
    delta: dict[str, object] = {}
    if content is not None:
        delta["content"] = content
    delta.update(extra)
    record = {"choices": [{"delta": delta, "finish_reason": None}]}
    return f"data: {json.dumps(record, ensure_ascii=False)}\n"


def _collect(parser: SSEChatParser, pieces: list[str]) -> str:
    return "".join(pieces)


def test_exact_concatenation_across_records() -> None:
    parser = SSEChatParser()
    chunks = parser.feed(_event("The ") + _event("test ") + _event("passed."))
    assert [c.text for c in chunks] == ["The ", "test ", "passed."]
    assert all(not c.done for c in chunks)
    chunks = parser.feed("data: [DONE]\n")
    assert chunks == []
    assert parser.saw_done
    terminal = parser.finish()
    assert terminal.done
    assert terminal.text == ""


def test_multiple_records_in_one_feed_and_partial_line_buffering() -> None:
    parser = SSEChatParser()
    out = parser.feed(_event("ab") + 'data: {"choices": [{"delta": {"con')
    assert [c.text for c in out] == ["ab"]
    out = parser.feed('tent": "cd"}}]}\n')
    assert [c.text for c in out] == ["cd"]


def test_byte_at_a_time_fragmentation_including_split_utf8() -> None:
    parser = SSEChatParser()
    payload = (
        _event("café → résumé ") + _event("ünïcödé ✓") + "data: [DONE]\n"
    ).encode("utf-8")
    pieces: list[str] = []
    for index in range(len(payload)):
        pieces.extend(c.text for c in parser.feed_bytes(payload[index : index + 1]))
    assert _collect(parser, pieces) == "café → résumé ünïcödé ✓"
    assert parser.finish().done


def test_crlf_framing_and_comments_and_blank_lines() -> None:
    parser = SSEChatParser()
    stream = (
        ": keep-alive\r\n"
        "\r\n"
        + _event("one").replace("\n", "\r\n")
        + ":another comment\r\n"
        + _event("two").replace("\n", "\r\n")
        + "data: [DONE]\r\n"
    )
    chunks = parser.feed(stream)
    assert [c.text for c in chunks] == ["one", "two"]
    assert parser.finish().done


def test_done_without_trailing_newline_flushed_by_finish() -> None:
    parser = SSEChatParser()
    parser.feed(_event("x"))
    parser.feed("data: [DONE]")  # no newline yet
    assert not parser.saw_done
    terminal = parser.finish()
    assert terminal.done


def test_eof_without_done_raises_never_fabricates_completion() -> None:
    parser = SSEChatParser()
    parser.feed(_event("partial"))
    with pytest.raises(LlamaCppError, match="before \\[DONE\\]"):
        parser.finish()


def test_empty_stream_finish_raises() -> None:
    parser = SSEChatParser()
    with pytest.raises(LlamaCppError):
        parser.finish()


def test_malformed_json_raises() -> None:
    parser = SSEChatParser()
    with pytest.raises(LlamaCppError, match="malformed JSON"):
        parser.feed("data: {not json}\n")


def test_non_object_record_raises() -> None:
    parser = SSEChatParser()
    with pytest.raises(LlamaCppError, match="unexpected"):
        parser.feed("data: [1, 2, 3]\n")


def test_provider_error_payload_raises_unavailable() -> None:
    parser = SSEChatParser()
    record = {"error": {"message": "model exploded", "code": 500}}
    with pytest.raises(LlamaCppUnavailable, match="model exploded"):
        parser.feed(f"data: {json.dumps(record)}\n")


def test_provider_error_string_payload() -> None:
    parser = SSEChatParser()
    with pytest.raises(LlamaCppUnavailable, match="plain failure"):
        parser.feed('data: {"error": "plain failure"}\n')


def test_context_error_payload_maps_to_budget_exceeded() -> None:
    parser = SSEChatParser()
    record = {"error": {"message": "n_ctx limit reached: context length exceeded"}}
    with pytest.raises(ContextBudgetExceeded):
        parser.feed(f"data: {json.dumps(record)}\n")


def test_reasoning_deltas_are_dropped_never_emitted() -> None:
    parser = SSEChatParser()
    chunks = parser.feed(
        _event(None, reasoning_content="secret chain of thought")
        + _event("visible", reasoning_content="more secrets")
        + _event(" answer")
    )
    joined = "".join(c.text for c in chunks)
    assert joined == "visible answer"
    assert "secret" not in joined
    parser.feed("data: [DONE]\n")
    terminal = parser.finish()
    assert "secret" not in terminal.text


def test_usage_and_finish_reason_captured_in_terminal_info() -> None:
    parser = SSEChatParser()
    parser.feed(_event("hi"))
    usage_record = {
        "choices": [],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }
    finish_record = {
        "choices": [{"delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }
    parser.feed(f"data: {json.dumps(usage_record)}\n")
    parser.feed(f"data: {json.dumps(finish_record)}\n")
    parser.feed("data: [DONE]\n")
    terminal = parser.finish()
    assert terminal.info["prompt_tokens"] == 11
    assert terminal.info["completion_tokens"] == 7
    assert terminal.info["total_tokens"] == 18
    assert terminal.info["finish_reason"] == "stop"


def test_non_integer_usage_values_not_promoted() -> None:
    parser = SSEChatParser()
    record = {"choices": [], "usage": {"prompt_tokens": True, "completion_tokens": "7"}}
    parser.feed(f"data: {json.dumps(record)}\n")
    parser.feed("data: [DONE]\n")
    terminal = parser.finish()
    assert "prompt_tokens" not in terminal.info
    assert "completion_tokens" not in terminal.info
    assert terminal.info["usage"]["prompt_tokens"] is True


def test_non_text_content_delta_raises() -> None:
    parser = SSEChatParser()
    record = {"choices": [{"delta": {"content": 42}}]}
    with pytest.raises(LlamaCppError, match="not text"):
        parser.feed(f"data: {json.dumps(record)}\n")


def test_empty_and_missing_content_deltas_emit_nothing() -> None:
    parser = SSEChatParser()
    chunks = parser.feed(_event("") + _event(None) + _event("kept"))
    assert [c.text for c in chunks] == ["kept"]


def test_message_shape_fallback_for_non_streaming_records() -> None:
    parser = SSEChatParser()
    record = {"choices": [{"message": {"content": "whole answer"}}]}
    chunks = parser.feed(f"data: {json.dumps(record)}\n")
    assert [c.text for c in chunks] == ["whole answer"]


def test_data_prefix_without_space_and_other_sse_fields_ignored() -> None:
    parser = SSEChatParser()
    record = {"choices": [{"delta": {"content": "tight"}}]}
    chunks = parser.feed(f"event: message\ndata:{json.dumps(record)}\nid: 7\n")
    assert [c.text for c in chunks] == ["tight"]


def test_chunks_are_generation_chunks() -> None:
    parser = SSEChatParser()
    (chunk,) = parser.feed(_event("typed"))
    assert isinstance(chunk, GenerationChunk)
    assert chunk.info == {}
